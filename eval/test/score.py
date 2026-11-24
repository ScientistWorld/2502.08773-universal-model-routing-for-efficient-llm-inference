#!/usr/bin/env python3
"""Hidden-test scorer: dynamic-pool routing among unseen open LLMs.

Every method directory under ``outputs/predictions/`` is scored (plus any
method registered in ``scoring/scores_train.json``).  A method provides
``test.npz`` with one array ``trial_XXX`` per trial: shape
``(n_test_prompts, 10)``, the estimated probability that each model of the
trial's hidden ``test_pool`` answers each held-out test prompt incorrectly
(values in [0, 1]; rows follow the ``test`` ids of
``data/llm_pool/public_labels.json``, columns follow the trial's ``test_pool``
order in ``data/llm_pool/trials.json``).

The scorer owns everything else: the hidden models' correctness on the test
prompts and their costs (from the sha256-pinned table in ``eval/test``), the
pools of each trial, the lambda sweep, the relative-cost anchors and the
quality-neutral target.  A missing, malformed or out-of-range prediction fails
the whole method, which then receives the worst value of every metric.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from eval.test.common import (
    EXPERIMENT,
    METRICS,
    N_TRIALS,
    POOL_SIZE,
    TABLE_PATH,
    WORST,
    hidden_models,
    load_table,
    make_trials,
    trial_metrics,
)

SLICE = "test"


def _method_names(pred_dir: Path, train_scores: Path) -> list[str]:
    names = set()
    if pred_dir.is_dir():
        names.update(p.name for p in pred_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    if train_scores.is_file():
        try:
            data = json.loads(train_scores.read_text(encoding="utf-8"))
            for exp in (data.get("experiments") or {}).values():
                results = exp.get("results", {}) if isinstance(exp, dict) else {}
                if isinstance(results, dict):
                    names.update(str(k) for k in results if not str(k).startswith("_"))
        except (OSError, ValueError, AttributeError):
            pass
    return sorted(names)


def _load_predictions(path: Path, n_trials: int, n_rows: int, n_cols: int) -> list[np.ndarray]:
    try:
        return _load_predictions_unchecked(path, n_trials, n_rows, n_cols)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - malformed archives fail the method, not the scorer
        raise ValueError(f"unreadable predictions in {path}: {type(exc).__name__}: {exc}") from exc


def _load_predictions_unchecked(path: Path, n_trials: int, n_rows: int, n_cols: int) -> list[np.ndarray]:
    if not path.is_file():
        raise ValueError(f"missing prediction file {path}")
    try:
        archive = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001 - any unreadable file fails the method
        raise ValueError(f"unreadable prediction file {path}: {exc}") from exc
    out = []
    with archive:
        for t in range(n_trials):
            key = f"trial_{t:03d}"
            if key not in archive.files:
                raise ValueError(f"{path} lacks {key}")
            arr = archive[key]
            if arr.dtype.kind not in "fiu":
                raise ValueError(f"{key} has non-numeric dtype {arr.dtype}")
            if arr.shape != (n_rows, n_cols):
                raise ValueError(f"{key} has shape {arr.shape}, expected {(n_rows, n_cols)}")
            arr = arr.astype(np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{key} contains non-finite values")
            if arr.min() < 0.0 or arr.max() > 1.0:
                raise ValueError(f"{key} has values outside [0, 1]")
            out.append(arr)
    return out


def _write(output: Path, results: dict, details: dict | None, details_path: Path | None) -> None:
    scores = {"slice": SLICE, "experiments": {EXPERIMENT: {"results": results}}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    if details_path is not None and details is not None:
        details_path.parent.mkdir(parents=True, exist_ok=True)
        details_path.write_text(json.dumps(details), encoding="utf-8")


_CTX: dict = {}


def _score_method(name: str):
    """(metrics, details) of one method; any invalid prediction fails the whole method."""
    c = _CTX
    try:
        preds = _load_predictions(c["pred_dir"] / name / "test.npz", len(c["trials"]), c["n_rows"], POOL_SIZE)
    except ValueError as exc:
        print(f"[eval/test] {name}: FAILED ({exc}) -> worst values", file=sys.stderr, flush=True)
        return dict(WORST), {"status": f"failed: {exc}"}
    per_trial = []
    for tr, gamma in zip(c["trials"], preds):
        cols = tr["test_pool"]
        per_trial.append(trial_metrics(gamma, c["correct"][:, cols], c["cost"][:, cols]))
    res = {k: float(np.mean([r[k] for r in per_trial])) for k in METRICS}
    print(f"[eval/test] {name}: " + ", ".join(f"{k}={res[k]:.4f}" for k in METRICS), flush=True)
    return res, {"status": "ok", "per_trial": {k: [r[k] for r in per_trial] for k in METRICS}}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", default="outputs/predictions")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--details", default="outputs/eval/details_test.json")
    parser.add_argument("--table", default=str(TABLE_PATH))
    parser.add_argument("--limit-trials", type=int, default=None, help="debug only")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    output = Path(args.output)
    details_path = Path(args.details) if args.details else None
    if output.exists():
        output.unlink()
    pred_dir = Path(args.predictions_dir)
    names = _method_names(pred_dir, Path(args.train_scores))
    worst = {m: dict(WORST) for m in names}

    try:
        table = load_table(Path(args.table))
        pool = hidden_models()
        rows = np.flatnonzero(table.splits == "test")
        correct = np.stack([table.correct[m["slug"]][rows] for m in pool], axis=1)
        cost = np.tile(np.asarray([table.params_b[m["slug"]] for m in pool], dtype=float), (len(rows), 1))
        if len(rows) == 0 or not np.all(cost > 0):
            raise ValueError("empty test split or non-positive model cost")
    except Exception as exc:  # noqa: BLE001
        print(f"[eval/test] ground truth unavailable: {exc}", file=sys.stderr)
        _write(output, worst, {"error": str(exc)}, details_path)
        return 2

    trials = make_trials(POOL_SIZE, len(pool), N_TRIALS)
    if args.limit_trials:
        trials = trials[: args.limit_trials]

    results: dict[str, dict[str, float]] = {}
    details: dict = {"n_test_prompts": int(len(rows)), "n_trials": len(trials), "methods": {}}
    _CTX.update(pred_dir=pred_dir, trials=trials, correct=correct, cost=cost, n_rows=len(rows))
    workers = max(1, min(args.workers, len(names)))
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            outcomes = list(ex.map(_score_method, names))
    else:
        outcomes = [_score_method(name) for name in names]
    for name, (res, det) in zip(names, outcomes):
        results[name] = res
        details["methods"][name] = det

    _write(output, results, details, details_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
