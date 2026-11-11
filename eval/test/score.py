#!/usr/bin/env python3
"""Hidden-test scorer for RouterBench dynamic-pool routing.

Every method directory under ``outputs/predictions/`` is scored (plus any
method registered in ``scoring/scores_train.json``).  A method provides
``test.npz`` with one array ``trial_XXX`` per trial: shape
``(n_hidden_prompts, n_test_models)``, the estimated probability that each
test-pool model answers each hidden prompt incorrectly (values in [0, 1];
rows follow ``routerbench_hidden_prompts.pkl``, columns follow the trial's
``test_models`` order).

The scorer owns everything else: hidden correctness and per-prompt costs (from
the checksum-verified raw artifact), the model pools of each trial, the
lambda sweep, the relative-cost anchors and the quality-neutral target.  A
missing, malformed or out-of-range prediction fails the whole method, which
then receives the worst value of every metric.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from eval.test.common import (
    EXPERIMENT,
    METRICS,
    N_TRIALS,
    RAW_PATH,
    WORST,
    load_raw,
    make_trials,
    partition,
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
            results = data.get("experiments", {}).get(EXPERIMENT, {}).get("results", {})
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", default="outputs/predictions")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--details", default="outputs/eval/details_test.json")
    parser.add_argument("--raw", default=str(RAW_PATH))
    parser.add_argument("--limit-trials", type=int, default=None, help="debug only")
    args = parser.parse_args()

    output = Path(args.output)
    details_path = Path(args.details) if args.details else None
    if output.exists():
        output.unlink()
    pred_dir = Path(args.predictions_dir)
    names = _method_names(pred_dir, Path(args.train_scores))
    worst = {m: dict(WORST) for m in names}

    try:
        raw = load_raw(Path(args.raw))
    except Exception as exc:  # noqa: BLE001
        print(f"[eval/test] ground truth unavailable: {exc}", file=sys.stderr)
        _write(output, worst, {"error": str(exc)}, details_path)
        return 2

    part = partition(raw)
    trials = make_trials(len(part.public_rows), len(raw.prompts), len(raw.model_names), N_TRIALS)
    if args.limit_trials:
        trials = trials[: args.limit_trials]
    hidden = part.hidden_rows
    correct_h = raw.correctness[hidden]
    cost_h = raw.costs[hidden]

    results: dict[str, dict[str, float]] = {}
    details: dict = {"n_hidden": int(len(hidden)), "n_trials": len(trials), "methods": {}}
    for name in names:
        try:
            preds = _load_predictions(
                pred_dir / name / "test.npz", len(trials), len(hidden), len(trials[0]["test_models"])
            )
        except ValueError as exc:
            print(f"[eval/test] {name}: FAILED ({exc}) -> worst values", file=sys.stderr)
            results[name] = dict(WORST)
            details["methods"][name] = {"status": f"failed: {exc}"}
            continue
        rows = []
        for tr, gamma in zip(trials, preds):
            cols = tr["test_models"]
            rows.append(trial_metrics(gamma, correct_h[:, cols], cost_h[:, cols]))
        results[name] = {k: float(np.mean([r[k] for r in rows])) for k in METRICS}
        details["methods"][name] = {
            "status": "ok",
            "per_trial": {k: [r[k] for r in rows] for k in METRICS},
        }
        print(f"[eval/test] {name}: " + ", ".join(f"{k}={results[name][k]:.4f}" for k in METRICS))

    _write(output, results, details, details_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
