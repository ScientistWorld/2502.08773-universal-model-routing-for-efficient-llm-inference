#!/usr/bin/env python3
"""Development (train-slice) scorer: dynamic-pool routing among the public dev LLMs.

Reads ``data/llm_pool/public_labels.json`` (the development pool's 0/1
correctness on the public ``dev`` prompts and each model's cost) and
``data/llm_pool/trials.json``.  Each method directory under
``outputs/predictions/`` provides ``train.npz`` with one array ``trial_XXX``
per trial: shape ``(n_dev_prompts, 10)``, the estimated probability that each
model of the trial's ``dev_pool`` answers each dev prompt incorrectly (values
in [0, 1]; rows follow the ``dev`` ids of ``public_labels.json``, columns
follow the trial's ``dev_pool`` order).

The scorer applies the cost-adjusted routing rule over a fixed lambda sweep,
computes realised quality and cost from the public labels, and summarises
each trial's deferral curve.  Invalid or missing predictions fail the method
(worst value in every metric).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

EXPERIMENT = "dynamic_pool_open_llms"
SLICE = "train"
METRICS = ("area25", "area50", "area", "quality_at_25", "quality_at_75", "qnc")
WORST = {"area25": 0.0, "area50": 0.0, "area": 0.0, "quality_at_25": 0.0, "quality_at_75": 0.0, "qnc": 1.0}
N_LAMBDA = 400


def _lambda_grid(model_cost: np.ndarray) -> np.ndarray:
    span = float(model_cost.max() - model_cost.min())
    gaps = np.abs(model_cost[:, None] - model_cost[None, :])
    gaps = gaps[gaps > 0]
    if span <= 0 or gaps.size == 0:
        return np.array([1.0])
    return np.geomspace(1e-6 / span, 2.0 / float(gaps.min()), N_LAMBDA)


def _summarise(gamma: np.ndarray, correct: np.ndarray, cost: np.ndarray) -> dict[str, float]:
    model_cost = cost.mean(axis=0)
    cmin, cmax = float(model_cost.min()), float(model_cost.max())
    target = float(correct.mean(axis=0).max())
    grid = _lambda_grid(model_cost)
    qs, cs = [], []
    for start in range(0, len(grid), 50):
        lam = grid[start : start + 50]
        pick = np.argmin(gamma[None, :, :] + lam[:, None, None] * model_cost[None, None, :], axis=2).T
        qs.extend(np.take_along_axis(correct, pick, axis=1).mean(axis=0).tolist())
        cs.extend(np.take_along_axis(cost, pick, axis=1).mean(axis=0).tolist())
    cheapest = int(np.argmin(model_cost))
    qs.append(float(correct[:, cheapest].mean()))
    cs.append(float(model_cost[cheapest]))
    span = cmax - cmin
    rel = (np.asarray(cs) - cmin) / span if span > 0 else np.zeros(len(cs))
    ux, inverse = np.unique(rel, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    uy = np.bincount(inverse, weights=np.asarray(qs)) / np.bincount(inverse)

    def area(limit: float) -> float:
        pts = np.unique(np.concatenate([[0.0, limit], ux[(ux > 0.0) & (ux < limit)]]))
        vals = np.interp(pts, ux, uy)
        return float(np.sum(np.diff(pts) * (vals[1:] + vals[:-1]) / 2.0))

    xs = np.unique(np.concatenate([[0.0, 1.0], ux[(ux > 0.0) & (ux < 1.0)]]))
    ys = np.interp(xs, ux, uy)
    qnc = 1.0
    for i in range(len(xs)):
        if ys[i] >= target - 1e-12:
            if i == 0:
                qnc = 0.0
            else:
                lo, hi = ys[i - 1], ys[i]
                frac = (target - lo) / (hi - lo) if hi > lo else 1.0
                qnc = float(xs[i - 1] + min(max(frac, 0.0), 1.0) * (xs[i] - xs[i - 1]))
            break
    return {
        "area25": area(0.25),
        "area50": area(0.5),
        "area": area(1.0),
        "quality_at_25": float(np.interp(0.25, ux, uy)),
        "quality_at_75": float(np.interp(0.75, ux, uy)),
        "qnc": qnc,
    }


def _read_predictions(path: Path, shapes: list[tuple[int, int]]) -> list[np.ndarray]:
    try:
        return _read_unchecked(path, shapes)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - malformed archives fail the method, not the scorer
        raise ValueError(f"unreadable predictions in {path}: {type(exc).__name__}: {exc}") from exc


def _read_unchecked(path: Path, shapes: list[tuple[int, int]]) -> list[np.ndarray]:
    if not path.is_file():
        raise ValueError(f"missing prediction file {path}")
    try:
        archive = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"unreadable prediction file {path}: {exc}") from exc
    arrays = []
    with archive:
        for t, shape in enumerate(shapes):
            key = f"trial_{t:03d}"
            if key not in archive.files:
                raise ValueError(f"{path} lacks {key}")
            arr = archive[key]
            if arr.dtype.kind not in "fiu" or arr.shape != shape:
                raise ValueError(f"{key}: dtype {arr.dtype} shape {arr.shape}, expected {shape}")
            arr = arr.astype(np.float64)
            if not np.all(np.isfinite(arr)) or arr.min() < 0.0 or arr.max() > 1.0:
                raise ValueError(f"{key} has non-finite or out-of-range values")
            arrays.append(arr)
    return arrays


_CTX: dict = {}


def _score_one(name: str):
    c = _CTX
    shapes = [(c["n_dev"], len(tr["dev_pool"])) for tr in c["trials"]]
    try:
        preds = _read_predictions(c["pred_dir"] / name / "train.npz", shapes)
    except ValueError as exc:
        print(f"[eval/train] {name}: FAILED ({exc}) -> worst values", file=sys.stderr, flush=True)
        return dict(WORST), {"status": f"failed: {exc}"}
    per_trial = []
    for tr, gamma in zip(c["trials"], preds):
        corr = np.stack([c["correct"][s] for s in tr["dev_pool"]], axis=1)
        cost = np.tile(np.asarray([float(c["models"][s]["cost"]) for s in tr["dev_pool"]]), (c["n_dev"], 1))
        per_trial.append(_summarise(gamma, corr, cost))
    res = {k: float(np.mean([r[k] for r in per_trial])) for k in METRICS}
    print(f"[eval/train] {name}: " + ", ".join(f"{k}={res[k]:.4f}" for k in METRICS), flush=True)
    return res, {"status": "ok", "per_trial": {k: [r[k] for r in per_trial] for k in METRICS}}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", default="outputs/predictions")
    parser.add_argument("--labels", default="data/llm_pool/public_labels.json")
    parser.add_argument("--trials", default="data/llm_pool/trials.json")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--details", default="outputs/eval/details_train.json")
    parser.add_argument("--limit-trials", type=int, default=None, help="debug only")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        output.unlink()
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    spec = json.loads(Path(args.trials).read_text(encoding="utf-8"))
    n_dev = len(labels["ids"]["dev"])
    models = {m["slug"]: m for m in labels["dev_models"]}
    correct = {s: np.frombuffer(m["dev"].encode("ascii"), dtype=np.uint8).astype(np.float64) - ord("0")
               for s, m in models.items()}
    trials = spec["trials"][: args.limit_trials] if args.limit_trials else spec["trials"]

    pred_dir = Path(args.predictions_dir)
    methods = sorted(
        p.name for p in pred_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    ) if pred_dir.is_dir() else []

    results, details = {}, {"n_dev_prompts": n_dev, "n_trials": len(trials), "methods": {}}
    _CTX.update(pred_dir=pred_dir, trials=trials, correct=correct, models=models, n_dev=n_dev)
    workers = max(1, min(args.workers, len(methods)))
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            outcomes = list(ex.map(_score_one, methods))
    else:
        outcomes = [_score_one(name) for name in methods]
    for name, (res, det) in zip(methods, outcomes):
        results[name] = res
        details["methods"][name] = det

    scores = {"slice": SLICE, "experiments": {EXPERIMENT: {"results": results}}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    if args.details:
        Path(args.details).parent.mkdir(parents=True, exist_ok=True)
        Path(args.details).write_text(json.dumps(details), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
