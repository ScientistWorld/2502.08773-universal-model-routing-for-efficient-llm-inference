#!/usr/bin/env python3
"""Development (train-slice) scorer for RouterBench dynamic-pool routing.

Reads the public RouterBench table and ``data/downloads/trials.json``.  Each
method directory under ``outputs/predictions/`` provides ``train.npz`` with
one array ``trial_XXX`` per trial: shape ``(n_dev_test_prompts,
n_test_models)``, the estimated probability that each test-pool model answers
each dev-test prompt incorrectly (values in [0, 1]; rows follow the trial's
``dev_test`` index list, columns follow its ``test_models`` order).

The scorer applies the cost-adjusted routing rule over a fixed lambda sweep,
computes realised quality and cost from the public labels, and summarises
each trial's deferral curve.  Invalid or missing predictions fail the method
(worst value in every metric).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXPERIMENT = "routerbench_dynamic"
SLICE = "train"
METRICS = ("area25", "area50", "area", "quality_at_25", "quality_at_75", "qnc")
WORST = {"area25": 0.0, "area50": 0.0, "area": 0.0, "quality_at_25": 0.0, "quality_at_75": 0.0, "qnc": 1.0}
N_LAMBDA = 400
COST_SUFFIX = "|total_cost"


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", default="outputs/predictions")
    parser.add_argument("--public", default="data/downloads/routerbench_public.pkl")
    parser.add_argument("--trials", default="data/downloads/trials.json")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--details", default="outputs/eval/details_train.json")
    parser.add_argument("--limit-trials", type=int, default=None, help="debug only")
    args = parser.parse_args()

    import pandas as pd

    output = Path(args.output)
    if output.exists():
        output.unlink()
    spec = json.loads(Path(args.trials).read_text(encoding="utf-8"))
    names_all = spec["model_names"]
    table = pd.read_pickle(args.public)
    correct = table[names_all].to_numpy(float)
    cost = table[[f"{m}{COST_SUFFIX}" for m in names_all]].to_numpy(float)
    trials = spec["trials"][: args.limit_trials] if args.limit_trials else spec["trials"]
    col = {m: j for j, m in enumerate(names_all)}

    pred_dir = Path(args.predictions_dir)
    methods = sorted(
        p.name for p in pred_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    ) if pred_dir.is_dir() else []

    results, details = {}, {"n_trials": len(trials), "methods": {}}
    for name in methods:
        shapes = [(len(tr["dev_test"]), len(tr["test_models"])) for tr in trials]
        try:
            preds = _read_predictions(pred_dir / name / "train.npz", shapes)
        except ValueError as exc:
            print(f"[eval/train] {name}: FAILED ({exc}) -> worst values", file=sys.stderr)
            results[name] = dict(WORST)
            details["methods"][name] = {"status": f"failed: {exc}"}
            continue
        per_trial = []
        for tr, gamma in zip(trials, preds):
            rows = np.asarray(tr["dev_test"], dtype=np.int64)
            cols = [col[m] for m in tr["test_models"]]
            per_trial.append(_summarise(gamma, correct[np.ix_(rows, cols)], cost[np.ix_(rows, cols)]))
        results[name] = {k: float(np.mean([r[k] for r in per_trial])) for k in METRICS}
        details["methods"][name] = {"status": "ok", "per_trial": {k: [r[k] for r in per_trial] for k in METRICS}}
        print(f"[eval/train] {name}: " + ", ".join(f"{k}={results[name][k]:.4f}" for k in METRICS))

    scores = {"slice": SLICE, "experiments": {EXPERIMENT: {"results": results}}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    if args.details:
        Path(args.details).parent.mkdir(parents=True, exist_ok=True)
        Path(args.details).write_text(json.dumps(details), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
