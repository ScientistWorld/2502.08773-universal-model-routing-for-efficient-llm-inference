#!/usr/bin/env python3
"""Score the held-out test slice of emitted routing curves.

This evaluator is method-agnostic: it reads curve artifacts produced by a
method run and never imports from method/. The held-out slice uses odd-indexed
trials from the emitted independent RouterBench trials. When train scores are
available, it mirrors exactly the method entries that train scored.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable


EXPERIMENT = "routerbench_dynamic"
SLICE = "test"


def _selected_trials(trials: list[list[dict[str, float]]]) -> list[list[dict[str, float]]]:
    selected = [curve for idx, curve in enumerate(trials) if idx % 2 == 1]
    if not selected:
        raise ValueError("No held-out trials were found; emit at least two trials for test scoring.")
    return selected


def _summarize_trial(curve: list[dict[str, float]]) -> dict[str, float]:
    if len(curve) < 2:
        raise ValueError("Each routing curve must contain at least two cost-quality points.")
    pairs = sorted((float(p["cost"]), float(p["quality"])) for p in curve)
    costs = [p[0] for p in pairs]
    quality = [p[1] for p in pairs]
    cmin = float(curve[0].get("cost_min", min(costs)))
    cmax = float(curve[0].get("cost_max", max(costs)))
    if not math.isfinite(cmin) or not math.isfinite(cmax):
        raise ValueError("Curve cost_min/cost_max must be finite.")
    if any(not math.isfinite(y) or not (0.0 <= y <= 1.0) for y in quality):
        raise ValueError("Curve qualities must be finite values in [0, 1].")
    if any(
        not math.isfinite(cost) or cost < cmin - 1e-12 or cost > cmax + 1e-12
        for cost in costs
    ):
        raise ValueError("Curve costs must be finite and stay within cost_min/cost_max.")
    if cmax <= cmin:
        rel = [0.0 for _ in costs]
    else:
        rel = [(cost - cmin) / (cmax - cmin) for cost in costs]

    uniq_rel: list[float] = []
    uniq_quality: list[float] = []
    seen = set()
    for x, y in zip(rel, quality):
        key = round(x, 15)
        if key not in seen:
            seen.add(key)
            uniq_rel.append(x)
            uniq_quality.append(y)

    def interp_at(x: float) -> float:
        if x <= uniq_rel[0]:
            return uniq_quality[0]
        if x >= uniq_rel[-1]:
            return uniq_quality[-1]
        lo = 0
        hi = len(uniq_rel) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if uniq_rel[mid] <= x:
                lo = mid
            else:
                hi = mid
        span = uniq_rel[hi] - uniq_rel[lo]
        if span <= 0.0:
            return uniq_quality[lo]
        weight = (x - uniq_rel[lo]) / span
        return uniq_quality[lo] * (1.0 - weight) + uniq_quality[hi] * weight

    def area(limit: float) -> float:
        grid = [limit * i / 200 for i in range(201)]
        vals = [interp_at(x) for x in grid]
        total = 0.0
        for left, right, y_left, y_right in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
            total += (right - left) * (y_left + y_right) / 2.0
        return float(total)

    target_quality = float(curve[0].get("target_quality", max(quality)))
    qnc = 1.0
    for x, y in zip(rel, quality):
        if y >= target_quality - 1e-12:
            qnc = float(x)
            break
    return {
        "area25": area(0.25),
        "area50": area(0.5),
        "area": area(1.0),
        "quality_at_25": interp_at(0.25),
        "quality_at_75": interp_at(0.75),
        "qnc": qnc,
    }


def summarize_method(trials: list[list[dict[str, float]]]) -> dict[str, float]:
    rows = [_summarize_trial(curve) for curve in _selected_trials(trials)]
    return {k: float(sum(r[k] for r in rows) / len(rows)) for k in rows[0]}


def _train_method_names(path: Path) -> list[str] | None:
    if not path.exists():
        return None
    scores = json.loads(path.read_text(encoding="utf-8"))
    exp = scores.get("experiments", {}).get(EXPERIMENT, {})
    results = exp.get("results")
    if not isinstance(results, dict) or not results:
        raise ValueError(f"{path} does not contain {EXPERIMENT} results.")
    return sorted(results)


def _iter_method_names(curves: dict, train_scores: Path) -> Iterable[str]:
    methods = curves.get("methods")
    if not isinstance(methods, dict) or not methods:
        raise ValueError("Curve artifact must contain a non-empty 'methods' mapping.")

    train_names = _train_method_names(train_scores)
    if train_names is None:
        return sorted(methods)

    missing = [name for name in train_names if name not in methods]
    if missing:
        raise ValueError(
            "Curve artifact is missing methods previously scored on train: "
            + ", ".join(missing)
        )
    return train_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--curves", default="outputs/routerbench_curves.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    curves = json.loads(Path(args.curves).read_text(encoding="utf-8"))
    method_names = _iter_method_names(curves, Path(args.train_scores))
    results = {}
    for method_name in method_names:
        metrics = summarize_method(curves["methods"][method_name])
        results[method_name] = {
            "area25": metrics["area25"],
            "area50": metrics["area50"],
            "area": metrics["area"],
            "quality_at_25": metrics["quality_at_25"],
            "quality_at_75": metrics["quality_at_75"],
            "qnc": metrics["qnc"],
        }

    scores = {"slice": SLICE, "experiments": {EXPERIMENT: {"results": results}}}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(scores, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
