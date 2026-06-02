#!/usr/bin/env python3
"""Score emitted routing curves without importing the method implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _summarize_trial(curve):
    pairs = sorted((float(p["cost"]), float(p["quality"])) for p in curve)
    costs = [p[0] for p in pairs]
    quality = [p[1] for p in pairs]
    cmin = float(curve[0].get("cost_min", min(costs)))
    cmax = float(curve[0].get("cost_max", max(costs)))
    if cmax <= cmin:
        rel = [0.0 for _ in costs]
    else:
        rel = [(cost - cmin) / (cmax - cmin) for cost in costs]

    uniq_rel = []
    uniq_quality = []
    seen = set()
    for x, y in zip(rel, quality):
        key = round(x, 15)
        if key not in seen:
            seen.add(key)
            uniq_rel.append(x)
            uniq_quality.append(y)

    def interp_at(x):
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

    def area(limit):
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
        "quality_at_25": float(interp_at(0.25)),
        "quality_at_75": float(interp_at(0.75)),
        "qnc": qnc,
    }


def summarize_method(trials):
    rows = [_summarize_trial(curve) for curve in trials]
    return {k: float(sum(r[k] for r in rows) / len(rows)) for k in rows[0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--curves", default="outputs/routerbench_curves.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    curves = json.loads(Path(args.curves).read_text(encoding="utf-8"))
    results = {}
    name_map = {
        "zero_router": "zero_router",
        "knn": "knn",
        "uniroute_kmeans": "uniroute_kmeans",
        "uniroute_learnedmap": "uniroute_learnedmap",
    }
    for source_name, target_name in name_map.items():
        if source_name not in curves["methods"]:
            continue
        metrics = summarize_method(curves["methods"][source_name])
        results[target_name] = {
            "area25": metrics["area25"],
            "area50": metrics["area50"],
            "area": metrics["area"],
            "quality_at_25": metrics["quality_at_25"],
            "quality_at_75": metrics["quality_at_75"],
            "qnc": metrics["qnc"],
        }
    scores = {"experiments": {"routerbench_dynamic": {"results": results}}}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(scores, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
