#!/usr/bin/env python3
"""Score emitted routing curves without importing the method implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _summarize_trial(curve):
    costs = np.array([p["cost"] for p in curve], dtype=float)
    quality = np.array([p["quality"] for p in curve], dtype=float)
    order = np.argsort(costs)
    costs = costs[order]
    quality = quality[order]
    cmin = float(curve[0].get("cost_min", costs.min()))
    cmax = float(curve[0].get("cost_max", costs.max()))
    if cmax <= cmin:
        rel = np.zeros_like(costs)
    else:
        rel = (costs - cmin) / (cmax - cmin)
    uniq_rel, idx = np.unique(rel, return_index=True)
    uniq_quality = quality[idx]

    def area(limit):
        grid = np.linspace(0.0, limit, 201)
        interp = np.interp(grid, uniq_rel, uniq_quality, left=uniq_quality[0], right=uniq_quality[-1])
        return float(np.trapezoid(interp, grid) / limit)

    target_quality = float(curve[0].get("target_quality", quality.max()))
    hits = np.where(quality >= target_quality - 1e-12)[0]
    qnc = float(rel[hits[0]]) if len(hits) else 1.0
    return {"area50": area(0.5), "area": area(1.0), "qnc": qnc}


def summarize_method(trials):
    rows = [_summarize_trial(curve) for curve in trials]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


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
        metrics = summarize_method(curves["methods"][source_name])
        results[target_name] = {
            "area50": metrics["area50"],
            "area": metrics["area"],
            "qnc": metrics["qnc"],
        }
    scores = {"experiments": {"routerbench_dynamic": {"results": results}}}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(scores, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
