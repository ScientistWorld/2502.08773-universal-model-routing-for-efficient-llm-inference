#!/usr/bin/env python3
"""Run a scaled RouterBench reproduction of UniRoute variants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.routerbench import load_routerbench
from method.routing import (
    fit_prompt_embeddings,
    knn_curve,
    lambda_grid,
    make_split,
    tune_knn_k,
    tune_kmeans_k,
    uniroute_kmeans_curve,
    uniroute_learnedmap_curve,
    zero_router_curve,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/routerbench_0shot.pkl")
    parser.add_argument("--output", default="outputs/routerbench_curves.json")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--max-examples", type=int, default=8000)
    parser.add_argument("--k", type=int, default=12)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["zero_router", "knn", "uniroute_kmeans", "uniroute_learnedmap"],
        default=["zero_router", "knn", "uniroute_kmeans", "uniroute_learnedmap"],
        help="Routing methods to emit. Defaults to the full reproduction set.",
    )
    args = parser.parse_args()

    rb = load_routerbench(args.data)
    rng = np.random.default_rng(args.seed)
    if args.max_examples and args.max_examples < len(rb.prompts):
        keep = np.sort(rng.choice(len(rb.prompts), size=args.max_examples, replace=False))
        prompts = rb.prompts[keep]
        correctness = rb.correctness[keep]
        costs = rb.costs[keep]
    else:
        prompts, correctness, costs = rb.prompts, rb.correctness, rb.costs

    methods = {name: [] for name in args.methods}
    trial_meta = []
    for trial in range(args.trials):
        split = make_split(len(prompts), len(rb.model_names), seed=args.seed + trial)
        _, embeddings = fit_prompt_embeddings(prompts, split.train_idx)
        test_costs = costs[split.test_idx][:, split.test_models]
        lambdas = lambda_grid(test_costs)
        if "knn" in args.methods:
            k_max = max(5, len(split.val_idx) // 3)
            knn_candidates = sorted(set([5, 10, max(1, int(np.sqrt(len(split.val_idx)))), k_max]))
            knn_candidates = [k for k in knn_candidates if k <= k_max and k <= len(split.train_idx)]
            chosen_knn_k = tune_knn_k(
                embeddings,
                split,
                correctness,
                costs,
                knn_candidates or [1],
            )
        else:
            chosen_knn_k = max(1, int(np.sqrt(len(split.val_idx))))
        if {"uniroute_kmeans", "uniroute_learnedmap"} & set(args.methods):
            k_candidates = sorted(set([3, 6, args.k, max(3, int(np.sqrt(len(split.val_idx))))]))
            chosen_k = tune_kmeans_k(embeddings, split, correctness, costs, k_candidates, args.seed + trial)
        else:
            chosen_k = args.k

        if "zero_router" in methods:
            methods["zero_router"].append(
                zero_router_curve(
                    correctness[split.val_idx],
                    costs[split.val_idx],
                    correctness[split.test_idx],
                    costs[split.test_idx],
                    split.test_models,
                    lambdas,
                )
            )
        if "knn" in methods:
            methods["knn"].append(
                knn_curve(
                    embeddings,
                    split,
                    correctness,
                    costs,
                    split.test_models,
                    k=chosen_knn_k,
                    lambdas=lambdas,
                )
            )
        if "uniroute_kmeans" in methods:
            methods["uniroute_kmeans"].append(
                uniroute_kmeans_curve(
                    embeddings,
                    split,
                    correctness,
                    costs,
                    split.test_models,
                    n_clusters=chosen_k,
                    seed=args.seed + trial,
                    lambdas=lambdas,
                )
            )
        if "uniroute_learnedmap" in methods:
            methods["uniroute_learnedmap"].append(
                uniroute_learnedmap_curve(
                    embeddings,
                    split,
                    correctness,
                    costs,
                    split.test_models,
                    n_clusters=chosen_k,
                    seed=args.seed + trial,
                    lambdas=lambdas,
                )
            )
        trial_meta.append(
            {
                "seed": args.seed + trial,
                "n_train": int(len(split.train_idx)),
                "n_val": int(len(split.val_idx)),
                "n_test": int(len(split.test_idx)),
                "train_models": [rb.model_names[i] for i in split.train_models],
                "test_models": [rb.model_names[i] for i in split.test_models],
                "knn_k": int(chosen_knn_k),
                "kmeans_k": int(chosen_k),
            }
        )

    out = {
        "experiment": "routerbench_dynamic",
        "dataset": "withmartian/routerbench routerbench_0shot.pkl",
        "embedding_deviation": "TF-IDF replaces proprietary Gecko 1B embeddings.",
        "learnedmap_deviation": "The learned cluster map uses the paper's BCE objective with a two-hidden-layer ReLU MLP over TF-IDF embeddings; batch normalization from the appendix is omitted.",
        "model_names": rb.model_names,
        "methods": methods,
        "trials": trial_meta,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
