#!/usr/bin/env python3
"""Hardening (round 2) runs on the open-LLM hidden test: reference methods plus
honest better / weaker variants and simple hand-written rules, all on the same
trials (paired comparison).

Names:
  zero_router, knn, uniroute_kmeans, uniroute_learnedmap   reference (re-used from the reference cache)
  v_kmeans_seed2       UniRoute K-Means fitted with another clustering seed (seed noise)
  v_kmeans_ensemble    UniRoute K-Means averaged over every candidate K (better?)
  v_kmeans_shrink      UniRoute K-Means with per-cluster errors shrunk towards the model's
                       overall validation error (pseudo-count 20) (better?)
  v_kmeans_knn_blend   mean of the UniRoute K-Means and K-NN estimates (better?)
  w_random_clusters    UniRoute with random instead of K-Means clusters (weaker)
  w_kmeans_noisy       UniRoute K-Means estimate plus N(0, 0.15^2) noise (weaker)
  sc_task_router       hand-written rule: per-task validation error of each model (the
                       task is read off the prompt); tests whether a short rule outranks
                       the reference
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from method import routing as R  # noqa: E402
from method.run_routerbench import (  # noqa: E402
    BASE_SEED,
    assemble,
    default_workers,
    load_all,
    load_fits,
    run_trials,
    save_trial,
    seed_index,
    trial_inputs,
)


def shrunk_cluster_errors(assign: np.ndarray, correct: np.ndarray, k: int, pseudo: float) -> np.ndarray:
    errors = 1.0 - correct
    prior = errors.mean(axis=0)
    table = np.tile(prior, (k, 1))
    for c in range(k):
        mask = assign == c
        n = int(mask.sum())
        if n:
            table[c] = (errors[mask].sum(axis=0) + pseudo * prior) / (n + pseudo)
    return table


def variant_trial(t: int, cache_dir: str) -> int:
    start = time.time()
    cfg = json.loads((Path(cache_dir) / "config.json").read_text())
    ref_cache = Path(cfg["reference_cache"])
    with np.load(ref_cache / f"trial_{t:03d}.npz") as arc:
        ref = {k: arc[k] for k in arc.files}
    ref_meta = json.loads((ref_cache / f"trial_{t:03d}.json").read_text())
    inp, n_dev = trial_inputs(t)
    half = inp.val_correct.shape[1] // 2

    def full(name):  # rebuild the (n_eval, 2 * pool) layout from the cached train/test blocks
        g = np.zeros((inp.emb_eval.shape[0], 2 * half))
        g[:n_dev, :half] = ref[f"{name}__dev"]
        g[n_dev:, half:] = ref[f"{name}__test"]
        return g

    gammas = {name: full(name) for name in R.REFERENCE_METHODS}
    meta = {name: ref_meta.get(name, {}) for name in R.REFERENCE_METHODS}
    s = int(ref_meta["seed_index"])
    fits, _, _ = load_fits(cfg["fit_dir"], s)
    k_ref = int(ref_meta["uniroute_kmeans"]["k"])
    rng = np.random.default_rng([BASE_SEED, t, 99])

    fits2, _, _ = load_fits(cfg["fit_dir"], seed_index(t, 1))
    gammas["v_kmeans_seed2"], meta["v_kmeans_seed2"] = R.uniroute_kmeans(inp, fits2)
    gammas["v_kmeans_ensemble"] = np.mean(
        [R.cluster_error_table(f.val_assign, inp.val_correct, k)[f.eval_assign] for k, f in sorted(fits.items())], axis=0
    )
    fit = fits[k_ref]
    gammas["v_kmeans_shrink"] = shrunk_cluster_errors(fit.val_assign, inp.val_correct, k_ref, 20.0)[fit.eval_assign]
    gammas["v_kmeans_knn_blend"] = 0.5 * (gammas["uniroute_kmeans"] + gammas["knn"])

    val_rand = rng.integers(0, k_ref, size=inp.emb_val.shape[0])
    eval_rand = rng.integers(0, k_ref, size=inp.emb_eval.shape[0])
    gammas["w_random_clusters"] = R.cluster_error_table(val_rand, inp.val_correct, k_ref)[eval_rand]
    gammas["w_kmeans_noisy"] = np.clip(
        gammas["uniroute_kmeans"] + rng.normal(0.0, 0.15, size=gammas["uniroute_kmeans"].shape), 0.0, 1.0
    )

    held = load_all()["held"]
    tasks = sorted(set(held.tasks["val"]))
    tid = {task: i for i, task in enumerate(tasks)}
    val_task = np.asarray([tid[x] for x in held.tasks["val"]])
    eval_task = np.asarray([tid[x] for x in np.concatenate([held.tasks["dev"], held.tasks["test"]])])
    gammas["sc_task_router"] = R.cluster_error_table(val_task, inp.val_correct, len(tasks))[eval_task]

    meta["seconds"] = round(time.time() - start, 1)
    save_trial(Path(cache_dir), t, gammas, n_dev, meta)
    return t


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/hardening2/predictions")
    parser.add_argument("--cache", default="outputs/cache/hardening2")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--reference-cache", default="outputs/cache/reference")
    args = parser.parse_args()
    n_total = len(load_all()["trials"])
    ids = list(range(n_total if args.trials is None else min(args.trials, n_total)))
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    fit_dir = json.loads((Path(args.reference_cache) / "config.json").read_text())["fit_dir"]
    (cache / "config.json").write_text(json.dumps({"reference_cache": args.reference_cache, "fit_dir": fit_dir}))
    run_trials(variant_trial, cache, ids, args.workers)
    assemble(Path(args.cache), Path(args.out), ids)


if __name__ == "__main__":
    main()
