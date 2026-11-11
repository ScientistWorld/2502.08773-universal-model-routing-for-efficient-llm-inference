#!/usr/bin/env python3
"""Hardening runs: reference methods plus honest better/weaker variants and a
constraint-violating oracle, all on the same trials (paired comparison).

Names:
  zero_router, knn, uniroute_kmeans, uniroute_learnedmap   reference (recomputed)
  v_kmeans_seed2       UniRoute K-Means with a different clustering seed (seed noise)
  v_kmeans_ensemble    average of UniRoute K-Means over every candidate K (better?)
  v_probe_logistic     train-model correctness probe + per-test-model logistic fit
                       on the validation set (better?)
  w_random_clusters    UniRoute with random instead of K-Means clusters (weaker)
  w_kmeans_noisy       UniRoute K-Means estimate plus N(0, 0.15^2) noise (weaker)
  sc_clairvoyant_mlp   MLP trained on *test-model* labels of the public training
                       prompts (breaks the dynamic-pool protocol; left shortcut)
  sc_clairvoyant_kmeans UniRoute K-Means with test-model cluster errors taken from
                       the training prompts (same violation)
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
    run_trials,
    save_trial,
    trial_inputs,
)


def _probe_net_predictions(inp: R.TrialInputs, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Predict each training model's correctness from the prompt embedding."""
    torch = R._torch()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = R._build_map(inp.emb_train.shape[1], inp.train_correct.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=0.005, eps=1e-7)
    x = torch.from_numpy(np.ascontiguousarray(inp.emb_train, dtype=np.float32))
    y = torch.from_numpy(np.ascontiguousarray(inp.train_correct, dtype=np.float32))
    bce = torch.nn.BCEWithLogitsLoss()
    net.train()
    for _ in range(5):
        perm = torch.randperm(x.shape[0], generator=gen)
        for s in range(0, x.shape[0], 64):
            idx = perm[s : s + 64]
            if idx.numel() < 2:
                continue
            loss = bce(net(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        lv = net(torch.from_numpy(np.ascontiguousarray(inp.emb_val, dtype=np.float32))).numpy()
        le = net(torch.from_numpy(np.ascontiguousarray(inp.emb_eval, dtype=np.float32))).numpy()
    return np.clip(lv, -8, 8).astype(np.float64), np.clip(le, -8, 8).astype(np.float64)


def probe_logistic(inp: R.TrialInputs, k: int, val_assign: np.ndarray, eval_assign: np.ndarray, seed: int) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    z_val, z_eval = _probe_net_predictions(inp, seed)
    x_val = np.hstack([z_val, np.eye(k)[val_assign]])
    x_eval = np.hstack([z_eval, np.eye(k)[eval_assign]])
    mu, sd = x_val.mean(axis=0), x_val.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)  # e.g. a cluster with no validation prompt
    x_val = (x_val - mu) / sd
    x_eval = (x_eval - mu) / sd
    gamma = np.zeros((x_eval.shape[0], inp.val_correct_test_models.shape[1]))
    for h in range(gamma.shape[1]):
        y = inp.val_correct_test_models[:, h]
        if y.sum() <= 0 or (1 - y).sum() <= 0:
            gamma[:, h] = 1.0 - y.mean()
            continue
        xx = np.vstack([x_val, x_val])
        yy = np.r_[np.ones(len(y)), np.zeros(len(y))]
        ww = np.r_[y, 1.0 - y]
        keep = ww > 0
        clf = LogisticRegression(C=1.0, max_iter=2000)
        clf.fit(xx[keep], yy[keep], sample_weight=ww[keep])
        gamma[:, h] = 1.0 - clf.predict_proba(x_eval)[:, 1]
    return np.clip(gamma, 0.0, 1.0)


def clairvoyant_mlp(train_x, train_y, eval_x, seed: int) -> np.ndarray:
    """Hu et al. MLP oracle: two hidden layers of 100, fitted on test-model labels."""
    torch = R._torch()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    nn = torch.nn
    net = nn.Sequential(
        nn.Linear(train_x.shape[1], 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU(), nn.Linear(100, train_y.shape[1])
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    bce = nn.BCEWithLogitsLoss()
    x = torch.from_numpy(np.ascontiguousarray(train_x, dtype=np.float32))
    y = torch.from_numpy(np.ascontiguousarray(train_y, dtype=np.float32))
    for _ in range(30):
        perm = torch.randperm(x.shape[0], generator=gen)
        for s in range(0, x.shape[0], 64):
            idx = perm[s : s + 64]
            loss = bce(net(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        p = torch.sigmoid(net(torch.from_numpy(np.ascontiguousarray(eval_x, dtype=np.float32)))).numpy()
    return np.clip(1.0 - p.astype(np.float64), 0.0, 1.0)


def variant_trial(t: int, cache_dir: str) -> int:
    """Variants for trial t, re-using the reference run's cached predictions and clusters."""
    start = time.time()
    cfg = json.loads((Path(cache_dir) / "config.json").read_text())
    ref_cache = Path(cfg["reference_cache"])
    with np.load(ref_cache / f"trial_{t:03d}.npz") as arc:
        ref = {k: arc[k] for k in arc.files}
    with np.load(ref_cache / f"trial_{t:03d}.state.npz") as arc:
        assign = {k: arc[k].astype(np.int64) for k in arc.files}
    ref_meta = json.loads((ref_cache / f"trial_{t:03d}.json").read_text())
    inp, n_dev = trial_inputs(t)
    gammas = {
        name: np.vstack([ref[f"{name}__dev"], ref[f"{name}__test"]]).astype(np.float64)
        for name in R.REFERENCE_METHODS
    }
    meta = {name: ref_meta.get(name, {}) for name in R.REFERENCE_METHODS}
    k_ref = int(ref_meta["uniroute_kmeans"]["k"])
    ks = sorted(int(key.split("K")[-1]) for key in assign if key.startswith("val_assign_K"))
    rng = np.random.default_rng([BASE_SEED, t, 99])

    # seed noise of the reference: same procedure, different clustering seed
    inp2, _ = trial_inputs(t, seed_offset=100_000)
    gammas["v_kmeans_seed2"], meta["v_kmeans_seed2"] = R.uniroute_kmeans(inp2)

    # better candidates
    ens = [
        R.cluster_error_table(assign[f"val_assign_K{k}"], inp.val_correct_test_models, k)[assign[f"eval_assign_K{k}"]]
        for k in ks
    ]
    gammas["v_kmeans_ensemble"] = np.mean(ens, axis=0)
    gammas["v_probe_logistic"] = probe_logistic(
        inp, k_ref, assign[f"val_assign_K{k_ref}"], assign[f"eval_assign_K{k_ref}"], inp.seed + 31
    )

    # weaker candidates
    val_rand = rng.integers(0, k_ref, size=inp.emb_val.shape[0])
    eval_rand = rng.integers(0, k_ref, size=inp.emb_eval.shape[0])
    gammas["w_random_clusters"] = R.cluster_error_table(val_rand, inp.val_correct_test_models, k_ref)[eval_rand]
    gammas["w_kmeans_noisy"] = np.clip(
        gammas["uniroute_kmeans"] + rng.normal(0.0, 0.15, size=gammas["uniroute_kmeans"].shape), 0.0, 1.0
    )

    # constraint violation: test-model labels on the public training prompts
    d = load_all()
    tr = d["trials"][t]
    rows = np.concatenate([tr.train, tr.val])
    labels = d["pub"].correctness[np.ix_(rows, tr.test_models)]
    gammas["sc_clairvoyant_mlp"] = clairvoyant_mlp(d["e_pub"][rows], labels, inp.emb_eval, inp.seed + 57)
    # UniRoute K-Means whose per-cluster test-model errors come from the ~18k training prompts
    # (test-model labels the protocol forbids) instead of the 365 validation prompts.
    train_te = d["pub"].correctness[np.ix_(tr.train, tr.test_models)]
    gammas["sc_clairvoyant_kmeans"] = R.cluster_error_table(
        assign[f"train_assign_K{k_ref}"], train_te, k_ref
    )[assign[f"eval_assign_K{k_ref}"]]

    meta["seconds"] = round(time.time() - start, 1)
    save_trial(Path(cache_dir), t, gammas, n_dev, meta)
    return t


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/hardening/predictions")
    parser.add_argument("--cache", default="outputs/cache/hardening")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--reference-cache", default="outputs/cache/reference")
    args = parser.parse_args()
    n_total = len(load_all()["trials"])
    ids = list(range(n_total if args.trials is None else min(args.trials, n_total)))
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "config.json").write_text(json.dumps({"reference_cache": args.reference_cache}))
    run_trials(variant_trial, cache, ids, args.workers)
    assemble(Path(args.cache), Path(args.out), ids)


if __name__ == "__main__":
    main()
