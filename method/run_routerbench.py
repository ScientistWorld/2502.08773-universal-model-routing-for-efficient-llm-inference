#!/usr/bin/env python3
"""Run the reference dynamic-pool routers on every benchmark trial.

For each trial the routers are fitted with the information the protocol allows
(RouterBench training-model labels on the training rows and tuning rows;
each pool model's correctness on the 1,000 validation prompts) and
predict, for every held-out ``dev`` and ``test`` prompt, the probability that
each pool model answers incorrectly.  The pool-independent pieces (K-Means fits
and LearnedMap cluster maps for every candidate K, the K-NN k) are fitted once
per seed and shared by the trials that use that seed.  The train slice routes among the trial's
public ``dev_pool`` on the ``dev`` prompts; the hidden slice routes among its
``test_pool`` on the ``test`` prompts.  Predictions are written to
``outputs/predictions/<method>/{train,test}.npz`` (one ``trial_XXX`` array per
trial).  Per-trial results are cached so an interrupted run resumes.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from method import routing as R  # noqa: E402
from method.routing import REFERENCE_METHODS, TrialInputs, run_reference  # noqa: E402

BASE_SEED = 1729
N_SEEDS = 4  # clustering / LearnedMap seeds, cycled over trials (trial t uses seed index t % N_SEEDS)
_DATA: dict = {}
_FITS: dict = {}


def load_all() -> dict:
    if not _DATA:
        from data.routerbench import load_embeddings, load_heldout, load_routerbench, load_trials

        rb = load_routerbench()
        held = load_heldout()
        trials = load_trials()
        e_rb, e_held = load_embeddings(len(rb.prompts))
        n = {s: len(held.ids[s]) for s in ("val", "dev", "test")}
        if e_rb.shape[0] != len(rb.prompts) or e_held.shape[0] != sum(n.values()):
            raise ValueError("embedding rows do not match the prepared tables; rerun python -m data.embed_prompts")
        tr = trials[0]  # the RouterBench train / tuning split is shared by every trial
        e_dev = e_held[n["val"] : n["val"] + n["dev"]]
        e_test = e_held[n["val"] + n["dev"] :]
        _DATA.update(
            rb=rb,
            held=held,
            trials=trials,
            e_train=np.ascontiguousarray(e_rb[tr.rb_train]),
            train_correct=rb.correctness[tr.rb_train],
            e_tune=e_rb[tr.rb_tune],
            tune_correct=rb.correctness[tr.rb_tune],
            tune_cost=rb.costs[tr.rb_tune],
            e_val=e_held[: n["val"]],
            e_dev=e_dev,
            e_test=e_test,
            e_eval=np.vstack([e_dev, e_test]),
        )
    return _DATA


def seed_index(t: int, offset: int = 0) -> int:
    return (t + offset) % N_SEEDS


def base_inputs(seed: int, val_correct: np.ndarray | None = None) -> TrialInputs:
    d = load_all()
    return TrialInputs(
        emb_train=d["e_train"],
        train_correct=d["train_correct"],
        emb_tune=d["e_tune"],
        tune_correct=d["tune_correct"],
        tune_cost=d["tune_cost"],
        emb_val=d["e_val"],
        val_correct=val_correct if val_correct is not None else np.zeros((d["e_val"].shape[0], 0)),
        emb_eval=d["e_eval"],
        seed=seed,
    )


def pool_val_correct(tr, held) -> np.ndarray:
    """Validation correctness of the trial's dev pool then test pool, (n_val, 2 * pool size)."""
    cols = [held.dev_val[s] for s in tr.dev_pool] + [held.hidden_val[a] for a in tr.test_pool]
    return np.stack(cols, axis=1)


def trial_inputs(t: int, seed_offset: int = 0) -> tuple[TrialInputs, int]:
    """Inputs of trial t; columns are dev_pool then test_pool, eval rows are dev then test prompts."""
    d = load_all()
    inp = base_inputs(BASE_SEED + seed_index(t, seed_offset), pool_val_correct(d["trials"][t], d["held"]))
    return inp, d["e_dev"].shape[0]


# ------------------------------------------- pool-independent pieces (fitted once)


def fit_job(s: int, k: int, fit_dir: str) -> str:
    """K-Means (Sec. 5.1) and LearnedMap (Sec. 5.2) for seed index s and K clusters."""
    inp = base_inputs(BASE_SEED + s)
    km = R.fit_kmeans(inp.emb_train, k, inp.seed)
    train_assign = km.labels_.astype(np.int64)
    tune_assign = km.predict(inp.emb_tune).astype(np.int64)
    psi_tr = R.cluster_error_table(train_assign, inp.train_correct, k)
    km_area = R.deferral_area(psi_tr[tune_assign], inp.tune_correct, inp.tune_cost)
    net = R.train_learned_map(inp.emb_train, 1.0 - inp.train_correct, psi_tr, inp.seed + 7919 * k)
    lm_area = R.deferral_area(R.predict_map(net, inp.emb_tune) @ psi_tr, inp.tune_correct, inp.tune_cost)
    out = Path(fit_dir) / f"s{s}_K{k:02d}.npz"
    tmp = out.with_suffix(".partial.npz")
    np.savez_compressed(
        tmp,
        train_assign=train_assign.astype(np.int16),
        tune_assign=tune_assign.astype(np.int16),
        val_assign=km.predict(inp.emb_val).astype(np.int16),
        eval_assign=km.predict(inp.emb_eval).astype(np.int16),
        train_psi=psi_tr,
        km_area=np.float64(km_area),
        lm_area=np.float64(lm_area),
        lm_eval=R.predict_map(net, inp.emb_eval).astype(np.float32),
    )
    tmp.rename(out)
    return out.name


def knn_job(fit_dir: str) -> str:
    k, areas = R.knn_select_k(base_inputs(BASE_SEED))
    (Path(fit_dir) / "knn.json").write_text(json.dumps({"k": int(k), "val_area": {int(c): a for c, a in areas.items()}}))
    return "knn.json"


def precompute(fit_dir: Path, workers: int) -> None:
    fit_dir.mkdir(parents=True, exist_ok=True)
    ks = R.kmeans_candidates(load_all()["e_val"].shape[0])
    jobs = [(s, k) for s in range(N_SEEDS) for k in sorted(ks, reverse=True) if not (fit_dir / f"s{s}_K{k:02d}.npz").exists()]
    need_knn = not (fit_dir / "knn.json").exists()
    print(f"[precompute] K in {ks[0]}..{ks[-1]}, {len(jobs)} fits to run, knn={'todo' if need_knn else 'cached'}", flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(fit_job, s, k, str(fit_dir)) for s, k in jobs]
        if need_knn:
            futures.append(pool.submit(knn_job, str(fit_dir)))
        for i, fut in enumerate(as_completed(futures)):
            print(f"[precompute] {fut.result()} ({i + 1}/{len(futures)}, {time.time() - start:.0f}s)", flush=True)


def load_fits(fit_dir: str, s: int):
    """({K: KMeansFit}, {"area": {K: a}, "eval": {K: probs}}, knn_k) for seed index s (memoised per process)."""
    key = (fit_dir, s)
    if key not in _FITS:
        fits, lm_area, lm_eval = {}, {}, {}
        for path in sorted(Path(fit_dir).glob(f"s{s}_K*.npz")):
            if path.name.endswith(".partial.npz"):
                continue
            k = int(path.stem.split("_K")[1])
            with np.load(path) as z:
                fits[k] = R.KMeansFit(
                    k, None, z["train_assign"].astype(np.int64), z["tune_assign"].astype(np.int64),
                    z["val_assign"].astype(np.int64), z["eval_assign"].astype(np.int64), z["train_psi"],
                    float(z["km_area"]),
                )
                lm_area[k] = float(z["lm_area"])
                lm_eval[k] = z["lm_eval"].astype(np.float64)
        knn_k = int(json.loads((Path(fit_dir) / "knn.json").read_text())["k"])
        _FITS[key] = (fits, {"area": lm_area, "eval": lm_eval}, knn_k)
    return _FITS[key]


def save_trial(cache_dir: Path, t: int, gammas: dict, n_dev: int, meta: dict) -> None:
    """gamma[(n_dev + n_test), (dev pool + test pool)] -> train / test blocks."""
    arrays = {}
    for name, gamma in gammas.items():
        gamma = np.asarray(gamma, dtype=np.float32)
        half = gamma.shape[1] // 2
        arrays[f"{name}__dev"] = gamma[:n_dev, :half]
        arrays[f"{name}__test"] = gamma[n_dev:, half:]
    (cache_dir / f"trial_{t:03d}.json").write_text(json.dumps(meta, default=float), encoding="utf-8")
    tmp = cache_dir / f"trial_{t:03d}.partial.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.rename(cache_dir / f"trial_{t:03d}.npz")


def reference_trial(t: int, cache_dir: str) -> int:
    start = time.time()
    config = json.loads((Path(cache_dir) / "config.json").read_text())
    methods = tuple(config["methods"])
    inp, n_dev = trial_inputs(t)
    s = seed_index(t)
    fits, lm, knn_k = load_fits(config["fit_dir"], s)
    gammas, meta, _ = run_reference(inp, methods, fits=fits, lm=lm, knn_k=knn_k)
    meta["seed_index"] = s
    meta["seconds"] = round(time.time() - start, 1)
    save_trial(Path(cache_dir), t, gammas, n_dev, meta)
    return t


def default_workers() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(32, n))


def run_trials(fn, cache_dir: Path, trial_ids: list[int], workers: int) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [t for t in trial_ids if not (cache_dir / f"trial_{t:03d}.npz").exists()]
    print(f"[run] {len(trial_ids) - len(todo)} cached, {len(todo)} to run with {workers} workers", flush=True)
    start = time.time()
    if workers <= 1:
        for i, t in enumerate(todo):
            fn(t, str(cache_dir))
            print(f"[run] trial {t} done ({i + 1}/{len(todo)}, {time.time() - start:.0f}s)", flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(fn, t, str(cache_dir)): t for t in todo}
        for i, fut in enumerate(as_completed(futures)):
            t = fut.result()
            print(f"[run] trial {t} done ({i + 1}/{len(todo)}, {time.time() - start:.0f}s)", flush=True)


def assemble(cache_dir: Path, out_dir: Path, trial_ids: list[int], methods=None) -> list[str]:
    first = np.load(cache_dir / f"trial_{trial_ids[0]:03d}.npz")
    names = sorted({k.split("__")[0] for k in first.files})
    if methods is not None:
        names = [n for n in names if n in methods]
    for name in names:
        dev, test, metas = {}, {}, []
        for t in trial_ids:
            with np.load(cache_dir / f"trial_{t:03d}.npz") as arc:
                dev[f"trial_{t:03d}"] = arc[f"{name}__dev"]
                test[f"trial_{t:03d}"] = arc[f"{name}__test"]
            meta = json.loads((cache_dir / f"trial_{t:03d}.json").read_text(encoding="utf-8"))
            metas.append(meta.get(name, {}))
        target = out_dir / name
        target.mkdir(parents=True, exist_ok=True)
        for fname, arrays in (("train.npz", dev), ("test.npz", test)):
            tmp = target / f"{fname[:-4]}.partial.npz"
            np.savez_compressed(tmp, **arrays)
            tmp.rename(target / fname)
        (target / "meta.json").write_text(json.dumps({"per_trial": metas}, default=float), encoding="utf-8")
        print(f"[assemble] {name}: {len(trial_ids)} trials -> {target}", flush=True)
    return names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/predictions")
    parser.add_argument("--cache", default="outputs/cache/reference")
    parser.add_argument("--fits", default="outputs/cache/fits", help="pool-independent fits (shared, resumable)")
    parser.add_argument("--trials", type=int, default=None, help="limit to the first N trials (smoke tests)")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--methods", nargs="+", default=list(REFERENCE_METHODS))
    args = parser.parse_args()

    n_total = len(load_all()["trials"])
    trial_ids = list(range(n_total if args.trials is None else min(args.trials, n_total)))
    out_dir = Path(args.out)
    for name in args.methods:  # a crashed run leaves empty directories -> scored as failed
        (out_dir / name).mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    config = cache / "config.json"
    if config.is_file() and sorted(json.loads(config.read_text())["methods"]) != sorted(args.methods):
        raise SystemExit(f"{cache} was produced for other methods; use a different --cache")
    config.write_text(json.dumps({"methods": sorted(args.methods), "fit_dir": args.fits}))
    precompute(Path(args.fits), args.workers)
    run_trials(reference_trial, cache, trial_ids, args.workers)
    assemble(Path(args.cache), out_dir, trial_ids, set(args.methods))


if __name__ == "__main__":
    main()
