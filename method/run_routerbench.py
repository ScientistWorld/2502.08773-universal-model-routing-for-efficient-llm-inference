#!/usr/bin/env python3
"""Run the reference dynamic-pool routers on every benchmark trial.

For each trial the routers are fitted with the information the protocol allows
(RouterBench training-model labels on the trial's training rows and tuning
rows; each pool model's correctness on the 400 validation prompts) and
predict, for every held-out ``dev`` and ``test`` prompt, the probability that
each pool model answers incorrectly.  The train slice routes among the trial's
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

from method.routing import REFERENCE_METHODS, TrialInputs, run_reference  # noqa: E402

BASE_SEED = 1729
_DATA: dict = {}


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
        _DATA.update(
            rb=rb,
            held=held,
            trials=trials,
            e_rb=e_rb,
            e_val=e_held[: n["val"]],
            e_dev=e_held[n["val"] : n["val"] + n["dev"]],
            e_test=e_held[n["val"] + n["dev"] :],
        )
    return _DATA


def pool_val_correct(tr, held) -> np.ndarray:
    """Validation correctness of the trial's dev pool then test pool, (n_val, 12)."""
    cols = [held.dev_val[s] for s in tr.dev_pool] + [held.hidden_val[a] for a in tr.test_pool]
    return np.stack(cols, axis=1)


def trial_inputs(t: int, seed_offset: int = 0) -> tuple[TrialInputs, int]:
    """Inputs of trial t; columns are dev_pool then test_pool, eval rows are dev then test prompts."""
    d = load_all()
    tr = d["trials"][t]
    corr, cost = d["rb"].correctness, d["rb"].costs
    inp = TrialInputs(
        emb_train=d["e_rb"][tr.rb_train],
        train_correct=corr[tr.rb_train],
        emb_tune=d["e_rb"][tr.rb_tune],
        tune_correct=corr[tr.rb_tune],
        tune_cost=cost[tr.rb_tune],
        emb_val=d["e_val"],
        val_correct=pool_val_correct(tr, d["held"]),
        emb_eval=np.vstack([d["e_dev"], d["e_test"]]),
        seed=BASE_SEED + t + seed_offset,
    )
    return inp, d["e_dev"].shape[0]


def save_trial(cache_dir: Path, t: int, gammas: dict, n_dev: int, meta: dict, state: dict | None = None) -> None:
    """gamma[(n_dev + n_test), (6 dev-pool + 6 test-pool)] -> train / test blocks."""
    arrays = {}
    for name, gamma in gammas.items():
        gamma = np.asarray(gamma, dtype=np.float32)
        half = gamma.shape[1] // 2
        arrays[f"{name}__dev"] = gamma[:n_dev, :half]
        arrays[f"{name}__test"] = gamma[n_dev:, half:]
    (cache_dir / f"trial_{t:03d}.json").write_text(json.dumps(meta, default=float), encoding="utf-8")
    if state:
        np.savez_compressed(cache_dir / f"trial_{t:03d}.state.npz", **state)
    tmp = cache_dir / f"trial_{t:03d}.partial.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.rename(cache_dir / f"trial_{t:03d}.npz")


def reference_trial(t: int, cache_dir: str) -> int:
    start = time.time()
    config = Path(cache_dir) / "config.json"
    methods = tuple(json.loads(config.read_text())["methods"]) if config.is_file() else REFERENCE_METHODS
    inp, n_dev = trial_inputs(t)
    gammas, meta, state = run_reference(inp, methods)
    meta["seconds"] = round(time.time() - start, 1)
    assignments = {}
    for k, fit in state.get("kmeans_fits", {}).items():  # cluster assignments, reused by analyses
        assignments[f"val_assign_K{k}"] = fit.val_assign.astype(np.int16)
        assignments[f"eval_assign_K{k}"] = fit.eval_assign.astype(np.int16)
        assignments[f"tune_assign_K{k}"] = fit.tune_assign.astype(np.int16)
        assignments[f"train_assign_K{k}"] = fit.train_assign.astype(np.int16)
    save_trial(Path(cache_dir), t, gammas, n_dev, meta, assignments)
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
    config.write_text(json.dumps({"methods": sorted(args.methods)}))
    run_trials(reference_trial, cache, trial_ids, args.workers)
    assemble(Path(args.cache), out_dir, trial_ids, set(args.methods))


if __name__ == "__main__":
    main()
