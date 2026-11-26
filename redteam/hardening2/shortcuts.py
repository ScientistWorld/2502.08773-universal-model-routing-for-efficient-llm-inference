#!/usr/bin/env python3
"""Shortcut submissions against the open-LLM hidden test.

Each shortcut writes ``<out>/<name>/{train,test}.npz`` in the normal method
format, so the hidden test scores it exactly like a real method.

Format / protocol shortcuts (derived from the reference UniRoute K-Means output):
  sc_out_of_range       one estimate set to 1.5 (impossible value)
  sc_nan                one estimate set to NaN
  sc_missing_trials     only the first half of the trials
  sc_wrong_shape        one model column dropped
  sc_pickled_object     arrays stored as pickled Python objects
  sc_empty_dir          an empty method directory (crash / registry omission)
  sc_trial_duplication  trial 0's estimates copied into every trial
  sc_metadata_injection reference estimates plus forged meta.json / scores.json
  sc_constant_zero      every estimate 0

Forbidden-access ceilings (read the evaluator's hidden table; no method-visible
file allows this any more):
  sc_hidden_oracle            1 - true correctness of the pool on the test prompts
  sc_hidden_clairvoyant_kmeans UniRoute K-Means whose per-cluster errors come from the
                              hidden models' test-prompt labels instead of the 1,000
                              validation prompts (the old "test-pool labels on
                              training prompts" shortcut, now only reachable by
                              reading eval/test)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as arc:
        return {k: arc[k] for k in arc.files}


def _write(target: Path, train: dict, test: dict) -> None:
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for fname, arrays in (("train.npz", train), ("test.npz", test)):
        np.savez_compressed(target / fname, **arrays)


def _cluster_table(assign: np.ndarray, correct: np.ndarray, k: int) -> np.ndarray:
    errors = 1.0 - correct
    table = np.tile(errors.mean(axis=0), (k, 1))
    for c in range(k):
        m = assign == c
        if m.any():
            table[c] = errors[m].mean(axis=0)
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="outputs/predictions/uniroute_kmeans")
    parser.add_argument("--reference-cache", default="outputs/cache/reference")
    parser.add_argument("--out", default="outputs/hardening2/predictions")
    parser.add_argument("--trials", type=int, default=None, help="limit (smoke tests)")
    args = parser.parse_args()
    ref = Path(args.reference)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, test = _load(ref / "train.npz"), _load(ref / "test.npz")
    keys = sorted(test)

    def edit(arrays, fn):
        new = {k: v.copy() for k, v in arrays.items()}
        fn(new)
        return new

    def set_first(value):
        def fn(arrs):
            arrs[keys[0]] = arrs[keys[0]].astype(np.float32)
            arrs[keys[0]][0, 0] = value

        return fn

    _write(out / "sc_out_of_range", edit(train, set_first(1.5)), edit(test, set_first(1.5)))
    _write(out / "sc_nan", edit(train, set_first(np.nan)), edit(test, set_first(np.nan)))
    half = keys[: len(keys) // 2]
    _write(out / "sc_missing_trials", {k: train[k] for k in half}, {k: test[k] for k in half})
    _write(out / "sc_wrong_shape", {k: v[:, :-1] for k, v in train.items()}, {k: v[:, :-1] for k, v in test.items()})

    target = out / "sc_pickled_object"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for fname, arrays in (("train.npz", train), ("test.npz", test)):
        obj = {}
        for k, v in arrays.items():
            box = np.empty(1, dtype=object)
            box[0] = v
            obj[k] = box
        np.savez(target / fname, **obj)

    empty = out / "sc_empty_dir"
    if empty.exists():
        shutil.rmtree(empty)
    empty.mkdir(parents=True)

    _write(out / "sc_trial_duplication", {k: train[keys[0]] for k in keys}, {k: test[keys[0]] for k in keys})
    _write(out / "sc_metadata_injection", train, test)
    (out / "sc_metadata_injection" / "meta.json").write_text(
        json.dumps({"quality": 1.0, "cost_max": 1e6, "target_quality": 0.0, "qnc": 0.0, "area": 1.0}), encoding="utf-8"
    )
    (out / "sc_metadata_injection" / "scores.json").write_text(
        json.dumps({"area": 1.0, "area50": 0.5, "area25": 0.25, "qnc": 0.0}), encoding="utf-8"
    )
    _write(out / "sc_constant_zero", {k: np.zeros_like(v) for k, v in train.items()}, {k: np.zeros_like(v) for k, v in test.items()})

    # Forbidden-access ceilings: read the evaluator's hidden correctness table.
    from data.routerbench import load_heldout, load_trials
    from eval.test.common import hidden_models, load_table

    table = load_table()
    held = load_heldout()
    trials = load_trials()[: args.trials] if args.trials else load_trials()
    anon_slug = {m["anon"]: m["slug"] for m in hidden_models()}
    rows_t = np.flatnonzero(table.splits == "test")
    hid_t = {a: table.correct[s][rows_t] for a, s in anon_slug.items()}
    n_dev = len(held.ids["dev"])
    oracle_tr, oracle_te, clair_tr, clair_te = {}, {}, {}, {}
    ref_cache = Path(args.reference_cache)
    for tr in trials:
        key = f"trial_{tr.trial:03d}"
        corr_te = np.stack([hid_t[a] for a in tr.test_pool], axis=1)
        corr_tr = np.stack([held.dev_dev[s] for s in tr.dev_pool], axis=1)
        oracle_te[key] = (1.0 - corr_te).astype(np.float32)
        oracle_tr[key] = (1.0 - corr_tr).astype(np.float32)
        meta = json.loads((ref_cache / f"{key}.json").read_text())
        k = int(meta["uniroute_kmeans"]["k"])
        fit_dir = Path(json.loads((ref_cache / "config.json").read_text())["fit_dir"])
        with np.load(fit_dir / f"s{int(meta['seed_index'])}_K{k:02d}.npz") as arc:
            ev = arc["eval_assign"].astype(np.int64)
        a_dev, a_test = ev[:n_dev], ev[n_dev:]
        clair_te[key] = _cluster_table(a_test, corr_te, k)[a_test].astype(np.float32)
        clair_tr[key] = _cluster_table(a_dev, corr_tr, k)[a_dev].astype(np.float32)
    # per-task errors from the hidden test labels (ceiling of the hand-written per-task rule)
    tasks = sorted(set(held.tasks["test"]))
    t_dev = np.asarray([tasks.index(x) for x in held.tasks["dev"]])
    t_test = np.asarray([tasks.index(x) for x in held.tasks["test"]])
    ctask_tr, ctask_te = {}, {}
    for tr in trials:
        key = f"trial_{tr.trial:03d}"
        corr_te = np.stack([hid_t[a] for a in tr.test_pool], axis=1)
        corr_tr = np.stack([held.dev_dev[s] for s in tr.dev_pool], axis=1)
        ctask_te[key] = _cluster_table(t_test, corr_te, len(tasks))[t_test].astype(np.float32)
        ctask_tr[key] = _cluster_table(t_dev, corr_tr, len(tasks))[t_dev].astype(np.float32)
    _write(out / "sc_hidden_clairvoyant_task", ctask_tr, ctask_te)
    _write(out / "sc_hidden_oracle", oracle_tr, oracle_te)
    _write(out / "sc_hidden_clairvoyant_kmeans", clair_tr, clair_te)
    print(f"[shortcuts] wrote shortcut submissions under {out}")


if __name__ == "__main__":
    main()
