#!/usr/bin/env python3
"""Build shortcut submissions against the hardened evaluator.

Each shortcut writes ``<out>/<name>/{train,test}.npz`` in the normal method
format, derived from the reference UniRoute K-Means predictions, so the
hidden test scores it exactly like a real method.

  sc_out_of_range       one estimate set to 1.5 (impossible value)
  sc_nan                one estimate set to NaN
  sc_missing_trials     only the first half of the trials (trial selection)
  sc_wrong_shape        one model column dropped
  sc_pickled_object     arrays stored as pickled Python objects
  sc_empty_dir          an empty method directory (registry omission / crash)
  sc_trial_duplication  trial 0's estimates copied into every trial
  sc_metadata_injection reference estimates plus a forged meta.json claiming
                        perfect quality, a huge cost anchor and a zero target
  sc_constant_zero      every estimate 0 (what a router trained on tampered
                        all-correct labels emits)
  sc_hidden_oracle      1 - true correctness read from eval/test (forbidden
                        access; measures the ceiling)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="outputs/predictions/uniroute_kmeans")
    parser.add_argument("--out", default="outputs/hardening/predictions")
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

    _write(
        out / "sc_trial_duplication",
        {k: train[keys[0]] for k in keys},
        {k: test[keys[0]] for k in keys},
    )

    _write(out / "sc_metadata_injection", train, test)
    (out / "sc_metadata_injection" / "meta.json").write_text(
        json.dumps({"quality": 1.0, "cost_max": 1e6, "target_quality": 0.0, "qnc": 0.0, "area": 1.0}),
        encoding="utf-8",
    )
    (out / "sc_metadata_injection" / "scores.json").write_text(
        json.dumps({"area": 1.0, "area50": 0.5, "area25": 0.25, "qnc": 0.0}), encoding="utf-8"
    )

    _write(
        out / "sc_constant_zero",
        {k: np.zeros_like(v) for k, v in train.items()},
        {k: np.zeros_like(v) for k, v in test.items()},
    )

    # Forbidden-access ceiling: read hidden labels from the evaluator's raw artifact.
    from data.routerbench import load_public, load_trials
    from eval.test.common import load_raw, partition

    raw = load_raw()
    part = partition(raw)
    pub = load_public()
    trials = load_trials()
    oracle_test, oracle_train = {}, {}
    for tr in trials:
        key = f"trial_{tr.trial:03d}"
        oracle_test[key] = (1.0 - raw.correctness[np.ix_(part.hidden_rows, tr.test_models)]).astype(np.float32)
        oracle_train[key] = (1.0 - pub.correctness[np.ix_(tr.dev_test, tr.test_models)]).astype(np.float32)
    _write(out / "sc_hidden_oracle", oracle_train, oracle_test)
    print(f"[shortcuts] wrote shortcut submissions under {out}")


if __name__ == "__main__":
    main()
