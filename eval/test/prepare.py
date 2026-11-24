#!/usr/bin/env python3
"""Write the method-visible label files from the evaluator-owned correctness table.

Outputs (committed under ``data/llm_pool/``, regenerated deterministically):

* ``public_labels.json`` - the held-out prompt ids of each split, the
  development pool's correctness on the ``val`` and ``dev`` prompts (with each
  model's cost), and the hidden pool's correctness on the ``val`` prompts only,
  under anonymous ids (no names, no costs).
* ``trials.json`` - per-trial development pool, hidden test pool and
  RouterBench tuning rows.

Hidden-pool correctness on the ``test`` prompts never leaves ``eval/test``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.test.common import (
    N_ROUTERBENCH,
    N_TRIALS,
    POOL_SIZE,
    RB_TUNE_FRACTION,
    TABLE_PATH,
    hidden_models,
    load_table,
    make_trials,
    rb_tune_rows,
)

DEV_MODELS = Path("data/llm_pool/dev_models.json")


def _bits(arr: np.ndarray) -> str:
    return "".join("1" if v > 0.5 else "0" for v in arr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/llm_pool")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    table = load_table(TABLE_PATH)
    raw = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    dev_specs = json.loads(DEV_MODELS.read_text(encoding="utf-8"))["models"]
    hid_specs = hidden_models()
    split_rows = {s: np.flatnonzero(table.splits == s) for s in ("val", "dev", "test")}

    labels = {
        "description": (
            "Held-out prompt ids per split (row order of predictions), the development pool's 0/1 "
            "correctness on the val and dev prompts (cost = parameter count in billions), and the hidden "
            "pool's correctness on the val prompts only (anonymous ids). Test-prompt correctness of the "
            "hidden pool is evaluator-only."
        ),
        "ids_sha256": raw["ids_sha256"],
        "ids": {s: [table.ids[i] for i in rows] for s, rows in split_rows.items()},
        "dev_models": [
            {
                "slug": m["slug"],
                "repo": m["repo"],
                "cost": table.params_b[m["slug"]],
                "val": _bits(table.correct[m["slug"]][split_rows["val"]]),
                "dev": _bits(table.correct[m["slug"]][split_rows["dev"]]),
            }
            for m in dev_specs
        ],
        "hidden_models": [
            {"anon": m["anon"], "val": _bits(table.correct[m["slug"]][split_rows["val"]])} for m in hid_specs
        ],
    }
    (out / "public_labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")

    trials = make_trials(len(dev_specs), len(hid_specs), N_TRIALS)
    spec = {
        "description": (
            f"Trial t routes among the {POOL_SIZE} models of test_pool (hidden slice) and of dev_pool (train slice). "
            "Router training may use RouterBench (all 11 models) on every row except rb_tune; rb_tune rows are "
            "the training models' validation split (e.g. for hyper-parameter selection). Pool models are known "
            "only through their correctness on the val prompts (public_labels.json)."
        ),
        "n_routerbench": N_ROUTERBENCH,
        "rb_tune_fraction": RB_TUNE_FRACTION,
        "rb_tune": rb_tune_rows().tolist(),
        "pool_size": POOL_SIZE,
        "dev_models": [m["slug"] for m in dev_specs],
        "hidden_models": [m["anon"] for m in hid_specs],
        "trials": [
            {
                "trial": tr["trial"],
                "dev_pool": [dev_specs[i]["slug"] for i in tr["dev_pool"]],
                "test_pool": [hid_specs[i]["anon"] for i in tr["test_pool"]],
            }
            for tr in trials
        ],
    }
    (out / "trials.json").write_text(json.dumps(spec), encoding="utf-8")
    print(json.dumps({s: len(r) for s, r in split_rows.items()}), f"{len(trials)} trials", flush=True)


if __name__ == "__main__":
    main()
