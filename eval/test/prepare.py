#!/usr/bin/env python3
"""Write the method-visible RouterBench files from the evaluator-owned raw artifact.

Outputs (all under ``data/downloads/``, regenerated deterministically):

* ``routerbench_public.pkl``  - public prompts with every model's correctness and cost.
* ``routerbench_hidden_prompts.pkl`` - hidden test prompts (text only, opaque ids).
* ``trials.json`` - per-trial model pools and public train/validation/dev-test indices.

Hidden-prompt correctness and costs never leave ``eval/test``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.test.common import (
    DEV_FRACTION,
    HIDDEN_FRACTION,
    N_TRIALS,
    RAW_PATH,
    RAW_SHA256,
    VAL_FRACTION,
    load_raw,
    make_trials,
    partition,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/downloads")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    raw = load_raw(RAW_PATH)
    part = partition(raw)
    n_total = len(raw.prompts)
    pub, hid = part.public_rows, part.hidden_rows

    columns = {
        "prompt_id": [f"p{i:05d}" for i in range(len(pub))],
        "prompt": raw.prompts[pub],
        "eval_name": raw.tasks[pub],
    }
    for j, name in enumerate(raw.model_names):
        columns[name] = raw.correctness[pub, j]
    for j, name in enumerate(raw.model_names):
        columns[f"{name}|total_cost"] = raw.costs[pub, j]
    pd.DataFrame(columns).to_pickle(out / "routerbench_public.pkl")
    pd.DataFrame(
        {"prompt_id": [f"h{i:05d}" for i in range(len(hid))], "prompt": raw.prompts[hid]}
    ).to_pickle(out / "routerbench_hidden_prompts.pkl")

    trials = make_trials(len(pub), n_total, len(raw.model_names), N_TRIALS)
    spec = {
        "description": (
            "Trial t routes among test_models. Fit using train-model labels on public rows "
            "'train', test-model labels on public rows 'val' only; score dev-test rows "
            "(train slice) and every hidden prompt (test slice). Indices are public-table rows."
        ),
        "model_names": raw.model_names,
        "n_public": int(len(pub)),
        "n_hidden": int(len(hid)),
        "n_total": int(n_total),
        "fractions": {
            "hidden_test": HIDDEN_FRACTION,
            "validation": VAL_FRACTION,
            "dev_test": DEV_FRACTION,
        },
        "trials": [
            {
                "trial": tr["trial"],
                "train_models": [raw.model_names[i] for i in tr["train_models"]],
                "test_models": [raw.model_names[i] for i in tr["test_models"]],
                "val": tr["val"].tolist(),
                "dev_test": tr["dev_test"].tolist(),
            }
            for tr in trials
        ],
    }
    (out / "trials.json").write_text(json.dumps(spec), encoding="utf-8")
    manifest = {
        "raw_sha256": RAW_SHA256,
        "n_total": int(n_total),
        "n_public": int(len(pub)),
        "n_hidden": int(len(hid)),
        "n_trials": len(trials),
        "n_val": int(len(trials[0]["val"])),
        "n_dev_test": int(len(trials[0]["dev_test"])),
        "n_train": int(len(trials[0]["train"])),
        "model_names": raw.model_names,
        "public_mean_quality": {
            name: float(np.mean(raw.correctness[pub, j])) for j, name in enumerate(raw.model_names)
        },
        "public_mean_cost": {
            name: float(np.mean(raw.costs[pub, j])) for j, name in enumerate(raw.model_names)
        },
    }
    (out / "public_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if not isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()
