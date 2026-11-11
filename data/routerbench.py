"""Loaders for the method-visible RouterBench files.

These files are produced by ``scripts/prepare_data.sh`` (see README):

* ``data/downloads/routerbench_public.pkl``: public prompts with every model's
  correctness score and per-prompt API cost.
* ``data/downloads/routerbench_hidden_prompts.pkl``: hidden test prompts (text only).
* ``data/downloads/trials.json``: per-trial model pools and public splits.
* ``data/downloads/prompt_embeddings_bge-m3.npy``: frozen prompt embeddings,
  public rows first, then hidden rows (L2-normalised).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DOWNLOADS = Path("data/downloads")
PUBLIC_PATH = DOWNLOADS / "routerbench_public.pkl"
HIDDEN_PROMPTS_PATH = DOWNLOADS / "routerbench_hidden_prompts.pkl"
TRIALS_PATH = DOWNLOADS / "trials.json"
EMBEDDINGS_PATH = DOWNLOADS / "prompt_embeddings_bge-m3.npy"
COST_SUFFIX = "|total_cost"


@dataclass(frozen=True)
class PublicData:
    prompt_ids: np.ndarray
    prompts: np.ndarray
    tasks: np.ndarray
    correctness: np.ndarray  # (n_public, n_models), quality score in [0, 1]
    costs: np.ndarray  # (n_public, n_models), USD per prompt
    model_names: list[str]
    hidden_prompt_ids: np.ndarray
    hidden_prompts: np.ndarray


@dataclass(frozen=True)
class Trial:
    trial: int
    train_models: np.ndarray  # model column indices
    test_models: np.ndarray  # model column indices, prediction column order
    train: np.ndarray  # public row indices
    val: np.ndarray
    dev_test: np.ndarray  # public row indices, prediction row order (train slice)


def load_public(downloads: Path = DOWNLOADS) -> PublicData:
    import pandas as pd

    spec = json.loads((downloads / TRIALS_PATH.name).read_text(encoding="utf-8"))
    names = list(spec["model_names"])
    table = pd.read_pickle(downloads / PUBLIC_PATH.name)
    hidden = pd.read_pickle(downloads / HIDDEN_PROMPTS_PATH.name)
    return PublicData(
        prompt_ids=table["prompt_id"].to_numpy(),
        prompts=table["prompt"].astype(str).to_numpy(),
        tasks=table["eval_name"].astype(str).to_numpy(),
        correctness=table[names].to_numpy(float),
        costs=table[[f"{m}{COST_SUFFIX}" for m in names]].to_numpy(float),
        model_names=names,
        hidden_prompt_ids=hidden["prompt_id"].to_numpy(),
        hidden_prompts=hidden["prompt"].astype(str).to_numpy(),
    )


def load_trials(downloads: Path = DOWNLOADS) -> list[Trial]:
    spec = json.loads((downloads / TRIALS_PATH.name).read_text(encoding="utf-8"))
    col = {m: j for j, m in enumerate(spec["model_names"])}
    n_public = int(spec["n_public"])
    trials = []
    for tr in spec["trials"]:
        val = np.asarray(tr["val"], dtype=np.int64)
        dev = np.asarray(tr["dev_test"], dtype=np.int64)
        mask = np.ones(n_public, dtype=bool)
        mask[val] = False
        mask[dev] = False
        trials.append(
            Trial(
                trial=int(tr["trial"]),
                train_models=np.asarray([col[m] for m in tr["train_models"]], dtype=np.int64),
                test_models=np.asarray([col[m] for m in tr["test_models"]], dtype=np.int64),
                train=np.flatnonzero(mask),
                val=val,
                dev_test=dev,
            )
        )
    return trials


def load_embeddings(downloads: Path = DOWNLOADS, n_public: int | None = None):
    """Return (public_embeddings, hidden_embeddings) as float32, L2-normalised."""
    emb = np.load(downloads / EMBEDDINGS_PATH.name).astype(np.float32, copy=False)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)
    if n_public is None:
        spec = json.loads((downloads / TRIALS_PATH.name).read_text(encoding="utf-8"))
        n_public = int(spec["n_public"])
    return emb[:n_public], emb[n_public:]
