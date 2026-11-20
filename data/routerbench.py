"""Loaders for the method-visible files.

Training pool (RouterBench, every label public):

* ``data/downloads/routerbench_0shot.pkl`` - 36,497 prompts x 11 API LLMs:
  correctness score and per-prompt USD cost (``scripts/download.sh``).

Unseen open-LLM pools (held-out prompts from RouterBench's source benchmarks):

* ``data/downloads/heldout_prompts.json`` - prompt text, task and split
  (``val`` / ``dev`` / ``test``) of every held-out prompt (``python -m data.heldout``).
* ``data/llm_pool/public_labels.json`` - prompt ids per split; the public
  development pool's correctness on ``val`` and ``dev`` prompts (and costs); the
  hidden test pool's correctness on ``val`` prompts only, under anonymous ids.
* ``data/llm_pool/trials.json`` - per-trial pools and RouterBench tuning rows.

Frozen prompt embeddings:

* ``data/downloads/prompt_embeddings_bge-m3.npy`` - RouterBench rows first
  (table order), then held-out prompts (``heldout_prompts.json`` order),
  L2-normalised (``python -m data.embed_prompts``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DOWNLOADS = Path("data/downloads")
POOL_DIR = Path("data/llm_pool")
ROUTERBENCH_PATH = DOWNLOADS / "routerbench_0shot.pkl"
HELDOUT_PATH = DOWNLOADS / "heldout_prompts.json"
LABELS_PATH = POOL_DIR / "public_labels.json"
TRIALS_PATH = POOL_DIR / "trials.json"
EMBEDDINGS_PATH = DOWNLOADS / "prompt_embeddings_bge-m3.npy"
COST_SUFFIX = "|total_cost"
RESERVED = {"sample_id", "prompt", "eval_name", "oracle_model_to_route_to"}


@dataclass(frozen=True)
class RouterBench:
    prompts: np.ndarray
    tasks: np.ndarray
    correctness: np.ndarray  # (n, 11) quality score in [0, 1]
    costs: np.ndarray  # (n, 11) USD per prompt
    model_names: list[str]


@dataclass(frozen=True)
class HeldOut:
    ids: dict[str, list[str]]  # split -> prompt ids (prediction row order)
    prompts: dict[str, list[str]]  # split -> prompt text (RouterBench storage format)
    tasks: dict[str, np.ndarray]
    dev_models: list[str]  # development pool slugs (public)
    dev_cost: dict[str, float]
    dev_val: dict[str, np.ndarray]  # slug -> (n_val,) 0/1
    dev_dev: dict[str, np.ndarray]  # slug -> (n_dev,) 0/1  (train-slice answers)
    hidden_models: list[str]  # anonymous ids
    hidden_val: dict[str, np.ndarray]  # anon -> (n_val,) 0/1


@dataclass(frozen=True)
class Trial:
    trial: int
    rb_train: np.ndarray  # RouterBench rows usable for router training
    rb_tune: np.ndarray  # RouterBench rows held out for tuning (training models' validation split)
    dev_pool: list[str]  # train slice: development-pool slugs (column order)
    test_pool: list[str]  # test slice: hidden anonymous ids (column order)


def _bits(s: str) -> np.ndarray:
    return np.frombuffer(s.encode("ascii"), dtype=np.uint8).astype(np.float64) - ord("0")


def load_routerbench(path: Path = ROUTERBENCH_PATH) -> RouterBench:
    import pandas as pd

    df = pd.read_pickle(path)
    names = [c for c in df.columns if c not in RESERVED and not c.endswith(COST_SUFFIX) and not c.endswith("|model_response")]
    names = [m for m in names if f"{m}{COST_SUFFIX}" in df.columns]
    corr = df[names].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    costs = df[[f"{m}{COST_SUFFIX}" for m in names]].apply(pd.to_numeric, errors="coerce").to_numpy(float, copy=True)
    for j in range(costs.shape[1]):
        bad = ~np.isfinite(costs[:, j])
        if bad.any():
            costs[bad, j] = float(np.mean(costs[~bad, j]))
    return RouterBench(
        prompts=df["prompt"].astype(str).to_numpy(dtype=object),
        tasks=df["eval_name"].astype(str).to_numpy(dtype=object),
        correctness=corr,
        costs=costs,
        model_names=list(names),
    )


def heldout_digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def load_heldout(path: Path = HELDOUT_PATH, labels_path: Path = LABELS_PATH) -> HeldOut:
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    by_split = {s: [it for it in items if it["split"] == s] for s in ("val", "dev", "test")}
    for s, rows in by_split.items():
        if [it["id"] for it in rows] != labels["ids"][s]:
            raise ValueError(f"{path} and {labels_path} disagree on the {s} prompts; rebuild with python -m data.heldout")
    return HeldOut(
        ids={s: [it["id"] for it in rows] for s, rows in by_split.items()},
        prompts={s: [it["prompt"] for it in rows] for s, rows in by_split.items()},
        tasks={s: np.asarray([it["task"] for it in rows]) for s, rows in by_split.items()},
        dev_models=[m["slug"] for m in labels["dev_models"]],
        dev_cost={m["slug"]: float(m["cost"]) for m in labels["dev_models"]},
        dev_val={m["slug"]: _bits(m["val"]) for m in labels["dev_models"]},
        dev_dev={m["slug"]: _bits(m["dev"]) for m in labels["dev_models"]},
        hidden_models=[m["anon"] for m in labels["hidden_models"]],
        hidden_val={m["anon"]: _bits(m["val"]) for m in labels["hidden_models"]},
    )


def load_trials(path: Path = TRIALS_PATH) -> list[Trial]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    n = int(spec["n_routerbench"])
    trials = []
    for tr in spec["trials"]:
        tune = np.asarray(tr["rb_tune"], dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        mask[tune] = False
        trials.append(Trial(int(tr["trial"]), np.flatnonzero(mask), tune, list(tr["dev_pool"]), list(tr["test_pool"])))
    return trials


def load_embeddings(n_routerbench: int, path: Path = EMBEDDINGS_PATH):
    """Return (routerbench_embeddings, heldout_embeddings) as float32, L2-normalised."""
    emb = np.load(path).astype(np.float32, copy=False)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    return emb[:n_routerbench], emb[n_routerbench:]
