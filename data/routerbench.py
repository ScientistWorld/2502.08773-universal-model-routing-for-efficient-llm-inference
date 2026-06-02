"""Utilities for loading RouterBench-style precomputed LLM results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path("data/downloads/routerbench_0shot.pkl")


@dataclass(frozen=True)
class RouterBenchData:
    prompts: np.ndarray
    tasks: np.ndarray
    correctness: np.ndarray
    costs: np.ndarray
    model_names: list[str]


def load_routerbench(path: str | Path = DATA_PATH) -> RouterBenchData:
    """Load RouterBench 0-shot table as numeric arrays.

    The public pickle stores one row per prompt. Plain model-name columns contain
    binary correctness scores; matching ``|total_cost`` columns contain API cost.
    """

    df = pd.read_pickle(path)
    cost_suffix = "|total_cost"
    response_suffix = "|model_response"
    reserved = {"sample_id", "prompt", "eval_name", "oracle_model_to_route_to"}
    model_names = [
        c
        for c in df.columns
        if c not in reserved and not c.endswith(cost_suffix) and not c.endswith(response_suffix)
    ]
    model_names = [m for m in model_names if f"{m}{cost_suffix}" in df.columns]
    if len(model_names) < 2:
        raise ValueError("Expected at least two models with correctness and cost columns.")

    correctness = df[model_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    costs = df[[f"{m}{cost_suffix}" for m in model_names]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(float, copy=True)
    finite_means = np.nanmean(np.where(np.isfinite(costs), costs, np.nan), axis=0)
    for j, mean in enumerate(finite_means):
        costs[~np.isfinite(costs[:, j]), j] = mean

    return RouterBenchData(
        prompts=df["prompt"].astype(str).to_numpy(),
        tasks=df["eval_name"].astype(str).to_numpy(),
        correctness=correctness,
        costs=costs,
        model_names=model_names,
    )
