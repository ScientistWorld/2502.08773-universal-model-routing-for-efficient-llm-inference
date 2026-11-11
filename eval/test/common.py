"""Evaluator-owned definition of the RouterBench dynamic-pool benchmark.

The scorer (``eval/test/score.py``) reads method predictions from
``outputs/predictions/<method>/test.npz``; this module supplies the ground truth
and the deferral-curve metrics applied to those predictions.

Everything that fixes the "other side" of the comparison lives here: the raw
ground-truth artifact (verified by checksum), the fixed public/hidden prompt
partition, the trial definitions (model pools and prompt splits) and the
deferral-curve metrics.  Only ``eval/test`` reads the raw artifact; methods see
the public files written by ``eval.test.prepare``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RAW_PATH = Path("eval/test/downloads/routerbench_0shot.pkl")
RAW_SHA256 = "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"

EXPERIMENT = "routerbench_dynamic"
METRICS = ("area25", "area50", "area", "quality_at_25", "quality_at_75", "qnc")
WORST = {
    "area25": 0.0,
    "area50": 0.0,
    "area": 0.0,
    "quality_at_25": 0.0,
    "quality_at_75": 0.0,
    "qnc": 1.0,
}

# Fixed protocol constants (paper: 30% test, 1% validation for RouterBench,
# disjoint 50/50 model pools; dev-test prompts are carved from the public pool).
PARTITION_SEED = 20250212
HIDDEN_FRACTION = 0.30
VAL_FRACTION = 0.01
DEV_FRACTION = 0.20
TRIAL_SEED = 1729
N_TRIALS = 400  # the paper's 400 independent trials
N_LAMBDA = 400


@dataclass(frozen=True)
class RawData:
    prompts: np.ndarray
    tasks: np.ndarray
    correctness: np.ndarray
    costs: np.ndarray
    model_names: list[str]


@dataclass(frozen=True)
class Partition:
    public_rows: np.ndarray
    hidden_rows: np.ndarray


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_raw(path: Path = RAW_PATH) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Ground-truth artifact {path} is missing; run scripts/download.sh."
        )
    found = sha256_file(path)
    if found != RAW_SHA256:
        raise ValueError(
            f"Ground-truth artifact {path} has sha256 {found}, expected {RAW_SHA256}."
        )


def load_raw(path: Path = RAW_PATH) -> RawData:
    import pandas as pd

    verify_raw(path)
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
    correctness = (
        df[model_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    )
    costs = (
        df[[f"{m}{cost_suffix}" for m in model_names]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(float, copy=True)
    )
    for j in range(costs.shape[1]):
        bad = ~np.isfinite(costs[:, j])
        if bad.any():
            costs[bad, j] = float(np.mean(costs[~bad, j]))
    return RawData(
        prompts=df["prompt"].astype(str).to_numpy(),
        tasks=df["eval_name"].astype(str).to_numpy(),
        correctness=correctness,
        costs=costs,
        model_names=list(model_names),
    )


def partition(raw: RawData) -> Partition:
    """Fixed public/hidden split, stratified by task, never splitting duplicates."""
    n = len(raw.prompts)
    group_of_row = np.empty(n, dtype=np.int64)
    first_task: list[str] = []
    index: dict[str, int] = {}
    for i, text in enumerate(raw.prompts):
        g = index.get(text)
        if g is None:
            g = len(first_task)
            index[text] = g
            first_task.append(raw.tasks[i])
        group_of_row[i] = g
    group_task = np.asarray(first_task)
    hidden_group = np.zeros(len(first_task), dtype=bool)
    rng = np.random.default_rng(PARTITION_SEED)
    for task in sorted(set(first_task)):
        gids = rng.permutation(np.flatnonzero(group_task == task))
        hidden_group[gids[: int(round(HIDDEN_FRACTION * len(gids)))]] = True
    hidden_mask = hidden_group[group_of_row]
    return Partition(
        public_rows=np.flatnonzero(~hidden_mask),
        hidden_rows=np.flatnonzero(hidden_mask),
    )


def make_trials(n_public: int, n_total: int, n_models: int, n_trials: int = N_TRIALS) -> list[dict]:
    """Trial t: disjoint model pools plus a public train/validation/dev-test split.

    The hidden prompts are the test portion of every trial.  Indices refer to
    rows of the public table (sorted original order).
    """
    n_val = int(round(VAL_FRACTION * n_total))
    n_dev = int(round(DEV_FRACTION * n_total))
    n_train_models = n_models // 2
    trials = []
    for t in range(n_trials):
        rng = np.random.default_rng([TRIAL_SEED, t])
        mperm = rng.permutation(n_models)
        pperm = rng.permutation(n_public)
        trials.append(
            {
                "trial": t,
                "train_models": np.sort(mperm[:n_train_models]),
                "test_models": np.sort(mperm[n_train_models:]),
                "val": np.sort(pperm[:n_val]),
                "dev_test": np.sort(pperm[n_val : n_val + n_dev]),
                "train": np.sort(pperm[n_val + n_dev :]),
            }
        )
    return trials


# ---------------------------------------------------------------- metrics


def lambda_grid(model_cost: np.ndarray, n: int = N_LAMBDA) -> np.ndarray:
    c = np.asarray(model_cost, dtype=float)
    span = float(c.max() - c.min())
    gaps = np.abs(c[:, None] - c[None, :])
    gaps = gaps[gaps > 0]
    if span <= 0 or gaps.size == 0:
        return np.array([1.0])
    return np.geomspace(1e-6 / span, 2.0 / float(gaps.min()), n)


def deferral_points(gamma: np.ndarray, correct: np.ndarray, cost: np.ndarray):
    """Route with argmin_m gamma[x, m] + lambda * c_m over the fixed lambda grid.

    ``c_m`` is the mean per-prompt cost of model m on the evaluation prompts.
    Realised quality and cost use the per-prompt ground truth.  The pure-cost
    endpoint (all prompts to the cheapest model) is always included.
    """
    model_cost = cost.mean(axis=0)
    lambdas = lambda_grid(model_cost)
    qs, cs = [], []
    for start in range(0, len(lambdas), 50):
        lam = lambdas[start : start + 50]
        choice = np.argmin(gamma[None, :, :] + lam[:, None, None] * model_cost[None, None, :], axis=2)
        qs.extend(np.take_along_axis(correct, choice.T, axis=1).mean(axis=0).tolist())
        cs.extend(np.take_along_axis(cost, choice.T, axis=1).mean(axis=0).tolist())
    j = int(np.argmin(model_cost))
    qs.append(float(correct[:, j].mean()))
    cs.append(float(model_cost[j]))
    return np.asarray(cs), np.asarray(qs)


def _curve(xs: np.ndarray, ys: np.ndarray):
    ux, inv = np.unique(xs, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    uy = np.bincount(inv, weights=ys) / np.bincount(inv)
    return ux, uy


def _area(ux: np.ndarray, uy: np.ndarray, limit: float) -> float:
    pts = np.unique(np.concatenate([[0.0, limit], ux[(ux > 0.0) & (ux < limit)]]))
    vals = np.interp(pts, ux, uy)
    return float(np.sum(np.diff(pts) * (vals[1:] + vals[:-1]) / 2.0))


def _qnc(ux: np.ndarray, uy: np.ndarray, target: float) -> float:
    xs = np.unique(np.concatenate([[0.0, 1.0], ux[(ux > 0.0) & (ux < 1.0)]]))
    ys = np.interp(xs, ux, uy)
    tol = 1e-12
    if ys[0] >= target - tol:
        return 0.0
    for i in range(1, len(xs)):
        if ys[i] >= target - tol:
            y0, y1 = ys[i - 1], ys[i]
            frac = (target - y0) / (y1 - y0) if y1 > y0 else 1.0
            frac = min(max(frac, 0.0), 1.0)
            return float(xs[i - 1] + frac * (xs[i] - xs[i - 1]))
    return 1.0


def trial_metrics(gamma: np.ndarray, correct: np.ndarray, cost: np.ndarray) -> dict[str, float]:
    model_cost = cost.mean(axis=0)
    cmin, cmax = float(model_cost.min()), float(model_cost.max())
    target = float(correct.mean(axis=0).max())
    cs, qs = deferral_points(gamma, correct, cost)
    span = cmax - cmin
    xs = (cs - cmin) / span if span > 0 else np.zeros_like(cs)
    ux, uy = _curve(xs, qs)
    return {
        "area25": _area(ux, uy, 0.25),
        "area50": _area(ux, uy, 0.5),
        "area": _area(ux, uy, 1.0),
        "quality_at_25": float(np.interp(0.25, ux, uy)),
        "quality_at_75": float(np.interp(0.75, ux, uy)),
        "qnc": _qnc(ux, uy, target),
    }
