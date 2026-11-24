"""Evaluator-owned definition of the dynamic-pool routing benchmark.

Routers are trained on RouterBench (11 API LLMs, every label public) and must
route among *unseen* open LLMs.  The hidden test pool is 21 open LLMs
whose answers exist only here: ``eval/test/llm_correctness.json`` holds every
pool LLM's 0/1 correctness on every held-out prompt (built once by
``eval/test/llm_eval.py``), and ``eval/test/hidden_models.json`` maps the
anonymous ids methods see to the models.  Methods only ever see a hidden
model's correctness on the 1,000 validation prompts.

This module fixes everything on the other side of the comparison: the
correctness table (sha256-pinned), the model costs (parameter count), the
trials (pools), the RouterBench tuning rows, the routing rule, the cost sweep,
the cost anchors, the quality target and the metrics.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TABLE_PATH = Path("eval/test/llm_correctness.json")
# sha256 of the committed correctness table (written when the table is built);
# every scoring run checks the table it reads against it.
TABLE_SHA256_PATH = Path("eval/test/llm_correctness.sha256")
HIDDEN_MODELS_PATH = Path("eval/test/hidden_models.json")

EXPERIMENT = "dynamic_pool_open_llms"
METRICS = ("area25", "area50", "area", "quality_at_25", "quality_at_75", "qnc")
WORST = {
    "area25": 0.0,
    "area50": 0.0,
    "area": 0.0,
    "quality_at_25": 0.0,
    "quality_at_75": 0.0,
    "qnc": 1.0,
}

# Protocol constants.  Paper: 400 trials, each routing among a random pool of
# unseen test LLMs; 1% of RouterBench is the validation (tuning) split of the
# training LLMs.  The held-out prompt splits are fixed (data/heldout.py), the
# RouterBench tuning rows are one fixed 1% draw, and trials resample the pools.
TRIAL_SEED = 1729
N_TRIALS = 400
POOL_SIZE = 10
N_ROUTERBENCH = 36497
RB_TUNE_FRACTION = 0.01
N_LAMBDA = 400


@dataclass(frozen=True)
class Table:
    ids: list[str]
    tasks: np.ndarray
    splits: np.ndarray
    correct: dict[str, np.ndarray]  # slug -> (n_items,) 0/1
    params_b: dict[str, float]  # slug -> parameter count (billions) = cost


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_table(path: Path = TABLE_PATH) -> Table:
    if not path.is_file():
        raise FileNotFoundError(f"correctness table {path} is missing (build it with eval/test/llm_eval.py)")
    expected = TABLE_SHA256_PATH.read_text(encoding="utf-8").split()[0]
    found = sha256_file(path)
    if found != expected:
        raise ValueError(f"{path} has sha256 {found}, expected {expected}")
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"]
    correct, params = {}, {}
    for slug, m in data["models"].items():
        bits = np.frombuffer(m["correct"].encode("ascii"), dtype=np.uint8) - ord("0")
        if bits.shape[0] != len(items) or bits.min() < 0 or bits.max() > 1:
            raise ValueError(f"{path}: malformed correctness for {slug}")
        correct[slug] = bits.astype(np.float64)
        params[slug] = float(m["params_b"])
    return Table(
        ids=[it["id"] for it in items],
        tasks=np.asarray([it["task"] for it in items]),
        splits=np.asarray([it["split"] for it in items]),
        correct=correct,
        params_b=params,
    )


def hidden_models(path: Path = HIDDEN_MODELS_PATH) -> list[dict]:
    """Hidden pool in anonymous-id order (the column order of every test pool)."""
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    return sorted(models, key=lambda m: m["anon"])


def rb_tune_rows(n_routerbench: int = N_ROUTERBENCH) -> np.ndarray:
    """RouterBench rows held out from router training (the training LLMs' validation split)."""
    n_tune = int(round(RB_TUNE_FRACTION * n_routerbench))
    return np.sort(np.random.default_rng([TRIAL_SEED, 2]).choice(n_routerbench, n_tune, replace=False))


def make_trials(n_dev_models: int, n_hidden_models: int, n_trials: int = N_TRIALS) -> list[dict]:
    """Trial t: a random development pool (train slice) and a random hidden test pool.

    Pools are column indices (sorted) into the development / hidden model lists.
    Independent streams, so the hidden pools never depend on public files.
    """
    trials = []
    for t in range(n_trials):
        dev = np.random.default_rng([TRIAL_SEED, t, 1])
        hidden = np.random.default_rng([TRIAL_SEED, t, 3])
        trials.append(
            {
                "trial": t,
                "dev_pool": np.sort(dev.choice(n_dev_models, POOL_SIZE, replace=False)),
                "test_pool": np.sort(hidden.choice(n_hidden_models, POOL_SIZE, replace=False)),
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
