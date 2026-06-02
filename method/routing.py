"""UniRoute and baseline routers over precomputed model-correctness tables."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import vstack
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances


@dataclass(frozen=True)
class Split:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_models: np.ndarray
    test_models: np.ndarray


def make_split(
    n_examples: int,
    n_models: int,
    seed: int,
    val_fraction: float = 0.01,
) -> Split:
    rng = np.random.default_rng(seed)
    example_perm = rng.permutation(n_examples)
    n_val = max(20, int(round(n_examples * val_fraction)))
    n_test = int(round(n_examples * 0.30))
    n_train = n_examples - n_val - n_test
    train_idx = example_perm[:n_train]
    val_idx = example_perm[n_train : n_train + n_val]
    test_idx = example_perm[n_train + n_val :]

    model_perm = rng.permutation(n_models)
    n_train_models = n_models // 2
    return Split(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_models=np.sort(model_perm[:n_train_models]),
        test_models=np.sort(model_perm[n_train_models:]),
    )


def fit_prompt_embeddings(prompts: np.ndarray, train_idx: np.ndarray):
    vectorizer = TfidfVectorizer(
        max_features=4096,
        ngram_range=(1, 2),
        min_df=2,
        strip_accents="unicode",
        sublinear_tf=True,
        norm="l2",
    )
    vectorizer.fit(prompts[train_idx])
    return vectorizer, vectorizer.transform(prompts)


def lambda_grid(costs: np.ndarray, n_grid: int = 80) -> np.ndarray:
    cmin = float(np.nanmin(costs))
    cmax = float(np.nanmax(costs))
    if cmax <= cmin:
        return np.array([0.0])
    return np.r_[0.0, np.geomspace(1e-4 / (cmax - cmin), 5.0 / (cmax - cmin), n_grid)]


def _curve_from_scores(
    estimated_errors: np.ndarray,
    correctness: np.ndarray,
    costs: np.ndarray,
    model_ids: np.ndarray,
    lambdas: np.ndarray,
) -> list[dict[str, float]]:
    model_cost = costs[:, model_ids].mean(axis=0)
    single_model_quality = correctness[:, model_ids].mean(axis=0)
    target_quality = float(np.max(single_model_quality))
    cost_min = float(np.min(model_cost))
    cost_max = float(np.max(model_cost))
    points = []
    for lam in lambdas:
        chosen = np.argmin(estimated_errors + lam * model_cost[None, :], axis=1)
        row = np.arange(correctness.shape[0])
        quality = correctness[row, model_ids[chosen]].mean()
        cost = costs[row, model_ids[chosen]].mean()
        points.append(
            {
                "lambda": float(lam),
                "quality": float(quality),
                "cost": float(cost),
                "cost_min": cost_min,
                "cost_max": cost_max,
                "target_quality": target_quality,
            }
        )
    return points


def zero_router_curve(val_correct, test_correct, test_costs, model_ids, lambdas):
    val_errors = 1.0 - val_correct[:, model_ids].mean(axis=0)
    estimated = np.repeat(val_errors[None, :], test_correct.shape[0], axis=0)
    return _curve_from_scores(estimated, test_correct, test_costs, model_ids, lambdas)


def knn_curve(embeddings, split: Split, correctness, costs, model_ids, k: int, lambdas):
    k = max(1, min(k, len(split.val_idx)))
    dists = pairwise_distances(embeddings[split.test_idx], embeddings[split.val_idx], metric="cosine")
    nn = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
    val_errors = 1.0 - correctness[split.val_idx][:, model_ids]
    estimated = val_errors[nn].mean(axis=1)
    return _curve_from_scores(
        estimated,
        correctness[split.test_idx],
        costs[split.test_idx],
        model_ids,
        lambdas,
    )


def uniroute_kmeans_curve(
    embeddings,
    split: Split,
    correctness,
    costs,
    model_ids,
    n_clusters: int,
    seed: int,
    lambdas,
):
    n_clusters = max(2, min(n_clusters, len(split.train_idx), len(split.val_idx)))
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=1024,
        n_init=5,
        max_iter=100,
    )
    km.fit(embeddings[split.train_idx])
    val_cluster = km.predict(embeddings[split.val_idx])
    test_cluster = km.predict(embeddings[split.test_idx])

    global_errors = 1.0 - correctness[split.val_idx][:, model_ids].mean(axis=0)
    cluster_errors = np.repeat(global_errors[None, :], n_clusters, axis=0)
    val_errors = 1.0 - correctness[split.val_idx][:, model_ids]
    for cluster in range(n_clusters):
        mask = val_cluster == cluster
        if np.any(mask):
            cluster_errors[cluster] = val_errors[mask].mean(axis=0)
    estimated = cluster_errors[test_cluster]
    return _curve_from_scores(
        estimated,
        correctness[split.test_idx],
        costs[split.test_idx],
        model_ids,
        lambdas,
    )


def tune_kmeans_k(embeddings, split: Split, correctness, costs, candidates, seed: int) -> int:
    if len(split.train_models) < 2:
        return int(candidates[0])
    lambdas = lambda_grid(costs[split.val_idx][:, split.train_models], n_grid=30)
    best_k = int(candidates[0])
    best_area = -np.inf
    pseudo_split = Split(
        train_idx=split.train_idx,
        val_idx=split.train_idx,
        test_idx=split.val_idx,
        train_models=split.train_models,
        test_models=split.train_models,
    )
    for k in candidates:
        curve = uniroute_kmeans_curve(
            embeddings,
            pseudo_split,
            correctness,
            costs,
            split.train_models,
            int(k),
            seed,
            lambdas,
        )
        area = area_under_curve(curve, costs[split.val_idx][:, split.train_models])
        if area > best_area:
            best_area = area
            best_k = int(k)
    return best_k


def area_under_curve(curve: list[dict[str, float]], cost_matrix: np.ndarray, max_relative_cost=1.0) -> float:
    cmin = float(np.nanmin(cost_matrix))
    cmax = float(np.nanmax(cost_matrix))
    if cmax <= cmin:
        return float(np.mean([p["quality"] for p in curve]))
    xs = np.array([(p["cost"] - cmin) / (cmax - cmin) for p in curve])
    ys = np.array([p["quality"] for p in curve])
    order = np.argsort(xs)
    xs = np.clip(xs[order], 0.0, 1.0)
    ys = ys[order]
    grid = np.linspace(0.0, max_relative_cost, 101)
    uniq_x, uniq_idx = np.unique(xs, return_index=True)
    uniq_y = ys[uniq_idx]
    interp = np.interp(grid, uniq_x, uniq_y, left=uniq_y[0], right=uniq_y[-1])
    return float(np.trapezoid(interp, grid) / max_relative_cost)
