"""UniRoute and baseline routers over precomputed model-correctness tables."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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


def zero_router_curve(val_correct, val_costs, test_correct, test_costs, model_ids, lambdas):
    """Pareto-random input-agnostic router from Appendix D.

    For each budget, choose the one- or two-model mixture that maximizes
    validation quality subject to the validation cost budget, then report its
    expected test quality and cost. This baseline deliberately ignores prompts.
    """
    val_model_quality = val_correct[:, model_ids].mean(axis=0)
    val_model_cost = val_costs[:, model_ids].mean(axis=0)
    test_model_quality = test_correct[:, model_ids].mean(axis=0)
    test_model_cost = test_costs[:, model_ids].mean(axis=0)
    cost_min = float(np.min(test_model_cost))
    cost_max = float(np.max(test_model_cost))
    target_quality = float(np.max(test_model_quality))

    budget_min = float(np.min(val_model_cost))
    budget_max = float(np.max(val_model_cost))
    budgets = np.linspace(budget_min, budget_max, max(2, len(lambdas)))
    points = []
    for budget in budgets:
        best_quality = -np.inf
        best_test_quality = 0.0
        best_test_cost = 0.0
        for lo in range(len(model_ids)):
            for hi in range(len(model_ids)):
                c_lo = val_model_cost[lo]
                c_hi = val_model_cost[hi]
                if c_lo > budget or c_hi < budget or c_lo > c_hi:
                    continue
                if np.isclose(c_lo, c_hi):
                    alpha_hi = 0.0
                else:
                    alpha_hi = (budget - c_lo) / (c_hi - c_lo)
                alpha_hi = float(np.clip(alpha_hi, 0.0, 1.0))
                quality = (1.0 - alpha_hi) * val_model_quality[lo] + alpha_hi * val_model_quality[hi]
                if quality > best_quality:
                    best_quality = quality
                    best_test_quality = (
                        (1.0 - alpha_hi) * test_model_quality[lo]
                        + alpha_hi * test_model_quality[hi]
                    )
                    best_test_cost = (
                        (1.0 - alpha_hi) * test_model_cost[lo]
                        + alpha_hi * test_model_cost[hi]
                    )
        points.append(
            {
                "lambda": float(budget),
                "quality": float(best_test_quality),
                "cost": float(best_test_cost),
                "cost_min": cost_min,
                "cost_max": cost_max,
                "target_quality": target_quality,
            }
        )
    return points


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


def tune_knn_k(embeddings, split: Split, correctness, costs, candidates) -> int:
    """Select K for K-NN using the paper's training-model validation protocol."""
    lambdas = lambda_grid(costs[split.val_idx][:, split.train_models], n_grid=30)
    dists = pairwise_distances(embeddings[split.val_idx], embeddings[split.train_idx], metric="cosine")
    train_errors = 1.0 - correctness[split.train_idx][:, split.train_models]
    best_k = int(candidates[0])
    best_area = -np.inf
    for raw_k in candidates:
        k = max(1, min(int(raw_k), len(split.train_idx)))
        nn = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
        estimated = train_errors[nn].mean(axis=1)
        curve = _curve_from_scores(
            estimated,
            correctness[split.val_idx],
            costs[split.val_idx],
            split.train_models,
            lambdas,
        )
        area = area_under_curve(curve, costs[split.val_idx][:, split.train_models])
        if area > best_area:
            best_area = area
            best_k = k
    return best_k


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


def _cluster_error_table(
    cluster_ids: np.ndarray,
    correctness_subset: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """Average 0-1 error per cluster with global fallback for empty clusters."""
    global_errors = 1.0 - correctness_subset.mean(axis=0)
    cluster_errors = np.repeat(global_errors[None, :], n_clusters, axis=0)
    errors = 1.0 - correctness_subset
    for cluster in range(n_clusters):
        mask = cluster_ids == cluster
        if np.any(mask):
            cluster_errors[cluster] = errors[mask].mean(axis=0)
    return cluster_errors


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _fit_mlp_learned_map(
    embeddings,
    train_idx: np.ndarray,
    train_errors: np.ndarray,
    train_cluster_errors: np.ndarray,
    seed: int,
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 0.005,
    l2: float = 1e-4,
    hidden_size: int = 128,
) -> np.ndarray:
    """Fit a two-hidden-layer learned cluster map with the paper's BCE loss.

    The returned dictionary parameterizes Phi_cluster(x; theta). Predictions
    are always combined with per-cluster LLM error vectors, matching Section 5.2.
    """
    rng = np.random.default_rng(seed)
    x_train = embeddings[train_idx].tocsr()
    n_train = x_train.shape[0]
    n_features = x_train.shape[1]
    n_clusters = train_cluster_errors.shape[0]
    n_models = train_errors.shape[1]
    w1 = rng.normal(scale=np.sqrt(2.0 / max(1, n_features)), size=(n_features, hidden_size))
    b1 = np.zeros(hidden_size)
    w2 = rng.normal(scale=np.sqrt(2.0 / hidden_size), size=(hidden_size, hidden_size))
    b2 = np.zeros(hidden_size)
    w3 = rng.normal(scale=np.sqrt(2.0 / hidden_size), size=(hidden_size, n_clusters))
    b3 = np.zeros(n_clusters)
    eps = 1e-5

    for _ in range(epochs):
        order = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            batch_ids = order[start : start + batch_size]
            xb = x_train[batch_ids]
            yb = train_errors[batch_ids]
            z1 = xb @ w1 + b1
            h1 = _relu(z1)
            z2 = h1 @ w2 + b2
            h2 = _relu(z2)
            probs = _softmax(h2 @ w3 + b3)
            pred = np.clip(probs @ train_cluster_errors, eps, 1.0 - eps)
            grad_pred = (pred - yb) / (pred * (1.0 - pred) * max(1, yb.shape[0] * n_models))
            grad_probs = grad_pred @ train_cluster_errors.T
            grad_logits = probs * (grad_probs - np.sum(grad_probs * probs, axis=1, keepdims=True))
            grad_w3 = h2.T @ grad_logits + l2 * w3
            grad_b3 = grad_logits.sum(axis=0)
            grad_h2 = grad_logits @ w3.T
            grad_z2 = grad_h2 * (z2 > 0.0)
            grad_w2 = h1.T @ grad_z2 + l2 * w2
            grad_b2 = grad_z2.sum(axis=0)
            grad_h1 = grad_z2 @ w2.T
            grad_z1 = grad_h1 * (z1 > 0.0)
            grad_w1 = np.asarray(xb.T.dot(grad_z1)) + l2 * w1
            grad_b1 = grad_z1.sum(axis=0)

            w3 -= learning_rate * grad_w3
            b3 -= learning_rate * grad_b3
            w2 -= learning_rate * grad_w2
            b2 -= learning_rate * grad_b2
            w1 -= learning_rate * grad_w1
            b1 -= learning_rate * grad_b1
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}


def _predict_mlp_cluster_probs(embeddings_subset, params: dict[str, np.ndarray]) -> np.ndarray:
    h1 = _relu(embeddings_subset @ params["w1"] + params["b1"])
    h2 = _relu(h1 @ params["w2"] + params["b2"])
    return _softmax(h2 @ params["w3"] + params["b3"])


def uniroute_learnedmap_curve(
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
    train_cluster = km.predict(embeddings[split.train_idx])
    val_cluster = km.predict(embeddings[split.val_idx])

    train_cluster_errors = _cluster_error_table(
        train_cluster,
        correctness[split.train_idx][:, split.train_models],
        n_clusters,
    )
    params = _fit_mlp_learned_map(
        embeddings,
        split.train_idx,
        1.0 - correctness[split.train_idx][:, split.train_models],
        train_cluster_errors,
        seed,
    )

    test_cluster_errors = _cluster_error_table(
        val_cluster,
        correctness[split.val_idx][:, model_ids],
        n_clusters,
    )
    test_probs = _predict_mlp_cluster_probs(embeddings[split.test_idx], params)
    estimated = test_probs @ test_cluster_errors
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
