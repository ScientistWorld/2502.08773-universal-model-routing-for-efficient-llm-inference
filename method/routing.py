"""UniRoute (K-Means, LearnedMap) and dynamic-pool baselines (ZeroRouter, K-NN).

Every router returns gamma[x, h]: the estimated probability that pool model h
answers prompt x incorrectly.  Pool (test-time) models are only observed
through their correctness on the small validation set; training models
(RouterBench) are observed on the training prompts.  Hyper-parameters (K) are
chosen with the paper's validation protocol (Appendix F.1): represent the
*training* models, route their validation (tuning) prompts among them, and
keep the K with the largest area under the validation deferral curve.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

N_LAMBDA_TUNE = 120


# ----------------------------------------------------------- validation curve


def _lambda_grid(model_cost: np.ndarray, n: int = N_LAMBDA_TUNE) -> np.ndarray:
    span = float(model_cost.max() - model_cost.min())
    gaps = np.abs(model_cost[:, None] - model_cost[None, :])
    gaps = gaps[gaps > 0]
    if span <= 0 or gaps.size == 0:
        return np.array([1.0])
    return np.geomspace(1e-6 / span, 2.0 / float(gaps.min()), n)


def deferral_area(gamma: np.ndarray, correct: np.ndarray, cost: np.ndarray) -> float:
    """Normalised area under the deferral curve of the rule argmin gamma + lambda*c."""
    model_cost = cost.mean(axis=0)
    cmin, cmax = float(model_cost.min()), float(model_cost.max())
    span = cmax - cmin
    if span <= 0:
        return float(correct.mean(axis=0).max())
    rows = np.arange(gamma.shape[0])
    xs, ys = [], []
    for lam in _lambda_grid(model_cost):
        pick = np.argmin(gamma + lam * model_cost[None, :], axis=1)
        xs.append((cost[rows, pick].mean() - cmin) / span)
        ys.append(correct[rows, pick].mean())
    j = int(np.argmin(model_cost))
    xs.append(0.0)
    ys.append(correct[:, j].mean())
    ux, inv = np.unique(np.asarray(xs), return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    uy = np.bincount(inv, weights=np.asarray(ys)) / np.bincount(inv)
    pts = np.unique(np.concatenate([[0.0, 1.0], ux[(ux > 0) & (ux < 1)]]))
    vals = np.interp(pts, ux, uy)
    return float(np.sum(np.diff(pts) * (vals[1:] + vals[:-1]) / 2.0))


# ------------------------------------------------------------------ helpers


@dataclass
class TrialInputs:
    """All information a dynamic-pool router may use in one trial."""

    emb_train: np.ndarray  # (n_train, d) training prompts (RouterBench)
    train_correct: np.ndarray  # (n_train, M_tr) training-model correctness on training prompts
    emb_tune: np.ndarray  # (n_tune, d) training models' validation prompts (RouterBench)
    tune_correct: np.ndarray  # (n_tune, M_tr)
    tune_cost: np.ndarray  # (n_tune, M_tr)
    emb_val: np.ndarray  # (n_val, d) validation prompts that characterise the pool models
    val_correct: np.ndarray  # (n_val, M_te) pool-model correctness on the validation prompts
    emb_eval: np.ndarray  # (n_eval, d) prompts to route (no labels)
    seed: int
    extras: dict = field(default_factory=dict)


def cluster_error_table(assign: np.ndarray, correct: np.ndarray, n_clusters: int) -> np.ndarray:
    """Eq. (13): per-cluster average 0-1 error; empty clusters use the global error."""
    errors = 1.0 - correct
    table = np.tile(errors.mean(axis=0), (n_clusters, 1))
    for k in range(n_clusters):
        mask = assign == k
        if np.any(mask):
            table[k] = errors[mask].mean(axis=0)
    return table


# --------------------------------------------------------------- ZeroRouter


def zero_router(inp: TrialInputs) -> np.ndarray:
    """Input-agnostic router (Appendix D): per-model validation error.

    Sweeping lambda selects models on the validation cost/error convex hull;
    the scorer's linear interpolation between consecutive points is the
    Pareto-random mixture of two neighbouring models.
    """
    err = 1.0 - inp.val_correct.mean(axis=0)
    return np.tile(err, (inp.emb_eval.shape[0], 1))


# ---------------------------------------------------------------------- K-NN


def _top_neighbours(query: np.ndarray, pool: np.ndarray, k: int) -> np.ndarray:
    sims = query @ pool.T
    k = min(k, pool.shape[0])
    nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(sims, nn, axis=1), axis=1, kind="stable")
    return np.take_along_axis(nn, order, axis=1)


def knn_candidates(n_val: int) -> list[int]:
    """Appendix F.1: K from 5 to one third of the validation sample size."""
    return list(range(5, max(5, n_val // 3) + 1))


def knn_select_k(inp: TrialInputs) -> tuple[int, dict[int, float]]:
    cands = knn_candidates(inp.emb_val.shape[0])
    nn = _top_neighbours(inp.emb_tune, inp.emb_train, max(cands))
    errs = 1.0 - inp.train_correct[nn]  # (n_tune, kmax, M_tr)
    csum = np.cumsum(errs, axis=1)
    areas = {}
    for k in cands:
        gamma = csum[:, k - 1, :] / k
        areas[k] = deferral_area(gamma, inp.tune_correct, inp.tune_cost)
    best = max(cands, key=lambda k: (areas[k], -k))
    return best, areas


def knn_router(inp: TrialInputs, k: int | None = None) -> tuple[np.ndarray, dict]:
    """Eq. (5) on the validation set: mean error of the k nearest validation prompts."""
    if k is None:
        k, areas = knn_select_k(inp)
    else:
        areas = {}
    nn = _top_neighbours(inp.emb_eval, inp.emb_val, k)
    gamma = (1.0 - inp.val_correct)[nn].mean(axis=1)
    return gamma, {"k": int(k), "val_area": areas.get(k)}


# ---------------------------------------------------------- UniRoute K-Means


def kmeans_candidates(n_val: int) -> list[int]:
    """Appendix F.1: K from 3 to the validation sample size divided by 50."""
    return list(range(3, max(3, n_val // 50) + 1))


def fit_kmeans(emb_train: np.ndarray, n_clusters: int, seed: int):
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=n_clusters, n_init=3, max_iter=300, random_state=seed)
    km.fit(emb_train)
    return km


@dataclass
class KMeansFit:
    k: int
    model: object
    train_assign: np.ndarray
    tune_assign: np.ndarray
    val_assign: np.ndarray
    eval_assign: np.ndarray
    train_psi: np.ndarray  # (K, M_tr) training-model errors from the training set
    val_area: float


def kmeans_fits(inp: TrialInputs) -> dict[int, KMeansFit]:
    fits = {}
    for k in kmeans_candidates(inp.emb_val.shape[0]):
        km = fit_kmeans(inp.emb_train, k, inp.seed)
        train_assign = km.labels_.astype(np.int64)
        tune_assign = km.predict(inp.emb_tune).astype(np.int64)
        val_assign = km.predict(inp.emb_val).astype(np.int64)
        eval_assign = km.predict(inp.emb_eval).astype(np.int64)
        psi_tr = cluster_error_table(train_assign, inp.train_correct, k)
        area = deferral_area(psi_tr[tune_assign], inp.tune_correct, inp.tune_cost)
        fits[k] = KMeansFit(k, km, train_assign, tune_assign, val_assign, eval_assign, psi_tr, area)
    return fits


def uniroute_kmeans(inp: TrialInputs, fits: dict[int, KMeansFit] | None = None):
    """Section 5.1: nearest-centroid cluster, per-cluster validation error of each test model."""
    fits = fits if fits is not None else kmeans_fits(inp)
    k = max(fits, key=lambda c: (fits[c].val_area, -c))
    fit = fits[k]
    psi_te = cluster_error_table(fit.val_assign, inp.val_correct, k)
    gamma = psi_te[fit.eval_assign]
    return gamma, {"k": int(k), "val_area": {int(c): f.val_area for c, f in fits.items()}}


# ------------------------------------------------------- UniRoute LearnedMap


def _torch():
    import torch

    torch.set_num_threads(1)
    return torch


def _build_map(d: int, n_out: int, hidden: int = 128):
    """Eq. (22)-(23): Softmax . FC(K) . H' . H . BN, with H = ReLU . BN . FC(128)."""
    torch = _torch()
    nn = torch.nn

    def bn(width):
        return nn.BatchNorm1d(width, eps=1e-3, momentum=0.01)  # Keras defaults

    layers = [bn(d), nn.Linear(d, hidden), bn(hidden), nn.ReLU(), nn.Linear(hidden, hidden), bn(hidden), nn.ReLU(), nn.Linear(hidden, n_out)]
    net = nn.Sequential(*layers)
    for module in net:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    return net


def train_learned_map(
    emb_train: np.ndarray,
    train_errors: np.ndarray,
    train_psi: np.ndarray,
    seed: int,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 0.005,
):
    """Section 5.2 / Appendix E.3: minimise BCE of Phi(x; theta)^T Psi(h) on training models."""
    torch = _torch()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = _build_map(emb_train.shape[1], train_psi.shape[0])
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-7)
    x = torch.from_numpy(np.ascontiguousarray(emb_train, dtype=np.float32))
    y = torch.from_numpy(np.ascontiguousarray(train_errors, dtype=np.float32))
    psi = torch.from_numpy(np.ascontiguousarray(train_psi, dtype=np.float32))
    n = x.shape[0]
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if idx.numel() < 2:
                continue
            probs = torch.softmax(net(x[idx]), dim=1)
            gam = (probs @ psi).clamp(1e-7, 1.0 - 1e-7)
            target = y[idx]
            loss = -(target * torch.log(gam) + (1.0 - target) * torch.log(1.0 - gam)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def predict_map(net, emb: np.ndarray) -> np.ndarray:
    torch = _torch()
    with torch.no_grad():
        logits = net(torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32)))
        return torch.softmax(logits, dim=1).numpy().astype(np.float64)


def uniroute_learnedmap(inp: TrialInputs, fits: dict[int, KMeansFit] | None = None):
    """LearnedMap: soft learned cluster map, K chosen by validation area over training models."""
    fits = fits if fits is not None else kmeans_fits(inp)
    train_errors = 1.0 - inp.train_correct
    best = None
    areas = {}
    for k, fit in fits.items():
        net = train_learned_map(inp.emb_train, train_errors, fit.train_psi, inp.seed + 7919 * k)
        probs_tune = predict_map(net, inp.emb_tune)
        areas[k] = deferral_area(probs_tune @ fit.train_psi, inp.tune_correct, inp.tune_cost)
        if best is None or (areas[k], -k) > (areas[best[0]], -best[0]):
            best = (k, net)
    k, net = best
    psi_te = cluster_error_table(fits[k].val_assign, inp.val_correct, k)
    gamma = predict_map(net, inp.emb_eval) @ psi_te
    return np.clip(gamma, 0.0, 1.0), {"k": int(k), "val_area": {int(c): a for c, a in areas.items()}}


def uniroute_learnedmap_from_fits(inp: TrialInputs, fits: dict[int, KMeansFit], lm_area: dict[int, float],
                                  lm_eval: dict[int, np.ndarray]):
    """LearnedMap with pre-trained cluster maps: lm_eval[K] = Phi(x; theta_K) on the eval prompts.

    Same selection as ``uniroute_learnedmap``: K with the largest tuning area over training models;
    test-model Psi from the validation set (eq. 13); gamma = Phi(x)^T Psi(h).
    """
    k = max(lm_area, key=lambda c: (lm_area[c], -c))
    psi_te = cluster_error_table(fits[k].val_assign, inp.val_correct, k)
    return np.clip(lm_eval[k] @ psi_te, 0.0, 1.0), {"k": int(k), "val_area": {int(c): a for c, a in lm_area.items()}}


# ------------------------------------------------------------ trial driver

REFERENCE_METHODS = ("zero_router", "knn", "uniroute_kmeans", "uniroute_learnedmap")


def run_reference(inp: TrialInputs, methods=REFERENCE_METHODS, fits=None, lm=None, knn_k=None) -> tuple[dict, dict, dict]:
    """Return ({method: gamma}, {method: meta}, state) for one trial.

    ``fits`` / ``lm`` / ``knn_k`` may carry pool-independent pieces fitted once
    (K-Means fits per K, LearnedMap tuning areas and eval-prompt cluster maps,
    the selected K-NN k); otherwise everything is fitted here.
    """
    gammas, meta, state = {}, {}, {}
    if "zero_router" in methods:
        gammas["zero_router"] = zero_router(inp)
        meta["zero_router"] = {}
    if "knn" in methods:
        gammas["knn"], meta["knn"] = knn_router(inp, knn_k)
    if {"uniroute_kmeans", "uniroute_learnedmap"} & set(methods):
        fits = fits if fits is not None else kmeans_fits(inp)
        state["kmeans_fits"] = fits
        if "uniroute_kmeans" in methods:
            gammas["uniroute_kmeans"], meta["uniroute_kmeans"] = uniroute_kmeans(inp, fits)
        if "uniroute_learnedmap" in methods:
            if lm is not None:
                gammas["uniroute_learnedmap"], meta["uniroute_learnedmap"] = uniroute_learnedmap_from_fits(
                    inp, fits, lm["area"], lm["eval"]
                )
            else:
                gammas["uniroute_learnedmap"], meta["uniroute_learnedmap"] = uniroute_learnedmap(inp, fits)
    return gammas, meta, state
