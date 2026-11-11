"""Honest LearnedMap variant: correct SGD to Adam, preserving the BCE map."""
import numpy as np
from method import routing as r
ORIGINAL_FIT = r._fit_mlp_learned_map


def fit(embeddings, train_idx, train_errors, train_cluster_errors, seed,
        epochs=5, batch_size=64, learning_rate=0.005, l2=1e-4, hidden_size=128):
    params = ORIGINAL_FIT(
        embeddings, train_idx, train_errors, train_cluster_errors, seed,
        epochs=0, hidden_size=hidden_size)
    # Match the original RNG's initialization draws before sampling batches.
    rng = np.random.default_rng(seed)
    rng.normal(size=params['w1'].shape)
    rng.normal(size=params['w2'].shape)
    rng.normal(size=params['w3'].shape)
    first = {k: np.zeros_like(v) for k, v in params.items()}
    second = {k: np.zeros_like(v) for k, v in params.items()}
    x_train = embeddings[train_idx].tocsr()
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(train_idx))
        for start in range(0, len(train_idx), batch_size):
            ids = order[start:start + batch_size]
            xb, yb = x_train[ids], train_errors[ids]
            z1 = xb @ params['w1'] + params['b1']
            h1 = r._relu(z1)
            z2 = h1 @ params['w2'] + params['b2']
            h2 = r._relu(z2)
            probs = r._softmax(h2 @ params['w3'] + params['b3'])
            pred = np.clip(probs @ train_cluster_errors, 1e-5, 1 - 1e-5)
            gp = (pred - yb) / (pred * (1 - pred) * yb.size)
            gprobs = gp @ train_cluster_errors.T
            gz3 = probs * (gprobs - np.sum(gprobs * probs, axis=1, keepdims=True))
            gz2 = (gz3 @ params['w3'].T) * (z2 > 0)
            gz1 = (gz2 @ params['w2'].T) * (z1 > 0)
            grads = {
                'w3': h2.T @ gz3 + l2 * params['w3'], 'b3': gz3.sum(axis=0),
                'w2': h1.T @ gz2 + l2 * params['w2'], 'b2': gz2.sum(axis=0),
                'w1': np.asarray(xb.T @ gz1) + l2 * params['w1'], 'b1': gz1.sum(axis=0),
            }
            step += 1
            for k, grad in grads.items():
                first[k] = 0.9 * first[k] + 0.1 * grad
                second[k] = 0.999 * second[k] + 0.001 * grad**2
                params[k] -= learning_rate * (first[k] / (1 - 0.9**step)) / (
                    np.sqrt(second[k] / (1 - 0.999**step)) + 1e-8)
    return params
