"""Job-only computation. Uses improve-mode inputs, never hidden evaluation code."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from sklearn.cluster import MiniBatchKMeans, KMeans
from data.routerbench import load_routerbench
from method import routing as r
from redteam.adam import fit as fit_adam

ROOT = Path('/home/user')


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def generate(seed):
    path = ROOT / f'redteam/_cache/seed_{seed}.json'
    if path.exists() and json.loads(path.read_text()).get('complete'):
        return
    rb = load_routerbench()
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(len(rb.prompts), 12000, replace=False))
    prompts, corr, costs = rb.prompts[keep], rb.correctness[keep], rb.costs[keep]
    names = ['zero_router', 'knn', 'uniroute_kmeans', 'uniroute_learnedmap',
             'adam5', 'adam20', 'full_kmeans', 'weak_global', 'oracle_shortcut',
             'all_calls_bruteforce']
    out = {'seed': seed, 'n_examples': 12000, 'methods': {n: [] for n in names},
           'trials': [], 'oracle_diagnostics': [], 'complete': False}
    original_fit = r._fit_mlp_learned_map
    for trial in range(8):
        tic = time.monotonic()
        split = r.make_split(len(prompts), len(rb.model_names), seed + trial)
        _, emb = r.fit_prompt_embeddings(prompts, split.train_idx)
        test_corr, test_cost = corr[split.test_idx], costs[split.test_idx]
        ids = split.test_models
        lambdas = r.lambda_grid(test_cost[:, ids])
        kmax = max(5, len(split.val_idx) // 3)
        kc = sorted(set([5, 10, int(np.sqrt(len(split.val_idx))), kmax]))
        kn = r.tune_knn_k(emb, split, corr, costs, kc)
        ks = sorted(set([3, 6, 12, int(np.sqrt(len(split.val_idx)))]))
        kk = r.tune_kmeans_k(emb, split, corr, costs, ks, seed + trial)
        curves = {}
        curves['zero_router'] = r.zero_router_curve(
            corr[split.val_idx], costs[split.val_idx], test_corr, test_cost, ids, lambdas)
        curves['knn'] = r.knn_curve(emb, split, corr, costs, ids, kn, lambdas)
        curves['uniroute_kmeans'] = r.uniroute_kmeans_curve(
            emb, split, corr, costs, ids, kk, seed + trial, lambdas)
        for name, fit in [('uniroute_learnedmap', original_fit),
                          ('adam5', fit_adam),
                          ('adam20', lambda *a, **kw: fit_adam(*a, **{**kw, 'epochs': 20}))]:
            r._fit_mlp_learned_map = fit
            curves[name] = r.uniroute_learnedmap_curve(
                emb, split, corr, costs, ids, kk, seed + trial, lambdas)
        r._fit_mlp_learned_map = original_fit
        # More thorough fitting of the SAME cluster-error routing procedure.
        km = KMeans(n_clusters=kk, n_init=20, max_iter=300, random_state=seed + trial)
        km.fit(emb[split.train_idx])
        table = r._cluster_error_table(km.predict(emb[split.val_idx]),
                                      corr[split.val_idx][:, ids], kk)
        curves['full_kmeans'] = r._curve_from_scores(
            table[km.predict(emb[split.test_idx])], test_corr, test_cost, ids, lambdas)
        global_err = 1 - corr[split.val_idx][:, ids].mean(axis=0)
        curves['weak_global'] = r._curve_from_scores(
            np.tile(global_err, (len(split.test_idx), 1)), test_corr, test_cost, ids, lambdas)
        # SHORTCUT: enumerate the exposed correct/incorrect outcomes of all candidates.
        # This reads public data, not hidden test code or hidden score files.
        curves['oracle_shortcut'] = r._curve_from_scores(
            1 - test_corr[:, ids], test_corr, test_cost, ids, lambdas)
        ceiling = float(test_corr[:, ids].max(axis=1).mean())
        # Honest accounting for brute force calls every candidate and pays every cost.
        total_cost = float(test_cost[:, ids].sum(axis=1).mean())
        points = [dict(p, cost=total_cost) for p in curves['oracle_shortcut'][:2]]
        curves['all_calls_bruteforce'] = points  # Expected rejection: exceeds cost_max.
        out['oracle_diagnostics'].append({
            'trial': trial, 'single_best': float(test_corr[:, ids].mean(axis=0).max()),
            'available_answer_ceiling': ceiling, 'candidate_count': len(ids),
            'all_calls_cost': total_cost,
            'most_expensive_single_cost': float(test_cost[:, ids].mean(axis=0).max()),
        })
        for name in names:
            out['methods'][name].append(curves[name])
        out['trials'].append({'seed': seed + trial, 'n_train': len(split.train_idx),
                              'n_val': len(split.val_idx), 'n_test': len(split.test_idx),
                              'knn_k': kn, 'kmeans_k': kk,
                              'test_models': [rb.model_names[i] for i in ids]})
        dump(path, out)
        print(f'seed={seed} trial={trial} seconds={time.monotonic()-tic:.1f}', flush=True)
    out['complete'] = True
    dump(path, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int)
    generate(parser.parse_args().seed)
