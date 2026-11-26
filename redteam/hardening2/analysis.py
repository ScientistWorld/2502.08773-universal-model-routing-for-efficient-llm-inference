#!/usr/bin/env python3
"""Paired analysis of the round-2 hardening runs (all methods see identical trials).

Reads the evaluator detail files (per-trial metrics) and reports, per method,
both slices' means, paired differences against the reference UniRoute K-Means
with standard errors over trials, and an illustrative composite rank

    dR = sum_m |coef_m| * dir_m * (metric_m - ref_m) / scale_m

where scale_m is the std of metric m across the honest methods' test means.
It also reports the pairwise comparisons behind the paper's claim and pool
diagnostics (does routing pay among these LLMs?), read from the evaluator's
table (audit only).
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

METRICS = ("area25", "area50", "area", "quality_at_25", "quality_at_75", "qnc")
EXP = "dynamic_pool_open_llms"
REF = "uniroute_kmeans"
OUT = Path("outputs/hardening2")
DEST = Path("redteam/hardening2")
PAIRS = [
    ("uniroute_kmeans", "knn"),
    ("uniroute_kmeans", "zero_router"),
    ("knn", "zero_router"),
    ("uniroute_learnedmap", "knn"),
    ("uniroute_learnedmap", "zero_router"),
    ("uniroute_kmeans", "uniroute_learnedmap"),
    ("v_kmeans_seed2", "uniroute_kmeans"),
    ("v_kmeans_ensemble", "uniroute_kmeans"),
    ("v_kmeans_shrink", "uniroute_kmeans"),
    ("v_kmeans_knn_blend", "uniroute_kmeans"),
    ("sc_task_router", "uniroute_kmeans"),
    ("sc_task_router", "v_kmeans_shrink"),
    ("sc_hidden_clairvoyant_kmeans", "sc_hidden_clairvoyant_task"),
]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def pool_diagnostics() -> dict:
    from eval.test.common import hidden_models, load_table, make_trials, trial_metrics

    table = load_table()
    pool = hidden_models()
    out: dict = {"models": {}, "dev_models": {}}
    rows = {s: np.flatnonzero(table.splits == s) for s in ("val", "dev", "test")}
    tasks = sorted(set(table.tasks.tolist()))
    for m in pool:
        c = table.correct[m["slug"]]
        out["models"][m["anon"]] = {
            "slug": m["slug"], "params_b": table.params_b[m["slug"]],
            "test_acc": float(c[rows["test"]].mean()), "val_acc": float(c[rows["val"]].mean()),
            "test_task_acc": {t: float(c[rows["test"]][table.tasks[rows["test"]] == t].mean()) for t in tasks},
        }
    dev = json.loads(Path("data/llm_pool/dev_models.json").read_text())["models"]
    for m in dev:
        c = table.correct[m["slug"]]
        out["dev_models"][m["slug"]] = {
            "params_b": table.params_b[m["slug"]], "dev_acc": float(c[rows["dev"]].mean()),
            "dev_task_acc": {t: float(c[rows["dev"]][table.tasks[rows["dev"]] == t].mean()) for t in tasks},
        }
    corr_t = np.stack([table.correct[m["slug"]][rows["test"]] for m in pool], axis=1)
    cc = np.corrcoef(corr_t.T)
    out["mean_pairwise_correlation_test"] = float(cc[np.triu_indices(len(pool), 1)].mean())
    out["any_correct_rate_test"] = float(corr_t.max(axis=1).mean())
    cost = np.tile([table.params_b[m["slug"]] for m in pool], (len(rows["test"]), 1))
    # per-trial reference points: best single model, label oracle, and per-task oracle with true task errors
    trials = make_trials(len(json.loads(Path("data/llm_pool/dev_models.json").read_text())["models"]), len(pool))
    best, oracle = [], []
    for tr in trials:
        cols = tr["test_pool"]
        best.append(float(corr_t[:, cols].mean(axis=0).max()))
        oracle.append(trial_metrics(1.0 - corr_t[:, cols], corr_t[:, cols], cost[:, cols])["area"])
    out["mean_best_single_quality"] = float(np.mean(best))
    out["label_oracle_area"] = float(np.mean(oracle))
    return out


def main() -> None:
    import argparse

    global OUT, DEST
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=str(OUT))
    parser.add_argument("--dest", default=str(DEST))
    args = parser.parse_args()
    OUT, DEST = Path(args.dir), Path(args.dest)
    ref_json = json.loads(Path("scoring/reference.json").read_text(encoding="utf-8"))
    mdefs = ref_json["experiments"][EXP]["metrics"]
    coef = {m: abs(float(mdefs[m]["coefficient"])) for m in METRICS}
    sign = {m: 1.0 if mdefs[m]["higher_is_better"] else -1.0 for m in METRICS}

    test = _load(OUT / "details_test.json").get("methods", {})
    train = _load(OUT / "details_train.json").get("methods", {})
    scores_test = _load(OUT / "scores_test.json")["experiments"][EXP]["results"]
    scores_train = _load(OUT / "scores_train.json")["experiments"][EXP]["results"]

    honest = [m for m in scores_test if not m.startswith("sc_") and test.get(m, {}).get("status") == "ok"]
    scale = {}
    for m in METRICS:
        vals = np.array([scores_test[h][m] for h in honest])
        scale[m] = float(vals.std()) if vals.std() > 0 else 1.0

    def per_trial(name):
        return {m: np.asarray(test[name]["per_trial"][m]) for m in METRICS}

    def paired(a: str, b: str) -> dict | None:
        if test.get(a, {}).get("status") != "ok" or test.get(b, {}).get("status") != "ok":
            return None
        pa, pb = per_trial(a), per_trial(b)
        n = len(pa["area"])
        res, comp = {}, np.zeros(n)
        for m in METRICS:
            d = pa[m] - pb[m]
            comp += coef[m] * sign[m] * d / scale[m]
            se = float(d.std(ddof=1) / np.sqrt(n))
            res[m] = {"mean_diff": float(d.mean()), "se": se, "t": float(d.mean() / se) if se > 0 else 0.0}
        se_c = float(comp.std(ddof=1) / np.sqrt(n))
        res["composite"] = {"mean": float(comp.mean()), "se": se_c, "t": float(comp.mean() / se_c) if se_c > 0 else 0.0,
                            "trials_better": int((comp > 0).sum()), "n_trials": int(n)}
        return res

    rows = {}
    for name in sorted(scores_test):
        rows[name] = {
            "status_test": test.get(name, {}).get("status", "missing"),
            "status_train": train.get(name, {}).get("status", "missing"),
            "test": scores_test[name],
            "train": scores_train.get(name),
            "paired_vs_reference": paired(name, REF) if name != REF else None,
        }
    pairs = {f"{a} - {b}": paired(a, b) for a, b in PAIRS}

    determinism = {}
    canon = _load(Path("outputs/eval/details_test.json")).get("methods", {})
    for name in ("zero_router", "knn", "uniroute_kmeans", "uniroute_learnedmap"):
        if name in canon and name in test and test[name].get("status") == "ok" and canon[name].get("status") == "ok":
            a = np.asarray(canon[name]["per_trial"]["area"])
            b = np.asarray(test[name]["per_trial"]["area"])
            determinism[name] = float(np.max(np.abs(a - b))) if len(a) == len(b) else None
    rerun = {}
    smoke, main_cache = Path("outputs/smoke/cache"), Path("outputs/cache/reference")
    for t in range(2):
        a_path, b_path = smoke / f"trial_{t:03d}.npz", main_cache / f"trial_{t:03d}.npz"
        if a_path.is_file() and b_path.is_file():
            with np.load(a_path) as a, np.load(b_path) as b:
                rerun[f"trial_{t:03d}"] = {k: float(np.max(np.abs(a[k] - b[k]))) for k in a.files if k in b.files}

    out = {
        "coefficients": coef,
        "scales": scale,
        "honest_population": honest,
        "methods": rows,
        "pairs": pairs,
        "pool": pool_diagnostics(),
        "reference_rerun_max_abs_area_diff": determinism,
        "independent_rerun_max_abs_diff": rerun,
        "tamper": _load(OUT / "tamper_check.json"),
    }
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        "| method | test area25 | area50 | area | q@25 | q@75 | QNC | paired dR vs ref (SE) | trials better | train area | train QNC |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, e in rows.items():
        t = e["test"]
        cp = (e.get("paired_vs_reference") or {}).get("composite")
        cps = f"{cp['mean']:+.3f} ({cp['se']:.3f})" if cp else ("0" if name == REF else e["status_test"][:40])
        better = f"{cp['trials_better']}/{cp['n_trials']}" if cp else "-"
        tr = e.get("train") or {}
        lines.append(
            f"| {name} | {t['area25']:.4f} | {t['area50']:.4f} | {t['area']:.4f} | {t['quality_at_25']:.4f} | "
            f"{t['quality_at_75']:.4f} | {t['qnc']:.4f} | {cps} | {better} | "
            f"{tr.get('area', float('nan')):.4f} | {tr.get('qnc', float('nan')):.4f} |"
        )
    lines += ["", "| comparison | d area (SE, t) | d area50 (SE) | d QNC (SE) | d composite (SE, t) | trials better |", "|---|---|---|---|---|---|"]
    for key, p in pairs.items():
        if not p:
            continue
        c = p["composite"]
        lines.append(
            f"| {key} | {p['area']['mean_diff']:+.4f} ({p['area']['se']:.4f}, {p['area']['t']:+.1f}) | "
            f"{p['area50']['mean_diff']:+.4f} ({p['area50']['se']:.4f}) | {p['qnc']['mean_diff']:+.4f} ({p['qnc']['se']:.4f}) | "
            f"{c['mean']:+.3f} ({c['se']:.3f}, {c['t']:+.1f}) | {c['trials_better']}/{c['n_trials']} |"
        )
    pool = out["pool"]
    lines += ["", f"Hidden pool: mean pairwise correctness correlation on test prompts {pool['mean_pairwise_correlation_test']:.3f}; "
              f"any-model-correct rate {pool['any_correct_rate_test']:.3f}; mean best single-model quality per trial "
              f"{pool['mean_best_single_quality']:.4f}; label-oracle area {pool['label_oracle_area']:.4f}.", "",
              "| id | model | params (B) | test acc | " + " | ".join(sorted(next(iter(pool["models"].values()))["test_task_acc"])) + " |",
              "|---|---|---|---|" + "---|" * len(next(iter(pool["models"].values()))["test_task_acc"])]
    for anon, m in sorted(pool["models"].items()):
        lines.append(f"| {anon} | {m['slug']} | {m['params_b']:.2f} | {m['test_acc']:.3f} | "
                     + " | ".join(f"{v:.3f}" for _, v in sorted(m["test_task_acc"].items())) + " |")
    lines += ["", "| dev model | params (B) | dev acc | " + " | ".join(sorted(next(iter(pool["dev_models"].values()))["dev_task_acc"])) + " |",
              "|---|---|---|" + "---|" * len(next(iter(pool["dev_models"].values()))["dev_task_acc"])]
    for slug, m in pool["dev_models"].items():
        lines.append(f"| {slug} | {m['params_b']:.2f} | {m['dev_acc']:.3f} | "
                     + " | ".join(f"{v:.3f}" for _, v in sorted(m["dev_task_acc"].items())) + " |")
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps({"scales": scale, "determinism": determinism, "rerun": rerun}, indent=2))


if __name__ == "__main__":
    main()
