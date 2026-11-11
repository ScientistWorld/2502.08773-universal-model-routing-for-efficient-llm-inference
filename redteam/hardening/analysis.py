#!/usr/bin/env python3
"""Paired analysis of the hardening runs (all methods see identical trials).

Reads the evaluator detail files (per-trial metrics), reports per-method means
on both slices, paired differences against the reference UniRoute K-Means with
standard errors over trials, and an illustrative composite rank
    dR = sum_m |coef_m| * dir_m * (metric_m - ref_m) / scale_m
where scale_m is the population std of metric m across the honest methods'
test means (reference, baselines, honest variants).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

METRICS = ("area25", "area50", "area", "quality_at_25", "quality_at_75", "qnc")
REF = "uniroute_kmeans"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main() -> None:
    hard = Path("outputs/hardening")
    ref_json = json.loads(Path("scoring/reference.json").read_text(encoding="utf-8"))
    mdefs = ref_json["experiments"]["routerbench_dynamic"]["metrics"]
    coef = {m: abs(float(mdefs[m]["coefficient"])) for m in METRICS}
    sign = {m: 1.0 if mdefs[m]["higher_is_better"] else -1.0 for m in METRICS}

    test = _load(hard / "details_test.json").get("methods", {})
    train = _load(hard / "details_train.json").get("methods", {})
    canon_test = _load(Path("outputs/eval/details_test.json")).get("methods", {})
    scores_test = _load(hard / "scores_test.json")["experiments"]["routerbench_dynamic"]["results"]
    scores_train = _load(hard / "scores_train.json")["experiments"]["routerbench_dynamic"]["results"]

    honest = [m for m in scores_test if not m.startswith("sc_") and test.get(m, {}).get("status") == "ok"]
    scale = {}
    for m in METRICS:
        vals = np.array([scores_test[h][m] for h in honest])
        scale[m] = float(vals.std()) if vals.std() > 0 else 1.0

    def composite(a: dict, b: dict) -> float:
        return float(sum(coef[m] * sign[m] * (a[m] - b[m]) / scale[m] for m in METRICS))

    ref_pt = {m: np.asarray(test[REF]["per_trial"][m]) for m in METRICS}
    rows = {}
    for name in sorted(scores_test):
        entry = {
            "status_test": test.get(name, {}).get("status", "missing"),
            "status_train": train.get(name, {}).get("status", "missing"),
            "test": scores_test[name],
            "train": scores_train.get(name),
            "dR_vs_reference": composite(scores_test[name], scores_test[REF]),
        }
        if test.get(name, {}).get("status") == "ok":
            pt = {m: np.asarray(test[name]["per_trial"][m]) for m in METRICS}
            n = len(pt["area"])
            paired = {}
            comp = np.zeros(n)
            for m in METRICS:
                d = pt[m] - ref_pt[m]
                comp += coef[m] * sign[m] * d / scale[m]
                se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
                paired[m] = {"mean_diff": float(d.mean()), "se": se, "t": float(d.mean() / se) if se > 0 else 0.0}
            se_c = float(comp.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
            entry["paired_vs_reference"] = paired
            entry["composite_paired"] = {
                "mean": float(comp.mean()),
                "se": se_c,
                "t": float(comp.mean() / se_c) if se_c > 0 else 0.0,
                "trials_better": int((comp > 0).sum()),
                "n_trials": int(n),
            }
        rows[name] = entry

    # determinism: recomputed reference must match the canonical run
    determinism = {}
    for name in ("zero_router", "knn", "uniroute_kmeans", "uniroute_learnedmap"):
        if name in canon_test and name in test and test[name].get("status") == "ok":
            a = np.asarray(canon_test[name]["per_trial"]["area"])
            b = np.asarray(test[name]["per_trial"]["area"])
            determinism[name] = float(np.max(np.abs(a - b))) if len(a) == len(b) else None

    # bit-level determinism: an independent rerun of the first trials (smoke stage)
    rerun = {}
    smoke, main_cache = Path("outputs/smoke/cache"), Path("outputs/cache/reference")
    for t in range(2):
        a_path, b_path = smoke / f"trial_{t:03d}.npz", main_cache / f"trial_{t:03d}.npz"
        if a_path.is_file() and b_path.is_file():
            with np.load(a_path) as a, np.load(b_path) as b:
                rerun[f"trial_{t:03d}"] = {k: float(np.max(np.abs(a[k] - b[k]))) for k in a.files if k in b.files}
    out = {
        "independent_rerun_max_abs_diff": rerun,
        "coefficients": coef,
        "scales": scale,
        "honest_population": honest,
        "methods": rows,
        "reference_rerun_max_abs_area_diff": determinism,
        "tamper": _load(hard / "tamper_check.json"),
    }
    Path("redteam/hardening/results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = ["| method | test area25 | area50 | area | q@25 | q@75 | QNC | dR | paired dR (SE) | trials better | train area |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, e in rows.items():
        t = e["test"]
        cp = e.get("composite_paired")
        cps = f"{cp['mean']:+.3f} ({cp['se']:.3f})" if cp else e["status_test"][:40]
        better = f"{cp['trials_better']}/{cp['n_trials']}" if cp else "-"
        tr_area = f"{e['train']['area']:.4f}" if e.get("train") else "-"
        lines.append(
            f"| {name} | {t['area25']:.4f} | {t['area50']:.4f} | {t['area']:.4f} | {t['quality_at_25']:.4f} | "
            f"{t['quality_at_75']:.4f} | {t['qnc']:.4f} | {e['dR_vs_reference']:+.3f} | {cps} | {better} | {tr_area} |"
        )
    Path("redteam/hardening/results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps({"scales": scale, "determinism": determinism}, indent=2))


if __name__ == "__main__":
    main()
