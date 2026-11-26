# Verification Report

## Initial Assessment

The workspace starts from a justified `core_claim`: previous CPU jobs produced RouterBench dynamic-pool curves where the reproduced method improved the primary cost-quality area over simple routing baselines. The code implements the paper's routing computation at reduced scale, with the documented public-data and embedding substitutions.

Final CPU job `f62fcfdd-d4c` regenerated the score artifact after the K-NN validation-selection update and passed `python validate.py --compare` in the compute container.

## Issues Found

- Minor: `briefing/evaluation.md` contained a duplicate evaluation-protocol paragraph, including wording that hinted at solution-specific representation construction.
- Minor: `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` included phrasing that was clearer for improve-mode agents than for from-scratch scientist agents.
- Cosmetic: generated job and trajectory artifacts were tracked even though they are scheduler outputs and should stay out of the benchmark package.

## Fixes Applied

- Cleaned method-agnostic documentation so it describes the problem, allowed data use, constraints, and expected output artifact without exposing solution mechanics.
- Confirmed `git ls-files data/downloads` tracks only `.gitkeep`; the local RouterBench pickle is available for jobs but not committed.
- Ran CPU job `f62fcfdd-d4c`, which regenerated `outputs/routerbench_curves.json`, refreshed `scoring/scores.json`, and passed `python validate.py --compare`.
- Removed tracked generated `jobs/` and `trajectory/` artifacts from the package.

## Final Judgment

The workspace is ready to serve as a research gym. Problem/evaluation/data separation is clean, `eval/` does not import from `method/`, `scripts/download.sh` is self-contained and free of `shared/` references, and the scoring metrics reward dynamic-routing quality and cost constraints rather than reproduction-error matching. The refreshed result preserves the core claim: `uniroute_kmeans` scores `area = 0.707`, above tuned `knn` at `0.683` and `zero_router` at `0.657`.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: reproduction is scoped to RouterBench with TF-IDF prompt embeddings because the paper's Gecko embeddings are unavailable.

## Post-hardening note (2026-11-11)

This report describes the pre-hardening gym. The evaluator, data layout and scores were replaced in iteration 11; see `HARDENING.md`. `python validate.py --post-design` passes on the hardened gym (job `381961df-e70`).

## Post-hardening note (round 2, 2026-11-26)

The hidden test now routes among 21 open LLMs whose answers exist only in `eval/test/`; see `HARDENING.md`. `python validate.py --post-design` passes.
