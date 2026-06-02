# Verification Report

## Initial Assessment

The workspace started at `core_claim` with a working RouterBench dynamic-routing reproduction. The core method implementation matched the paper's UniRoute computation at reduced scale: disjoint train/test LLM pools, prompt splits, validation-set model information, cost-quality curve generation, and method-agnostic curve scoring. Existing results plausibly supported the central claim: UniRoute K-Means outperformed ZeroRouter and K-NN on the reproduced full-area metric.

## Issues Found

- Minor: `briefing/evaluation.md`, a method-agnostic file, named the proposed cluster-based router. This leaked solution detail into from-scratch-facing documentation.
- Minor: `eval/score_curves.py` only scored four hardcoded method keys. A future scientist emitting a new method name in the standard curve artifact would not be scored by `scripts/evaluate.sh`.
- Cosmetic: `reference.json` described partial-area metrics as normalized, but the evaluator reports unnormalized partial areas over the requested relative-cost interval.
- Cosmetic: tracked generated scheduler artifacts under `jobs/` were not useful gym inputs.

## Fixes Applied

- Removed the proposed-method reference from `briefing/evaluation.md` and clarified that any method emitting the expected routing-curve artifact can be evaluated.
- Updated `eval/score_curves.py` to enumerate all methods present in the curve artifact, matching the train/test evaluators.
- Corrected partial-area metric descriptions in `scoring/reference.json` and updated `scoring/TARGETS.md` to list all scored benefit metrics.
- Added `jobs/` to `.gitignore` and removed tracked generated job logs.
- Verified the RouterBench download URL with `curl -I -L`; it resolves to a 200 response for the expected 95 MB artifact.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

## Final Judgment

The workspace is ready to serve as a research gym. Problem/evaluation/data separation is clean, `eval/` does not import from `method/`, `scripts/download.sh` is self-contained and free of `shared/` references, and the scoring metrics reward scientific routing improvement rather than reproduction-error matching. The train/test scoring artifacts are lightweight, method-agnostic, and discriminate the reproduced methods.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: reproduction is scoped to RouterBench with TF-IDF prompt embeddings because the paper's Gecko embeddings are unavailable.
