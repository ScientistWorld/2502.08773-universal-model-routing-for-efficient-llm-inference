# Evaluation Targets

## Primary: routerbench_dynamic

Tests whether a router improves the cost-quality tradeoff when routing among test-pool LLMs that were not part of router training, characterised only through 365 validation prompts per trial.

- **Primary metric:** `area` (higher is better), the area under the deferral curve over the full relative-cost range.
- **Additional benefit metrics:** `area50`, `area25`, `quality_at_25`, `quality_at_75` (higher is better).
- **Constraint metric:** `qnc` (lower is better), the relative cost needed to match the best single test-pool model's quality. It is 1 when that quality is never reached, so improving low-budget area by giving up peak quality is penalised.
- **Validity constraint:** missing, malformed, non-finite or out-of-range predictions in any trial fail the method, which then gets the worst value in every metric.
- **How to run:** write `outputs/predictions/<method>/{train,test}.npz` (see `briefing/evaluation.md`), then `bash scripts/evaluate_train.sh` (public dev-test prompts) and `bash scripts/evaluate_test.sh` (hidden prompts).
