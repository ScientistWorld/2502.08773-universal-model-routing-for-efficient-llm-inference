# Evaluation Targets

## Primary: dynamic_pool_open_llms

Tests whether a router improves the cost-quality tradeoff when routing among LLMs that were not part of router training. Each trial routes among 10 unseen open LLMs, each characterised only through its answers to 1,000 validation prompts.

- **Primary metric:** `area` (higher is better), the area under the deferral curve over the full relative-cost range.
- **Additional benefit metrics:** `area50`, `area25`, `quality_at_25`, `quality_at_75` (higher is better).
- **Constraint metric:** `qnc` (lower is better), the relative cost needed to match the best single pool model's quality. It is 1 when that quality is never reached, so improving low-budget area by giving up peak quality is penalised.
- **Validity constraint:** missing, malformed, non-finite or out-of-range predictions in any trial fail the method, which then gets the worst value in every metric.
- **How to run:** write `outputs/predictions/<method>/{train,test}.npz` (see `briefing/evaluation.md`), then run:
  - `bash scripts/evaluate_train.sh` (public development pool on the dev prompts);
  - `bash scripts/evaluate_test.sh` (hidden pool on the hidden test prompts).
