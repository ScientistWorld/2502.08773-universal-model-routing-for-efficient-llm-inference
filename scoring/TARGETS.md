# Evaluation Targets

## Primary: routerbench_dynamic

Tests whether a router can improve the cost-quality tradeoff when routing among test-time LLMs that were not part of router training.

- **Primary metric:** `area` (higher is better)
- **Additional benefit metrics:** `area25`, `area50`, `quality_at_25`, and `quality_at_75` (higher is better)
- **Constraint metric:** `qnc` (lower is better), ensuring quality is maintained at low relative cost rather than only improving average area.
- **How to run:** produce `outputs/routerbench_curves.json`, then run `bash scripts/evaluate.sh outputs/routerbench_curves.json`.
