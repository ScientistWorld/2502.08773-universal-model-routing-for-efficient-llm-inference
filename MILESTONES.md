# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 05:44] - none
- Read the paper and identified UniRoute dynamic LLM routing as the core method.
- Selected RouterBench 0-shot as the first public benchmark because it provides precomputed model correctness and cost tables.

### [2026-06-02 05:55] - method_runs
- Implemented UniRoute K-Means, ZeroRouter, and K-NN over RouterBench-style tables.
- Implemented deferral-curve scoring with area, area50, and quality-neutral cost.
- Ran a local smoke test on a small subset; the method executed end-to-end and wrote scores.

### [2026-06-02 06:02] - method_runs
- Reviewed failed CPU job `e842b50e-69c`; container build and package setup succeeded.
- Diagnosed runtime failure as a missing workspace root on Python's module path when invoking `method/run_routerbench.py` directly.
- Patched the shell entrypoints to run package modules with `PYTHONPATH=/home/user`.

### [2026-06-02 06:08] - core_claim
- Job `71cc621a-bef` completed successfully on RouterBench with 8 trials and 12,000 examples.
- UniRoute K-Means beat ZeroRouter and K-NN on the primary deferral-curve area metric: `0.707` vs. `0.662` and `0.690`.
- UniRoute K-Means also improved the cost-side QNC constraint in the reproduced evaluator: `0.725` vs. `0.845` and `0.753`.
- Added the UniRoute LearnedMap variant for the next run to expand coverage within the same reported experiment.

## Stop Justification
- Not stopped. A follow-up CPU job is being submitted to score the second proposed UniRoute variant.
