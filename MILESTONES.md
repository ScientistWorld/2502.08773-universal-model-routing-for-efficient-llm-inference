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

### [2026-06-02 06:15] - core_claim
- Job `da1d75f8-820` completed and validated all four dynamic-pool methods.
- The initial linear LearnedMap ran but underperformed K-NN (`area=0.666` vs. `0.690`), so no higher milestone is claimed from it.
- Replaced the linear LearnedMap assignment map with a two-hidden-layer ReLU MLP trained through the same UniRoute BCE objective for another iteration.

### [2026-06-02 06:24] - core_claim
- Job `aa1fd9c6-27f` completed and validated the MLP LearnedMap implementation.
- MLP LearnedMap remained below K-NN (`area=0.653` vs. `0.690`), likely due to the TF-IDF embedding replacement and reduced trial count.
- Final packaged environment keeps the validated K-Means core claim and records LearnedMap as an attempted but unreproduced secondary result.

## Stop Justification
- Stopped at `core_claim`. The central UniRoute K-Means dynamic-pool claim is reproduced and the gym is packaged; two LearnedMap iterations ran but did not support a higher milestone under the available public embedding replacement.
