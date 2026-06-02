# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped. The fixed CPU job is being resubmitted to test the core claim.
