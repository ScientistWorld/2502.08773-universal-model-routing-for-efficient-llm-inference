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

## Stop Justification
- Not stopped. A larger CPU job is being submitted to test the core claim.
