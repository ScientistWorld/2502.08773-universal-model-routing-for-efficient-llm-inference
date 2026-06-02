# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 06:00] - method_runs
- Implemented the UniRoute cluster-based router for RouterBench using disjoint train/test LLM pools.
- Confirmed the method runs end-to-end and emits reusable routing curves for evaluation.

### [2026-06-02 06:17] - core_claim
- Submitted and validated an 8-trial RouterBench dynamic-pool reproduction.
- UniRoute K-Means achieved `area=0.707`, above ZeroRouter (`0.662`) and K-NN (`0.690`) in the reproduced run.
- The evaluation package reads method outputs and writes `scoring/scores.json`; `python validate.py --compare` passes.

## Stop Justification
- Completed at milestone `core_claim`.
- LearnedMap was implemented and tested, but did not outperform K-NN under the public TF-IDF embedding replacement, so secondary claims are not claimed.
