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

### [2026-06-02 06:19] - method_runs
- Continuation audit reset the active milestone to `method_runs`.
- Found and fixed a baseline fidelity issue: ZeroRouter now implements the paper's Pareto-random validation-budget baseline rather than a best-single-model plug-in rule.
- Submitted a CPU recomputation job to regenerate curves and scores after the fix.

### [2026-06-02 06:29] - core_claim
- Job `90913cf1-66c` completed successfully after the ZeroRouter fix and passed `python validate.py --compare`.
- Corrected reproduced results: ZeroRouter `area=0.657`, K-NN `area=0.690`, UniRoute K-Means `area=0.707`.
- UniRoute K-Means remains above both dynamic-pool baselines on the primary area metric, restoring the core claim.

## Stop Justification
- Completed at milestone `core_claim`.
- LearnedMap ran successfully but did not outperform K-NN under the public TF-IDF embedding replacement, so secondary claims are not claimed.
