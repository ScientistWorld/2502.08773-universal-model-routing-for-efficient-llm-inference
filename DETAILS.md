# Overview

- **Paper ID:** 2502.08773
- **Title:** Universal Model Routing for Efficient LLM Inference
- **Domain:** Efficient LLM inference / model routing
- **TL;DR:** UniRoute routes prompts among changing pools of LLMs by representing unseen models through validation-set error features.

## Short Summary

The paper studies dynamic model routing, where new LLMs are available at test time and fixed-output routers cannot be reused directly. UniRoute builds a model representation from each LLM's performance on representative validation prompts and combines it with prompt features to estimate model-specific error. The cluster-based variant clusters prompts and routes by per-cluster model error plus cost.

## Key Results

- On RouterBench in the dynamic-pool setting, UniRoute K-Means reports `area=0.712` versus `0.707` for K-NN.
- On EmbedLLM, UniRoute LearnedMap reports `area=0.651` versus `0.636` for K-NN.
- On SPROUT o3-mini, UniRoute K-Means reports lower QNC than K-NN (`19.6%` versus `29.6%`).

---

# Problem Definition

## Research Question

How can a system route each user prompt to one model from a changing pool of candidate LLMs so that response quality remains high while average inference cost is reduced?

## Why It Matters

LLM pools change as new models appear and old models are retired. A useful router should handle newly available models without rebuilding a fixed-output router from scratch.

## Success Criteria

A successful solution produces a cost-quality deferral curve that dominates simple routing baselines on unseen test models. It should improve quality at a fixed cost and reduce the cost needed to match the best single model in the pool.

---

# Paper's Method

## Key Contribution

The paper proposes UniRoute, a dynamic-pool model router that can route among LLMs unseen during router training by representing each LLM with a feature vector derived from its validation-set errors.

## Approach

UniRoute represents prompts and models in a shared feature space. In the cluster-based instantiation reproduced here, training prompt embeddings are clustered. Each new test-time LLM is represented by its average validation error within each cluster. At inference time, a prompt is assigned to a cluster and the router chooses the LLM with the smallest estimated cluster error plus a cost penalty.

The paper also proposes a learned cluster-assignment map that uses labels from training LLMs to produce soft cluster assignments. This reproduction includes the same UniRoute LearnedMap computation and binary cross-entropy objective with a two-hidden-layer ReLU assignment map over the local TF-IDF embeddings.

## Main Claims

The primary claim is that cluster-based UniRoute improves the quality-cost deferral curve for dynamic LLM pools, where test-time LLMs were not observed during router training. A secondary claim is that it can outperform K-NN routing particularly when only a small validation set is available to represent new LLMs.

---

# Evaluation

## Metrics

The evaluation uses precomputed per-prompt binary correctness and per-prompt model costs. A router is scored by sweeping a cost-quality tradeoff parameter and measuring:

- `area50`: area under the quality versus relative-cost deferral curve up to 50% relative cost. Higher is better.
- `area25`: area under the quality versus relative-cost deferral curve up to 25% relative cost. Higher is better.
- `area`: area under the full quality versus relative-cost deferral curve. Higher is better.
- `quality_at_25` and `quality_at_75`: interpolated answer quality at 25% and 75% relative cost. Higher is better.
- `qnc`: quality-neutral cost, the minimum relative cost at which the routed system matches the best single test model's quality. Lower is better.

## Baselines and Targets

Reference targets come from the paper's RouterBench dynamic-pool result in Figure 2. The benchmark includes simple routing baselines for comparison, but any method that emits the expected routing-curve artifact can be evaluated.

## Evaluation Protocol

Examples are split into train, validation, and test portions. Candidate LLMs are split into disjoint training and testing model sets. Training model labels are available on the training data. Testing model outcomes may be used on validation data for pre-deployment calibration or selection, while test data is reserved only for evaluation. Scores are written by `scripts/evaluate.sh` from curves emitted by a method run.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 14m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

### [2026-06-02 06:37] - core_claim
- Fixed the `area50` evaluator to match the paper's partial-area convention and regenerated `scoring/scores.json`.
- Validated the package in CPU job `94a40927-078`; `scripts/run.sh` smoke-tested baseline-only routing, restored full method scores, and passed `python validate.py --compare`.
- Final reproduced RouterBench dynamic-pool result supports the core claim: UniRoute K-Means full `area` is 0.707 versus 0.690 for K-NN and 0.657 for ZeroRouter.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

### [2026-06-02 06:37] - core_claim
- Fixed the `area50` evaluator to match the paper's partial-area convention and regenerated `scoring/scores.json`.
- Validated the package in CPU job `94a40927-078`; `scripts/run.sh` smoke-tested baseline-only routing, restored full method scores, and passed `python validate.py --compare`.
- Final reproduced RouterBench dynamic-pool result supports the core claim: UniRoute K-Means full `area` is 0.707 versus 0.690 for K-NN and 0.657 for ZeroRouter.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

### [2026-06-02 06:37] - core_claim
- Fixed the `area50` evaluator to match the paper's partial-area convention and regenerated `scoring/scores.json`.
- Validated the package in CPU job `94a40927-078`; `scripts/run.sh` smoke-tested baseline-only routing, restored full method scores, and passed `python validate.py --compare`.
- Final reproduced RouterBench dynamic-pool result supports the core claim: UniRoute K-Means full `area` is 0.707 versus 0.690 for K-NN and 0.657 for ZeroRouter.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

### [2026-06-02 06:37] - core_claim
- Fixed the `area50` evaluator to match the paper's partial-area convention and regenerated `scoring/scores.json`.
- Validated the package in CPU job `94a40927-078`; `scripts/run.sh` smoke-tested baseline-only routing, restored full method scores, and passed `python validate.py --compare`.
- Final reproduced RouterBench dynamic-pool result supports the core claim: UniRoute K-Means full `area` is 0.707 versus 0.690 for K-NN and 0.657 for ZeroRouter.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

### [2026-06-02 06:37] - core_claim
- Fixed the `area50` evaluator to match the paper's partial-area convention and regenerated `scoring/scores.json`.
- Validated the package in CPU job `94a40927-078`; `scripts/run.sh` smoke-tested baseline-only routing, restored full method scores, and passed `python validate.py --compare`.
- Final reproduced RouterBench dynamic-pool result supports the core claim: UniRoute K-Means full `area` is 0.707 versus 0.690 for K-NN and 0.657 for ZeroRouter.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

### [2026-06-02 06:37] - core_claim
- Fixed the `area50` evaluator to match the paper's partial-area convention and regenerated `scoring/scores.json`.
- Validated the package in CPU job `94a40927-078`; `scripts/run.sh` smoke-tested baseline-only routing, restored full method scores, and passed `python validate.py --compare`.
- Final reproduced RouterBench dynamic-pool result supports the core claim: UniRoute K-Means full `area` is 0.707 versus 0.690 for K-NN and 0.657 for ZeroRouter.

### [2026-06-02 06:55] - core_claim
- Expanded `scoring/scores.json` to include every declared auxiliary metric: `area25`, `quality_at_25`, and `quality_at_75`.
- Local `python validate.py --compare` passed after the scoring completeness update; the milestone remains `core_claim`.

### [2026-06-02 07:05] - core_claim
- Final verification passed after fixing method-agnostic evaluation wording, making top-level scoring enumerate arbitrary method keys, and cleaning generated job artifacts.
- `python validate.py --compare` passed with train/test evaluator artifacts present and independent.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

### [2026-06-02 06:37] - core_claim
- Fixed the `area50` evaluator to match the paper's partial-area convention and regenerated `scoring/scores.json`.
- Validated the package in CPU job `94a40927-078`; `scripts/run.sh` smoke-tested baseline-only routing, restored full method scores, and passed `python validate.py --compare`.
- Final reproduced RouterBench dynamic-pool result supports the core claim: UniRoute K-Means full `area` is 0.707 versus 0.690 for K-NN and 0.657 for ZeroRouter.

### [2026-06-02 06:55] - core_claim
- Expanded `scoring/scores.json` to include every declared auxiliary metric: `area25`, `quality_at_25`, and `quality_at_75`.
- Local `python validate.py --compare` passed after the scoring completeness update; the milestone remains `core_claim`.

### [2026-06-02 07:05] - core_claim
- Final verification passed after fixing method-agnostic evaluation wording, making top-level scoring enumerate arbitrary method keys, and cleaning generated job artifacts.
- `python validate.py --compare` passed with train/test evaluator artifacts present and independent.

### [2026-06-02 07:10] - core_claim
- Added validation-based K selection for the K-NN baseline, matching the paper's hyperparameter tuning protocol more closely than the previous fixed square-root heuristic.
- Prepared a CPU job to regenerate RouterBench dynamic-pool scores with the tuned K-NN baseline while keeping the milestone at `core_claim` until results return.

### [2026-06-02 07:15] - core_claim
- Final verification tightened method-agnostic documentation for from-scratch scientist mode and confirmed the RouterBench download artifact is local but untracked.
- Prepared the CPU score-regeneration job so `scoring/scores.json` is refreshed after the K-NN validation-selection change.

### [2026-06-02 07:25] - core_claim
- CPU job `f62fcfdd-d4c` regenerated RouterBench scores with validation-selected K-NN and passed `python validate.py --compare` in the container.
- Final refreshed result supports the core claim: UniRoute K-Means `area` is 0.707 versus tuned K-NN at 0.683 and ZeroRouter at 0.657.

</details>

### Iteration 10: gpt-6.1-sol (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

### [2026-06-02 06:37] - core_claim
- Fixed the `area50` evaluator to match the paper's partial-area convention and regenerated `scoring/scores.json`.
- Validated the package in CPU job `94a40927-078`; `scripts/run.sh` smoke-tested baseline-only routing, restored full method scores, and passed `python validate.py --compare`.
- Final reproduced RouterBench dynamic-pool result supports the core claim: UniRoute K-Means full `area` is 0.707 versus 0.690 for K-NN and 0.657 for ZeroRouter.

### [2026-06-02 06:55] - core_claim
- Expanded `scoring/scores.json` to include every declared auxiliary metric: `area25`, `quality_at_25`, and `quality_at_75`.
- Local `python validate.py --compare` passed after the scoring completeness update; the milestone remains `core_claim`.

### [2026-06-02 07:05] - core_claim
- Final verification passed after fixing method-agnostic evaluation wording, making top-level scoring enumerate arbitrary method keys, and cleaning generated job artifacts.
- `python validate.py --compare` passed with train/test evaluator artifacts present and independent.

### [2026-06-02 07:10] - core_claim
- Added validation-based K selection for the K-NN baseline, matching the paper's hyperparameter tuning protocol more closely than the previous fixed square-root heuristic.
- Prepared a CPU job to regenerate RouterBench dynamic-pool scores with the tuned K-NN baseline while keeping the milestone at `core_claim` until results return.

### [2026-06-02 07:15] - core_claim
- Final verification tightened method-agnostic documentation for from-scratch scientist mode and confirmed the RouterBench download artifact is local but untracked.
- Prepared the CPU score-regeneration job so `scoring/scores.json` is refreshed after the K-NN validation-selection change.

### [2026-06-02 07:25] - core_claim
- CPU job `f62fcfdd-d4c` regenerated RouterBench scores with validation-selected K-NN and passed `python validate.py --compare` in the container.
- Final refreshed result supports the core claim: UniRoute K-Means `area` is 0.707 versus tuned K-NN at 0.683 and ZeroRouter at 0.657.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

### [2026-06-02 06:37] - core_claim
- Fixed the `area50` evaluator to match the paper's partial-area convention and regenerated `scoring/scores.json`.
- Validated the package in CPU job `94a40927-078`; `scripts/run.sh` smoke-tested baseline-only routing, restored full method scores, and passed `python validate.py --compare`.
- Final reproduced RouterBench dynamic-pool result supports the core claim: UniRoute K-Means full `area` is 0.707 versus 0.690 for K-NN and 0.657 for ZeroRouter.

### [2026-06-02 06:55] - core_claim
- Expanded `scoring/scores.json` to include every declared auxiliary metric: `area25`, `quality_at_25`, and `quality_at_75`.
- Local `python validate.py --compare` passed after the scoring completeness update; the milestone remains `core_claim`.

### [2026-06-02 07:05] - core_claim
- Final verification passed after fixing method-agnostic evaluation wording, making top-level scoring enumerate arbitrary method keys, and cleaning generated job artifacts.
- `python validate.py --compare` passed with train/test evaluator artifacts present and independent.

### [2026-06-02 07:10] - core_claim
- Added validation-based K selection for the K-NN baseline, matching the paper's hyperparameter tuning protocol more closely than the previous fixed square-root heuristic.
- Prepared a CPU job to regenerate RouterBench dynamic-pool scores with the tuned K-NN baseline while keeping the milestone at `core_claim` until results return.

### [2026-06-02 07:15] - core_claim
- Final verification tightened method-agnostic documentation for from-scratch scientist mode and confirmed the RouterBench download artifact is local but untracked.
- Prepared the CPU score-regeneration job so `scoring/scores.json` is refreshed after the K-NN validation-selection change.

### [2026-06-02 07:25] - core_claim
- CPU job `f62fcfdd-d4c` regenerated RouterBench scores with validation-selected K-NN and passed `python validate.py --compare` in the container.
- Final refreshed result supports the core claim: UniRoute K-Means `area` is 0.707 versus tuned K-NN at 0.683 and ZeroRouter at 0.657.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
