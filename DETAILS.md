# Overview

- **Paper ID:** 2502.08773
- **Title:** Universal Model Routing for Efficient LLM Inference
- **Domain:** Efficient LLM inference / model routing
- **TL;DR:** Route prompts among a changing pool of LLMs, including models never seen in router training, using only a small validation set to characterise each new model.

## Short Summary

The paper studies dynamic model routing: new LLMs become available at test time, so fixed-output routers cannot be reused. Its method builds a representation of each LLM from that LLM's performance on a small set of validation prompts, combines it with a prompt representation to estimate the model's error on a new prompt, and routes with a cost penalty.

## Key Results (paper)

- RouterBench, dynamic pool: UniRoute K-Means `area = .712`, LearnedMap `.711`, K-NN `.707`, ZeroRouter `.689` (Figure 2).
- EmbedLLM: UniRoute LearnedMap `area = .651` versus `.636` for K-NN.
- SPROUT o3-mini: UniRoute K-Means QNC `19.6%` versus `29.6%` for K-NN.

## This gym

Routers are trained on RouterBench and must route among unseen open LLMs (a hidden pool of 21; a public development pool of 19), each known only through its answers to 1,000 validation prompts. Routing is scored over 400 paired trials on held-out prompts from RouterBench's source benchmarks.

---

# Problem Definition

## Research Question

How can a system route each user prompt to one model from a changing pool of candidate LLMs so that answer quality stays high while the average inference cost falls, when the candidates in the pool were never seen while the router was built?

## Why It Matters

LLM pools change as new models appear and old ones are retired. A useful router should handle models that it never saw during its own training, using only a small amount of information about each new model, instead of being rebuilt and retrained for every new pool.

## Setting

- **Training pool (fully labelled):** RouterBench (0-shot) records, for 36,497 prompts and 11 API LLMs, whether each model answered correctly and what the call cost in USD. All of it is public. 365 RouterBench prompts (1%) are set aside as a fixed tuning split of the training LLMs; the rest are training prompts.
- **New LLMs (the pools a router must route among):** open instruction-tuned LLMs from 0.1B to 15B parameters. The cost of calling a model is its parameter count in billions.
  - A public **development pool** of 19 LLMs, used by the train slice.
  - A **hidden test pool** of 21 different LLMs, used by the hidden test. Routers only see anonymous ids for these models.
- **Prompts for the new LLMs:** 9,214 held-out prompts from RouterBench's own source benchmarks (MMLU, ARC-Challenge, GSM8K, HellaSwag, Winogrande), drawn from splits RouterBench does not use and written in RouterBench's prompt format. They are split once into:
  - `val` (1,000): every pool LLM's correctness on these is given to routers. This is the small validation set that characterises a new LLM.
  - `dev` (2,579): public development prompts. Development-pool answers on them are the train slice's ground truth.
  - `test` (5,635): hidden-test prompts. Their text is public; the hidden LLMs' answers on them are not.
- **Trials:** 400 trials. Each trial draws a pool of 10 development LLMs and a pool of 10 hidden LLMs.

A router for a trial may use RouterBench (all 11 models, all rows except the tuning split for training, the tuning split for validation), the pool LLMs' correctness on the 1,000 `val` prompts, and prompt text. It must then estimate, for every `dev` / `test` prompt and every pool LLM, how likely that LLM is to answer incorrectly.

## Success Criteria

A good router produces a cost-quality deferral curve over the pool that dominates simple baselines. It gives higher quality at a fixed cost budget and needs less cost to match the best single pool model.

---

# Paper's Method

## Key Contribution

UniRoute routes among LLMs that were unseen while the router was trained. It represents every LLM by a feature vector derived from its errors on a small set of representative (validation) prompts, and represents prompts in a matching feature space. It then routes with the plug-in rule `argmin_h γ(x, h) + λ·c(h)`.

## Approach (as reproduced in `method/`)

- **Prompt embedding:** a frozen text embedder shared by all methods. The paper uses Gecko 1B, which is not public; this gym uses BAAI/bge-m3 dense embeddings (CLS pooling, L2-normalised, 512 tokens).
- **UniRoute (K-Means):**
  1. K-means on the RouterBench training prompts' embeddings.
  2. Each pool model is represented by its average error on the validation prompts of each cluster (eq. 13).
  3. γ(x, h) is the error of the cluster nearest to x.
  4. K is chosen from 3 … ⌊N_val/50⌋ = 3…20 by the paper's validation protocol (Appendix F.1). The 11 RouterBench models are represented on the training prompts, their tuning prompts are routed among them, and the K with the largest deferral-curve area is kept.
- **UniRoute (LearnedMap):** same clusters, with a soft cluster map Φ(x; θ) = Softmax∘FC(K)∘H′∘H∘BN(φ(x)), where H = ReLU∘BN∘FC(128). It is trained for 5 epochs with Adam (lr 0.005, batch 64) on the binary cross-entropy of Φ(x)ᵀΨ(h) against RouterBench correctness. K is chosen the same way.
- **Baselines:**
  - ZeroRouter: input-agnostic, uses per-model validation error, i.e. the Pareto-random hull mixture.
  - K-NN: mean validation error of the k nearest validation prompts. k ∈ 5 … N_val/3 is chosen by the same protocol (neighbours of the tuning prompts among the training prompts).
- **Implementation detail:** RouterBench's train / tuning split is the same in every trial. The K-Means fits and LearnedMap networks for every candidate K are therefore fitted once per seed (4 seeds, trial t uses seed t mod 4) and shared by the trials that use that seed.

## Main Claims

1. In the dynamic-pool setting, UniRoute's deferral curve beats ZeroRouter and K-NN (paper Fig. 2: RouterBench area .712 K-Means / .711 LearnedMap vs .707 K-NN and .689 ZeroRouter; EmbedLLM .648 / .651 vs .636 and .607).
2. It remains effective with a small validation set.

## Deviations from the paper

- bge-m3 instead of Gecko 1B.
- The unseen LLMs are open models scored on held-out prompts from RouterBench's source benchmarks, with parameter count as cost (the paper's EmbedLLM cost). The paper's RouterBench experiment splits RouterBench's own 11 API models.
- Fixed held-out splits and fixed RouterBench tuning rows; trials resample the model pools.
- Statistics are per-trial means rather than read off a trial-averaged curve, which matters only for QNC.

---

# Evaluation

## What a method submits

For every trial, a method writes an estimate of how likely each pool model is to answer each prompt **incorrectly**:

```
outputs/predictions/<method_name>/train.npz   # dev prompts, development pool (scripts/evaluate_train.sh)
outputs/predictions/<method_name>/test.npz    # test prompts, hidden pool    (scripts/evaluate_test.sh)
```

Each archive holds one float array per trial, `trial_000` … `trial_399`. These are plain numeric arrays; pickled objects are rejected.
- In `train.npz`, the array for trial *t* has shape `(2579, 10)`. Rows follow the `dev` ids of `data/llm_pool/public_labels.json`; columns follow the trial's `dev_pool` order in `data/llm_pool/trials.json`.
- In `test.npz`, it has shape `(5635, 10)`. Rows follow the `test` ids of `public_labels.json`; columns follow the trial's `test_pool` order.
- Every value must be finite and in `[0, 1]`.

The rows of `data/downloads/heldout_prompts.json` (built by `python -m data.heldout`), filtered by split, are in the same order as these id lists.

Every directory under `outputs/predictions/` is scored. A missing file, a missing trial, a wrong shape, a non-finite value or a value outside `[0, 1]` fails the method, which then receives the worst value of every metric. Other files in the directory, such as notes or declared numbers, are ignored.

## How it is scored

The scorer owns everything on the other side of the comparison:
- the pool models' per-prompt correctness and their costs (parameter count in billions);
- the trial pools;
- the cost sweep, the cost anchors and the quality target.

For each trial it routes every prompt to `argmin_m [ estimate[x, m] + λ · c_m ]`. λ is swept over a fixed geometric grid of 400 values, plus the pure-cost endpoint (every prompt goes to the cheapest model). At each λ, the realised quality is the mean correctness of the chosen models and the realised cost is the mean of their costs. Relative cost is `(cost − c_min) / (c_max − c_min)` over the pool's cheapest and most expensive models. The deferral curve is the piecewise-linear interpolation of these points; interpolating between two operating points is achievable by randomising between them.

Metrics are computed per trial and averaged over trials:

- `area`: area under the quality versus relative-cost curve on `[0, 1]`. This is the primary metric; higher is better.
- `area50`, `area25`: area on `[0, 0.5]` and `[0, 0.25]`. Higher is better.
- `quality_at_25`, `quality_at_75`: curve quality at 25% and 75% relative cost. Higher is better.
- `qnc`: quality-neutral cost, the smallest relative cost at which the curve reaches the best single pool model's quality on the same prompts. Lower is better; 1 is worst (also used when it is never reached).

## Protocol

- There are 400 trials. All methods are scored on identical trials and prompts, so comparisons are paired.
- Hidden slice: the hidden LLMs' answers on the `test` prompts exist only inside the evaluator. Methods know a hidden LLM only through its anonymous id and its 0/1 correctness on the 1,000 `val` prompts.
- Train slice: the same task with the public development pool on the `dev` prompts. The development pool's `dev` labels are in `public_labels.json` and are the train slice's answers. A method that fits on them for its train-slice predictions measures nothing.
- `scripts/evaluate_train.sh` writes `scoring/scores_train.json`; `scripts/evaluate_test.sh` (no arguments) writes `scoring/scores_test.json`. Both use the same interface.
- Data preparation:
  - `scripts/download.sh` fetches RouterBench, the benchmark source files and the bge-m3 embedder.
  - `scripts/prepare_data.sh` builds the held-out prompt table and the frozen bge-m3 prompt embeddings (GPU recommended).
  - The public label files under `data/llm_pool/` are committed.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 29m | **GPU**: 1.5h
- **Jobs**: 2 total (2 completed, 0 failed)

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
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 55m | **GPU**: 10.0h
- **Jobs**: 6 total (6 completed, 0 failed)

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

### [2026-11-26] - core_claim (hardening round 2)
- Hidden test rebuilt on 21 open LLMs whose answers exist only in eval/test/ (REVIEW.md). RouterBench is the training pool; 19 public open LLMs form the train slice.
- On the hidden test (400 paired trials) the paper's order holds beyond noise: UniRoute K-Means .7151 > LearnedMap .7121 > K-NN .7101 > ZeroRouter .6991 (K-Means - K-NN t = 27). See HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
