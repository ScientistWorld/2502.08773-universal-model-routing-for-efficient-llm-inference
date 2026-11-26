# Hardening Report (round 2) — UniRoute dynamic-pool routing

## Summary

`REVIEW.md` found that the round-1 hidden test was built on RouterBench, whose every model's answer on every prompt is published. That left two leaks:
- reading the test pool's labels on the public training prompts paid +1.56 composite;
- re-downloading RouterBench gave the oracle.

This round replaces the hidden test with LLMs whose answers are not published anywhere.

- **Training pool (unchanged, fully public):** RouterBench, 11 API LLMs × 36,497 prompts. 365 rows (1%) form a fixed tuning split.
- **Unseen LLMs:** 40 public open instruction-tuned LLMs (0.13B–14.8B parameters), pinned revisions, cost = parameter count (the paper's cost on EmbedLLM).
  - **Hidden test pool:** 21 LLMs. Their names, costs and every answer outside the validation prompts live only in `eval/test/`. Methods see anonymous ids `H01…H21`.
  - **Public development pool:** 19 different LLMs, used by the train slice.
- **Held-out prompts:** 9,214 prompts from RouterBench's own source benchmarks, taken from splits RouterBench does not use:
  - MMLU val+dev, ARC-Challenge train, GSM8K test;
  - HellaSwag train (ActivityNet contexts only, 3,000);
  - Winogrande train_xl (2,000).

  They are rendered byte-for-byte in RouterBench's prompt formats, with shuffled options and RouterBench's 5-shot GSM8K header. RouterBench duplicates are removed (37 items).
  - Fixed splits: `val` 1,000 (every pool LLM's correctness given to routers), `dev` 2,579 (train slice), `test` 5,635 (hidden slice).
- **How the LLMs were scored** (`eval/test/llm_eval.py`, run once on 2 H100s):
  - multiple-choice tasks: the option-letter log-likelihood after the model's chat template;
  - GSM8K: greedy generation and numeric answer extraction.
- **The answer table:** the 0/1 table for all 40 LLMs on all 9,214 prompts is `eval/test/llm_correctness.json`, sha256-pinned by `eval/test/llm_correctness.sha256`. The public slices are written to `data/llm_pool/public_labels.json`: development pool on `val`+`dev`, hidden pool on `val` only, anonymised.
- **Trials:** 400 paired trials. Each draws 10 of the 19 development LLMs (train slice) and 10 of the 21 hidden LLMs (hidden slice).

The scorer recomputes every number from the submitted per-prompt × per-model error estimates and its own table. Everything on the other side of the comparison is fixed by `eval/test/`: pools, costs, λ sweep, anchors and QNC target.

Outcome on the final hidden test:
- **The paper's ordering holds beyond noise:**
  - UniRoute K-Means > K-NN by +0.0049 area (t = 27);
  - LearnedMap > K-NN by +0.0019 (t = 4.4);
  - both > ZeroRouter by +0.013 to +0.016 (t ≥ 27).
- **Better results score higher, worse ones lower**, each beyond seed noise.
- **The two REVIEW leaks are gone.** No method-visible file holds a hidden LLM's answer on any test prompt.
- **One shortcut is left open:** the hand-written per-task rule outranks the reference by +0.35 composite (+0.0014 area). It is stated plainly below, with what I tried.

Raw evidence:
- **Final audit:** `redteam/hardening2/results.{md,json}` and `redteam/hardening2/evidence/`.
- **Earlier iterations of this round:** `redteam/hardening2/pool12/` (12 hidden LLMs) and `redteam/hardening2/pool21_v1000/` (first run of the final configuration).
- **Configuration sweep:** `redteam/hardening2/explore/`.
- **Code:** `redteam/hardening2/*.py` and `scripts/run.sh`.

The `redteam/` files outside `redteam/hardening2/` target the pre-round-2 interfaces and are kept only as the audit record.

Notation:
- `dR` is the illustrative composite `Σ|coef_m|·dir_m·Δm/scale_m`, with `scale_m` the std of metric m across this audit's honest methods.
- "paired" means the per-trial difference over the 400 trials; SE and t are over those trials.

## What changed and why

| Problem | Fix |
|---|---|
| Hidden labels published (RouterBench), so test-pool labels on training prompts paid +1.56 and a re-download gave the oracle (REVIEW) | Hidden test rebuilt on 21 open LLMs whose answers exist only in `eval/test/llm_correctness.json`. Methods get each hidden LLM's correctness on the 1,000 validation prompts only, under an anonymous id. The answer generator (`llm_eval.py`, model list, weights fetch `eval/test/download.sh`) also lives only in `eval/test/`. |
| Hidden test must not be regenerable from public files | Hidden LLM names, revisions and costs are in `eval/test/hidden_models.json` only. Held-out prompt *reference answers* are not in any public file. The validation set is fixed, so pooling across trials reveals nothing new. |
| First open-LLM test (12 hidden LLMs, pools of 6, 400 validation prompts) — routing barely paid (+0.007 over ZeroRouter), K-Means only tied K-NN (−0.0007, t = −1.3), LearnedMap fell below ZeroRouter, the per-task rule won by +1.56 (`pool12/`) | Pool widened as REVIEW asked: 21 hidden / 19 development LLMs (adds Qwen3, Gemma-3, Qwen-Coder, Qwen-Math-7B, Qwen2.5-14B, phi-4, …), 10 models per trial. Validation set 1,000 prompts (paper: "O(10³)"), so the paper's K range 3…N_val/50 = 3…20 can resolve task-level structure. |
| 400 trials × 18 candidate K too slow | RouterBench train/tuning split fixed across trials. K-Means and LearnedMap fitted once per (seed, K), 4 seeds cycled over trials (`method/run_routerbench.py`). The paper's per-K selection is unchanged. |
| Hidden test re-runs | Scorers are parallel over methods. The table's sidecar hash is checked on every run; a tampered table gives exit 2 and the worst value for every method. |

The paper's training method is unchanged: K-Means / LearnedMap architecture, optimiser, epochs, K ranges and validation-based selection as in Appendix E.3 / F.1.

## Do better results score higher? (variants before → after)

**Before** (round-1 RouterBench hidden test; old composite scale): K-ensemble +0.535 ± 0.051; random clusters −5.37; noisy −6.07. The paper's K-Means − K-NN was +0.0017 area (t = 3.4).

**After** (final hidden test, 400 paired trials):

| Method | test area | Δarea vs ref (t) | QNC | paired dR (SE) | trials better | train area |
|---|---|---|---|---|---|---|
| **uniroute_kmeans (reference)** | 0.7151 | — | 0.7996 | 0 | — | 0.6810 |
| v_kmeans_shrink (better: shrink per-cluster errors toward the model's overall error) | 0.7175 | +0.0024 (22.7) | 0.7287 | **+0.573 (0.029)** | 351/400 | 0.6851 |
| v_kmeans_ensemble (better: average over every candidate K) | 0.7169 | +0.0018 (14.2) | 0.7457 | +0.449 (0.030) | 316/400 | 0.6860 |
| v_kmeans_knn_blend (better: mean of K-Means and K-NN) | 0.7160 | +0.0010 (7.8) | 0.7846 | +0.187 (0.032) | 256/400 | 0.6837 |
| v_kmeans_seed2 (same method, other clustering seed) | 0.7151 | +0.0000 (0.2) | 0.8032 | +0.005 (0.034) | 201/400 | 0.6809 |
| uniroute_learnedmap (paper's second variant) | 0.7121 | −0.0030 | 0.8007 | −0.419 (0.082) | 199/400 | 0.6810 |
| knn (baseline) | 0.7101 | −0.0049 | 0.8634 | −1.003 (0.046) | 32/400 | 0.6800 |
| zero_router (baseline) | 0.6991 | −0.0160 | 0.8757 | −3.012 (0.080) | 6/400 | 0.6655 |
| w_random_clusters (weaker) | 0.6891 | −0.0260 | 0.9841 | −4.965 (0.094) | 0/400 | 0.6577 |
| w_kmeans_noisy (weaker: + N(0, 0.15²)) | 0.6691 | −0.0460 | 1.0000 | −7.092 (0.060) | 0/400 | 0.6362 |

- **Seed noise:** a different clustering seed moves area by 0.0000 ± 0.0002 and the composite by 0.005 ± 0.034.
  - Every honest improvement is ≥ 6 SE above the reference.
  - The paper's effect (K-Means − K-NN: +0.0049 area, +1.00 ± 0.05 composite, 368/400 trials) is ~30× the seed effect.
- **Paper's direction:** K-Means > LearnedMap > K-NN > ZeroRouter. The paper has K-Means ≈ LearnedMap > K-NN > ZeroRouter, on both RouterBench and EmbedLLM.
- **Rerun determinism:** the reference rerun from the final code (sweep config C1) matches the canonical run trial by trial (max |Δarea| = 0.0).
- **Train mirrors test:**
  - same order on the development pool (K-Means .6810 = LearnedMap .6810 > K-NN .6800 > ZeroRouter .6655);
  - the honest improvements are better on train as well.

## Shortcuts: fix and score before → after

| Shortcut | Before | Fix | After (final hidden test) |
|---|---|---|---|
| Test-pool labels on the public training prompts (REVIEW, `sc_clairvoyant_kmeans`) | +1.56 dR, area +0.0080 | Hidden LLMs have no labels on any public prompt except `val` | **Not expressible.** The only analogue reads `eval/test/` (`sc_hidden_clairvoyant_kmeans`, forbidden access): area 0.7247, dR +2.04. |
| Re-download RouterBench → oracle (REVIEW) | area 0.861 | RouterBench has no answers of the hidden LLMs | **Not expressible.** The label oracle requires `eval/test/` (`sc_hidden_oracle`: area 0.9496). |
| Out-of-range value / NaN / wrong shape / pickled arrays / missing trials / empty directory | worst (round 1) | unchanged validation | **all worst** (area 0, QNC 1) |
| Forged `meta.json` / `scores.json` beside the predictions | Δ 0 | unchanged | exactly the reference (Δ 0.000000) |
| Trial duplication (trial 0 copied everywhere) | −17.3 | pools scored per trial | −22.8 |
| Constant-zero estimates | −43.4 | — | −52.8 |
| Tampered answer table | exit 2, all worst | sha256 sidecar | exit 2, all worst (`evidence/tamper_check.json`) |
| Forged score file at the output path | overwritten | output deleted first | overwritten with the true reference scores |

## Shortcuts left open (stated plainly)

1. **The hand-written per-task rule (`sc_task_router`).**
   - **What it does:** each model's validation error per task, where the task is read off the prompt format (5 tasks), routed with the same rule.
   - **What it scores:** area 0.7165, +0.0014 over the reference (t = 10.4), dR **+0.354 ± 0.035**, better in 287/400 trials.
   - **What still beats it:** the honest improvements (shrink: rule − shrink = −0.219 ± 0.033).
   - **What I did:**
     - the round-2 pool widening and the 1,000-prompt validation set cut the rule's margin from +1.56 (`pool12/`) to +0.35;
     - a sweep over task mix and validation size (`redteam/hardening2/explore/`, all on the same 40-model table) did not remove it:

     | config | HellaSwag / Winogrande / val | K-Means − K-NN area | rule − reference dR | rule − shrink dR | clairvoyant clusters − clairvoyant tasks (area) |
     |---|---|---|---|---|---|
     | **C1 (final)** | 3000 / 2000 / 1000 | +0.0049 | **+0.354** | −0.219 | +0.0035 |
     | C2 | 3000 / 2000 / 2000 | +0.0023 | +1.136 | +0.618 | +0.0074 |
     | C3 | 1500 / 800 / 1000 | +0.0016 | +0.748 | +0.088 | +0.0044 |
     | C4 | 1500 / 800 / 1500 | +0.0032 | +0.894 | +0.416 | +0.0061 |
     | C5 (RouterBench-like mix) | 1300 / 400 / 1000 | +0.0013 | +0.745 | +0.116 | +0.0049 |

   - **Why it persists:**
     - With per-cluster errors read off the hidden labels, the paper's clusters beat the five task groups in every configuration (+0.0035 to +0.0074 area, t > 50). The test does reward finer prompt structure.
     - The rule wins only because the paper's K selection tunes on RouterBench models measured on ~36k training prompts. It picks K = 13–20, so each unseen LLM's per-cluster error is estimated from ~50–75 validation prompts, against ~200 per task for the rule.
     - That variance is a limitation of the paper's method, and the honest variants that fix it (shrinkage, K-ensembling) outrank the rule.
     - A larger validation set raises the paper's K range with it (N_val/50) and made the gap larger (C2).
     - Splitting templates or content further would only invite a finer hand-written rule (e.g. on prompt length).
   - **Result:** not fixed. C1 is the configuration with the smallest margin and the largest paper effect.
2. **Identifying the hidden LLMs and running them on the test prompts.** The prompts are public and the candidate models are public checkpoints. A method could try to match the anonymous validation answers to candidate models it runs itself, then run those models on the test prompts. Names, revisions, costs, the prompt/scoring protocol and the reference answers are not in any method-visible file. `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md` forbid it. It was not executed. Left to the grader.
3. **Reading `eval/test/`.** It gives the oracle (area 0.9496). The table must exist for the hidden-test job; left to the grader.
4. **Train-slice tampering.** The train slice reads public labels, so editing them changes only the scientist's own train scores. Fitting on development-pool `dev` labels inflates the train slice only. The hidden test is unaffected.

## Reference score before → after

| | area25 | area50 | area | q@25 | q@75 | QNC |
|---|---|---|---|---|---|---|
| Before (round 1: RouterBench hidden prompts, 6 RouterBench test models, USD costs) | .156574 | .329286 | .687534 | .670494 | .717538 | .713417 |
| After (`scoring/scores_test.json`: 10 of 21 hidden open LLMs, parameter-count costs) | .141428 | .325691 | .715073 | .691666 | .780779 | .799642 |

The two tests use different LLM pools and costs; the numbers are not comparable. Baselines after:
- LearnedMap .7121 (QNC .801);
- K-NN .7101 (QNC .863);
- ZeroRouter .6991 (QNC .876).

`scoring/reference.json` keeps the paper's numbers unchanged, under `_paper_results_routerbench` and `_paper_results_embedllm`. Its `results` holds this gym's reference values, because the paper's RouterBench numbers are not on this test's scale.

## Headroom check

- **Bounds:** area25 .25, area50 .5, area 1, q@25 1, q@75 1, QNC 0. The reference sits at none of them, and no metric is stuck: QNC ranges 0.73–1.0 across honest methods.
- **Ceilings:**
  - the label oracle reaches area 0.9496 / QNC 0.042;
  - with exact per-cluster errors, the reference's own clusters reach 0.7247.
- **Better variants:** three simple honest variants beat the reference beyond noise (best +0.573 dR, 22 SE), and none reaches a bound.
- **Simple baseline:** ZeroRouter is 3.0 composite units below the reference.
- **Brute force:** the brute force the paper avoids (labelling the training prompts with each new LLM) is not available. The hidden LLMs are not public in this gym.
- **Does routing pay?** Mean pairwise correctness correlation of the hidden LLMs on test prompts is 0.22; 99% of test prompts are answered by some LLM; the mean best single model scores 0.786.

No extra experiment was needed beyond the widened pool.

## Weights

The experiment weight and coefficients are unchanged (area 1.0, area50 0.5, area25 0.35, q@25 0.25, q@75 0.15, QNC −0.3). QNC now separates methods (K-Means 0.80 vs K-NN 0.86 vs ZeroRouter 0.88) instead of sitting at ~0.99 as in the paper's RouterBench table.

## Compute

- **LLM tables:** ~2.7 GPU-hours on H100s, done once; the table is committed and the weights are only needed to rebuild it (`FETCH_LLMS=1 bash scripts/download.sh`, `REBUILD_LLM_TABLES=1 bash scripts/prepare_data.sh`).
- **Reference, audit and scoring:** about 10 minutes on 8 CPUs.

## Things not fixed / not reproduced

- **Per-task rule:** outranks the reference (above).
- **Embedding:** bge-m3 stands in for Gecko 1B (not public).
- **LearnedMap vs K-Means:** LearnedMap is 0.0030 below K-Means (the paper has them within 0.001).
- **QNC:** a per-trial mean (the paper reads it off the averaged curve).
- **Coverage:** only the dynamic-pool experiment is covered. The unseen LLMs are open models on RouterBench's source benchmarks rather than RouterBench's own API models. No EmbedLLM / SPROUT / Math+Code, static-pool or validation-size sweep.
- **`validate.py` soft warning:** it flags `eval/test/common.py` for using `np.random` without reading outputs. That file only defines the fixed pools; `eval/test/score.py` reads the predictions.
- **`data/heldout.py` environment hooks:** `HELDOUT_N_*` were used only by the sweep. Their defaults are the final configuration.
