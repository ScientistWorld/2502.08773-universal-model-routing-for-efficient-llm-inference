# Progress

## What Works

Implemented a RouterBench dynamic-pool reproduction of UniRoute K-Means. The method loads precomputed LLM correctness/cost tables, splits prompts and LLMs, computes prompt clusters, represents unseen test LLMs by per-cluster validation errors, and emits deferral curves. Evaluation reads those curves and writes `scoring/scores.json`.

Added a UniRoute LearnedMap implementation that preserves the paper's computation `soft cluster assignment @ per-cluster model error` and trains the cluster-assignment map with the paper's binary cross-entropy objective over training-model correctness labels.

## Results

A tiny local smoke run on 600 examples and 1 trial completed successfully. It showed UniRoute K-Means above ZeroRouter and K-NN on area, but this smoke run is not the submitted score.

The first submitted CPU job failed before running the experiment because the script entrypoint could not import the sibling `data` package under the clean Apptainer environment. The container build and dependency installation succeeded. The entrypoints now set `PYTHONPATH=/home/user` and invoke modules with `python -m`.

Job `71cc621a-bef` reran 8 trials on 12,000 RouterBench examples and passed `python validate.py --compare`. Reproduced results:

| Method | area50 | area | QNC |
| --- | ---: | ---: | ---: |
| ZeroRouter | 0.622 | 0.662 | 0.845 |
| K-NN | 0.660 | 0.690 | 0.753 |
| UniRoute K-Means | 0.675 | 0.707 | 0.725 |

This supports the core claim that UniRoute improves the cost-quality deferral curve in the dynamic unseen-LLM-pool setting.

Continuation job `90913cf1-66c` reran the same 8-trial experiment after fixing ZeroRouter to match the paper's Pareto-random baseline. It passed `python validate.py --compare` with:

| Method | area50 | area | QNC |
| --- | ---: | ---: | ---: |
| ZeroRouter | 0.613 | 0.657 | 1.000 |
| K-NN | 0.660 | 0.690 | 0.753 |
| UniRoute K-Means | 0.675 | 0.707 | 0.725 |
| UniRoute LearnedMap | 0.615 | 0.653 | 0.882 |

The corrected baseline leaves the core claim intact: UniRoute K-Means has the strongest reproduced primary area metric among the dynamic-pool methods.

Job `da1d75f8-820` added the first LearnedMap implementation. It validated successfully but the linear assignment map was weak:

| Method | area50 | area | QNC |
| --- | ---: | ---: | ---: |
| UniRoute LearnedMap, linear | 0.628 | 0.666 | 0.873 |

Because this is below K-NN, it is not counted as a secondary-claim reproduction. The implementation has been revised to a two-hidden-layer ReLU MLP assignment map for the next run.

Job `aa1fd9c6-27f` validated the MLP LearnedMap implementation:

| Method | area50 | area | QNC |
| --- | ---: | ---: | ---: |
| UniRoute LearnedMap, MLP | 0.615 | 0.653 | 0.882 |

This remained below K-NN and ZeroRouter on the primary area metric. The final milestone remains `core_claim`, based on the successful K-Means reproduction.

Evaluator audit on 2026-06-02 found that `area50` was being normalized by the width of the first half of the cost range. The paper reports the partial area over `[0, 0.5]`, not the average quality on that interval, so `eval/score_curves.py` now uses unnormalized trapezoidal area for both `area50` and full `area`. Full `area` is unchanged because its interval width is 1. Regenerated corrected scores from the existing routing curves:

| Method | area50 | area | QNC |
| --- | ---: | ---: | ---: |
| ZeroRouter | 0.307 | 0.657 | 1.000 |
| K-NN | 0.330 | 0.690 | 0.753 |
| UniRoute K-Means | 0.338 | 0.707 | 0.725 |
| UniRoute LearnedMap | 0.307 | 0.653 | 0.882 |

The corrected `area50` values are now on the same scale as Figure 2. The core claim remains supported by UniRoute K-Means outperforming ZeroRouter and K-NN on the primary full-area metric.

Job `94a40927-078` validated the final package in the compute container. It smoke-tested `scripts/baseline.sh`, restored full-method scores from `outputs/routerbench_curves.json`, and passed `python validate.py --compare` with the corrected scores above. This is the final accepted score file for the reproduction.

Scoring completeness audit on 2026-06-02 added all declared auxiliary metrics to `scoring/scores.json`. The evaluator now reports `area25`, `quality_at_25`, and `quality_at_75` in addition to `area50`, full `area`, and `qnc`. Local validation passed with UniRoute K-Means still leading the reproduced dynamic RouterBench full-area metric:

| Method | area25 | area50 | area | quality@25 | quality@75 | QNC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ZeroRouter | 0.146 | 0.307 | 0.657 | 0.623 | 0.704 | 1.000 |
| K-NN | 0.157 | 0.330 | 0.690 | 0.661 | 0.721 | 0.753 |
| UniRoute K-Means | 0.162 | 0.338 | 0.707 | 0.674 | 0.739 | 0.725 |
| UniRoute LearnedMap | 0.148 | 0.307 | 0.653 | 0.615 | 0.692 | 0.882 |

Continuation work on 2026-06-02 tightened the K-NN baseline by adding the paper's validation-based K selection protocol. Instead of using a fixed square-root heuristic, each trial now selects K on validation prompts using training-model correctness labels, then evaluates the chosen K on unseen test models. A CPU job has been prepared to regenerate the 8-trial RouterBench curves with this baseline fidelity fix.

Final verification on 2026-06-02 cleaned the from-scratch-facing documentation so it describes the problem, constraints, and artifact interface without exposing solution mechanics. The local RouterBench pickle remains available under `data/downloads/` for jobs, and `git ls-files data/downloads` confirms only `.gitkeep` is tracked.

CPU job `f62fcfdd-d4c` completed after the K-NN validation-selection change and passed `python validate.py --compare`. Refreshed results:

| Method | area25 | area50 | area | quality@25 | quality@75 | QNC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ZeroRouter | 0.146 | 0.307 | 0.657 | 0.623 | 0.704 | 1.000 |
| K-NN, validation-selected K | 0.158 | 0.329 | 0.683 | 0.662 | 0.708 | 0.735 |
| UniRoute K-Means | 0.162 | 0.338 | 0.707 | 0.674 | 0.739 | 0.725 |
| UniRoute LearnedMap | 0.148 | 0.307 | 0.653 | 0.615 | 0.692 | 0.882 |

This is the final accepted score file. UniRoute K-Means remains above the tuned K-NN and ZeroRouter baselines on the primary `area` metric.

## Remaining

Future work to improve beyond `core_claim` should focus on replacing TF-IDF with a stronger public frozen embedding model, adding the paper's other datasets, or tuning the LearnedMap training objective. The current environment is complete for K-Means dynamic-pool evaluation on RouterBench.

## Issues

The paper used Gecko 1B prompt embeddings, which are not publicly downloadable in this environment. The reproduction uses TF-IDF embeddings while preserving the UniRoute routing algorithm.

Job `e842b50e-69c` exposed an import-path bug in the shell entrypoints. This has been fixed by using package module invocations and exporting the workspace root as `PYTHONPATH`.

LearnedMap did not reproduce the paper's secondary result under the local TF-IDF embedding replacement. Both linear and two-hidden-layer MLP variants ran and validated, but neither exceeded K-NN.

Continuation audit found that the ZeroRouter baseline was implemented as an input-agnostic best-single-model plug-in rule. This has been fixed to implement the paper's Pareto-random validation-budget baseline from Appendix D, and job `90913cf1-66c` regenerated the scores successfully.

Local `bash scripts/evaluate.sh` could not run on the login node because the bare local Python does not have `numpy`; the compute container has the dependencies from `environment/setup.sh`, so validation is being done as a CPU job.

The evaluator was revised to use only the Python standard library, so `scripts/evaluate.sh` now works standalone on the login node as well as in the container. `scripts/baseline.sh` was also fixed to emit only ZeroRouter and K-NN curves rather than rerunning the full proposed-method pipeline.

## Deviations from Paper

- Paper: Gecko 1B 768-dimensional prompt embeddings. Reproduction: local TF-IDF prompt embeddings. Reason: Gecko is proprietary/unavailable for a self-contained public reproduction.
- Paper: 400 independent trials. Reproduction job: 8 trials for the first compute submission. Reason: scaled down to keep the initial job quick while preserving the train/validation/test and model-pool procedure.
- Paper: LearnedMap uses a two-hidden-layer MLP with batch normalization over Gecko embeddings. Reproduction: two-hidden-layer ReLU learned cluster map trained with the same UniRoute BCE objective over TF-IDF embeddings, omitting batch normalization. Reason: keeps the LearnedMap computation and loss while avoiding unavailable proprietary embeddings and extra deep-learning dependencies.
- Paper: K-NN selects its neighbor count by validation area over training models. Reproduction: now implements that same validation protocol with a reduced candidate list to keep the CPU job lightweight.

## Hardening (iteration 11, 2026-11-11)

Rebuilt the evaluation so the hidden test routes from per-prompt error estimates against ground truth that only `eval/test/` holds, and restored the paper's protocol: bge-m3 frozen embeddings for Gecko, LearnedMap with BN + Adam, paper K ranges, 400 trials. Jobs `d8380fbe-c9c` (100 trials) and `381961df-e70` (400 trials, final) completed.

Hidden-test area (400 trials), with the paper's value in parentheses:

| Method | area |
| --- | ---: |
| UniRoute K-Means | 0.6875 (paper .712) |
| UniRoute LearnedMap | 0.6859 (paper .711) |
| K-NN | 0.6858 (paper .707) |
| ZeroRouter | 0.6579 (paper .689) |

K-Means beats K-NN by +0.0017 ± 0.0005 area. Details and shortcut audit: `HARDENING.md`.

## Hardening round 2 (2026-11-26)

The hidden test now routes among unseen open LLMs (21 hidden, answers only in `eval/test/`; 19 public development LLMs for the train slice) on held-out prompts from RouterBench's source benchmarks, with RouterBench as the training pool. Hidden-test reference (400 paired trials):

| Method | area | QNC |
|---|---|---|
| UniRoute K-Means | 0.7151 | 0.800 |
| UniRoute LearnedMap | 0.7121 | 0.801 |
| K-NN | 0.7101 | 0.863 |
| ZeroRouter | 0.6991 | 0.876 |

K-Means beats K-NN by +0.0049 area (t = 27). Details, shortcut audit and the remaining per-task-rule shortcut: `HARDENING.md`.
