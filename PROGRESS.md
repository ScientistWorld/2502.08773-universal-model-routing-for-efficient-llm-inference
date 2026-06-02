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

Job `da1d75f8-820` added the first LearnedMap implementation. It validated successfully but the linear assignment map was weak:

| Method | area50 | area | QNC |
| --- | ---: | ---: | ---: |
| UniRoute LearnedMap, linear | 0.628 | 0.666 | 0.873 |

Because this is below K-NN, it is not counted as a secondary-claim reproduction. The implementation has been revised to a two-hidden-layer ReLU MLP assignment map for the next run.

## Remaining

Run the revised MLP UniRoute LearnedMap variant and compare it to K-Means, K-NN, and ZeroRouter. If it runs and remains competitive on the same RouterBench dynamic setting, update to `core_claim_plus` or `secondary_claims` depending on the result.

## Issues

The paper used Gecko 1B prompt embeddings, which are not publicly downloadable in this environment. The reproduction uses TF-IDF embeddings while preserving the UniRoute routing algorithm.

Job `e842b50e-69c` exposed an import-path bug in the shell entrypoints. This has been fixed by using package module invocations and exporting the workspace root as `PYTHONPATH`.

## Deviations from Paper

- Paper: Gecko 1B 768-dimensional prompt embeddings. Reproduction: local TF-IDF prompt embeddings. Reason: Gecko is proprietary/unavailable for a self-contained public reproduction.
- Paper: 400 independent trials. Reproduction job: 8 trials for the first compute submission. Reason: scaled down to keep the initial job quick while preserving the train/validation/test and model-pool procedure.
- Paper: LearnedMap uses a two-hidden-layer MLP with batch normalization over Gecko embeddings. Reproduction: two-hidden-layer ReLU learned cluster map trained with the same UniRoute BCE objective over TF-IDF embeddings, omitting batch normalization. Reason: keeps the LearnedMap computation and loss while avoiding unavailable proprietary embeddings and extra deep-learning dependencies.
