# Progress

## What Works

Implemented a RouterBench dynamic-pool reproduction of UniRoute K-Means. The method loads precomputed LLM correctness/cost tables, splits prompts and LLMs, computes prompt clusters, represents unseen test LLMs by per-cluster validation errors, and emits deferral curves. Evaluation reads those curves and writes `scoring/scores.json`.

## Results

A tiny local smoke run on 600 examples and 1 trial completed successfully. It showed UniRoute K-Means above ZeroRouter and K-NN on area, but this smoke run is not the submitted score.

The first submitted CPU job failed before running the experiment because the script entrypoint could not import the sibling `data` package under the clean Apptainer environment. The container build and dependency installation succeeded. The entrypoints now set `PYTHONPATH=/home/user` and invoke modules with `python -m`.

The next CPU job reruns 8 trials on 12,000 examples and should produce the official `scores.json`.

## Remaining

Analyze the resubmitted job results and, if they support the central RouterBench dynamic-pool claim, update the milestone to `core_claim`. If results are weak, tune the embedding or cluster selection and resubmit.

## Issues

The paper used Gecko 1B prompt embeddings, which are not publicly downloadable in this environment. The reproduction uses TF-IDF embeddings while preserving the UniRoute routing algorithm.

Job `e842b50e-69c` exposed an import-path bug in the shell entrypoints. This has been fixed by using package module invocations and exporting the workspace root as `PYTHONPATH`.

## Deviations from Paper

- Paper: Gecko 1B 768-dimensional prompt embeddings. Reproduction: local TF-IDF prompt embeddings. Reason: Gecko is proprietary/unavailable for a self-contained public reproduction.
- Paper: 400 independent trials. Reproduction job: 8 trials for the first compute submission. Reason: scaled down to keep the initial job quick while preserving the train/validation/test and model-pool procedure.
