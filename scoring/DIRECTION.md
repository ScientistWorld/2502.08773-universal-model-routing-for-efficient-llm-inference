# Research Direction

## Research Problem

This benchmark concerns dynamic LLM routing: choosing which model in a changing candidate pool should answer each prompt under a cost-quality tradeoff.

## Core Contribution

Work should improve dynamic-pool routing methods that can evaluate and use previously unseen candidate LLMs without retraining a fixed-output router for each new pool.

## Approach Scope

In-scope approaches estimate per-prompt, per-model quality or loss for candidate LLMs and combine that estimate with model cost to route individual prompts. They may change prompt representations, model representations, clustering, calibration, hyperparameter selection, or the cost-quality decision rule.

## Out of Bounds

- Replacing routing with an ensemble that calls multiple LLMs per prompt and combines answers.
- Training or fine-tuning the underlying candidate LLMs.
- Using test-set correctness labels to choose routes.
- Changing the problem to static-pool routing where all test models are observed during training.
