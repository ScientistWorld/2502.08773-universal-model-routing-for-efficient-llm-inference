# Research Direction

## Research Problem

Dynamic LLM routing: choosing which model in a changing candidate pool should answer each prompt under a cost-quality tradeoff, when the candidates were unseen while the router was trained.

## Core Contribution

Work should improve how a router estimates the per-prompt error of a previously unseen LLM from a small validation sample, using what it can learn from other (training-pool) LLMs and from the prompts themselves.

## Approach Scope

In-scope approaches change how prompts are represented, how a new model is characterised from its validation results, how training-pool models are used to learn either of these, how hyper-parameters are selected, or how estimates are calibrated. The evaluator applies the cost-adjusted routing rule to the submitted estimates.

## Out of Bounds

- Calling several LLMs per prompt and combining answers.
- Training or fine-tuning the candidate LLMs.
- Using test-pool labels beyond each trial's validation rows, dev-test labels, or the evaluator's hidden data.
- Turning the problem into static-pool routing where test-pool models are observed on the training prompts.
