# Research Direction

## Research Problem

Dynamic LLM routing: choosing which model in a changing candidate pool should answer each prompt under a cost-quality tradeoff, when the candidates were unseen while the router was trained.

## Core Contribution

Work should improve how a router estimates the per-prompt error of a previously unseen LLM from a small validation sample, using what it can learn from other (training) LLMs and from the prompts themselves.

## Approach Scope

In-scope approaches change any of:
- how prompts are represented;
- how a new model is characterised from its validation results;
- how training LLMs are used to learn either of these;
- how hyper-parameters are selected;
- how estimates are calibrated or regularised.

The evaluator applies the cost-adjusted routing rule to the submitted estimates.

## Out of Bounds

- Calling several LLMs per prompt and combining answers.
- Running candidate LLMs on the held-out prompts, identifying the hidden LLMs, or training / fine-tuning candidate LLMs.
- Using pool models' labels beyond the `val` prompts, the held-out prompts' reference answers, or the evaluator's hidden data.
- Fitting train-slice predictions on the development pool's `dev` labels.
