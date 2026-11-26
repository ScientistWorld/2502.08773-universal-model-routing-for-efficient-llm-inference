# Experiment Overview

## dynamic_pool_open_llms

Tests whether a router can trade answer quality against model-call cost when the models it must choose between were not available while the router was built.

- **Router training:** routers learn from a fully labelled pool of API models.
- **Models to route among:** each trial draws 10 open LLMs. The router knows each of them only through its answers to a fixed set of 1,000 validation prompts.
- **Scoring:** 400 paired trials, on prompts from the same benchmarks whose answers by the hidden models no method can see.

Every metric summarises the resulting cost-quality deferral curve:
- the areas over the full, cheaper-half and cheapest-quarter cost ranges (benefit);
- the quality at two fixed budgets (benefit);
- the cost needed to match the best single model in the pool (constraint).
