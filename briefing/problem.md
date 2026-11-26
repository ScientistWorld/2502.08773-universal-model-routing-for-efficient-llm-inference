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
