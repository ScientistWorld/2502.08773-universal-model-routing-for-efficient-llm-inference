# Problem Definition

## Research Question

How can a system route each user prompt to one model from a changing pool of candidate LLMs so that answer quality stays high while the average inference cost falls?

## Why It Matters

LLM pools change as new models appear and old ones are retired. A useful router should handle models that it never saw during its own training, using only a small amount of information about each new model, instead of being rebuilt and retrained for every new pool.

## Setting

The benchmark uses RouterBench (0-shot), which records for 36,497 prompts and 11 LLMs whether each model answered correctly and what the call cost in USD. Each trial splits the 11 models into a **training pool** (5 models) and a disjoint **test pool** (6 models). A router for that trial may use:

- the training-pool models' correctness on the trial's training prompts (about 18k);
- the test-pool models' correctness on the trial's small validation set only (365 prompts, 1% of the data);
- prompt text (and the provided frozen prompt embeddings) for any prompt.

The router must then decide, for unseen prompts, which test-pool model to call.

## Success Criteria

A good router achieves a cost-quality deferral curve over the test pool that dominates simple baselines. It gives higher quality at a fixed cost budget, and needs less cost to match the best single test-pool model.
