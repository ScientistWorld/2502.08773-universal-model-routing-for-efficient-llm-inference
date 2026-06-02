# Problem Definition

## Research Question

How can a system route each user prompt to one model from a changing pool of candidate LLMs so that response quality remains high while average inference cost is reduced?

## Why It Matters

LLM pools change as new models appear and old models are retired. A useful router should handle newly available models without rebuilding a fixed-output router from scratch.

## Success Criteria

A successful solution produces a cost-quality deferral curve that dominates simple input-agnostic or nearest-neighbor routing baselines on unseen test models. It should improve quality at a fixed cost and reduce the cost needed to match the best single model in the pool.
