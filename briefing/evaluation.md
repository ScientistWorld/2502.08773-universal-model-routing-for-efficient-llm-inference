# Evaluation

## Metrics

The evaluation uses precomputed per-prompt binary correctness and per-prompt model costs. A router is scored by sweeping a cost-quality tradeoff parameter and measuring:

- `area50`: area under the quality versus relative-cost deferral curve up to 50% relative cost. Higher is better.
- `area25`: area under the quality versus relative-cost deferral curve up to 25% relative cost. Higher is better.
- `area`: area under the full quality versus relative-cost deferral curve. Higher is better.
- `quality_at_25` and `quality_at_75`: interpolated answer quality at 25% and 75% relative cost. Higher is better.
- `qnc`: quality-neutral cost, the minimum relative cost at which the routed system matches the best single test model's quality. Lower is better.

## Baselines and Targets

Reference targets come from the paper's RouterBench dynamic-pool result in Figure 2. The benchmark includes input-agnostic and nearest-neighbor routing baselines for comparison, but any method that emits the expected routing-curve artifact can be evaluated.

## Evaluation Protocol

Examples are split into train, validation, and test portions. Candidate LLMs are split into disjoint training and testing model sets. Training model labels are available on the training data; testing model labels are available on validation data only for model representation, and test data only for evaluation. Scores are written by `scripts/evaluate.sh` from curves emitted by a method run.
