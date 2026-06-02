# Scientist Constraints

## Data

Use `data/downloads/routerbench_0shot.pkl` from `withmartian/routerbench` as the only benchmark data for `routerbench_dynamic`. Do not add new labeled prompts, external model outputs, or test-set annotations.

## Splits

Keep the train/validation/test prompt split proportions and disjoint train/test model-pool setting used by the provided scripts. Test prompt correctness must not be used to build model representations or tune router hyperparameters.

## Costs

Use the per-prompt `|total_cost` columns from RouterBench. Do not replace cost with latency, parameter count, or a custom cost proxy for this experiment.

## Compliance Checklist

- [ ] Uses only the provided RouterBench 0-shot artifact for this experiment
- [ ] Keeps train and test model pools disjoint
- [ ] Does not use test prompt correctness during training, tuning, or model representation
- [ ] Uses RouterBench API cost columns for cost metrics
