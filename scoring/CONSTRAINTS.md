# Scientist Constraints

## Data

Use only the RouterBench 0-shot data prepared under `data/downloads/` (`routerbench_public.pkl`, `routerbench_hidden_prompts.pkl`, `trials.json`, and optionally the provided prompt embeddings or embeddings you compute yourself from prompt text). Do not read `eval/test/` or its downloads, re-download RouterBench, or use any other source of model outputs or labels.

## Information allowed per trial (dynamic pool)

For trial *t* a router may use:
- correctness and costs of the trial's **training-pool** models on the trial's training prompts (public rows that are neither `val` nor `dev_test`);
- correctness and costs of the trial's **test-pool** models on the trial's `val` rows only;
- prompt text and embeddings of any prompt.

Do not use test-pool models' labels or costs on training or dev-test prompts, any labels of the trial's `dev_test` rows, or anything from another trial's validation set that the trial itself would not see. The dev-test rows exist only for `scripts/evaluate_train.sh`.

## Output

Emit per-prompt, per-test-model error estimates in `[0, 1]` for every trial, in the format described in `briefing/evaluation.md`. The scorer fixes the cost sweep, the cost anchors, the quality target and the trials. Methods do not declare any of them.

## Compliance Checklist

- [ ] Uses only the prepared public files (no `eval/test/` access, no external RouterBench copy)
- [ ] Test-pool labels used only on each trial's validation rows
- [ ] Dev-test labels used only for train-slice scoring, never for fitting
- [ ] Predictions for all 400 trials, finite and in [0, 1]
