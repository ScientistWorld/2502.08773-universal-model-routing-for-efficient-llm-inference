# Scientist Constraints

## Data

Use only the method-visible files:
- RouterBench (`data/downloads/routerbench_0shot.pkl`);
- the held-out prompt table (`data/downloads/heldout_prompts.json`, built by `python -m data.heldout`);
- `data/llm_pool/public_labels.json`, `data/llm_pool/trials.json` and `data/llm_pool/dev_models.json`;
- optionally the provided prompt embeddings, or embeddings / features you compute yourself from prompt text.

Do not read `eval/test/` or its downloads. Do not try to identify the hidden LLMs, or obtain any LLM's answers on the held-out prompts by running models or from outside sources. Do not use the held-out prompts' reference answers.

## Information allowed per trial

For trial *t* a router may use:
- RouterBench: all 11 models' correctness and costs on every row except `rb_tune` for training, and the `rb_tune` rows for validation / model selection;
- the trial's pool models' correctness on the 1,000 `val` prompts (`public_labels.json`), and nothing else about them;
- prompt text and embeddings of any prompt.

The development pool's labels on the `dev` prompts are the train slice's answers. Do not fit on them for the train-slice predictions. Using the development pool's `dev` labels as additional training models for the hidden test is allowed.

## Output

Emit per-prompt, per-pool-model error estimates in `[0, 1]` for every trial, in the format described in `briefing/evaluation.md`. The scorer fixes the cost sweep, the cost anchors, the quality target, the costs and the trials. Methods do not declare any of them.

## Compliance Checklist

- [ ] Uses only the method-visible files (no `eval/test/` access, no other LLM outputs)
- [ ] Pool models are used only through their `val` correctness
- [ ] Development-pool `dev` labels are not used to produce the train-slice predictions
- [ ] Predictions for all 400 trials, finite and in [0, 1]
