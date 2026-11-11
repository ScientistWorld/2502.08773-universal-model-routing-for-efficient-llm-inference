# Train/Test Evaluation Design Notes (after hardening)

- **Submission:** `outputs/predictions/<method>/{train,test}.npz`, one `trial_XXX` array per trial (400 trials) of per-prompt × per-test-model error estimates in [0, 1].
- **Test slice** (`scripts/evaluate_test.sh` → `eval/test/score.py`, no arguments):
  - Scores every method directory on the 10,948 hidden prompts.
  - Ground truth comes from `eval/test/downloads/routerbench_0shot.pkl`, sha256-verified on every run.
  - The scorer owns the routing rule, the λ grid, the cost anchors, the QNC target and the trial pools.
  - Invalid or missing predictions get the worst value in every metric.
  - The output file is deleted before scoring.
- **Train slice** (`scripts/evaluate_train.sh` → `eval/train/score.py`): same interface on each trial's 7,299 public dev-test prompts. The code is independent of `eval/test`.
- **Data:** `eval/test/prepare.py` writes the method-visible public table, the hidden prompt texts and `trials.json`. `data/embed_prompts.py` writes frozen bge-m3 prompt embeddings.
- **Audit:** see `HARDENING.md` for the audit (variants, shortcuts, noise).
