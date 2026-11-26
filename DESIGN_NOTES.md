# Train/Test Evaluation Design Notes (after hardening round 2)

- **Submission:** `outputs/predictions/<method>/{train,test}.npz`, one `trial_XXX` array per trial (400 trials) of per-prompt × per-pool-model error estimates in [0, 1]. Pools have 10 models.
- **Test slice** (`scripts/evaluate_test.sh` → `eval/test/score.py`, no arguments):
  - Routes among 10 of 21 hidden open LLMs per trial on 5,635 held-out prompts.
  - Ground truth comes from `eval/test/llm_correctness.json` (built by `eval/test/llm_eval.py`), sha256-checked against `eval/test/llm_correctness.sha256` on every run.
  - The scorer owns the routing rule, the λ grid, the costs (parameter counts), the cost anchors, the QNC target and the pools.
  - Invalid or missing predictions get the worst value in every metric. The output file is deleted before scoring.
- **Train slice** (`scripts/evaluate_train.sh` → `eval/train/score.py`): same interface, 10 of 19 public development LLMs on 2,579 dev prompts. It shares no code with `eval/test`.
- **Data:**
  - `data/heldout.py` builds the held-out prompts (RouterBench formats) from the downloaded benchmark sources.
  - `eval/test/prepare.py` writes the committed public files `data/llm_pool/{public_labels,trials}.json`: dev-pool labels on val+dev, hidden-pool labels on val only (anonymous).
  - `data/embed_prompts.py` writes frozen bge-m3 embeddings.
- **Audit:** see `HARDENING.md`.
