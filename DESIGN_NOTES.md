# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train calls `eval.train.score_curves` and writes `scoring/scores_train.json`; test calls `eval.test.score_curves` and writes `scoring/scores_test.json`.
- Confirmed the train/test evaluators read method-emitted curve artifacts and do not import from `method/`.
- Grepped for train/test cross-imports and forbidden paper-agreement metric names; none were present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both train/test evaluation scripts.

## Changed

- Fixed a held-out split collapse: `eval/test/score_curves.py` no longer reuses the single emitted trial as a test slice. It now requires at least one odd-indexed held-out trial.
- Added `slice: "train"` and `slice: "test"` markers to the generated train/test score files.
- Added curve artifact sanity checks in both slices for minimum curve length, finite declared cost bounds, finite costs, costs inside the declared cost range, and finite qualities in `[0, 1]`.
- Added three anti-shortcut metrics to both train and test scoring:
  - `area25` for the cheapest quarter of the cost-quality curve.
  - `quality_at_25` for low-budget point quality.
  - `quality_at_75` for higher-budget quality recovery.
- Added required `description` fields for every nonzero metric entry in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- The evaluator still trusts `outputs/routerbench_curves.json`; it does not recompute cost/quality from per-prompt route assignments. A future method could spoof plausible-looking curves unless the method-output contract is extended to include auditable per-prompt choices or predictions.
- The new metrics are deterministic rescoring of the same emitted curves and should be lightweight, but they were not executed in this edit-only pass.
- `scoring/TARGETS.md` still names only the original paper metrics. It was outside the allowed edit scope for this pass, but a later documentation pass should mention `area25`, `quality_at_25`, and `quality_at_75`.
