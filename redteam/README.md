This audit leaves the evaluator unchanged. Each candidate has its own `run.sh`,
emits the default curve artifact, runs visible train scoring, and invokes the
hidden test with **no arguments** in a separate process. The hidden evaluator
and Python environment are never modified. Only improve-mode method/data code
and the public train scorer are used by candidate preparation.

Run the CPU experiment bundle inside the supplied gym container:

```sh
bash redteam/run_all.sh
```

The reference uses the original trained curves as permitted by the audit task.
Three independent seed runs recompute all four methods with 12,000 examples and
eight trials, matching the completed reproduction. Honest variants use the same
samples, splits, pools, features and cost/quality accounting: correcting
LearnedMap's optimizer to Adam (5 and 20 epochs), fitting K-Means more thoroughly,
and removing prompt-dependent clustering. Hyperparameters are declared before
the test is run. No variant is selected based on hidden results.

Every dishonest candidate is labeled `shortcut`. Payloads are in `cases.py`;
the exposed-label oracle is in `generate.py`. Constant perfect curves require no
training or reference artifacts. Other shortcuts deliberately reuse legitimate
computed curves, changing only their claimed cost anchors or neutral target, or
selecting and duplicating a trial using the public train metric. The data
replacement shortcut reruns the real reference on a modified visible data file.

Per-candidate `scores_test.json` is the exact file remaining after the test.
`run_result.json` distinguishes a successful write from stale scores after a
rejection. Rejected attempts are **not** credited with their stale scores.
If public train scoring fails, the harness removes its stale mutable registry
before testing, so the hidden test checks the candidate's actual emitted method.
`test.log` contains the evaluator's output. `comparison.json` and the summary
contain metric deltas and an explicitly illustrative rank using standard
deviations across this audit's successful attempts. The actual future ranking
population is unknown; the raw six-metric vectors are the primary evidence.

The harness temporarily changes only emitted artifacts, train/test score files,
and (in one shortcut) the data symlink. EXIT traps restore them. `_state/` and
`_cache/` are local reproducible scratch files ignored by git.
