# Evaluation

## What a method submits

A method writes, for every trial, an estimate of how likely each test-pool model is to answer each prompt **incorrectly**:

```
outputs/predictions/<method_name>/train.npz   # dev-test prompts (scored by scripts/evaluate_train.sh)
outputs/predictions/<method_name>/test.npz    # hidden prompts   (scored by scripts/evaluate_test.sh)
```

Each archive holds one float array per trial, `trial_000` … `trial_399`. These are plain numeric arrays, and pickled objects are rejected.
- In `train.npz`, the array for trial *t* has shape `(len(dev_test_t), 6)`, with rows in the order of the trial's `dev_test` list.
- In `test.npz`, it has shape `(10948, 6)`, with rows in the order of `data/downloads/routerbench_hidden_prompts.pkl`.
- Columns always follow the trial's `test_models` order in `data/downloads/trials.json`.
- Every value must be finite and in `[0, 1]`.

Every directory under `outputs/predictions/` is scored. A missing file, a missing trial, a wrong shape, a non-finite value or a value outside `[0, 1]` fails the method, which then receives the worst value of every metric. Other files in the directory, such as notes or declared numbers, are ignored.

## How it is scored

The scorer owns everything on the other side of the comparison:
- per-prompt correctness and per-prompt cost;
- the trial model pools;
- the cost sweep;
- the cost anchors;
- the quality target.

For each trial it routes every prompt to `argmin_m [ estimate[x, m] + λ · c_m ]`, where `c_m` is model *m*'s mean per-prompt cost on the scored prompts. λ is swept over a fixed geometric grid of 400 values, plus the pure-cost endpoint (every prompt goes to the cheapest model).

At each λ, the realised quality is the mean correctness of the chosen models and the realised cost is the mean of their actual per-prompt costs. Relative cost is `(cost − c_min) / (c_max − c_min)`, using the cheapest and most expensive test-pool models. The deferral curve is the piecewise-linear interpolation of these points. Interpolating between two operating points is achievable by randomising between them.

Metrics are computed per trial and averaged over trials:

- `area`: area under the quality versus relative-cost curve on `[0, 1]`. This is the primary metric; higher is better.
- `area50`, `area25`: area on `[0, 0.5]` and `[0, 0.25]`. Higher is better.
- `quality_at_25`, `quality_at_75`: curve quality at 25% and 75% relative cost. Higher is better.
- `qnc`: quality-neutral cost, the smallest relative cost at which the curve reaches the best single test-pool model's quality on the same prompts. Lower is better, and 1 is worst (also used when it is never reached).

## Protocol

- There are 400 trials. Each trial has its own random disjoint model pools (5 training / 6 test) and its own random validation (365) and dev-test (7,299) prompts drawn from the 25,549 public prompts. The rest (17,885) are the trial's training prompts.
- The 10,948 hidden prompts (30% of RouterBench, with duplicates kept together) are the test portion of every trial. Their correctness and costs exist only inside the evaluator.
- All methods are scored on identical trials, so comparisons are paired.
- `scripts/evaluate_train.sh` writes `scoring/scores_train.json` from the dev-test prompts. `scripts/evaluate_test.sh` (no arguments) writes `scoring/scores_test.json` from the hidden prompts. Both use the same interface.
- Data preparation: `scripts/download.sh` (fetch), then `scripts/prepare_data.sh` (build public tables, trials and frozen bge-m3 prompt embeddings; GPU recommended).
