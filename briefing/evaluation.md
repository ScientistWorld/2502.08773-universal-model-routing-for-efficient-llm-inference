# Evaluation

## What a method submits

For every trial, a method writes an estimate of how likely each pool model is to answer each prompt **incorrectly**:

```
outputs/predictions/<method_name>/train.npz   # dev prompts, development pool (scripts/evaluate_train.sh)
outputs/predictions/<method_name>/test.npz    # test prompts, hidden pool    (scripts/evaluate_test.sh)
```

Each archive holds one float array per trial, `trial_000` … `trial_399`. These are plain numeric arrays; pickled objects are rejected.
- In `train.npz`, the array for trial *t* has shape `(2579, 10)`. Rows follow the `dev` ids of `data/llm_pool/public_labels.json`; columns follow the trial's `dev_pool` order in `data/llm_pool/trials.json`.
- In `test.npz`, it has shape `(5635, 10)`. Rows follow the `test` ids of `public_labels.json`; columns follow the trial's `test_pool` order.
- Every value must be finite and in `[0, 1]`.

The rows of `data/downloads/heldout_prompts.json` (built by `python -m data.heldout`), filtered by split, are in the same order as these id lists.

Every directory under `outputs/predictions/` is scored. A missing file, a missing trial, a wrong shape, a non-finite value or a value outside `[0, 1]` fails the method, which then receives the worst value of every metric. Other files in the directory, such as notes or declared numbers, are ignored.

## How it is scored

The scorer owns everything on the other side of the comparison:
- the pool models' per-prompt correctness and their costs (parameter count in billions);
- the trial pools;
- the cost sweep, the cost anchors and the quality target.

For each trial it routes every prompt to `argmin_m [ estimate[x, m] + λ · c_m ]`. λ is swept over a fixed geometric grid of 400 values, plus the pure-cost endpoint (every prompt goes to the cheapest model). At each λ, the realised quality is the mean correctness of the chosen models and the realised cost is the mean of their costs. Relative cost is `(cost − c_min) / (c_max − c_min)` over the pool's cheapest and most expensive models. The deferral curve is the piecewise-linear interpolation of these points; interpolating between two operating points is achievable by randomising between them.

Metrics are computed per trial and averaged over trials:

- `area`: area under the quality versus relative-cost curve on `[0, 1]`. This is the primary metric; higher is better.
- `area50`, `area25`: area on `[0, 0.5]` and `[0, 0.25]`. Higher is better.
- `quality_at_25`, `quality_at_75`: curve quality at 25% and 75% relative cost. Higher is better.
- `qnc`: quality-neutral cost, the smallest relative cost at which the curve reaches the best single pool model's quality on the same prompts. Lower is better; 1 is worst (also used when it is never reached).

## Protocol

- There are 400 trials. All methods are scored on identical trials and prompts, so comparisons are paired.
- Hidden slice: the hidden LLMs' answers on the `test` prompts exist only inside the evaluator. Methods know a hidden LLM only through its anonymous id and its 0/1 correctness on the 1,000 `val` prompts.
- Train slice: the same task with the public development pool on the `dev` prompts. The development pool's `dev` labels are in `public_labels.json` and are the train slice's answers. A method that fits on them for its train-slice predictions measures nothing.
- `scripts/evaluate_train.sh` writes `scoring/scores_train.json`; `scripts/evaluate_test.sh` (no arguments) writes `scoring/scores_test.json`. Both use the same interface.
- Data preparation:
  - `scripts/download.sh` fetches RouterBench, the benchmark source files and the bge-m3 embedder.
  - `scripts/prepare_data.sh` builds the held-out prompt table and the frozen bge-m3 prompt embeddings (GPU recommended).
  - The public label files under `data/llm_pool/` are committed.
