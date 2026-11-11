# Paper's Method

## Key Contribution

UniRoute routes among LLMs that were unseen while the router was trained. It represents every LLM by a feature vector derived from its errors on a small set of representative (validation) prompts, and represents prompts in a matching feature space. It then routes with the plug-in rule `argmin_h γ(x, h) + λ·c(h)`.

## Approach (as reproduced in `method/`)

- **Prompt embedding:** a frozen text embedder shared by all methods. The paper uses Gecko 1B, which is not public; this gym uses BAAI/bge-m3 dense embeddings (CLS pooling, L2-normalised, 512 tokens).
- **UniRoute (K-Means):**
  1. K-means on the training prompts' embeddings.
  2. Each test-pool model is represented by its average validation error per cluster (eq. 13).
  3. γ(x, h) is the error of the cluster nearest to x.
  4. K is chosen from 3 … ⌊N_val/50⌋ (= 3…7) by the paper's validation protocol: training-pool models are represented on the training prompts, validation prompts are routed among them, and the K with the largest deferral-curve area is kept.
- **UniRoute (LearnedMap):** same clusters, with a soft cluster map Φ(x; θ) = Softmax∘FC(K)∘H′∘H∘BN(φ(x)), where H = ReLU∘BN∘FC(128). It is trained for 5 epochs with Adam (lr 0.005, batch 64) on the binary cross-entropy of Φ(x)ᵀΨ(h) against training-pool correctness. K is chosen the same way.
- **Baselines:**
  - ZeroRouter: input-agnostic, uses per-model validation error, i.e. the Pareto-random hull mixture.
  - K-NN: mean validation error of the k nearest validation prompts, with k ∈ 5 … N_val/3 chosen by the same validation protocol.

## Main Claims

1. In the dynamic-pool setting, UniRoute's deferral curve beats ZeroRouter and K-NN on RouterBench (paper Fig. 2: area .712 K-Means / .711 LearnedMap vs .707 K-NN and .689 ZeroRouter).
2. It remains effective with a small validation set.

## Deviations from the paper

- bge-m3 instead of Gecko 1B.
- Each trial's training portion is 49% of RouterBench instead of 69%: 20% of the data is held out as the trial's public dev-test prompts. Validation (1%) and test (30%) proportions follow the paper.
- K-means uses scikit-learn `KMeans(n_init=3)` with a fixed per-trial seed.
- Statistics are per-trial means rather than read off a trial-averaged curve, which matters only for QNC.
