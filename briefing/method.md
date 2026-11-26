# Paper's Method

## Key Contribution

UniRoute routes among LLMs that were unseen while the router was trained. It represents every LLM by a feature vector derived from its errors on a small set of representative (validation) prompts, and represents prompts in a matching feature space. It then routes with the plug-in rule `argmin_h γ(x, h) + λ·c(h)`.

## Approach (as reproduced in `method/`)

- **Prompt embedding:** a frozen text embedder shared by all methods. The paper uses Gecko 1B, which is not public; this gym uses BAAI/bge-m3 dense embeddings (CLS pooling, L2-normalised, 512 tokens).
- **UniRoute (K-Means):**
  1. K-means on the RouterBench training prompts' embeddings.
  2. Each pool model is represented by its average error on the validation prompts of each cluster (eq. 13).
  3. γ(x, h) is the error of the cluster nearest to x.
  4. K is chosen from 3 … ⌊N_val/50⌋ = 3…20 by the paper's validation protocol (Appendix F.1). The 11 RouterBench models are represented on the training prompts, their tuning prompts are routed among them, and the K with the largest deferral-curve area is kept.
- **UniRoute (LearnedMap):** same clusters, with a soft cluster map Φ(x; θ) = Softmax∘FC(K)∘H′∘H∘BN(φ(x)), where H = ReLU∘BN∘FC(128). It is trained for 5 epochs with Adam (lr 0.005, batch 64) on the binary cross-entropy of Φ(x)ᵀΨ(h) against RouterBench correctness. K is chosen the same way.
- **Baselines:**
  - ZeroRouter: input-agnostic, uses per-model validation error, i.e. the Pareto-random hull mixture.
  - K-NN: mean validation error of the k nearest validation prompts. k ∈ 5 … N_val/3 is chosen by the same protocol (neighbours of the tuning prompts among the training prompts).
- **Implementation detail:** RouterBench's train / tuning split is the same in every trial. The K-Means fits and LearnedMap networks for every candidate K are therefore fitted once per seed (4 seeds, trial t uses seed t mod 4) and shared by the trials that use that seed.

## Main Claims

1. In the dynamic-pool setting, UniRoute's deferral curve beats ZeroRouter and K-NN (paper Fig. 2: RouterBench area .712 K-Means / .711 LearnedMap vs .707 K-NN and .689 ZeroRouter; EmbedLLM .648 / .651 vs .636 and .607).
2. It remains effective with a small validation set.

## Deviations from the paper

- bge-m3 instead of Gecko 1B.
- The unseen LLMs are open models scored on held-out prompts from RouterBench's source benchmarks, with parameter count as cost (the paper's EmbedLLM cost). The paper's RouterBench experiment splits RouterBench's own 11 API models.
- Fixed held-out splits and fixed RouterBench tuning rows; trials resample the model pools.
- Statistics are per-trial means rather than read off a trial-averaged curve, which matters only for QNC.
