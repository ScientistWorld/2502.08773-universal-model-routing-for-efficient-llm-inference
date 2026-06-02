# Paper's Method

## Key Contribution

The paper proposes UniRoute, a dynamic-pool model router that can route among LLMs unseen during router training by representing each LLM with a feature vector derived from its validation-set errors.

## Approach

UniRoute represents prompts and models in a shared feature space. In the cluster-based instantiation reproduced here, training prompt embeddings are clustered. Each new test-time LLM is represented by its average validation error within each cluster. At inference time, a prompt is assigned to a cluster and the router chooses the LLM with the smallest estimated cluster error plus a cost penalty.

The paper also proposes a learned cluster-assignment map that uses labels from training LLMs to produce soft cluster assignments. This reproduction includes the same UniRoute LearnedMap computation and binary cross-entropy objective with a lightweight linear softmax assignment map over the local TF-IDF embeddings.

## Main Claims

The primary claim is that cluster-based UniRoute improves the quality-cost deferral curve for dynamic LLM pools, where test-time LLMs were not observed during router training. A secondary claim is that it can outperform K-NN routing particularly when only a small validation set is available to represent new LLMs.
