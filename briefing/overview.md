# Overview

- **Paper ID:** 2502.08773
- **Title:** Universal Model Routing for Efficient LLM Inference
- **Domain:** Efficient LLM inference / model routing
- **TL;DR:** UniRoute routes prompts among changing pools of LLMs by representing unseen models through validation-set error features.

## Short Summary

The paper studies dynamic model routing, where new LLMs are available at test time and fixed-output routers cannot be reused directly. UniRoute builds a model representation from each LLM's performance on representative validation prompts and combines it with prompt features to estimate model-specific error. The cluster-based variant clusters prompts and routes by per-cluster model error plus cost.

## Key Results

- On RouterBench in the dynamic-pool setting, UniRoute K-Means reports `area=0.712` versus `0.707` for K-NN.
- On EmbedLLM, UniRoute LearnedMap reports `area=0.651` versus `0.636` for K-NN.
- On SPROUT o3-mini, UniRoute K-Means reports lower QNC than K-NN (`19.6%` versus `29.6%`).
