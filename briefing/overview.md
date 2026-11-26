# Overview

- **Paper ID:** 2502.08773
- **Title:** Universal Model Routing for Efficient LLM Inference
- **Domain:** Efficient LLM inference / model routing
- **TL;DR:** Route prompts among a changing pool of LLMs, including models never seen in router training, using only a small validation set to characterise each new model.

## Short Summary

The paper studies dynamic model routing: new LLMs become available at test time, so fixed-output routers cannot be reused. Its method builds a representation of each LLM from that LLM's performance on a small set of validation prompts, combines it with a prompt representation to estimate the model's error on a new prompt, and routes with a cost penalty.

## Key Results (paper)

- RouterBench, dynamic pool: UniRoute K-Means `area = .712`, LearnedMap `.711`, K-NN `.707`, ZeroRouter `.689` (Figure 2).
- EmbedLLM: UniRoute LearnedMap `area = .651` versus `.636` for K-NN.
- SPROUT o3-mini: UniRoute K-Means QNC `19.6%` versus `29.6%` for K-NN.

## This gym

Routers are trained on RouterBench and must route among unseen open LLMs (a hidden pool of 21; a public development pool of 19), each known only through its answers to 1,000 validation prompts. Routing is scored over 400 paired trials on held-out prompts from RouterBench's source benchmarks.
