# Universal Model Routing for Efficient LLM Inference

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2502.08773"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2502.08773-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2502.08773](https://arxiv.org/abs/2502.08773) |
|:---|:---|
| **Domain** | Efficient LLM inference / model routing |
| **TL;DR** | UniRoute routes prompts among changing pools of LLMs by representing unseen models through validation-set error features. |

## Summary

The paper studies dynamic model routing, where new LLMs are available at test time and fixed-output routers cannot be reused directly. UniRoute builds a model representation from each LLM's performance on representative validation prompts and combines it with prompt features to estimate model-specific error. The cluster-based variant clusters prompts and routes by per-cluster model error plus cost.

## Problem

How can a system route each user prompt to one model from a changing pool of candidate LLMs so that response quality remains high while average inference cost is reduced?

## The paper's method

The paper proposes UniRoute, a dynamic-pool model router that can route among LLMs unseen during router training by representing each LLM with a feature vector derived from its validation-set errors.

## Key results of the paper

- On RouterBench in the dynamic-pool setting, UniRoute K-Means reports `area=0.712` versus `0.707` for K-NN.
- On EmbedLLM, UniRoute LearnedMap reports `area=0.651` versus `0.636` for K-NN.
- On SPROUT o3-mini, UniRoute K-Means reports lower QNC than K-NN (`19.6%` versus `29.6%`).

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-terra-xhigh` | +2.0 |
| `gpt-5.6-sol-xhigh` | -75.0 |
| `gpt-5.5-xhigh` | -84.0 |
| `gpt-5.6-luna-xhigh` | -156.1 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2502.08773 --mode innovate --agent claude-code
sw evaluate 2502.08773
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

