# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

## Stop Justification
- Not stopped. Current work is validating a corrected `area50` scorer scale before final submission.
