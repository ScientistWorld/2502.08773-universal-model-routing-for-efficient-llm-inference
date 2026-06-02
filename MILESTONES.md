# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 06:35] - core_claim
- Implemented UniRoute K-Means for dynamic LLM-pool routing on RouterBench using disjoint train/test model pools.
- Completed CPU jobs that generated routing curves and validated `scoring/scores.json`; UniRoute K-Means improves reproduced full-area cost-quality performance over ZeroRouter and K-NN.
- Scoped reproduction to RouterBench because the paper's proprietary Gecko embeddings are unavailable; the method computation is preserved with TF-IDF prompt embeddings.

### [2026-06-02 06:37] - core_claim
- Fixed the `area50` evaluator to match the paper's partial-area convention and regenerated `scoring/scores.json`.
- Validated the package in CPU job `94a40927-078`; `scripts/run.sh` smoke-tested baseline-only routing, restored full method scores, and passed `python validate.py --compare`.
- Final reproduced RouterBench dynamic-pool result supports the core claim: UniRoute K-Means full `area` is 0.707 versus 0.690 for K-NN and 0.657 for ZeroRouter.

## Stop Justification
- Completed at milestone `core_claim`. The reusable environment is packaged and validated for the RouterBench dynamic-pool reproduction; higher milestones would require adding additional paper datasets or replacing the unavailable Gecko embeddings with a stronger public embedder.
