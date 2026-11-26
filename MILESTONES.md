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

### [2026-06-02 06:55] - core_claim
- Expanded `scoring/scores.json` to include every declared auxiliary metric: `area25`, `quality_at_25`, and `quality_at_75`.
- Local `python validate.py --compare` passed after the scoring completeness update; the milestone remains `core_claim`.

### [2026-06-02 07:05] - core_claim
- Final verification passed after fixing method-agnostic evaluation wording, making top-level scoring enumerate arbitrary method keys, and cleaning generated job artifacts.
- `python validate.py --compare` passed with train/test evaluator artifacts present and independent.

### [2026-06-02 07:10] - core_claim
- Added validation-based K selection for the K-NN baseline, matching the paper's hyperparameter tuning protocol more closely than the previous fixed square-root heuristic.
- Prepared a CPU job to regenerate RouterBench dynamic-pool scores with the tuned K-NN baseline while keeping the milestone at `core_claim` until results return.

### [2026-06-02 07:15] - core_claim
- Final verification tightened method-agnostic documentation for from-scratch scientist mode and confirmed the RouterBench download artifact is local but untracked.
- Prepared the CPU score-regeneration job so `scoring/scores.json` is refreshed after the K-NN validation-selection change.

### [2026-06-02 07:25] - core_claim
- CPU job `f62fcfdd-d4c` regenerated RouterBench scores with validation-selected K-NN and passed `python validate.py --compare` in the container.
- Final refreshed result supports the core claim: UniRoute K-Means `area` is 0.707 versus tuned K-NN at 0.683 and ZeroRouter at 0.657.

### [2026-11-26] - core_claim (hardening round 2)
- Hidden test rebuilt on 21 open LLMs whose answers exist only in eval/test/ (REVIEW.md). RouterBench is the training pool; 19 public open LLMs form the train slice.
- On the hidden test (400 paired trials) the paper's order holds beyond noise: UniRoute K-Means .7151 > LearnedMap .7121 > K-NN .7101 > ZeroRouter .6991 (K-Means - K-NN t = 27). See HARDENING.md.

## Stop Justification
- Completed at milestone `core_claim`.
