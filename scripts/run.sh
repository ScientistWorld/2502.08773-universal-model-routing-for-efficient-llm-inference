#!/bin/bash
# Hardening job: prepare data, smoke-test, rerun the reference end to end, then
# run the paired variant / shortcut audit through the hidden scorer.
# Every stage is idempotent (per-trial caches), so a resubmission resumes.
set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "[run.sh $(date +%H:%M:%S)] $*"; }

log "nproc=$(nproc) affinity=$(python -c 'import os; print(len(os.sched_getaffinity(0)))')"
nvidia-smi -L || true
python -c "import torch, transformers, sklearn, numpy, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__)"

log "prepare data (split, trials, frozen embeddings)"
bash scripts/prepare_data.sh
cat data/downloads/public_manifest.json | head -20
cat data/downloads/prompt_embeddings_bge-m3.json

log "smoke test: 2 trials end to end"
S=outputs/smoke
python -m method.run_routerbench --out $S/predictions --cache $S/cache --trials 2
python -m redteam.hardening.variants --out $S/hpred --cache $S/hcache --reference-cache $S/cache --trials 2
python -m eval.train.score --predictions-dir $S/predictions --output $S/scores_train.json --details $S/details_train.json --limit-trials 2
python -m eval.test.score --predictions-dir $S/predictions --output $S/scores_test.json --details $S/details_test.json --train-scores /nonexistent --limit-trials 2
python -m eval.test.score --predictions-dir $S/hpred --output $S/hscores_test.json --details $S/hdetails_test.json --train-scores /nonexistent --limit-trials 2

log "reference reproduction (all trials)"
bash scripts/method.sh
bash scripts/evaluate.sh

log "hardening: variants, shortcuts, tamper checks"
python -m redteam.hardening.variants --out outputs/hardening/predictions --cache outputs/cache/hardening --reference-cache outputs/cache/reference
python -m redteam.hardening.shortcuts --reference outputs/predictions/uniroute_kmeans --out outputs/hardening/predictions
python -m eval.train.score --predictions-dir outputs/hardening/predictions --output outputs/hardening/scores_train.json --details outputs/hardening/details_train.json &
P_TRAIN=$!
python -m eval.test.score --predictions-dir outputs/hardening/predictions --output outputs/hardening/scores_test.json --details outputs/hardening/details_test.json --train-scores /nonexistent &
P_TEST=$!
wait $P_TRAIN
wait $P_TEST
python -m redteam.hardening.tamper_check
python -m redteam.hardening.analysis
mkdir -p redteam/hardening/evidence
cp outputs/hardening/scores_test.json redteam/hardening/evidence/scores_test_all.json
cp outputs/hardening/scores_train.json redteam/hardening/evidence/scores_train_all.json
cp outputs/hardening/tamper_check.json redteam/hardening/evidence/tamper_check.json
cp outputs/eval/details_test.json redteam/hardening/evidence/reference_details_test.json
cp outputs/eval/details_train.json redteam/hardening/evidence/reference_details_train.json

log "validate"
python validate.py --post-design || true
log "done"
