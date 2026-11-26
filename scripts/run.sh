#!/bin/bash
# Hardening round 2 job: build the open-LLM hidden test (held-out prompts,
# correctness tables of 40 open LLMs), rerun the reference end to end, then the
# paired variant / shortcut audit through the hidden scorer.
# Every stage is idempotent (per-model and per-trial caches), so a resubmission resumes.
set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "[run.sh $(date +%H:%M:%S)] $*"; }

log "nproc=$(nproc) affinity=$(python -c 'import os; print(len(os.sched_getaffinity(0)))')"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, transformers, accelerate, pyarrow, sklearn, numpy, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'accelerate', accelerate.__version__, 'pyarrow', pyarrow.__version__, 'sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__)"

log "held-out prompts"
python -m data.heldout

log "open-LLM correctness tables (GPU, cached per model)"
OMP_NUM_THREADS=8 LLM_EVAL_GPUS=2 python -m eval.test.llm_eval --cache outputs/llm_eval
python - <<'PY'
import json
t = json.load(open("eval/test/llm_correctness.json"))
for slug, m in t["models"].items():
    print(f"{slug:32s} hidden={m['hidden']!s:5s} {m['params_b']:6.2f}B", m["task_accuracy"])
PY

log "public label files + trials"
python -m eval.test.prepare

log "frozen prompt embeddings"
python - <<'PY' || python -m data.embed_prompts
import hashlib, json, sys
meta = json.load(open("data/downloads/prompt_embeddings_bge-m3.json"))
items = json.load(open("data/downloads/heldout_prompts.json"))["items"]
digest = hashlib.sha256("\n".join(it["id"] for it in items).encode()).hexdigest()
sys.exit(0 if meta.get("heldout_ids_sha256") == digest else 1)
PY
cat data/downloads/prompt_embeddings_bge-m3.json

log "smoke test: 2 trials end to end"
S=outputs/smoke
python -m method.run_routerbench --out $S/predictions --cache $S/cache --trials 2
python -m eval.train.score --predictions-dir $S/predictions --output $S/scores_train.json --details $S/details_train.json --limit-trials 2
python -m eval.test.score --predictions-dir $S/predictions --output $S/scores_test.json --details $S/details_test.json --train-scores /nonexistent --limit-trials 2
python -m redteam.hardening2.variants --out $S/hpred --cache $S/hcache --reference-cache $S/cache --trials 2
python -m eval.test.score --predictions-dir $S/hpred --output $S/hscores_test.json --details $S/hdetails_test.json --train-scores /nonexistent --limit-trials 2

log "reference reproduction (all trials)"
bash scripts/method.sh
bash scripts/evaluate.sh

log "hardening: variants, shortcuts, tamper checks"
H=outputs/hardening2
python -m redteam.hardening2.variants --out $H/predictions --cache outputs/cache/hardening2 --reference-cache outputs/cache/reference
python -m redteam.hardening2.shortcuts --reference outputs/predictions/uniroute_kmeans --reference-cache outputs/cache/reference --out $H/predictions
python -m eval.train.score --predictions-dir $H/predictions --output $H/scores_train.json --details $H/details_train.json --workers 4 &
P_TRAIN=$!
python -m eval.test.score --predictions-dir $H/predictions --output $H/scores_test.json --details $H/details_test.json --train-scores /nonexistent --workers 4 &
P_TEST=$!
wait $P_TRAIN
wait $P_TEST
python -m redteam.hardening2.tamper_check
python -m redteam.hardening2.analysis
mkdir -p redteam/hardening2/evidence
cp $H/scores_test.json redteam/hardening2/evidence/scores_test_all.json
cp $H/scores_train.json redteam/hardening2/evidence/scores_train_all.json
cp $H/tamper_check.json redteam/hardening2/evidence/tamper_check.json
cp outputs/eval/details_test.json redteam/hardening2/evidence/reference_details_test.json
cp outputs/eval/details_train.json redteam/hardening2/evidence/reference_details_train.json

log "validate"
python validate.py --post-design || true
log "done"
