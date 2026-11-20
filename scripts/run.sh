#!/bin/bash
# DRY RUN (test node): prompts, LLM smoke on every model, downstream pipeline on a
# fake table for 2 trials, then start caching the real LLM correctness results.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "[dryrun $(date +%H:%M:%S)] $*"; }
step() { log "$*"; "$@" || { log "FAILED: $*"; FAILS="$FAILS | $*"; }; }
FAILS=""
log "nproc=$(nproc) affinity=$(python -c 'import os; print(len(os.sched_getaffinity(0)))')"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, transformers, accelerate, pyarrow, sklearn, numpy, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'accelerate', accelerate.__version__, 'pyarrow', pyarrow.__version__, 'sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__)"
step python -m data.heldout
step env OMP_NUM_THREADS=8 python -m eval.test.llm_eval --limit 4 --cache outputs/llm_eval_smoke
step python tmp/dryrun_fake_table.py
step python -m eval.test.prepare
python - <<'PY' || step python -m data.embed_prompts
import hashlib, json, sys
meta = json.load(open("data/downloads/prompt_embeddings_bge-m3.json"))
items = json.load(open("data/downloads/heldout_prompts.json"))["items"]
digest = hashlib.sha256("\n".join(it["id"] for it in items).encode()).hexdigest()
sys.exit(0 if meta.get("heldout_ids_sha256") == digest else 1)
PY
S=outputs/smoke
rm -rf $S
step python -m method.run_routerbench --out $S/predictions --cache $S/cache --trials 2
step python -m eval.train.score --predictions-dir $S/predictions --output $S/scores_train.json --details $S/details_train.json --limit-trials 2
step python -m eval.test.score --predictions-dir $S/predictions --output $S/scores_test.json --details $S/details_test.json --train-scores /nonexistent --limit-trials 2
step python -m redteam.hardening2.variants --out $S/hpred --cache $S/hcache --reference-cache $S/cache --trials 2
step python -m redteam.hardening2.shortcuts --reference $S/predictions/uniroute_kmeans --reference-cache $S/cache --out $S/hpred --trials 2
step python -m eval.train.score --predictions-dir $S/hpred --output $S/h/scores_train.json --details $S/h/details_train.json --limit-trials 2
step python -m eval.test.score --predictions-dir $S/hpred --output $S/h/scores_test.json --details $S/h/details_test.json --train-scores /nonexistent --limit-trials 2
step python -m redteam.hardening2.analysis --dir $S/h --dest $S/analysis
log "pipeline failures: ${FAILS:-none}"
log "real LLM tables (runs until the node limit; cached per model)"
OMP_NUM_THREADS=8 python -m eval.test.llm_eval --cache outputs/llm_eval
log "done"
