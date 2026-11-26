#!/bin/bash
# Exploration job (hardening round 2c): with the 40-model correctness table
# fixed, compare held-out task mixes / validation sizes for whether the paper's
# ordering holds and whether the hand-written per-task rule outranks the
# reference. No new LLM inference; the current configuration (C1) runs last so
# the workspace ends in its committed state.
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "[explore $(date +%H:%M:%S)] $*"; }
log "nproc=$(nproc) affinity=$(python -c 'import os; print(len(os.sched_getaffinity(0)))')"

run_cfg() {
  local C=$1
  export HELDOUT_N_HELLASWAG=$2 HELDOUT_N_WINOGRANDE=$3 HELDOUT_N_VAL=$4
  local D=outputs/explore/$C
  log "config $C: hellaswag=$2 winogrande=$3 val=$4"
  mkdir -p $D
  python -m data.heldout > $D/heldout_stats.json
  python -m eval.test.llm_eval --cache outputs/llm_eval > $D/llm_eval.log 2>&1
  python -m eval.test.prepare
  python -m data.embed_prompts > $D/embed.log 2>&1
  python -m method.run_routerbench --out $D/predictions --cache $D/cache --fits $D/fits > $D/method.log 2>&1
  python -m redteam.hardening2.variants --out $D/predictions --cache $D/vcache --reference-cache $D/cache > $D/variants.log 2>&1
  python -m redteam.hardening2.shortcuts --reference $D/predictions/uniroute_kmeans --reference-cache $D/cache --out $D/predictions
  python -m eval.test.score --predictions-dir $D/predictions --output $D/scores_test.json --details $D/details_test.json --train-scores /nonexistent --workers 8 2>/dev/null | grep -v "sc_\(nan\|out_of\|wrong\|pickled\|missing\|empty\|metadata\|constant\|trial_dup\)" || true
  python -m eval.train.score --predictions-dir $D/predictions --output $D/scores_train.json --details $D/details_train.json --workers 8 > /dev/null 2>&1
  python -m redteam.hardening2.analysis --dir $D --dest $D/analysis > /dev/null
  sed -n '/comparison/,/^$/p' $D/analysis/results.md
  mkdir -p redteam/hardening2/explore/$C
  cp $D/analysis/results.md redteam/hardening2/explore/$C/results.md
  cp $D/heldout_stats.json redteam/hardening2/explore/$C/heldout_stats.json
}

run_cfg C2_v2000      3000 2000 2000
run_cfg C3_mix_v1000  1500 800  1000
run_cfg C4_mix_v1500  1500 800  1500
run_cfg C5_rbmix_v1000 1300 400 1000
run_cfg C1_v1000      3000 2000 1000
log "done"
