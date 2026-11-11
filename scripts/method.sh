#!/bin/bash
# Reference reproduction: UniRoute (K-Means, LearnedMap) and the dynamic-pool
# baselines on every trial; writes outputs/predictions/<method>/{train,test}.npz.
set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m method.run_routerbench --out outputs/predictions --cache outputs/cache/reference "$@"
