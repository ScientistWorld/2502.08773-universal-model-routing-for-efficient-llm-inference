#!/bin/bash
# Simple dynamic-pool baselines only (ZeroRouter, K-NN).
set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m method.run_routerbench --out outputs/predictions --cache outputs/cache/baselines \
  --methods zero_router knn "$@"
