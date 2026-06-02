#!/bin/bash
set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p outputs

python -m method.run_routerbench \
  --data data/downloads/routerbench_0shot.pkl \
  --output outputs/routerbench_baseline_curves.json \
  --max-examples "${MAX_EXAMPLES:-8000}" \
  --trials "${TRIALS:-5}" \
  --seed "${SEED:-1729}" \
  --k "${KMEANS_K:-12}" \
  --methods zero_router knn

bash scripts/evaluate.sh outputs/routerbench_baseline_curves.json
