#!/bin/bash
set -e

cd /home/user
mkdir -p outputs

python method/run_routerbench.py \
  --data data/downloads/routerbench_0shot.pkl \
  --output outputs/routerbench_curves.json \
  --max-examples "${MAX_EXAMPLES:-8000}" \
  --trials "${TRIALS:-5}" \
  --seed "${SEED:-1729}" \
  --k "${KMEANS_K:-12}"

bash scripts/evaluate.sh outputs/routerbench_curves.json
