#!/bin/bash
set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

bash scripts/evaluate_train.sh outputs/routerbench_curves.json
bash scripts/evaluate_test.sh outputs/routerbench_curves.json
