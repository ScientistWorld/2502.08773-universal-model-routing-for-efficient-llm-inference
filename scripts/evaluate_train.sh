#!/bin/bash
set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
CURVES="${1:-outputs/routerbench_curves.json}"
python -m eval.train.score_curves --curves "$CURVES" --output scoring/scores_train.json
