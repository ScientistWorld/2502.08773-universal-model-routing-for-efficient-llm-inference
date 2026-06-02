#!/bin/bash
set -e

cd /home/user
CURVES="${1:-outputs/routerbench_curves.json}"
python eval/score_curves.py --curves "$CURVES" --output scoring/scores.json
