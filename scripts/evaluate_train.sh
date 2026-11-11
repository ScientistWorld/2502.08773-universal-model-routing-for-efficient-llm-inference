#!/bin/bash
# Score every method under outputs/predictions/ on the public dev-test prompts.
set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
python -m eval.train.score --predictions-dir outputs/predictions --output scoring/scores_train.json
