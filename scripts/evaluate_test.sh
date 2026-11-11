#!/bin/bash
# Hidden test: score every method under outputs/predictions/ on the hidden prompts.
set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
python -m eval.test.score --predictions-dir outputs/predictions --output scoring/scores_test.json
