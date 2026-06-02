#!/bin/bash
set -e

cd /home/user
python -m py_compile data/routerbench.py method/routing.py method/run_routerbench.py eval/score_curves.py
TRIALS=1 MAX_EXAMPLES=600 bash scripts/baseline.sh
TRIALS=8 MAX_EXAMPLES=12000 bash scripts/method.sh
python validate.py --compare
