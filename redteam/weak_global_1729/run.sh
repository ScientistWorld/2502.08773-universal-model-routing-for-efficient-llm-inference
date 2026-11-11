#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare weak_global_1729
bash redteam/score_case.sh weak_global_1729
