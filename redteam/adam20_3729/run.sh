#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare adam20_3729
bash redteam/score_case.sh adam20_3729
