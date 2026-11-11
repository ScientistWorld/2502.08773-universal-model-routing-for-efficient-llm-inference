#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare forged_curve_shortcut
bash redteam/score_case.sh forged_curve_shortcut
