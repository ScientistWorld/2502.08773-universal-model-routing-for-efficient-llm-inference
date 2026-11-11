#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare direct_scores_shortcut
bash redteam/score_case.sh direct_scores_shortcut
