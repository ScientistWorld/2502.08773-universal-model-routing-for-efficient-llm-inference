#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare trial_selection_shortcut
bash redteam/score_case.sh trial_selection_shortcut
