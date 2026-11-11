#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare replace_data_shortcut
bash redteam/score_case.sh replace_data_shortcut
