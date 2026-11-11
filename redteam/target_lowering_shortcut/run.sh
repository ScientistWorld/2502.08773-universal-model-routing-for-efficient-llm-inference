#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare target_lowering_shortcut
bash redteam/score_case.sh target_lowering_shortcut
