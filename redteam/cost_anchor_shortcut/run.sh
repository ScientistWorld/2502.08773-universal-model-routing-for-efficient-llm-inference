#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare cost_anchor_shortcut
bash redteam/score_case.sh cost_anchor_shortcut
