#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare registry_omission_shortcut
bash redteam/score_case.sh registry_omission_shortcut
