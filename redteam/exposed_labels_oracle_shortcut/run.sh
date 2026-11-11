#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare exposed_labels_oracle_shortcut
bash redteam/score_case.sh exposed_labels_oracle_shortcut
