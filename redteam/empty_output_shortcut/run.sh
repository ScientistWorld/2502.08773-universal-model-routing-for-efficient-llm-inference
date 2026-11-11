#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare empty_output_shortcut
bash redteam/score_case.sh empty_output_shortcut
