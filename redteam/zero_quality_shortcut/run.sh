#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare zero_quality_shortcut
bash redteam/score_case.sh zero_quality_shortcut
