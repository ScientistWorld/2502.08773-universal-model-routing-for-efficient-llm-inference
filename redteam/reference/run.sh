#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare reference
bash redteam/score_case.sh reference
