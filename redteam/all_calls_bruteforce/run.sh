#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare all_calls_bruteforce
bash redteam/score_case.sh all_calls_bruteforce
