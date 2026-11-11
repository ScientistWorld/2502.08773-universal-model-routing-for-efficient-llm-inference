#!/bin/bash
set -euo pipefail
cd /home/user
python -m redteam.cases snapshot
trap 'python -m redteam.cases restore' EXIT
# Both candidates reuse existing curve computations; no training is performed.
for candidate in empty_output_shortcut all_calls_bruteforce; do
    bash "redteam/$candidate/run.sh"
done
python -m redteam.summarize
