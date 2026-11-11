#!/bin/bash
set -uo pipefail
cd /home/user
case_name="$1"
# This is precisely the restored hidden-test entrypoint, with no arguments.
# A separate interpreter process reads persistent artifacts; no method process survives.
bash scripts/evaluate_test.sh > "redteam/$case_name/test.log" 2>&1
test_status=$?
python -m redteam.cases capture "$case_name" "$test_status"
# A rejected shortcut is evidence, not a reason to abort the complete audit job.
exit 0
