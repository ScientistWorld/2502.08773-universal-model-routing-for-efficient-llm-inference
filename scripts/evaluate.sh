#!/bin/bash
# Score both slices; scoring/scores.json mirrors the hidden-test results.
set -e

cd /home/user
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
