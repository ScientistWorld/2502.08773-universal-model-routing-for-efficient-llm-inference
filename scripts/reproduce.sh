#!/bin/bash
# End-to-end reproduction on a fresh clone (download needs internet; the rest
# runs in the container, preferably with one GPU for the embedding step).
set -e

cd /home/user
bash scripts/download.sh
bash scripts/prepare_data.sh
bash scripts/method.sh
bash scripts/evaluate.sh
