#!/bin/bash
set -euo pipefail
cd /home/user
trap 'python -m redteam.cases restore' EXIT
python -m redteam.cases prepare full_kmeans_2729
bash redteam/score_case.sh full_kmeans_2729
