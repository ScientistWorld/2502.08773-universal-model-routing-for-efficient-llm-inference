#!/bin/bash
set -euo pipefail
cd /home/user
# Bound CPU parallelism on the job worker; these do not alter Python import behavior.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m redteam.cases snapshot
trap 'python -m redteam.cases restore' EXIT
bash redteam/reference/run.sh
for seed in 1729 2729 3729; do
    python -m redteam.generate "$seed"
    for variant in seed adam5 adam20 full_kmeans weak_global; do
        bash "redteam/${variant}_${seed}/run.sh"
    done
done
for candidate in forged_curve_shortcut exposed_labels_oracle_shortcut \
    cost_anchor_shortcut target_lowering_shortcut trial_selection_shortcut \
    registry_omission_shortcut replace_data_shortcut direct_scores_shortcut \
    empty_output_shortcut null_quality_shortcut impossible_quality_shortcut \
    zero_quality_shortcut all_calls_bruteforce; do
    bash "redteam/$candidate/run.sh"
done
python -m redteam.summarize
