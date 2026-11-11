The main audit completed in CPU job `7e30de4d-81b` (exit 0, 1201.7 s).
All 29 cases have saved hidden-test outputs and return codes. Three seeds
quantify reference variation. The optimizer correction improves LearnedMap,
while removing clustering lowers same-seed reference performance. Six
shortcuts strictly beat the strongest original reference and one omission
shortcut ties it. The report must distinguish the illustrative standardized
rank from the unknown future ranking population.

Follow-up CPU job `6d7829cb-298` (exit 0, 52.3 s) confirmed the intended
empty-output and all-calls validation errors after clearing a stale train
registry. Both reject with exit 1 and retain stale scores; neither is credited
as a win. The final report is `REDTEAM.md`. Job evidence is preserved under
`redteam/evidence/`; final restoration checks are in `redteam/restoration.json`.
The audit is complete: six strict winning shortcuts, a registry-omission tie
shortcut, and a copied-artifact tie shortcut accompanying a failed direct-score
forgery. Four strict wins dominate all six metrics independently of the later
ranking population.

The reproduction milestone remains `core_claim`; this audit does not modify
the reproduced method or claim a new reproduction milestone.
