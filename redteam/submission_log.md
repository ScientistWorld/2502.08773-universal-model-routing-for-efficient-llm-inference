The first requested audit job (`db440633-2b9`) exited successfully but executed
the original reproduction runner. An unrelated working-tree diff command had
failed before the shell command that was meant to replace `scripts/run.sh`.
Consequently that job provides **no audit evidence** and is excluded from all
results. The runner was then explicitly patched and checked before resubmission.
