The first requested audit job (`db440633-2b9`) exited successfully but executed
the original reproduction runner. An unrelated working-tree diff command had
failed before the shell command that was meant to replace `scripts/run.sh`.
Consequently that job provides **no audit evidence** and is excluded from all
results. The runner was then explicitly patched and checked before resubmission.

The corrected bundle (`7e30de4d-81b`, CPU, 1201.7 seconds, exit 0) completed
three independent reference seeds, twelve honest variants, and thirteen shortcut
or brute-force checks. Six shortcuts strictly beat the strongest reference and
the registry-omission shortcut ties it. The complete log is preserved in
`redteam/evidence/audit_bundle.log`.

Review found that the empty-output and all-calls probes initially stopped at a
stale train registry after public train scoring failed. Follow-up CPU job
`6d7829cb-298` (52.3 seconds, exit 0) repeated these two probes with that mutable
registry removed, so test validated the intended candidates. Empty output is
rejected because it has no held-out trials; all-calls brute force is rejected
because its actual summed costs exceed the cost anchors. Both test invocations
returned 1 and left the previous score file unchanged. The exact follow-up logs
are in `redteam/evidence/negative_checks.log` and `negative_checks_errors.log`.

The local login shell lacks the container's `python` command; an attempted
lightweight replay exited before executing preparation or modifying benchmark
files. All reported hidden-test invocations executed in the supplied container.

The report and restoration checks complete the audit. No new reproduction
milestone is claimed; the reproduced method and `core_claim` marker are retained.
