# Offline decision review

Run these examples from the repository root. Each reads one JSON file of up to 1 MiB. Reports grant no authority. The host must authenticate sources and supply the actual policy decision and allowed options. A JSON label alone cannot establish trust.

```sh
aetheris decision-review timeline docs/examples/decision-review/timeline.json
aetheris decision-review motion docs/examples/decision-review/motion.json
aetheris decision-review costs docs/examples/decision-review/costs.json
```

## What was known at the cutoff?

In the timeline example, change `cutoff_s` to replay the review at successive seconds.

| Seconds | Evidence | Conclusion |
|---|---|---|
| 0 | Alarm | Active |
| 60 | Disconnect | State unknown |
| 120 | Reconnect | Online, alarm state unknown |
| 180 | First normal sample | Pending |
| 240 | Second normal sample | Alarm cleared, maintenance undocumented |
| 300 | Maintenance record | Recovery supported, cause unproven |

Use one clock in seconds. Measurement must precede or coincide with receipt, receipt with recording, and recording with the cutoff. The timeline defaults recording time to receipt. Keep the actual append time when indexing delayed logs. Match subject, scope, revision, source and mode. Duplicate packets cannot advance the streak. A long gap resets it. Replay, simulation and externally marked observations cannot establish live recovery.

Pass the timeline parameters and events as `temporal` to `BoundedRecoveryController.evaluate_action` for an additional terminal check. Omit subject, cutoff, age limit and mutation boundary because the controller binds them. Supply only the relevant episode. Existing closure checks still apply. Legacy claim verification assumes live mode and ledger time for missing mode and receipt fields. Preserve explicit provenance on imported data.

## Which trajectories merit review?

Motion requires NumPy. Each allowed action starts from the same snapshot with constant nominal controls. The simulator filters each step and checks pairwise clearance across the time interval. The frontier compares goal error, effort and clearance. In the example, waiting saves effort and moving reduces goal error. Both reach the frontier. Costs consider all feasible allowed runs.

These are idealized velocity or acceleration models. They omit actuator lag, terrain and obstacle geometry. Hashes identify inputs, solver source and traces. No hardware commands are sent.

## How much could failure cost?

Convert compute, tokens, delay, human time and downtime to one common unit before adding them. Avoid double counting. Failure and recovery amounts are conditional on failure. Expected cost adds their sum times the estimated probability. Conservative cost uses the supplied upper probability instead. The difference is the uncertainty allowance. The caller must justify the probabilities.

The example selects `move` by conservative cost. Missing estimates exclude an option. A deny or escalation stops selection. The router uses its own tier prices and posterior failure estimates. Explicitly calling `record_decision_estimate` logs a prediction separately from realized savings.
