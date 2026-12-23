# From recommendations to verified outcomes

Plan based on `052e771`. See the [implementation guide](TEMPORAL_DECISIONS.md) and [simulation results](DECISION_REVIEW_PILOT.json). The first deliverable is a reproducible answer to one operator question. Why was this episode closed, and what evidence was available when that happened?

## PR 1 — Bind recovery evidence to the operation

In [temporal_evidence.py](../aetheris_microbrains/core/temporal_evidence.py), clearance plus a maintenance document can support recovery. The [claim verifier](../aetheris_microbrains/core/claim_evidence_verifier.py) separately understands post-repair checks. A maintenance record may document work that failed. Preserve both facts.

* Add an opt-in strict close profile to [bounded_recovery.py](../aetheris_microbrains/core/bounded_recovery.py). Bind scope, revision, clock, source policy, required checks and mutation boundary from trusted controller state. Missing required inputs escalate even if the caller omits the temporal bundle.
* Use the deployment ledger with an independently supplied head. Derive observations once, then evaluate the timeline and claims at the same cutoff. Require explicit receipt, recording time and mode for strict review. Carry run-level external provenance through any Black Box projection. Keep raw JSON previews advisory.
* Show connection, alarm, work documented, function retested and closure eligibility separately. Require a matching successful check after the last operation and no unresolved contradiction. A successful check alone cannot override any existing denial.

Acceptance fixture — reconnect, two healthy samples, signed-off work, failed functional test. Expect a cleared alarm and refused closure. Repeat with absent evidence, a different revision, a future receipt, replay, an external run and a valid control. Appending later evidence must leave the historical verdict and cited prefix unchanged when replayed against the original head.

## PR 2 — Explain decisions and record outcomes

Extend [decision-review](TEMPORAL_DECISIONS.md) with an offline episode view. Reuse Black Box events and verified snapshots. Avoid a second event store or synchronous hook write.

1. Before execution, capture decision ID, operation ID, as-of time, evidence references, policy revision, admissible actions, rejected alternatives and reason codes. Record the recommendation separately from the action actually selected.
2. Later, append an outcome linked to that decision. Distinguish observed success, observed failure, cancelled, pending and unobservable. Record the observation window. Never label an unexecuted alternative as a success.
3. Show the earliest blocking condition, the missing check or conflicting citations, and the next permissible review step. Maintain separate scores for task completion and handoff quality.

Acceptance — deterministic replay from pinned inputs, idempotent duplicate ingestion, conflicting outcomes sent to review, missing follow-up visible in denominators. Test with one incomplete paginated tool result and one robot recovery. Keep ingestion optional and outside the control loop.

## PR 3 — Explain the final robot command

The [verification record](VERIFICATION_CYCLE.md) reports 29 Go2 effort differences. All matched a damping candidate on the benchmark side. This identifies a signature, but stage comparisons remain incomplete.

* Run the benchmark and stack against identical frozen pre-step state, including history, dwell counters, packet freshness and control mode. Log measured state and target separately.
* Record nominal command, chunk selection, pre-filter fallback, filter output, arbiter selection and final effort with units and reason. Mark unavailable stages explicitly. Never compare a missing stage to zero.
* Replay one changed factor at a time in simulation. Report first difference, whether the intervention reproduced the final difference, and remaining unknowns. Keep equal rejection with unequal effort as a separate outcome.
* For Panda, focus on segment two. Cross dwell settings with fallback selection on fixed seeds. Measure completion, stall duration, minimum clearance, peak effort and segment delay. Keep failed runs in the report.

Acceptance — account for every tick on analytical and MuJoCo backends. Retain the original report as a regression fixture. Only call a difference explained when a controlled replay reproduces it. No hardware parameter changes or requirement to force identical outputs.

## PR 4 — Test when a motion preview is useful

[Motion preview](../aetheris_microbrains/physics_preview.py) compares idealized controls. Its cheapest feasible option may make no task progress. Give the host an optional minimum progress or terminal tolerance constraint before ranking. Keep safe hold available as a fallback and report its task status separately.

Start with the same multi-agent plant and vary latency, actuation saturation and sensor dropout. Compare predicted clearance and progress against a separate closed-loop replay. Track false-feasible cases, ranking reversals and abstention by regime. Preserve the baseline and freeze thresholds before inspecting held-out cases. If admissibility changes across plausible disturbances, flag the action for review. Do not extrapolate point-agent results to articulated robots.

For articulated forecasts, retain velocity and timer controls. Evaluate on disjoint disturbance families using the existing trials protocol. Require greater paired warning lead without additional misses or false alarms before proposing activation. Publish negative results.

## PR 5 — Check whether economic estimates predict real costs

Join [decision estimates](../aetheris_microbrains/core/economics_ledger.py) to PR 2 outcomes using decision ID, executed action, unit and price revision. Record estimated probability, upper bound and their source before execution. Keep predictions, observed spend and simulated alternatives separate.

* Publish follow-up coverage, component-level absolute error, probability calibration and observed loss by risk tier. Report partial costs as incomplete. Never substitute zero for missing downtime or operator time.
* Compare current routing and shadow recommendations descriptively. A shadow choice has no measured outcome when the executed action differs. Use paired replay or a separately approved controlled study for savings claims.
* Stop at reporting if follow-up is biased or loss assumptions dominate the ranking. No automated policy updates, retries, model promotion or changes to risk floors.

## Delivery boundaries

Start PR 1 and PR 3 independently. PR 2 enables PR 5. PR 4 can begin with lab fixtures while real outcomes accumulate. The smallest useful release is strict closure plus one replayable episode report.

Keep policy checks in stdlib core, simulation dependencies in lab, and historical formats readable. Run strict core isolation, minimal and Windows tests, evidence tamper fixtures, replay regression and documentation count checks. Benchmark the disabled path for new imports, writes and latency. Reject changes that add mandatory simulator imports or persistent writes to ordinary hooks.
