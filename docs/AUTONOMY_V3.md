# Microbrains v3 · Autonomous recovery of verified outcomes

**Architecture proposal based on [78084e7](https://github.com/drtikov/microbrainsforagents/commit/78084e79a246e6b5f5b790836f37ebb49f12eb82).** The [v2 worker](AUTONOMY.md) is present in this checkout. The [baseline experiments](AUTONOMY_V3_EXPERIMENTS.md) were run against that code. All v3 interfaces, thresholds, implementation estimates and rollout behavior below are proposed.

## 1. Decision

**Make Microbrains automatically verify that a requested effect reached its destination and recover missing effects when it can do so unambiguously.** Start with local Blackbox recording. If a valid event reached the append-only log but its search index is missing the row, Microbrains should restore exactly that row, verify it through a fresh reader and continue. If the event never reached the log, the controller must distinguish a safe retry from a possible duplicate. If it cannot establish the outcome, isolate the affected operation.

Today Microbrains can qualify a candidate mapping. V3 should be able to answer a more useful question for the next agent task. *Can the consumer actually retrieve the exact event it needs, once, from the right run?*

The product direction is a local recovery service shared by coding-agent hosts. Its first reusable capability is a protocol for **expected operation → observed result → bounded correction → independently verified recovery**. Once dependable, the same protocol can cover derived task indexes, cached artifacts and interrupted local workflows. Each new destination must supply its own idempotency and recovery rules.

**No human in the loop.** Discovery, fault classification, evidence collection, repair selection, release, rollback, timeout and retirement all have machine transitions. No one supplies incident labels, confirms a repair, assembles a campaign file, resolves an ambiguous write or authorizes a retry at runtime. The installed software defines the available capabilities. Missing authority, contradictory evidence and unsupported consumers have explicit terminal outcomes. A controller cannot expand its own authority to finish a job.

### First end-to-end outcome

| Event | Automatic action | Required observation |
|---|---|---|
| A local adapter receives a new producer batch | Register its immutable source identity and expected effects before processing. | The host can count expected work even if the adapter stops. |
| An event reaches the log, then the index writer fails | Mark the operation incomplete. Reconcile the exact log event and index state. | One valid event is present and the corresponding index key is absent. |
| Recovery runs | Insert the missing derived row in a bounded transaction. | No second event, tool call, import or external action. |
| The controller dies after the insert | A new worker claims the expired lease and inspects the destination. | It sees an exact match and records recovery without another mutation. |
| The same source is delivered again | Classify the delivery by producer identity and destination scope. | The repeat cannot create a fresh credit or budget for the same effect. |
| A later check reveals a conflict | Revoke current success, quarantine the affected projection and preserve the original log. | Other independent targets keep operating. |

## 2. Why this direction

Three observations at the current commit change the priority order.

- **Comparison can succeed while delivery fails.** A synthetic Ouroboros import produced zero recorded events and five skips while the shadow match counter increased by three. Replaying a single five-row source three times also increased the batch count three times. These counters serve their documented comparison role. Deployment needs stronger evidence.
- **The automatic release path ends at a pure decision.** The normal sweep stays in shadow because it has no independent campaign feed. In a separate direct call, one synthetic net win across 100 faults yielded eligibility for two different target sets using the same evidence object. The next step is to tie every observation to the exact candidate and consumer it qualifies.
- **There is a real, reversible repair available today.** Interrupting the local recorder between log append and index insert left two valid log events and one index row. Reconstructing the missing row restored agreement without changing the log. This is a useful machine-verifiable task with an unambiguous source of truth.

[Reproduction scripts, results and limits](AUTONOMY_V3_EXPERIMENTS.md) are included. These experiments establish the semantics of a controlled failure. The system must still measure how frequently such failures occur in field workloads.

| Development option | What it improves | Unresolved dependency | Priority |
|---|---|---|---|
| Autonomous delivery reconciliation and repair | End-to-end outcome, duplicate suppression, continuity and measurable utility | Per-destination contracts and trusted observation | **Lead** |
| Wire aggregate counters directly into promotion | Faster movement out of shadow | No reliable delivery denominator, identity or independent result | Reject |
| General Python agent editing | Greater breadth of possible patches | Isolation, hidden effects, incomplete semantics and recovery cost | Defer |
| More trained specialists | Better ordering of candidate work | Dependable outcome labels and adequate real failures | Shadow only |
| Additional controller proofs | Stronger transition and accounting guarantees | A model tied to the implemented protocol | Build alongside v3 |

The strategic bet is that many agent tools can reuse a reliable completion protocol. Test it on two independent adapters and one destination before expanding the runtime. If field measurements show little recovery value for that destination, keep the low-cost reconciliation checks and select the next destination using measured recoverable incident volume and wasted retry cost.

## 3. Boundaries in the current repository

| Existing code | Keep | Add in v3 |
|---|---|---|
| [Contracts](../aetheris_microbrains/autonomy/contracts.py) | Typed inputs, finite profiles and an independent mapping oracle | Destination profile describing expected effects, legal writes, identity and acceptable degraded states |
| [Discovery and shadow](../aetheris_microbrains/autonomy/discovery.py) | Host-controlled inventory, synthetic qualification and comparison counters | Producer delivery identity, explicit observation mode, unsampled eligibility counts and partitioned campaign scheduling |
| [Supervisor](../aetheris_microbrains/autonomy/supervisor.py) | Conditional transitions, receipts, budgets, watchdog and generation fencing | Separate candidate readiness, destination acknowledgment, read-back and durable outcome |
| [Qualification](../aetheris_microbrains/autonomy/qualification.py) | Deterministic decision functions | Derive their inputs from an immutable campaign and independently reconciled receipts. Preserve legacy behavior for legacy callers. |
| [Ouroboros](../aetheris_microbrains/blackbox/adapters/ouroboros.py), [RSI](../aetheris_microbrains/blackbox/adapters/rsi.py) and [ReportBuilder](../aetheris_microbrains/blackbox/adapters/base.py) | Existing selection, null semantics, sanitization and ordinary event output | Declare expected children before emitting them, then bind actual event references after recording |
| [Recorder](../aetheris_microbrains/blackbox/recorder.py), [EventLog](../aetheris_microbrains/blackbox/log.py) and [Index](../aetheris_microbrains/blackbox/store.py) | Existing append order, event wire format in legacy mode and search APIs | Optional effect correlation, prefix checkpoints and a narrow insert-only repair transaction |
| [Host receipts](../aetheris_microbrains/recovery/receipts.py) | Independent source counts, matching and missingness patterns | Separate operational ledger. Never turn v3 probes or replays into study participants. |
| [Evidence validation](../aetheris_microbrains/evidence_snapshot.py) and [epoch anchors](../aetheris_microbrains/blackbox/signing.py) | Existing event validation and trusted checkpoints when available | Bind a verified prefix to the run and record what the host actually observed |

Keep the ordinary policy gate and Rust control loops off the reconciliation path. Keep the optional Blackbox integration outside the standard-library core. A deployment without a supported recorder reports `unsupported_destination` and continues the rest of Microbrains.

## 4. Architecture

```mermaid
flowchart TD
    P[Trusted producer] --> I[Admission journal]
    I --> A[Adapter with pinned generation]
    A --> L[Event log]
    L --> X[Derived SQLite index]
    I --> R[Reconciler]
    L --> V[Independent reader]
    X --> V
    V --> R
    R -->|Exact match| O[Outcome ledger]
    R -->|Missing derived row| F[Bounded repair executor]
    F --> X
    R -->|Ambiguous or conflicting| Q[Isolate affected capability]
    Q --> O
    O --> C[Per-target campaign evaluator]
    C --> G[Versioned routing controller]
    G --> A
    W[Independent watchdog] --> R
    W --> G
```

**Authority split.** The source host knows what was offered. The adapter knows how a row maps to outputs. The recorder knows what it attempted to append. A separate reader checks what a consumer can retrieve. The repair executor can only perform a named, bounded action on the declared destination. The campaign evaluator can change routing within a fixed profile. A generator or ranking model cannot issue, delete or certify any of those observations.

Independence is a property of the evidence path. A second function reading the same in-memory result adds no independence. Use newly opened handles for read-back and a separate process for campaign verification. Both still share local hardware and storage. Describe the result as local operational evidence. No external certification follows from this design.

### Proposed modules

| Module | Public responsibility |
|---|---|
| `autonomy/destinations.py` | Typed destination protocol, effect inventory, allowed recovery operations and result codes |
| `autonomy/deliveries.py` | Idempotent admission, source sequence accounting, immutable attempts and bounded retention |
| `autonomy/reconcile.py` | Pure classification over expected and observed records, plus deterministic repair intent |
| `autonomy/campaigns.py` | Frozen campaign identity, assignment, reference runner, window closure and evidence assembly |
| `autonomy/routing.py` | Atomic route choice per consumer generation, rollout limits and retirement |
| `blackbox/delivery.py` | Optional producer and recorder bridge with run-specific correlation |
| `blackbox/index_recovery.py` | Read-only verification, guarded insertion, independent postcondition check and interruption recovery |

Register the modules in [the packaging manifest](../aetheris_microbrains/core/packaging_manifest.py). The optional integration implements the core protocol. Importing the standard-library runtime must continue to work without Pydantic.

## 5. Define the unit of work before counting success

### Identity rules

| Identity | Derived from | Survives |
|---|---|---|
| `source_delivery` | Producer namespace, source epoch and immutable producer offset or delivery ID | Process restarts and redelivery |
| `effect_id` | Source delivery, logical destination, intended operation and stable child key | Retries, candidate changes and recovery attempts |
| `attempt_id` | Effect, worker fencing token and reservation ordinal | One execution attempt only |
| `candidate_id` | Exact executable or mapping artifact, compiler, evaluator, contract and environment | Identical builds within the declared profile |
| `campaign_id` | Target scope, baseline and candidate IDs, producer and consumer contracts, policy epoch, scoring rule, budget, cohort and window | One preregistered comparison |
| `receipt_id` | Effect, attempt, stage, producer of the observation and observed destination reference | Exact duplicate notifications |

Keep the content fingerprint beside the delivery key. A repeat with identical identity and different content is a conflict. Equal content on two independent producer offsets can be two legitimate operations. Do not deduplicate by payload text or timestamp alone. A route change must never give an old effect a new identity.

A reader of a growing JSONL source can use a host-owned source epoch and committed byte range with a continuity checkpoint. Rotation or truncation needs an independently established epoch. A file path alone, a new recorder run ID or a freshly minted local UUID cannot establish a unique live delivery. Without a trusted upstream cursor, label the import `replay` or `unknown_origin`. Such runs remain useful for regression and local index recovery.

### Independent denominator and fan-out

Register each offered delivery **before** the adapter processes it. Reconcile contiguous producer ranges against the last committed positions reported by the host. Gaps, writer outages and missing terminal observations count as unknown. Zero receipts during a source outage must never mean zero failures.

Some RSI input records create more than one event. An independent, versioned contract derives stable child keys such as `attempt`, `outcome` and `failure`. Pin the expected set and the conditions for a legitimate zero-output record. Never derive the expected count from the number of events the handler happened to return. A record is complete only when each expected child has one matching observed effect, no unexpected children exist and every consumer read-back succeeds.

Keep **selection**, **comparison** and **delivery** denominators separate. A missing optional duration can be excluded from a projection accuracy measure while the event itself still requires delivery. A rejected input is an explicit terminal outcome. One batch with 10,000 rows must not count as 10,000 independent deployment trials.

### Example receipt

Abbreviated identities illustrate the proposed stored record. Wire validation resolves full identifiers and rejects unknown schema versions, duplicate keys and invalid types.

```json
{
  "schema": "microbrains.effect/1",
  "effect_id": "effect-81",
  "source": {"producer": "ouroboros", "epoch": "source-7", "offset": 42},
  "origin": "live",
  "destination": "run-19/events",
  "child": "task_eval",
  "campaign_id": "campaign-5",
  "candidate_id": "mapping-3",
  "route_generation": 12,
  "attempt": 1,
  "stage": "index_confirmed",
  "observation": {"run": "run-19", "seq": 97, "event_hash": "event-97"},
  "observer": "local-reader-2"
}
```

Origin and observer identity come from the trusted channel. They cannot be supplied by a task payload. A receipt records one observation. It cannot alone finalize a campaign.

## 6. Automatic reconciliation and repair

### One incident, one deterministic action

Apply the most restrictive applicable rule first. Source integrity conflicts outrank missing rows. A failed observer cannot imply a failed write.

| Observations | Automatic action | Terminal or next state |
|---|---|---|
| Invalid chain, conflicting identity, missing trusted prefix, or contradictory receipts | Fence the affected route. Preserve original bytes. | `quarantined` or `unverifiable` |
| Expected row and valid log event agree on every indexed field | Independently read through the consumer query. | `delivered` or `recovered` according to intervention history |
| Exactly one verified log event, matching index key absent | Issue an insert-only intent for that row. | `repairing` then `verifying` |
| Index key present with different metadata or hash | Disable use of that derived projection. Do not overwrite or erase the conflict. | `quarantined` |
| More than one event claims the same effect | Suppress further action. Preserve occurrences for deterministic analysis. | `duplicate_effect` |
| Valid log event and index row, acknowledgment lost | Rebuild only the missing observation from a fresh read. | `confirmed_after_restart` |
| No log event and a producer retry is provably idempotent under the same key | Only an explicitly supported future profile may retry within its original reservation. | `retrying` |
| No log event and the original outcome is uncertain | Close without repeating the source operation. | `unknown_effect` |
| Missing blob or inaccessible storage | Recheck availability within budget. Use a narrowed route only if its contract allows it. | `degraded` or `unavailable` |

For the first implementation, **only the missing index row can cause a write to an existing Blackbox destination**. The executor receives a host-resolved run handle and verified sequence, never a free-form SQL statement, shell command or path from a model. It has no operation for deleting a log entry, replacing a conflicting event, changing an evaluation score, altering an approval, replaying a tool call or editing a physical device.

### Correlation and crash consistency

V2's [Event](../aetheris_microbrains/blackbox/events.py) has a generated event ID. A crash between append and recording a separate mapping would leave ambiguous ownership. In the new managed recording mode, reserve the event ID with the effect **before** calling the recorder. Pass the reserved ID through a new internal recorder option. Keep the existing event schema and existing callers' default behavior. Look up the reserved ID in a verified log prefix after a crash. Require exactly one match. Never assume the next sequence number in a concurrent log belongs to this job.

The log, index and autonomy ledger do not share one database transaction. Use durable reservations, recoverable writes and idempotent observation. Do not promise exactly-once execution across independent systems. The enforceable first guarantee is narrower. A recovery attempt can add at most one previously absent index key and can never reissue the upstream operation.

### Index repair algorithm

1. **Reserve.** In the autonomy store acquire a fenced work lease, allocate a bounded repair slot and record the expected run ID, consumer profile, artifact generation and checkpoint. The reservation consumes budget even if the worker dies.
2. **Verify the source.** Begin with closed runs or a stable prefix obtained through the recorder's coordination protocol. Verify sequence continuity, one run identity, linkage and each event using [the existing verifier](../aetheris_microbrains/evidence_snapshot.py). Compare the prefix with the retained producer checkpoint. Verify required blob references if the consumer requires their contents. An internally consistent chain without an independent checkpoint cannot establish that the tail is complete.
3. **Inspect without side effects.** Open SQLite read-only and verify the schema. Constructing the current `Index` may create tables or migrate columns. Keep that constructor off the inspection path. Compare `run_id`, `seq`, `kind`, `actor`, `ts` and `hash`. Derive every value from the verified event. Reject invalid or non-finite fields.
4. **Fence the destination.** Acquire the run maintenance lock respected by append, rollover and pruning. Recheck the file identity, checkpoint and authority. If those operations cannot share a lock or the source moved, release the job without writing. Do not hold a long-lived SQLite transaction while scanning the log.
5. **Insert only the missing row.** Use a short transaction with the existing composite primary key. Re-read inside the transaction. An exact existing row is an idempotent success. A conflicting row ends the job. A uniqueness race requires a fresh comparison. Never use `INSERT OR REPLACE` in the repair executor.
6. **Verify the effect.** Close the writer and open a fresh read-only handle. Re-run the exact consumer lookup, check unrelated rows against the protected projection and recheck the log checkpoint. Confirm no new log event was appended by repair. An index lookup alone cannot claim blob availability or application-level success without the corresponding consumer probe.
7. **Settle.** Commit a terminal outcome and notification in the autonomy store. If this step fails, the new worker repeats inspection. An already-correct row earns confirmation without another write.

The current append implementation flushes its file handle. Process interruption and power-loss durability are separate test classes. Record the observed durability mode. Where power-loss survival is required, use a host-owned durable checkpoint policy and verify it on the target filesystem before enabling that claim.

### What happens if restoration fails?

The local dispatcher automatically falls back to a bounded scan of a previously verified log prefix if that query permits stale data and the retention policy still covers it. It labels the response with its cutoff and generation. Otherwise it returns a typed unavailable result and isolates the affected projection. Ordinary recording continues where independent storage remains healthy. A recovery worker must not block unrelated checks, silently serve stale decisions or turn unavailable evidence into a positive completion result.

A repaired row derived from the verified log remains valid even when a new release is retired. Rollback changes the selected **implementation and permissions**. It does not erase the history of completed repairs. Any later inconsistency revokes present confidence and starts reconciliation from the current generation.

## 7. Persistent state, concurrency and scheduling

Use additive v3 tables alongside the [existing autonomy registry](../aetheris_microbrains/autonomy/store.py). Keep the Blackbox destination index separate. Store the minimum observations needed for reconciliation and independent replay.

| Table | Unique key or ordering | Responsibility |
|---|---|---|
| `v3_deliveries` | producer, epoch, offset | Source fingerprint, origin, expected effects, host cutoff and disposition |
| `v3_effects` | effect ID | Pinned destination, reserved event ID, source checkpoint and consumer predicate |
| `v3_attempts` | effect, fence, ordinal | Reservation, budget charge, strategy, deadline and terminal reason |
| `v3_observations` | observer, effect, stage, receipt ID | Immutable log, index and consumer observations, including conflicting arrivals |
| `v3_campaigns` | campaign ID | Immutable manifest, assignment rule, window, baseline, candidate and configuration |
| `v3_routes` | scope, generation | Active qualified profile, compatible fallback, probation limits and rollback state |
| `v3_outbox` | transition ID | Idempotent publication of committed transitions and revocations |

Retain attempt costs, reason codes, opaque source references, bounded typed metadata and digests. Avoid copying prompts, raw arguments, payloads, secrets or original diagnostics into the autonomy registry. Retention covers the longest open campaign, rollback horizon and redelivery window. Compact completed history into deduplication records only once all dependent campaigns and recovery windows close. If required evidence expires early, automatically withdraw the corresponding claim.

**Fencing across stores.** Checking an autonomy lease and then writing a different database leaves a race. Give the destination writer a per-run fencing record checked inside its transaction. The new owner must advance that fence before executing. A delayed worker from an older lease cannot commit once the destination has accepted the newer fence. Until that is available, restrict automatic repair to one serialized local maintenance service with a shared exclusive lock and closed runs. Treat inability to establish ownership as a terminal refusal.

**Scheduling.** Prefer active consumer failures over background drift scans. Deduplicate by effect and allocate resources by producer scope. Reserve a separate watchdog budget. Start with one write worker per run, at most three inspection attempts, one insertion per missing key and one independent verification pass with a single retry for transient reader loss. Cap an initial incident at 30 seconds and 1,000 inspected events from a trusted checkpoint. For longer histories, run bounded checkpoint-building jobs first. A partial scan cannot earn complete status.

**Lifecycle.** At startup reconcile expired leases and late results before new mutations. Use monotonic time for live deadlines, persistent host time and a boot identity for restart checks. Reject future observations and impossible timestamp order. A clock discontinuity ends probation without promotion. Every nonterminal state has a deadline and a machine successor. When the registry is unavailable, stop new managed writes and continue only the independent paths that were already permitted.

## 8. Close the automated qualification loop

The v2 [decision function](../aetheris_microbrains/autonomy/qualification.py) provides a useful starting point for deterministic rules. Its default evidence remains empty at the [sweep call site](../aetheris_microbrains/autonomy/discovery.py). V3 must generate evidence internally, reconcile it and update a real route within the established authority boundary.

### Freeze scope before observing outcomes

A release unit is one producer family, consumer contract, destination type, permitted effect class and compatible runtime build. A target that lacks a contract receives its own `unsupported` result. It cannot stall an unrelated qualified route. Two targets sharing a failed dependency are retired together. Global policy or observation integrity failures stop all affected writes.

The campaign compiler registers the full set of applicable targets, fault families, scoring functions, deterministic assignment seed, resource limits, minimum observation time, maximum elapsed time and fallback. It records source builds, dependency versions, policy and schema digests. A different target set, new runtime or changed oracle needs a new campaign. Immutable past results remain bound to their original context.

Generate receipts from host-controlled observations and authenticated local producers. The routing controller accepts a campaign reference and checks the ledger itself. It has no interface for an agent to submit arbitrary success totals. Missing, duplicate, stale, cross-generation or contradictory observations block promotion. Keep the evaluation reader and repair writer in separate processes with distinct store access.

### Four stages, each with a way out

| Stage | Machine-generated input | Success transition | Automatic failure or timeout |
|---|---|---|---|
| 1. Disposable fault tests | Frozen independent fixtures, v2 controls and deliberate faulty variants | Start shadow comparison | Disable that candidate variant |
| 2. Shadow | Unique physical deliveries or explicitly labeled replays, protected-field checks and independent read-back | Enable one bounded local canary if profile permits | Keep the prior route. Close as insufficient evidence when the window expires. |
| 3. Canary | A leased destination, verified preconditions and a consumer acknowledgment bound to actual output | Enter probation for the same scope | Fence new writes, use compatible fallback and record the reason |
| 4. Probation | Distinct live deliveries, follow-up observations, recovery cost and late regressions | Expand within the fixed scope or remain limited | Revert routing, preserve history and automatically retire the failed revision |

Use v2's 1,000 comparison records per applicable adapter, a 60-second canary ceiling and at least 100 distinct live batches spanning 24 hours as initial volume floors. Give each field stage a fixed seven-day maximum. An idle installation closes as `insufficient_volume`. It can continue the existing qualified behavior. A later closed cohort can launch a new campaign only under the target's budget. Synthetic runs can qualify a disposable profile but can never count as live time or real delivery.

### A stronger automatic decision

- **Compare against the simplest correct baseline.** For the index profile this is a deterministic missing-row reconciler, alongside the current observer-only path. A specialist receives deployment priority only if it beats the deterministic alternative under the same compute budget.
- **Test matched faults.** Snapshot once, run both arms on independent copies and use a third reader to verify the postcondition. Include no-fault cases, benign duplicates, writer interruption, missing blobs, conflicting rows, expired authority and unavailable storage. Group near-duplicate variants from one origin into a single independent unit.
- **Require useful improvement.** Initial pilot settings require at least 100 distinct held-out faults across at least three families, no unauthorized writes, no false success in the challenge set and no protected-field divergence. Freeze a meaningful effect threshold before execution. For a recovery-rate claim, start with a five-percentage-point minimum gain and a positive one-sided 95% lower bound on paired improvement at the independent cluster level. If clusters are too sparse for the chosen estimation method, automatically retain the baseline.
- **Keep deployment and measurement independent.** For routine repairs that already reach a ceiling, a separately registered cost experiment can target a 20% reduction in median recovery time with a prespecified noninferiority margin for correctness. Do not switch metrics after seeing results.
- **Count uncertainty honestly.** Missing follow-up receives no success credit. Report bounds under best and worst unresolved outcomes. One incremental win in 100 cannot satisfy the proposed five-point rule. Zero observed errors still leaves uncertainty outside the tested sample.
- **Confirm the actual effect.** The state `eligible` permits a conditional route transaction. Only a matching acknowledgment plus read-back can establish `serving`. A later failure supersedes the current claim. Counters do not retroactively change what was known at an earlier cutoff.

These defaults require evaluation on the target workload. Encode them in versioned host policy. Any change starts a fresh comparison under that policy.

## 9. What the microbrains learn

A learned strategy should earn its place where there is uncertainty or scheduling pressure. Rebuilding one known missing row has a deterministic solution. Do not spend model inference on it.

| Specialist | Input available before action | Output | Boundary |
|---|---|---|---|
| Fault prioritization | Backlog depth, age, prior incident classes and observed consumer impact | Which run to inspect first | Cannot defer mandatory watchdog work |
| Inspection planning | Checkpoint age, segment size and prior scan cost | Order and chunk size of permitted reads | Cannot reduce required coverage |
| Recovery strategy | Complete diagnosis and available profile actions | Order of independently legal attempts | Cannot issue a new kind of write |
| Cost prediction | Completed CPU, I/O, elapsed time and retry receipts | Predicted work under the current budget | Cannot raise limits |
| Drift monitoring | Late reversals, disagreement rate and missing source windows | Trigger requalification or disable learned ordering | Cannot certify its own success |

Start with fixed priorities, then evaluate specialist rankings in shadow using [the existing fleet lifecycle](FLEET_EVALUATION.md). Labels come from the independent consumer observation after follow-up. Unresolved outcomes stay censored. Do not treat a model's prediction, a successful command exit, the controller's previous verdict or silence after deployment as truth. Revert to deterministic ordering whenever the model is unavailable, its cohort changes or its evaluation expires.

Collect operational metrics per destination. Separate source coverage, comparison coverage, actual delivery, confirmed recovery, duplicate effects, false recovery, late recurrence, unavailable time, intervention cost and time to terminal disposition. Track how many cases close without mutating anything. A worker that always isolates would meet a narrow safety property and fail the recovery and continuity gates.

## 10. Unattended operation

The proposed service is launched by the existing host runtime or its service manager for a provisioned local destination. The source supplies runtime identity and storage handles. No per-incident configuration is required. A missing optional integration returns a capability status and leaves unrelated scopes operational.

Proposed commands support reproducible CI and automation.

```sh
aetheris autonomy reconcile --once --json
aetheris autonomy campaign --once --json
aetheris autonomy supervisor-v3 --json
aetheris autonomy replay-effect --id EFFECT_ID --offline
```

`reconcile` scans admitted work, reserves actions and settles observed outcomes. `campaign` evaluates only ledger-bound evidence. `supervisor-v3` runs discovery, reconciliation, qualification, dispatch and watchdog coordination continuously. `replay-effect` recomputes classifications without mutating a destination. None of these commands should accept an interactive approval, free-form repair program or file of pass counts.

Example terminal message for the interrupted index fixture:

```json
{
  "scope": "blackbox.events-index/v1",
  "effect": "effect-81",
  "observation": "verified_log_event_missing_index_row",
  "action": "insert_missing_index_row",
  "result": "recovered",
  "consumer_readback": "exact",
  "additional_log_entries": 0,
  "upstream_retries": 0,
  "campaign_credit": "synthetic_only",
  "routing": "unchanged"
}
```

Events and metrics are machine-consumable. The runtime has no `awaiting_review` state. A persistent ambiguity closes the effect as unknown or isolated. New independently established facts can trigger a linked successor. Repeated notifications and expired timers alone cannot replenish an incident's budget.

## 11. Delivery plan

Engineering estimates assume one runtime engineer, the current local Python and SQLite stack, and available CI on Windows and Linux. Observation windows are additional elapsed time. All runtime entry and exit decisions are automatic.

| Order | Work | Indicative effort | Executable exit criterion |
|---|---|---|---|
| 1 | Admission and delivery receipts | 1–2 weeks | Replaying the same producer batch yields distinct attempt records, one logical delivery and no duplicate field credit. A failing sink earns zero confirmed deliveries. |
| 2 | Closed-run index recovery | 1–2 weeks | A real index omission is restored with unchanged log bytes and exact consumer read-back. An existing conflict is never overwritten. |
| 3 | Crash recovery, destination fencing and automatic degradation | 2 weeks | Every injected interruption converges to confirmed, restored, degraded or isolated under bounded storage and clock assumptions. |
| 4 | Campaign collector and per-scope router | 2 weeks | Cross-target evidence, future timestamps, incomplete source ranges and a 1/100 gain cannot promote. A clean positive control reaches a real disposable consumer. |
| 5 | Controlled field operation | 1–2 weeks plus observation | A supported local cohort proceeds or expires independently. No field evidence is manufactured to keep a campaign moving. |
| 6 | Optional specialist scheduling | Evidence dependent | On a held-out workload a specialist beats deterministic scheduling under the frozen rule or remains disabled. |

### Mandatory fault-injection matrix

| Fault or control | Required machine outcome |
|---|---|
| Healthy recorded event with complete matching index | Confirm once, zero repair writes |
| Projection matched but recorder failed before append | Zero delivery credit. Unknown or confirmed absence according to the host checkpoint |
| Log append succeeded and index insert failed | Insert one missing row after source verification |
| Crash after insert before settlement | Read existing row, record confirmation, zero extra writes |
| Same content at two independent producer offsets | Preserve both logical deliveries |
| Same delivery ID with different content | Quarantine scope and block deployment credit |
| Partial fan-out with one dropped child | Parent remains incomplete. Recover only the identifiable missing effect |
| Equal event counts with one conflicting index hash | Quarantine. Count equality cannot overrule the mismatch |
| Log rotated, pruned, incomplete or checkpoint unavailable | Stop writes. No positive repair claim |
| Consumer does not acknowledge, or clock jumps backward | End probation, restore a compatible route or isolate |
| Unrelated unsupported target appears during qualification | Close that scope only. Preserve qualified independent consumers |
| Ranker unavailable, networking disabled and no interactive terminal | Deterministic path completes without a prompt |

Model the worker and destination transitions separately from the numerical repair checks. Add a bounded state model alongside [the existing specifications](../spec/ArbiterRecovery.tla) with two writers, one observer, duplicate deliveries, expiry and crash boundaries. Verify stale-writer exclusion, scope isolation, budget conservation, no mutation on conflict and eventual terminal disposition under explicit progress assumptions. Include traces reaching both successful repair and successful no-op. Use the [assurance evidence approach](ASSURANCE.md) to publish exact model scope and execution results.

### First implementation milestone

Start with the three experimentally observed failure modes. Deliver a disposable, offline run that generates a source batch, replays it, drops an acknowledgment, interrupts one index write and introduces a conflicting row in a separate run. Let the supervisor discover all expected work, repair the single safe omission, preserve the conflict, prove the result through an independent query and close every job.

**Acceptance requires one recovered omission, zero repeated upstream actions, zero overwrites of conflicting evidence, zero live credits from synthetic runs and zero human interventions.** That is the smallest credible demonstration that the next Microbrains agent can rely on a repaired outcome.
