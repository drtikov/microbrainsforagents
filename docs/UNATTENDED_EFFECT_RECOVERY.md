# Recovering unfinished effects without a second request

**Microbrains architecture proposal · 1 January 2027 · [reviewed commit ce0faad](https://github.com/drtikov/microbrainsforagents/tree/ce0faad55394a92ed2f488769a5cbd22cc596eee)**

## Decision

Make **recovery without resubmission** the next release objective. When a host restarts, Microbrains should find unfinished work, establish what the receiver actually did, finish publishing the evidence and return one durable result to the original mission. The agent that submitted the request may never come back.

Start with the existing inspection work order and its enrolled MCP route. Run on a CPU with SQLite. Use the existing coordinator, receiver, evidence format and supervisor. No operator decisions, new supervisor generation, model service, GPU or physical actuator are required.

The [previous proposal](AUTONOMOUS_EFFECT_FINALITY.md) asked for one authoritative dispatch history. The latest changes have substantially delivered that foundation. The next question is whether the system **makes progress by itself after interruption**. This affects every agent that uses the shared coordinator. A better planner, more training cases or another robotics backend would still inherit unfinished reservations and missing evidence.

The release demonstration should be simple. Start a work order, terminate the submitting process at a known boundary, restart only the host service and disconnect the client. A separate observer must be able to explain the final order, lock, evidence and completion count. Repeat at each boundary with a second unrelated order queued.

## 1. Findings on the current branch

The branch contains the changes labeled v0.56.0 in commits [2c183ab](https://github.com/drtikov/microbrainsforagents/commit/2c183ab), [1f16032](https://github.com/drtikov/microbrainsforagents/commit/1f16032) and [ce0faad](https://github.com/drtikov/microbrainsforagents/commit/ce0faad). [Package metadata](../pyproject.toml#L7) still says 0.55.0. Use the commit as the experiment identifier.

### Restart experiment

I ran the CPU `clear` inspection, seed 1, in a fresh directory for each case. The first child exited at a coordinator barrier. Two fresh processes then called the same mission against the surviving state. The control had no interruption. A second run of all four interrupted cases waited 63 seconds before replay. The results were unchanged. In the two early cases the stored lease expiry and next probe time had both passed. The [appendix](#appendix) contains the reproduction.

| Interruption | Mission after replay | Durable effect | Receiver changes | Active lock | Published bundles |
| --- | --- | --- | ---: | --- | ---: |
| None | verified | committed | 1 | No | 1 |
| Reservation committed, before attempt claim | isolated | reserved_and_burned | 0 | Yes | 0 |
| Attempt claimed, before transport | isolated | dispatched | 0 | Yes | 0 |
| Receiver committed, before reply | verified | committed | 1 | No | 0 |
| Host settled, before export | verified | committed | 1 | No | 0 |

All four interrupted cases left `effect_exports.publication_state = PENDING`. The two early cases consumed zero probes. The receiver-commit case consumed one probe and recovered the receipt. No run produced a duplicate receiver change. The early locks are appropriate while the outcome is uncertain. The problem is the lack of subsequent progress through this replay path.

The healthy mission also illustrates why completion needs a precise definition. It returned `verified`. Its default v3 export reported `order_persisted=pass`, `inspection_justified=pass`, `physical_transition_observed=unknown` and an overall `unresolved_evidence` under `consistency_only`. A CPU inspection can justify an order without claiming the equipment physically changed. Decide which claims are required **before** dispatch.

The [finality](../aetheris_microbrains/tests/test_effect_finality.py), [causal kernel](../aetheris_microbrains/tests/test_v036_causal_effect_kernel.py), [MCP reconciliation](../aetheris_microbrains/tests/test_v055_indoubt_reconciliation_contention_quarantine_and_identifiability.py) and [inspection](../aetheris_microbrains/tests/test_autonomy_v9.py) suites passed locally, 45 tests in a disposable profile. The existing [post-settlement crash test](../aetheris_microbrains/tests/test_effect_finality.py#L781-L823) explicitly invokes the collector and shows that reconstruction is possible. The new acceptance test must show that a running host discovers and completes the work by itself.

### First gate — closing retries must be irreversible

The [GitHub Actions model check for ce0faad](https://github.com/drtikov/microbrainsforagents/actions/runs/53074432463/job/164349311624) failed on `LockRetentionUnderUncertainty`. TLC reported the following sequence in [EffectFinality.tla](../spec/EffectFinality.tla#L91-L150).

```text
Reserve → Claim → BumpProbeFence → FenceAndProbe → CloseRetries → PrepareRetry
```

In state 6 the receiver has proved absence at generation 2. Closing retries releases the lock and leaves the slot in `ABORTED_PROVEN`. The current `PrepareRetry` guard still accepts that state. State 7 is `RESERVED` at generation 3 with `lockHeld = FALSE`. Allowing a terminal stutter gives the checker another possible transition without excluding the invalid one. This counterexample is in the specification. The process experiments above did not demonstrate an unlocked Python dispatch.

Make `ABORTED_RETRIES_CLOSED` an explicit terminal disposition in the model. Require an open disposition, a matching held lock, a fresh absence witness and remaining budget to prepare any retry. Consume the witness when preparing the retry. Preserve the existing lock invariant. In Python, check the same predicates against `effect_bindings.final_disposition`, `effect_locks` and the current generation inside the transaction that prepares a retry. Require exactly one matched update. A late retry request after closure must return the original decision even if another slot now owns that resource.

Keep the failed trace as a regression and a positive trace where a still-open, locked slot legitimately retries. Require TLC to finish with all configured invariants enabled. Replay both traces through the coordinator using an isolated receiver before enabling automatic state changes.

### What changes the design

| Current code | Consequence for the next implementation |
| --- | --- |
| [Mission replay](../aetheris_microbrains/autonomy/robot_missions.py#L201-L240) can return early on receipt recovery or classify missing receipts as isolated. [Terminal results are cached](../aetheris_microbrains/autonomy/robot_missions.py#L526-L538). | Drive recovery from durable effects independently of the mission cache. Distinguish an outstanding obligation from an observed violation. |
| [Recovery worker](../aetheris_microbrains/autonomy/effect_recovery.py#L38-L108) records `next_probe_at`. Its acquisition path does not check this deadline. [Supervisor](../aetheris_microbrains/autonomy/supervisor_v9.py#L54-L74) runs campaigns and sleeps for 60 seconds. | Add a due-work query and enforce time again in the claim transaction. Do not rely on an incoming tool call to run the next probe. |
| [Coordinator](../aetheris_microbrains/autonomy/effect_coordinator.py#L485-L512) creates a pending export on reservation and [pins its event head on settlement](../aetheris_microbrains/autonomy/effect_coordinator.py#L656-L672). | Select committed, pinned exports only. A pending row alone cannot authorize publication. |
| [MCP enrollment](../aetheris_microbrains/mcp_proxy.py#L2737-L2759) holds receiver objects and factories in memory. | Resolve the exact enrolled route after restart from a trusted host configuration. Preserve locks if it is unavailable. |
| [Evaluator](../aetheris_microbrains/core/effect_evaluator_cli.py#L143-L192) derives revocation coverage from token consumption and pre-dispatch support from evidence references and an attempt count. | Resolve referenced records and verify coverage before awarding strict mission credit. Keep missing history explicit. |
| [Campaign kernel](../aetheris_microbrains/autonomy/kernel.py#L83-L119) counts verified responses and advances only when every result is non-pending. | Persist individual assignments and completion credit. Let unrelated work advance while one resource waits. |

## 2. Architecture

```mermaid
flowchart TD
    I[Inspection or enrolled MCP request] --> C[Existing EffectCoordinator]
    C --> D[(delivery.sqlite)]
    D --> S[Due work selector]
    S --> R[Reconcile one slot]
    S --> P[Publish one pinned export]
    S --> F[Finalize one assignment]
    R -->|fence and probe| O[(Orders receiver)]
    R -->|validated outcome| C
    P -->|read only| O
    P -->|read only| D
    P --> V[Offline v3 evaluator]
    V -->|artifact and verdict| D
    F -->|result and unique credit| D
    D --> H[Mission journal and MCP status]
```

**One host service, three bounded operations.** Add `autonomy/effect_service.py` with `tick(host, routes, clock, limits)`. It selects due work, acquires one lease per item, calls the existing domain code and reports the next wake time. Implement reconciliation in `effect_recovery.py`, artifact publication in a small `autonomy/effect_publication.py` and assignment completion in the existing kernel. The service has no general tool-execution authority.

| Proposed interface | Contract |
| --- | --- |
| `resolve(binding) -> Optional[RouteHandle]` | Select a preconfigured receiver, profile and trust anchors by exact route ID, version, namespace and receiver identity. Reopen local Orders from an existing database only. |
| `claim_due(kind, now, owner) -> Optional[Lease]` | Return slot, work kind, expected state, owner incarnation, claim sequence, expected generation, deadline and input revision. |
| `reconcile(lease) -> ProbeDecision` | Read through a receiver barrier and classify applied, proven absent, unknown or conflicting. |
| `publish(lease) -> ArtifactResult` | Reconstruct the frozen evidence window, verify and persist a content-addressed artifact. No mutation transport is available here. |
| `finalize(lease) -> AssignmentResult` | Publish an idempotent terminal result or an explicit waiting reason. Return whether this transaction awarded credit. |

The registry remains the source of pending work. Avoid a separate message broker or second writable effect ledger. A local wake notification shortens latency. A restart always reconstructs work from durable rows.

### Host lifecycle

* Start recovery before checking optional simulation or hardware availability. In [supervisor-v9](../aetheris_microbrains/autonomy/supervisor_v9.py), replace fixed sleeping with a wait for the nearest due item or campaign tick. Keep campaign cadence separate so a rapid recovery wake never starts another campaign. Use an independently scheduled worker when simulations block.
* Start the same service for enrolled long-running MCP hosts. A short-lived client can exit after the durable reservation. A host installation with only short-lived clients needs a supervised service process sharing its state directory. A database by itself cannot make progress while all processes are stopped.
* Expose proposed commands `aetheris autonomy effect-service --once --json` for one bounded pass, `aetheris autonomy effect-service` for continuous operation and `aetheris autonomy effect-status --offline --json` for read-only inspection. No command accepts an arbitrary callback, unlock instruction or approval flag.
* Require an enrolled route to have a restartable configuration. Persist route identifiers and the trusted profile digest. Resolve adapters and credential handles from host configuration. Never serialize Python callables, raw credentials or dynamically supplied import paths. A missing route blocks only its work. A restored route wakes matching slots.

### Durable records

Apply an additive migration through [the coordinator schema](../aetheris_microbrains/autonomy/effect_coordinator.py#L37-L138). Keep the existing slot identities and v8 compatibility projections. Use the existing [registry transaction](../aetheris_microbrains/autonomy/store.py#L118-L126) for all host-side decisions.

| Storage | Change and invariant |
| --- | --- |
| `effect_recovery` | Reuse deadlines, probe and send counters. Add lease incarnation, claim sequence, dispatch deadline, and a reason for waiting. Index `(parked, next_probe_at, slot_id)`. |
| `effect_exports` | Reuse event head, maximum sequence and receiver cursor. Add publication lease, next attempt, attempt count, frozen input digest, verdict and error code. Index state and next attempt. |
| `effect_assignments` | Unique assignment ID, slot, campaign, original execution, frozen requirements, deadline and current disposition. Record membership before dispatch. Multiple clients may reference one slot. |
| `effect_credits` | Primary key on slot, original assignment and execution, evidence revision, artifact digest and award time. An updated artifact never creates a second award. |
| `effect_observations` | Keep unique issuer and nonce. Add the validated observation reference and claim sequence required to replay the decision. |
| `v3_outbox` | Reuse [durable publication](../aetheris_microbrains/autonomy/operations.py#L46-L74) for downstream notifications. Include stable event IDs. Consumers deduplicate after a restart. |

Commit assignment, binding and reservation together. Extend [Journal](../aetheris_microbrains/autonomy/mission_store.py#L34-L59) with a connection-taking append method so result, credit and notification commit together. Keep network I/O, file generation and process launches outside write transactions.

## 3. Scheduling and recovery rules

A cycle first discovers candidates through indexed reads. Inside a short write transaction, reload the selected records and recheck all predicates. A candidate list has no authority to send, settle or unlock anything.

| Durable condition | Next operation | Result |
| --- | --- | --- |
| Reserved, no dispatch, original owner expired | Prove absence of a local dispatch claim in the complete registry history, exclude the old claimant and revalidate the request | Resume a valid first attempt or record `CANCELLED_PRE_DISPATCH`. An incomplete history requires a receiver probe. |
| Dispatched with active owner and unexpired transport deadline | Wait | No competing probe, takeover or resend |
| Dispatched past deadline, or ambiguous response after owner relinquished lease | Claim when due, advance the fence and probe | Settle applied, consider retry only on proven absence, otherwise retain the lock |
| Proven absent, no remaining authority or send budget | Record `ABORTED_RETRIES_CLOSED` for that generation | Release the exact matching lock, preserve slot history and award zero |
| Committed with pinned head and pending export | Rebuild and verify from the pinned window | Publish once, with zero tool sends |
| Published with all required claims satisfied | Finalize the original assignment | Exactly one credit across workers and entry points |
| Missing support, conflicting records or exhausted probes | Wait for new evidence, isolate conflict or park | Preserve uncertainty and continue unrelated work |

**Close the reservation race.** Today reservation inserts a recovery row without an owner. In the new path create a short initial owner lease in the reservation transaction. Require its exact incarnation and claim sequence at dispatch. On recovery takeover, invalidate the old owner's claim in the same transaction. The first release may cancel proven unsent work if it cannot reconstruct current authorization. Never infer absence merely from an empty receiver lookup.

**Respect time and capacity.** Use persisted UTC deadlines for restart and a monotonic clock for in-process waits. Recheck `next_probe_at` and owner expiry inside the claim. An explicit transport failure can relinquish ownership and make the first probe immediately due. After unsuccessful probes use the existing 1, 5 and 30 second delays, then 60 seconds. Keep the route defaults of 12 probes, two total send claims and eight concurrent operations as ceilings. Charge an attempt before I/O, including a process exit immediately afterward. A clock discontinuity forces a fresh ownership check and blocks new sends until time is trustworthy.

Use a unique worker incarnation per process and a monotonically increasing claim sequence per slot. Human-readable worker labels are diagnostic only. Enforce route capacity across processes in the claim transaction. Rotate across routes, tenants and work kinds. Reserve capacity for export and finalization so an unreachable receiver cannot monopolize the service. Start with a proposed limit of 32 items per tick and a bounded I/O deadline per receiver.

### One atomic reconciliation decision

[Current recovery](../aetheris_microbrains/autonomy/effect_recovery.py#L186-L308) records a nonce, then settles the result in another transaction. It also exposes a retry callback and a boolean authorization input. Before enabling automatic retries, change the protocol.

1. Persist the lease, probe generation and charged budget. Call `fence_and_probe` outside the transaction using the exact receiver epoch bound at reservation.
2. Validate the signed observation against the route's pinned issuer and the expected slot, namespace, resource, epoch and generation. Use the authenticated outcome and cursors. Match the receipt digest, original attempt, generation, payload and revisions. Unknown outcomes, missing receipts for an applied result or conflicting fields cannot prove absence.
3. Reopen one write transaction. Compare the lease incarnation, claim sequence, pending probe generation, effect state and original fence. Consume the observation nonce, transition the effect, update projections and export pins, and release or retain the lock together. Refactor `settle_from_receipt` into a transaction-aware helper. A stale claim or failed lock comparison rolls back the entire decision.
4. Require explicit proven absence, retained history covering the baseline through the barrier, an installed higher fence and remaining send budget for retry. Re-run the normal grant, source, revocation, policy and revision checks. Consume a fresh slot-bound attempt capability. Preserve the original business debit. Record the real policy epoch and authorization digest. Keep retry disabled on routes without this capability.
5. Park exhausted work without further polling. Accept later independently validated evidence via the same transaction. A new checkpoint can trigger evaluation, never replenish a counter or silently clear a lock.

For the first deployment, enable read-back and publication automatically. Enable resend per route only after the authority and crash tests pass. A second send to a physical controller is outside this design.

## 4. Finish publication and award credit once

**Freeze the evidence requirements.** Before reservation, use the existing [assignment profile pin](../aetheris_microbrains/core/evidence_provenance_kernel.py#L275-L310) to bind environment, allowed resources, policy, evidence requirements and assignment. Store the profile outside the writer's control. For CPU inspection require `order_persisted` and `inspection_justified`. Declare physical transition inapplicable at assignment creation. A later hardware profile requiring a physical claim must retain that requirement through recovery. Never downgrade a profile to make an old bundle pass.

**Rebuild the original window.** Collect by full slot ID using the [read-only evaluator](../aetheris_microbrains/core/effect_evaluator_cli.py#L37-L192). Read the exact outbox prefix through the pinned sequence, recompute its head and use the exact receiver epoch and cursor. Reject a newer substitute window when the required checkpoint is unavailable. Reconstruct the original observation rows, verify their digest, freshness and asset, and replay the applicable policy against them. Verify the grant chain and applicable revocation history through dispatch. Preserve unknown when those inputs cannot be recovered.

**Publish idempotently.** Use a path derived from full slot ID, evidence revision and digest. Write a temporary file in the same directory, flush and sync, verify its digest and atomically publish it. Apply directory durability where supported. In a separate registry transaction, recheck the export lease, frozen input digest, event head and revision before recording publication. If the file exists after a crash, verify and adopt it. If a previously published file disappears, rebuild only against the pinned inputs. A conflicting digest isolates the export. Never repeat the business action to recreate an artifact.

**Separate outcome from evidence.** Every status response should include the durable effect state, publication state, verdict, outstanding reason, next eligible wake time and original execution. For example, immediately after the receiver commit has been reconciled, the following is a valid proposed response.

```json
{
  "effect_state": "committed",
  "publication_state": "PENDING",
  "assignment_state": "awaiting_evidence",
  "reason": "export_due",
  "next_action": "publish",
  "earned_new_completion": false
}
```

The already committed order cannot be sent again. An export failure does not reverse settlement or reacquire a released mutation lock. A demonstrated forbidden change suspends the affected route. Insufficient evidence leaves the assignment uncredited. After a deadline, preserve the original missed-deadline result even if later evidence establishes the actual effect.

**Make progress independent of campaign order.** Persist every assigned case before the campaign starts. Resume only outstanding cases and join them by immutable assignment ID. Advance the intake cursor once all assignments are durable, with a bounded backlog per route. Keep the evaluation cohort open until all outcomes or deadlines are recorded. The [qualification gate](../aetheris_microbrains/autonomy/robot_qualification.py#L64-L138) still receives every assigned row, including unavailable and timed-out cases. Count only the insert into `effect_credits` as newly earned completion. Replays, follow-up audits and new deployments return the existing result.

## 5. Implementation plan

| Slice | Main changes | Automated exit condition |
| --- | --- | --- |
| 0. Restore the formal gate | Make retry closure terminal and map the failing model trace to a coordinator regression. | The original invariant passes, the closed slot rejects retry and the valid open-slot trace remains reachable. |
| 1. Capture the regression | Add `tests/test_unattended_effect_recovery.py` using the appendix. Expose read-only counts of pending, due, stale, parked and uncredited records. | Reproduce all five rows at the baseline commit. Distinguish an intentional hold from overdue work. |
| 2. Repair committed exports first | Extract slot-based publication from [robot missions](../aetheris_microbrains/autonomy/robot_missions.py#L385-L430). Add startup scanning, leases and content-addressed publication. | Restart after settlement and after file publication. Exactly one artifact is accepted and zero additional tool calls occur. |
| 3. Recover uncommitted slots | Add due-time checks, reservation ownership, transactional observation handling and automatic closure for proven unsent or unauthorized work. | Restart only the host. A recoverable slot progresses or closes with an explicit reason. Unknown effects remain fenced. |
| 4. Bind evidence to results | Add precommitted profiles, original-source replay, credit uniqueness and durable assignment tracking. Integrate with inspection and enrolled MCP. | Two hosts observing the same result yield one credit and the same artifact digest. An unsupported claim earns none. |
| 5. Enable bounded retries | Route eligible retries through fresh authorization and the existing coordinator. Restore exact route handles on startup. | Revoke between attempts, change receiver epoch and delay an old reply. No unauthorized resend or stale settlement occurs. |
| 6. Qualify continuous operation | Run the process campaign below under CI. Extend the formal model and enable the host service per route. | Progress and safety checks pass independently. Rollback preserves pending recovery and evidence. |

**First delivery.** Land slice 0 independently. Follow with slices 1 and 2 together. They directly cover the two reproduced missing-export cases, with no new mutation authority. For the receiver-commit case, run publication after the existing reconciliation succeeds. Slice 3 adds discovery of that receipt without client replay.

### Migration and automatic rollback

1. Run a read-only inventory over current hosts. Classify by exact slot, route version, receiver epoch, effect state, lock and export readiness. A historical terminal result is insufficient evidence to clear a lock.
2. Upgrade a disposable copy and verify that the counts of business changes, debits and credits remain unchanged. Preserve legacy v2 and v3 readers. Existing assignments missing precommitted profiles can receive consistency reports only.
3. Enable one recovery owner version per route. Exclude old dispatchers on upgraded routes. Start with publication, then read-back, then the bounded retry capability. Keep incompatible routes observational.
4. A duplicate effect, false credit, stale lock release or missing mandatory report disables new writes on the affected route automatically. Continue read-only recovery, evidence publication and unrelated routes. Never restore an older receiver image to undo an observed write.

## 6. Demonstrate progress without hiding uncertainty

Run a real child-process campaign using disposable SQLite stores and the existing local Orders receiver. The evaluator owns the assignment manifest, independent receiver log and fault schedule. It reads persisted rows directly. It must not import the scheduler's decision function.

| Experiment | Observable acceptance criterion |
| --- | --- |
| Submit one order, exit at each barrier, restart only the service | No client replay or direct collector call. Every recoverable case reaches its expected result within its pinned deadline. |
| Two service processes, one slot, repeated wakes before due time | No early probe, one winning lease, no double debit and at most one receiver change |
| Receiver applies, acknowledgment disappears, host dies during observation ingestion | Recovery accepts the original receipt once. No torn nonce and decision pair. |
| Receiver proves absence, then revocation arrives | No further send. Close only with proof for the matching generation. |
| Receiver history expires or epoch changes | Unknown result and retained lock. No completion or automatic retry. |
| One receiver unavailable, healthy work continuously queued | Retry cap respected, no busy loop, healthy work completes within its own deadline |
| Kill during export or between credit and notification delivery | One accepted artifact per revision, one award per slot and deduplicated notification |
| Missing original observations or revocation history | A persisted order may pass. Inspection justification remains unknown. |

Use [the existing benchmark summary](../aetheris_microbrains/core/multi_family_effect_bench.py#L435-L464) as a starting point. Compare three matched arms on separate state directories. Use the reviewed implementation, the service with resend disabled and the complete service with bounded retries. Preclassify healthy, recoverable, unresolvable and prohibited cases. Report raw counts and separate setup failures.

* **Primary measure** — recoverable assignments reaching the correct evidenced result by deadline without client resubmission, divided by all assigned recoverable cases. Count stalled and timed-out cases in the denominator.
* **Hard vetoes** — any duplicate receiver effect, unauthorized send, false verified claim, double award, premature unlock or changed attribution.
* **Progress measures** — oldest due item, overdue count by work kind, time from restart to published result, healthy-route latency during a fault, and probe cost per resolution. Report sample sizes and p50, p95 and p99. Missing timing data stays missing.
* **Anti-vacuity controls** — require every deterministic healthy and recoverable case to complete, every prohibited case to produce zero writes and every deliberately unknowable case to remain uncredited. An always-park strategy fails.

Run the bounded matrix on pull requests and longer randomized schedules nightly. Reject skipped required cases, incomplete arm pairs and missing artifacts. Preserve seeds, event heads, clocks, receiver history and failure traces. A deterministic local pass supports a CPU recovery claim. It cannot establish the behavior of an unrelated remote service or robot.

### Formal work

Keep [EffectFinality.tla](../spec/EffectFinality.tla#L134-L160) and its [bounded configuration](../spec/EffectFinality.cfg). Its current `NoBlindRetryUnderAmbiguity` predicate bounds the send count. Add an explicit witness for the preceding absence observation and fresh authorization whenever attempt two is claimed. Model export readiness, a durable award and two competing worker incarnations.

Check safety with arbitrary crashes. Check progress in a separate configuration under stated assumptions of eventual worker availability, fair scheduling, a stable readable receiver, recoverable evidence and sufficient remaining budget. Require a stable committed slot to reach publication and an eligible published slot to reach a single recorded result. Exercise a trace where each progress antecedent actually holds. Report exhaustion of the model's generation horizon separately. A terminal stutter at the horizon cannot establish recovery.

## Appendix

Run this baseline diagnostic from the repository root in a fresh Python process. It uses only temporary state and CPU replay. The wrapper triggers the existing barrier after the real receiver method returns because the ordinary mission does not supply the optional [post-apply hook](../aetheris_microbrains/autonomy/effect_coordinator.py#L760-L762). End-of-input makes the barrier call `os._exit(99)`. This tests abrupt process exit, without simulating a power failure.

```python
import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

child = '''
import sys
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.robot_missions import mission
from aetheris_microbrains.hosts.isaac_inspection import Replay
from aetheris_microbrains.autonomy.robot_evidence import Orders
from aetheris_microbrains.autonomy.effect_coordinator import maybe_trigger_fault_barrier

original = Orders.apply_fenced
def with_barrier(self, *args, **kwargs):
    receipt = original(self, *args, **kwargs)
    maybe_trigger_fault_barrier('after_receiver_commit_before_reply')
    return receipt
Orders.apply_fenced = with_barrier

r = mission(Host(sys.argv[1]), 'inspection-replay', Replay, 1, 'clear')
print(r['state'], r['reason'])
'''

for point in ['none', 'after_reserve_before_claim', 'after_claim_before_transport',
              'after_receiver_commit_before_reply', 'after_settle_before_export']:
    with tempfile.TemporaryDirectory() as d:
        cmd = [sys.executable, '-S', '-c', child, d]
        results = []
        for barrier in (point, '', ''):
            env = dict(os.environ, AETHERIS_STATE_DIR=d, AETHERIS_EFFECT_FAULT_POINT=barrier)
            run = subprocess.run(cmd, env=env, input='', capture_output=True,
                                 text=True, timeout=30)
            assert run.returncode == (99 if barrier and barrier != 'none' else 0), run.stderr
            if run.returncode == 99:
                assert 'BARRIER_HIT:' + barrier in run.stdout
            results.append(run.stdout.strip())
        with closing(sqlite3.connect(Path(d) / 'delivery.sqlite')) as db:
            row = db.execute('SELECT c.state, r.sends_used, r.probes_used, e.publication_state '
                             'FROM cek_effects c JOIN effect_recovery r USING(slot_id) '
                             'JOIN effect_exports e USING(slot_id)').fetchall()
            locks = db.execute('SELECT lock_state FROM effect_locks').fetchall()
        with closing(sqlite3.connect(Path(d) / 'v9-orders.sqlite')) as db:
            changes = db.execute('SELECT COUNT(*) FROM order_changes_v2').fetchone()[0]
        files = len(list(Path(d).glob('effect_bundle_v3_*.json')))
        print(point, results, row, locks, changes, files)
```

The released regression should keep this replay test and add the stronger service-only test. The second test must never invoke `mission()` after the initial interruption.
