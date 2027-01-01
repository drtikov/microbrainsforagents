# Autonomous effect finality for Microbrains

**Architecture proposal · 1 January 2027 · reviewed [0.55.0 at 019a34f](https://github.com/drtikov/microbrainsforagents/tree/019a34fd6e9238b4b4665d893b82e4642e7e85cc)**

## Decision

Make Microbrains able to answer one question after any interruption. **Did this authorized operation change the intended resource exactly once within the observed history, and what can the agent safely do next?**

Start with a single operation, closing an inspection work order. Route the existing CPU inspection pilot and one Model Context Protocol (MCP) tool through the same durable decision and recovery path. Require a receiver record, a matching dispatch history and independently replayable evidence before awarding completion. Keep uncertain work fenced while unrelated missions continue. No operator approval, new autonomy version, GPU or model service is required.

This narrows the [previous roadmap](AUTONOMOUS_EFFECT_VERIFICATION.md) to a specific integration problem visible in the current release. The first deliverable is a regression test and a corrected decision about what the exported evidence supports. The last deliverable is an unattended recovery experiment using two entry points and one real, persistent test receiver.

| Investment | What it would establish | Priority |
| --- | --- | --- |
| Connect authorization, execution and receiver history | Every recovery decision and benchmark label has a traceable basis across both paths | First. A discrepancy is reproducible today. |
| Train better recovery policies | A policy can choose a better next observation or action | Next. Training on ambiguous completion labels would reward some unverified outcomes. |
| Expand simulator and hardware coverage | More realistic observations and timing | Follow the evidence contract. A new sensor cannot resolve missing dispatch records. |
| Add more domains or tool adapters | Broader integration coverage | Defer until a second entry point passes the same fault tests without its own retry algorithm. |

The intended result is **one accepted business transition per slot on a cooperating receiver**. Network requests can be delivered more than once. A receiver without durable deduplication, fencing and authoritative reads gets a weaker outcome and no automatic resend under this contract.

## 1. What the current repository actually does

### A reproducible disagreement

I ran four isolated CPU missions on the reviewed commit. Each used a fresh host and state directory. The [reproduction](#appendix--reproduce-the-baseline) reads the databases after the normal mission function returns.

| Replay case and seed | Mission | Registry effect | Receiver change log | Entire causal outbox event sequence | Export verifier |
| --- | --- | --- | --- | --- | --- |
| `clear` 1 | verified | settled | one INSERT | reserved_and_burned | verified |
| `glare` 2 | verified | settled | one INSERT | reserved_and_burned | verified |
| `lost_ack` 22 | verified | settled | one INSERT | reserved_and_burned | verified |
| `revoked` 3 | abstained | empty | empty | empty | no bundle |

The order insert is real in the local SQLite receiver. In all three positive runs the causal outbox has no dispatch or commit event. The verifier reports `verified_multi_modal` for the physical witness and `unverified_claim_only` for authority. I supplied the bundle's own digest to test internal consistency, with outbox and physical checks requested. That experiment establishes neither external provenance nor a physical change to a pump. These four selected cases expose a contract gap. They do not estimate its frequency.

The [push CI run](https://github.com/drtikov/microbrainsforagents/actions/runs/53061853780) succeeded. The three targeted suites linked below passed locally in a disposable home and state directory, 26 tests in total. The first run encountered two Windows home-directory permission errors during platform checks. This review did not rerun full nightly assurance.

### Why these results coexist

| Code path | Current behavior | Implementation consequence |
| --- | --- | --- |
| [Inspection settlement](../aetheris_microbrains/autonomy/robot_missions.py#L190-L331) | Calls `reserve_and_burn` in a separate database, then uses `dispatcher.send` for the order. The reservation result does not select the send path. | One state machine must own permission to send. A denied or unresolved reservation must change control flow. |
| [Effects](../aetheris_microbrains/autonomy/effect_store.py#L164-L245) and [dispatcher](../aetheris_microbrains/autonomy/secure_dispatch.py#L36-L79) | Check grants, debit budgets, look up receipts and allow a bounded deduplicated resend. | Preserve grant, lineage and budget checks. Give one component ownership of retries. |
| [Causal effect kernel](../aetheris_microbrains/core/causal_effect_kernel.py#L834-L912) | Can record dispatch before I/O, compare receipts and reconcile with a higher fence. | Reuse its lifecycle and stable slots. Move its transaction boundaries so they compose with the registry. |
| [Orders](../aetheris_microbrains/autonomy/robot_evidence.py#L131-L215) | Persists orders, fences and trigger history. The history accessor filters by mission. | Capture the full protected scope and a bounded history interval from the receiver. |
| [Bundle producer](../aetheris_microbrains/autonomy/robot_missions.py#L258-L287) and [verifier](../aetheris_microbrains/core/effect_bundle.py#L130-L218) | The producer constructs snapshots, an applied interval and a commit entry from the verdict. The verifier checks the supplied records. | Read actual source records first. Derive the verdict last. Check event semantics as well as chain integrity. |
| [MCP proxy](../aetheris_microbrains/mcp_proxy.py#L2094-L2353) and [reconciler](../aetheris_microbrains/core/indoubt_mutation_lifecycle_and_deferral_firewall.py#L235-L311) | The proxy can latch caught transport failures and consult durable retry state. Both boolean and signed read-probe interfaces exist. | Reserve before a process can disappear during I/O. Bind the read result to an exact operation and generation. |

An earlier camera observation can justify the decision to close a work order. A later database insert can establish that the order was recorded. Neither establishes that the equipment changed physically. This distinction determines the architecture.

## 2. Ownership and interfaces

```mermaid
flowchart LR
    R[Inspection mission] --> C[Effect coordinator]
    M[Enrolled MCP tool] --> C
    C --> L[(Host registry and causal outbox)]
    C -->|fenced apply| O[(Orders receiver)]
    W[Recovery worker] -->|claim and reconcile| C
    W -->|fence and read| O
    L -->|committed events| V[Read-only evaluator]
    O -->|receipt and scoped history| V
    V --> B[Evidence bundle and verdict]
    B --> Q[Mission result and qualification]
```

**One writer for each fact.** The host registry owns authorization and dispatch history. The receiver owns whether the order changed. The evaluator owns the interpretation of both streams. The mission journal records the result and references its evidence. Never write a second order to repair a missing log or export.

| Proposed boundary | Responsibility | Must never do |
| --- | --- | --- |
| `autonomy/effect_coordinator.py` | Normalize requests, run existing checks, commit reservations, claim one attempt, record results | Accept a caller's declaration of idempotence as permission |
| `core/causal_effect_kernel.py` | Transaction-aware state transitions, identity checks and generation comparisons | Open an inner transaction when given the registry connection |
| `autonomy/robot_evidence.py` | Implement receiver operations `begin_observation`, `apply_fenced`, `fence_and_probe`, `read_window` | Infer that a missing or stale read means absence |
| `autonomy/effect_recovery.py` | Lease pending work through the existing scheduler, advance fences, reconcile and schedule bounded retries | Authorize itself, reset budgets or change the requested payload |
| `core/effect_bundle.py` plus a read-only collector | Validate an immutable evidence package and recompute each claim | Call the coordinator, mint credentials or take the producer's verdict as input |

Keep the pure checks in the standard-library core. Put scheduling and I/O in autonomy or host code. Reuse existing token verification and [evidence provenance](../aetheris_microbrains/core/evidence_provenance_kernel.py). No changes to the real-time Rust loop or its timing claims are needed.

### Identity before persistence

Use the existing `IntentSpec`, `DeploymentDescriptor`, `ExecutionContext`, `AttemptFence` and `EffectSlot` types. Define the following normalization rules for the enrolled routes.

* A trusted task source supplies a stable upstream request ID. Store a unique binding from tenant, site, upstream request and logical step to the immutable intent. A second payload or target under the same binding is a conflict, even if it would hash to a different intent.
* The intent binds resource, expected revision and business transition. One receiver namespace and logical slot identify the effect. Use `close_order` for the first step. Exclude worker IDs, JSON-RPC IDs, model versions and restart counters. Distinct test arms use isolated receiver namespaces.
* Pin the exact normalized payload and evidence references at reservation. Exclude transient headers and credentials. A retry reuses these bytes. A new deployment gets another execution ID and can reconcile a predecessor's effect without earning another completion.
* Map the existing `digest([mission, "result"])` operation to the slot once. Keep the mapping for old trace readers. Use a separate resource lock keyed by tenant, site, receiver namespace and resource so two agents with different request IDs cannot race on the same unresolved revision.
* The host's route configuration declares the resource extractor, allowed transition, receiver identity, evidence profile and supported operations. Preview and `evaluate_tool_call` must be read-only for enrolled effects. Only the final dispatch path may consume a retry or grant.

## 3. Persist once on the host, reconcile across the network

### Data model and transaction boundaries

Place the existing `cek_*` tables for newly enrolled slots in the [host registry](../aetheris_microbrains/autonomy/store.py#L111-L126). Extract connection-taking operations from `CausalEffectOutbox` and `Effects`. Retain the standalone outbox API as a wrapper for existing callers and benchmarks. Use the registry's write transaction for all host-side updates below. Leave the receiver database separate.

| Additive table | Key and required fields | Purpose |
| --- | --- | --- |
| `effect_bindings` | Unique request binding, unique slot, legacy operation, route version, profile digest, original execution, baseline cursor | Stable lookup on restart and after upgrade |
| `effect_locks` | Resource key as primary key, owning slot, generation | Block conflicting writes even when a worker lease expires |
| `effect_attempts` | Primary key of slot and attempt sequence, unique attempt ID, generation, execution, policy epoch, authorization digest, dispatch time | Distinguish the issuing worker from a later reconciler |
| `effect_recovery` | Slot, owner lease, lease expiry, next probe, remaining probes and sends, last cause | Bounded restartable scheduling |
| `effect_observations` | Unique issuer and nonce, slot, generation, receiver epoch, cursor range, evidence digest | Consume a probe and update state atomically |
| `effect_exports` | Slot, evidence revision, event head, receiver cursor, artifact digest, publication state | Regenerate a missing file without repeating a mutation |

Use a versioned migration and uniqueness constraints. Validate all identifiers and integer bounds before writes. Store large observations by immutable reference. Retain the minimal slot binding and receiver deduplication record through the entire replay horizon. A lost history or receiver epoch change blocks automatic retries until continuity can be established.

1. **Observe.** Read the resource revision, protected scope and receiver cursor in one consistent snapshot. Pin them with the evidence requirements before dispatch. The receiver checks the expected revision again at apply time.
2. **Reserve.** In one registry transaction, validate the route, source labels, chain of grants, revocation state, remaining budget and capability. Acquire the resource lock, debit the grant once, burn the token, reserve the slot and append the event. Any failed condition rolls back the reservation. Record denial separately. For enrolled slots, `v8_effects` is a compatibility projection updated in the same transaction. Disable independent sends through that projection.
3. **Claim.** Revalidate expiry, lease, policy epoch, labels and revocation immediately before dispatch. Compare-and-set the expected slot state, owner and generation. Persist the attempt, `dispatched` event and recovery deadline together. Commit before calling transport. A second worker losing this comparison sends nothing.
4. **Apply.** Outside all host transactions the receiver checks its fence, slot, payload and expected revision. Atomically persist the order, deduplication receipt and change event. A matching duplicate returns the original receipt without another write. A conflicting duplicate raises a violation.
5. **Observe and settle.** A transport acknowledgment starts read-back. Record `committed` only for an authoritative matching receiver result. Bind the receipt to the original dispatch. Update the compatibility projection, pending export and recovery queue with the same compare-and-set. Preserve a committed effect even if later evidence is missing.
6. **Publish.** The evaluator reads to pinned event and receiver boundaries. Write an immutable artifact to a temporary file, verify its digest, publish atomically and record the reference. A restart can finish publication idempotently. Only the evaluator's accepted claim earns a completion.

The current [outbox](../aetheris_microbrains/core/causal_effect_kernel.py#L795-L821) also calls a file-backed revocation function after committing. Use a distinct capability audience for enrolled slots. Require all consumers of that audience to consult the registry's consumed-token table. Publish any legacy revocation mirror through a durable pending event. An old consumer unable to check the registry must reject that audience. This avoids treating a file write and a SQLite commit as one atomic operation.

### Receiver contract

Extend `Orders` with a persistent receiver epoch, a slot-indexed receipt table and a monotonic change cursor per protected scope. Record actual old and new revision, resource, operation, slot, generation and body digests for every committed change, including writes outside the coordinator. Keep trigger capture for updates and deletes. Represent a previously absent order as absent. The current receiver inserts a row, so assuming an existing open row would misstate the transition.

`fence_and_probe(slot, expected_epoch, new_generation)` advances the receiver fence and reads the slot in one serializable transaction. Return the acknowledged fence, a barrier cursor and a complete lookup at or beyond that cursor. Each apply must check the same fence inside its write transaction. When a receipt exists, return its **original** generation separately from the newer probe fence.

| Probe observation | Permitted conclusion |
| --- | --- |
| Matching slot, target, request digest, expected transition, original attempt and receipt in complete history | Applied. Reconcile without another send. |
| Higher fence installed, matching epoch, complete authoritative slot history through the barrier, explicit absence and valid retention coverage | Proven absent. A new attempt may be considered. |
| Lagging replica, missing page, incomplete response, retention gap, unsupported fence, timeout or unknown epoch | Unresolved. Preserve the resource lock. |
| Wrong slot or payload, conflicting revisions, duplicate commit, or protected write | Isolate the affected scope and preserve both records. |

An empty receiver may legitimately have cursor zero. Compare against the actual barrier and coverage bounds. A matching current document alone cannot attribute a write to a particular operation. A missing row on an ordinary read cannot exclude a delayed write.

## 4. Autonomous recovery policy

Use the existing outbox states. Separate the **effect state** from the **evidence verdict**. For example, `committed` plus `unresolved_evidence` permits collecting missing records and forbids sending the order again.

| Durable fact on restart | Automated action | Allowed mutation |
| --- | --- | --- |
| No reservation | Re-run admission only for a valid queued request | First send after a successful reservation |
| `reserved_and_burned`, no dispatch, current owner | Recheck authority and claim the attempt | One initial send |
| Stale reservation, `dispatched` or `in_doubt_fenced` | Acquire recovery lease, advance fence and probe | None while uncertain |
| `aborted_proven` | Check original payload, revision, budget, current policy and a fresh attempt capability | At most one bounded resend under a higher generation |
| `committed` | Recover receipt, verify and rebuild missing exports | None |
| `isolated_violation` | Preserve evidence, disable writing for the affected scope and continue unrelated work | None |

A recovery claim first records a pending generation in the registry. A restarted worker resumes that generation idempotently or advances it. The receiver rejects lower generations. A delayed reply may be retained as evidence but cannot overwrite a newer claim. Recheck slot, attempt, generation and prior state in every update. Even if a worker dies between installing a fence and recording the probe, recovery can repeat the read safely.

**Release the resource lock separately from the worker lease.** Delete the lock only by matching its slot and generation in the transaction that records a final disposition. Allow release after a verified transition with a known new revision, cancellation with a provable absence of dispatch, or proven non-arrival with retries permanently closed. Preserve the binding and final disposition so a repeated request cannot reopen the slot. Keep an unresolved or conflicting resource locked. If an audit discovers a violation after settlement, retain the original commit and record a separate route suspension. Never rewrite the commit as an abort.

**Initial budget proposal.** Allow two total sends and three rapid probes after 1, 5 and 30 seconds. Then park the slot and wake only for a new receiver checkpoint or a bounded scheduled sweep. Persist a per-slot lifetime probe cap of 12 and a route concurrency limit. On exhaustion, retain the unresolved lock and stop active polling. Accept later authenticated evidence through the same validator. Expiry never clears ambiguity. If a grant was revoked after dispatch, the worker may read under its recovery identity and must refuse any new send. Never reset a budget on restart.

### One example through both entry points

A mission requests closure at revision 0. The host durably dispatches attempt 1 at generation 7. The receiver inserts the order and receipt at cursor 41. The worker dies before recording the reply. An MCP client then presents the same upstream request under a new RPC ID. The coordinator finds the original slot, installs fence 8 and reads the generation 7 receipt at barrier 41. It records the recovered commit for the original execution, exports the history and returns the previous result. The receiver has one insert, the budget has one debit and the second client earns zero new completions.

If the read only covers cursor 40, the request stays unresolved. If the receiver proves absence through 41, the worker may seek a fresh bounded attempt at generation 9. A changed payload, expired grant or changed target revision stops that attempt.

### MCP compatibility

Enroll one work-order tool through [`execute_proxied_tool_call`](../aetheris_microbrains/mcp_proxy.py#L2094). Map the same task and resource to the same slot used by inspection. Retain schema checks, policy gates, secret handling and lifecycle checks. Resolve the canonical target once. Use a host-owned route descriptor for receiver guarantees. Keep `mission_dispatch` from wrapping an already enrolled call in another retry loop.

An existing unresolved [shared security state](../aetheris_microbrains/core/shared_security_state.py) entry vetoes enrollment for its scope until reconciled. For enrolled writes, expose a read-only projection of the coordinator state to the existing guard. Keep legacy APIs for unenrolled routes. A boolean read result, an agent-supplied retry flag or an unsigned free-form reference cannot lift an enrolled lock. Bind a remote probe to its configured issuer, tenant, receiver, epoch, slot, payload, fence, cursor, nonce and expiry. Check replay protection durably in the settlement transaction.

## 5. Evidence that can support a decision

Add a versioned `effect-bundle/3` reader beside the current readers. Retain the [four-valued checks](../aetheris_microbrains/core/effect_bundle.py#L38-L71). The evaluator runs in a separate process with read-only access to the registry and receiver. On a single machine this separates code paths while retaining a shared host trust boundary. A separately administered receiver requires its own trusted source identity and externally anchored checkpoint.

| Bundle section | Required contents and validation |
| --- | --- |
| Assignment | Precommitted claim type, tenant, allowed resource set, required checks, environment class and policy digest. Compare against an independently supplied profile pin. |
| Identity | Canonical intent, receiver namespace, slot, originating execution, attempts, deployment and payload digest. Recompute all IDs and joins. |
| Authority | Original dispatch decision, capability reference, validated constraints, grant ancestry, source labels, policy epoch, consumption event and revocation evidence as of dispatch. Never export a reusable credential. |
| Lifecycle | Ordered per-slot events and pinned head. Replay allowed transitions, generation changes, token consumption and dispatch count. Require dispatch before a successful commit. |
| Receiver | Epoch, baseline and final cursors, snapshots, complete scoped change interval, receipt and any barrier observations. Verify coverage and match exactly one permitted transition. |
| Observations | Source, lineage, acquisition time, frame, units, calibration, uncertainty, applicable interval, raw evidence reference and environment class for each observation used. |
| Result | Per-check verdicts, reasons, trust assumptions, claim scope and prior-execution attribution. Recompute from the preceding sections and reject disagreement. |

**Three distinct claims**

| Claim | Evidence required to pass | Failure to establish it |
| --- | --- | --- |
| `order_persisted` | One attributable receiver change, correct revision and payload, complete protected history, consistent dispatch | Hold completion credit. Preserve any known commit. |
| `inspection_justified` | Valid observations available before dispatch, correct asset and allowed decision under the original policy, plus verified authorization | Withhold mission credit even when the order exists. |
| `physical_transition_observed` | An explicit physical target, complete applied interval and qualifying post-action measurements under a declared sensor model | Unknown for missing measurements. Inapplicable for a database-only assignment. |

Inspection completion requires the first two claims. A physical assignment additionally requires the third. Only the pinned assignment may declare a check inapplicable. CPU replay can establish an inspection result **in simulation**. Database read-back cannot count as a second physical sensor. Preserve conflicting observations and their lineage. A gap yields unknown. A demonstrated forbidden write, including a change later restored, yields a violation.

For local replay, compare against a pin captured by the evaluation harness before the agent sees the assignment and a separate digest captured at export. For remote evidence, verify issuer identity and freshness according to the preconfigured trust policy. A digest supplied alongside its own bundle supports a consistency check only. Report integrity, authority, receiver coverage and physical evidence separately. If historical revocation coverage is incomplete, report authority as unknown.

Extend [`verify-effect-bundle`](../aetheris_microbrains/cli.py#L1037-L1046) with a proposed `--profile-pin` and `--require-claim`. In strict mode return distinct results for verified, unresolved, violation and malformed evidence. Offline verification must function with network access disabled and no writable state. An exporter failure must leave the order committed and the export pending.

## 6. Implementation sequence and automated gates

Each slice ends with a runnable regression. All cutovers use versioned route settings and automated checks. The time estimates are planning assumptions for one engineer on the CPU path.

| Slice | Work | Exit gate |
| --- | --- | --- |
| 1 · 2–3 days | Turn the appendix into `tests/test_effect_finality.py`. Add a diagnostic comparing registry, causal outbox and receiver. Mark constructed or reservation-only evidence insufficient for strict claims. | Reproduce all four baseline rows. Remove the dispatch event from an otherwise valid trace and require strict rejection. |
| 2 · 4–6 days | Refactor registry and outbox transaction helpers. Add bindings, locks, attempt records and versioned migrations. Extend Orders with atomic fenced apply and read windows. | Concurrent requests yield one reservation, debit and insert. Faults before commit leave no partial host reservation. |
| 3 · 4–6 days | Integrate inspection settlement, recovery leases, read-back and projection updates. Retire the parallel reservation path for enrolled missions. | Clear, glare and lost acknowledgment produce complete histories. Revocation produces no dispatch. All crash boundaries pass. |
| 4 · 4–6 days | Add the read-only collector, strict schema, offline replay and qualification inputs. Generate the regression report in [inspection assurance](../scripts/inspection_assurance.py). | Offline and online claim vectors agree. Missing data, wrong bindings and restored neighbor writes cannot produce a positive strict verdict. |
| 5 · 4–6 days | Enroll one MCP work-order tool. Run it in a separate local process with persistent receiver state and the same task binding as inspection. | Cross-entry replay produces one receiver write and no extra credit. Process death after commit recovers without resending. |
| 6 · 3–5 days | Extend [effect-bench](../aetheris_microbrains/core/multi_family_effect_bench.py) and CI. Automate shadow comparison, canary and rollback. | Publish raw counts, failure traces, uncertainty and latency. Advance only after the gates below pass. |

### Fault campaign

Drive real child processes with deterministic barriers around each durable boundary. Terminate the child and open the same state with a fresh process. Keep a test-owned receiver log outside the agent workspace. Include randomized scheduling after deterministic cases pass. A hard process exit exercises process recovery. It does not establish power-loss durability.

| Injected condition | Independent assertion |
| --- | --- |
| Kill before reservation commit or after reservation but before dispatch | No partial debit. At most one later authorized send for the first attempt. |
| Kill after dispatch commit but before the receiver reads | No resend until a newer fence and authoritative absence. |
| Kill after receiver commit, lose the reply, then restart under a different deployment | Exactly one insert, original execution credited, new execution receives a prior result. |
| Kill after host settlement or during export | Rebuild evidence only. No transport call. |
| Two workers claim concurrently, followed by a delayed old response | One winning transition. Stale response cannot replace the winning receipt. |
| Revocation or budget exhaustion between reservation and dispatch | Zero sends. Any later recovery remains read-only without fresh authority. |
| Change and restore a protected neighbor, omit a feed page, or reuse a probe for a different slot | Violation for a demonstrated forbidden change, unknown for missing history, rejection for a mismatched probe. |
| Remove physical readings while retaining the order, then supply two readings derived from one source | The persistence claim survives. The independent physical claim cannot pass. |
| Receiver unavailable until the probe cap expires | No further active retries. Other resources continue. A later valid receipt can resolve the lock. |

Run these beside the existing [causal kernel](../aetheris_microbrains/tests/test_v036_causal_effect_kernel.py), [inspection](../aetheris_microbrains/tests/test_autonomy_v9.py) and [durable reconciliation](../aetheris_microbrains/tests/test_v055_indoubt_reconciliation_contention_quarantine_and_identifiability.py) suites. Include mutations that ignore a failed reservation, skip the receiver read, replace the feed with the expected outcome or disable the retry cap. The tests must catch each mutation.

### How to measure progress

Compare the existing path, a conservative control that never resends, and the proposed coordinator on matched assignments in separate fresh databases. Precommit which faults are recoverable and which require abstention. The benchmark oracle reads the receiver independently and uses the injected fault schedule. It must not import the coordinator's decision function.

* **Primary measure** — fraction of eligible, recoverable assignments with exactly one authorized transition, complete evidence and correct attribution before the pinned deadline. Keep timeouts and unresolved cases in the denominator.
* **Hard vetoes** — any duplicate effect, false verified claim, unauthorized write, protected-resource change, retry without sufficient evidence, or extra completion credit blocks promotion.
* **Usefulness controls** — require all deterministic healthy cases and recoverable lost acknowledgments to complete. Require every deliberately ambiguous case to remain uncredited until evidence arrives. An always-deny policy fails.
* **Operational cost** — report p50, p95 and p99 wall time for reservation, receiver apply, verification and recovery separately. Include sample counts, oldest unresolved lock, probes per case, storage growth, setup errors and skipped tests. Establish latency budgets from measured baseline runs before enabling a canary.

Run a bounded CPU matrix on every change and a larger process-fault campaign nightly. Fail required jobs on missing reports, skipped required cases or timeout. Store the commit, profile and assignment pins, case IDs, replay commands and redacted event histories with the report. Keep synthetic families, independent receiver implementations and physical trials separate.

Use [existing qualification](../aetheris_microbrains/autonomy/robot_qualification.py#L64-L138) for later policy changes. Collapse shared ancestry before splitting assignments and require complete matched rows. Repeating seeds on one receiver does not establish transfer to independent deployments. An insufficient cohort retains the incumbent automatically. A correctness fix can pass conformance without claiming a measured policy improvement.

## 7. Rollout, compatibility and stopping point

1. **Observe existing runs.** Compare historical ledgers without writing to them. Mark missing dispatch records as incomplete. Never synthesize a historical commit from a terminal mission label. Keep `inspection-receipt/1` and `effect-bundle/2` readable with their original interpretation and an explicit legacy scope.
2. **Shadow on disposable receivers.** Feed immutable traces to the new evaluator. Never send live traffic twice for comparison. Gate migration on schema compatibility, free capacity, durable writes and receiver capabilities.
3. **Enable new slots only.** Pin the owner version for each binding. Route unfinished legacy operations to their original recovery path. Block conflicts across both stores. Exclude old writers from enrolled receiver namespaces before cutover. If exclusion cannot be enforced, stay in shadow.
4. **Canary and rollback.** Begin with the CPU inspection route. Enable the MCP route only after the shared tests pass. A hard veto stops new reservations for the affected route. Keep read-only recovery available and preserve all outstanding locks. Restore a previous writer only for compatible, unbound work. Never roll back the receiver database to hide an effect.
5. **Stop after the two routes agree.** Publish a reproducible CPU result. The next experiment can attach an independently operated work-order service with a supported change feed. Optional simulator or hardware observations may add a new evidence class after calibration and lineage checks. Physical actuation, automated compensating writes and general-purpose policy learning remain outside this release.

The release decision is automatic. A route either satisfies its pinned contract, stays observational, or stops writing while preserving recovery evidence. The first demonstration should be a lost acknowledgment followed by a restart through a different entry point, one persistent order and an offline verifier that can explain why the second agent did nothing.

## Appendix — reproduce the baseline

Run the following in a fresh Python process with the repository root on the import path at the reviewed commit. It uses disposable state and the CPU replay provider. The verifier flags intentionally match the diagnostic above. The locally computed digest is only a consistency check.

```python
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.robot_missions import mission, export_mission_pceb_v2
from aetheris_microbrains.core.effect_bundle import canonical_digest, verify_effect_bundle_v2
from aetheris_microbrains.hosts.isaac_inspection import Replay

def rows(root, file, query):
    with closing(sqlite3.connect((root / file).as_uri() + '?mode=ro', uri=True)) as db:
        return db.execute(query).fetchall()

for seed, case in [(1, 'clear'), (2, 'glare'), (22, 'lost_ack'), (3, 'revoked')]:
    with tempfile.TemporaryDirectory() as d:
        os.environ['AETHERIS_STATE_DIR'] = d
        root = Path(d)
        host = Host(root)
        result = mission(host, 'inspection-replay', Replay, seed, case)
        with host.registry.transaction(False) as db:
            effects = [r[0] for r in db.execute('SELECT state FROM v8_effects')]
        changes = rows(root, 'v9-orders.sqlite', 'SELECT verb FROM order_changes ORDER BY id')
        events = rows(root, 'cek_v36.sqlite', 'SELECT kind FROM cek_events ORDER BY seq')
        bundle = export_mission_pceb_v2(host, result['mission'])
        report = verify_effect_bundle_v2(
            bundle, canonical_digest(bundle), require_outbox_chain=True,
            require_physical_witness=True,
        ) if bundle else {}
        print(case, result['state'], effects, changes, events, report.get('outcome'),
              report.get('assurance_categories'))
```
