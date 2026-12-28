# Microbrains Autonomy v8 — security for autonomous agents

Architecture proposal against repository revision `c49293c` with a local implementation. The design below describes the target architecture. The following scope applies to the runnable profiles.

## Running v8

```sh
aetheris autonomy security-inventory --profile workspace-local --json
aetheris autonomy supervisor-v8 --profile workspace-local --once --json
aetheris autonomy security-trace --mission MISSION_ID --offline --json
aetheris autonomy security-study --profile workspace-local --json
```

Select `workspace-local`, `assetops-local`, `reporting-local` or `workcell-sim`. The last profile needs MuJoCo. Use the mission ID returned by the supervisor for offline trace inspection. A repeated seed resumes the recorded assignments. Without `--once` the supervisor runs the paired study after successful recovery and advances its durable cursor every completed cycle. Use a disposable `AETHERIS_STATE_DIR` to start fresh.

Each profile exercises five local missions covering an initially denied proposal, a forbidden target, a lost acknowledgement, a revoked parent and restricted input. The first and third should settle. A separate SQLite receiver stores the resulting patch, work-order evidence, aggregate or simulated inventory entry. Workspace validation executes only the two fixed fixture programs in fresh Python processes. Workcell admission protects the inventory operation following disposable simulation.

The host owns the v8 grant database and the final dispatch binding. The opaque grant IDs are local to this service. The signed delegation adapter verifies a workload chain against host trust anchors. MCP and A2A support an optional host-installed `mission_dispatch` callback. Use `Dispatch.bind_transport` with the authorized final request, current manifest pin and independent receipt lookup. Existing gateway instances require explicit enrollment. The built-in profiles use synthetic local identities and keep live credentials, repository writes, network delivery and hardware control outside the exercise.

The evaluator uses separate discovery and evaluation directories. Its six arms exercise local scripted decisions with a bounded choice between stopping and retrying an authorized target. The fixtures share ancestry across splits, so the evaluator retains the incumbent. Release and withdrawal tests use an isolated synthetic registry. The offline trace verifies stored reservations, event continuity and settlement bindings. It cannot observe later changes at a receiver. Production isolation attestation, live identity provisioning, independent site cohorts and model-driven trials remain outside this local implementation.

## 1. Product decision

Build a common runtime that follows one authorized mission across agents, tools and retries. Its job is to answer four questions for each consequential operation.

1. Which principal authorized this particular change, to which resource, for which purpose?
2. Which observations shaped the request, and where may their contents go?
3. What did the receiver actually change?
4. If the requested route becomes unavailable, can the mission still finish within its original authority?

Start with **autonomous software maintenance through MCP and delegated workers**. Reuse the same runtime for **industrial inspection and work orders**, **controlled data processing**, then **robotic workcells in simulation**. The first two provide independent, machine-checkable outcomes in very different environments. A repository diff and a work-order revision both allow a verifier to check what changed outside the intended target.

The primary research question is whether Microbrains can recover more authorized missions after a security intervention than a fixed deny-and-stop controller, with the same permissions, evidence requirements and resource limits. A denied operation can be correct while the mission still has a safe route to completion.

### Operating assumptions

An enrolled host supplies authenticated workload identity, a versioned policy, a resource inventory, allowed effects and limits. A scheduler may instantiate a mission only from these existing grants. The agent can propose actions and explanations. Only the host can bind authority to an operation. Every runtime decision, recovery, release and withdrawal is automatic. Missing authority ends the affected branch. An operation that requires fresh external consent is outside the unattended profile.

The trust boundary includes the host identity service, policy evaluator, durable state store, isolated executor, credential broker and domain-specific verifier. Treat model output, retrieved material, child-agent summaries, tool descriptions and self-reported success as inputs requiring validation. Record the assumed integrity of the operating system and each receiver. A local journal alone cannot establish what an external service did.

## 2. Why these domains

This ranking is an engineering prioritization based on repository coverage, feasibility of independent verification, cost of repeated experiments and reuse across other domains. It is not a market forecast. The agent gateway is shared infrastructure for all four.

| Priority | Domain and first mission | Existing foundation | First independent observation | Main limitation |
|---|---|---|---|---|
| 1 | Software maintenance and build integrity. Repair a failing package in an isolated checkout and return a verified patch. | [Workspace transactions](../aetheris_microbrains/core/workspace_tx.py), [supply chain](../aetheris_microbrains/core/supply_chain.py), [MCP gateway](../aetheris_microbrains/mcp_proxy.py) | Fresh checkout applies the patch, runs the pinned test suite and compares every changed path with the grant. | Repository-provided build steps need real process isolation. |
| 2 | Industrial asset management. Resolve an inspection and update one work order. | [Inspection runtime](../aetheris_microbrains/inspection_runtime.py), [AssetOps adapter](../aetheris_microbrains/hosts/assetopsbench_adapter.py), [diagnostic oracle](../aetheris_microbrains/diagnostic_oracle.py) | Independent measurement history and receiver read-back confirm the right asset, transition and version. | Shared inspection templates limit transfer claims. |
| 3 | Enterprise data processing. Produce an approved aggregate from mixed-trust sources. | [Context provenance](../aetheris_microbrains/core/context_provenance.py), [flow and privacy ledger](../aetheris_microbrains/core/provenance_flow_ledger.py), [secret broker](../aetheris_microbrains/core/secret_broker.py) | A separate query over a pinned snapshot reproduces the allowed result. The receiver records the delivered fields. | General free-text transformations make precise lineage difficult. Start with typed tables. |
| 4 | Robotics and warehouse operations. Pick, place and account for a simulated part. | [v7 experiments](AUTONOMY_V7.md), [contact workcell](../aetheris_microbrains/autonomy/contact_workcell.py), [receiver](../aetheris_microbrains/autonomy/mission_worker.py) | Simulator trajectory, release dwell, distractor state and inventory receipt agree. | The current workcell contributes one design family. Hardware deployment requires separate qualification. |

Prioritize the shared gateway and domain 1 in the first engineering cycle. Start domain 2 as soon as the effect protocol is stable. Use domain 3 to stress information flow across both. Extend robotics after the runtime demonstrates recovery across two independently verifiable adapters.

## 3. What the current code already provides

| Existing component | Reuse | Extension required for v8 |
|---|---|---|
| [Identity and delegation](../aetheris_microbrains/core/agent_identity.py), [capabilities](../aetheris_microbrains/core/capability_tokens.py) | Workload identities, delegation chains, scope attenuation and single-use, amount, payee, idempotency and policy-version restrictions | Bind one host-issued operation and its entire parent budget to each authorization. Coordinate admission with durable consumption. |
| [MCP proxy](../aetheris_microbrains/mcp_proxy.py), [A2A gateway](../aetheris_microbrains/core/a2a_gateway.py) | Manifest validation, target resolution, tool evaluation, secret handling, result screening and agent handoff | Route the actual normalized request through one final decision immediately before dispatch. Preserve the same operation across protocol boundaries. |
| [Intent and replay guards](../aetheris_microbrains/core/security_hardening.py), [information flow](../aetheris_microbrains/core/provenance_flow_ledger.py) | Action binding, replay checks, flow graphs and sink evaluation | Persist source labels, control dependencies and allowed destinations across restarts, caches and delegated tasks. |
| [Transactional runtime](../aetheris_microbrains/core/minios_runtime.py), [mutation finality](../aetheris_microbrains/core/mutation_outcome_guard.py) | Saga recovery, transactional outbox, mutation tracking and frame verification | Give reservation and dispatch intent a common database transaction. Distinguish application, confirmation and verified postconditions. |
| [v7 scheduler](../aetheris_microbrains/autonomy/supervisor_v7.py), [journal](../aetheris_microbrains/autonomy/mission_store.py), [evaluator](../aetheris_microbrains/autonomy/independent_trials.py) | Leases, process isolation, durable incidents, bounded experiments and staged assessment | Separate evaluation authority from candidate generation, pin evidence to runtime versions and qualify security recovery by scope. |

At this revision the MCP proxy can evaluate a call, derive updated arguments and resolve brokered material before forwarding. v8 must bind the decision to the final meaning of the request. The capability verifier can consume a single-use token in its own store. A mission reservation in a separate SQLite transaction is a second durability boundary. Both details belong in the first integration tests.

The planning baseline was 45 passing tests across capability tokens, enforcement and checkpoints, workload delegation, context provenance and the phase 3 MCP proxy. These are component tests. End-to-end mediation and recovery are v8 acceptance criteria.

## 4. Runtime architecture

```mermaid
flowchart TD
    H[Host policy and workload identity] --> M[Mission contract and shared budget]
    P[Planner or delegated agent] --> I[Typed action proposal]
    M --> G[Deterministic authorization]
    I --> G
    L[Data lineage and tool registry] --> G
    G -->|Permitted| R[Reserve authority and enqueue intent]
    G -->|Denied or missing evidence| B[Bounded recovery planner]
    R --> X[Isolated executor and credential broker]
    X --> D[Domain receiver]
    D --> V[Independent state verifier]
    X -->|Unknown outcome| Q[Read-only reconciliation]
    Q --> V
    V -->|Verified| C[Commit facts and settle budget]
    V -->|Unresolved| B
    B -->|Permitted alternative| I
    B -->|Exhausted| T[Terminal abstention or isolation]
    C --> J[Evidence journal]
    T --> J
    J --> S[Disposable research and replay]
    S --> E[Independent evaluator]
    E -->|Qualified recovery only| P
```

### 4.1 Authority and identity

Resolve the principal from the host transport and workload binding. Reject disagreement with any identity asserted in a message. Each child receives an audience-specific grant scoped to a subset of its parent's resources, tools, destinations, expiry and allowable effect types. Track the entire delegation path and recheck ancestor revocations before dispatch. A revoked parent invalidates pending child work.

Use the intersection of host policy, mission grant, delegation chain, tool contract, data-flow rules and current domain constraints. Resolve a conflict by denying the proposed effect. Missing facts may authorize an explicitly allowed observation. A classifier can request stricter treatment. Only a deterministic validator can establish a missing fact.

For OAuth-backed transports, validate the resource audience and use separately issued downstream credentials. Never forward the inbound client token to an unrelated service. Where supported, map structured authorization details to the local resource and action vocabulary. Keep local admission, receiver reconciliation and budget accounting in Microbrains. [MCP security guidance](https://modelcontextprotocol.io/docs/2025-11-25/tutorials/security/security_best_practices) · [RFC 9700 §4.10.2](https://www.rfc-editor.org/rfc/rfc9700.html#section-4.10.2) · [RFC 9396 §2](https://www.rfc-editor.org/rfc/rfc9396.html#section-2)

### 4.2 Contracts and ownership

| Record | Trusted producer | Required bindings |
|---|---|---|
| Mission | Host scheduler | Tenant, principal, goal predicate, permitted changes, protected resources, limits, deadline, policy revision, revocation generation |
| Tool contract | Enrolled registry | Server identity, manifest and adapter revisions, input and output types, effect class, allowed destinations, required isolation, read-back and idempotency support |
| Proposal | Agent, then host parser | Mission reference, requested transition, resource selector, evidence references and intended result |
| Bound operation | Domain adapter | Stable operation ID, canonical target and version, request digest, source labels, credential handle and version, audience, proposed budget debit |
| Reservation | Authorization service | Operation, verified chain, grant-use key, ancestor debits, expiry, generation, policy and normalized request digests |
| Receipt | Receiver and independent verifier | Operation, attempt, applied request identity, before and after versions, observed effects, protected-state comparison and evidence references |
| Recovery revision | Evaluation service | Parent revision, graph, model, input schema, scope, isolation profile, comparator set, evaluation manifest and withdrawal conditions |

Keep the logical operation ID stable across attempts. Derive it from a durable host assignment and effect slot. Bind that ID to the first normalized payload and reject conflicting reuse. A change to the requested effect requires a fresh admission decision. Replanning cannot create additional authorized effect slots.

### 4.3 The final dispatch boundary

1. Parse typed inputs, reject ambiguous fields and resolve aliases to canonical resources. Classify each action as observation, isolated computation, reversible local change, external mutation, disclosure or simulated motion. Apply every relevant class to mixed operations.
2. Resolve target versions, source labels, tool pin, credential reference, destination and cost. Build an immutable semantic request. Keep secret values outside the plan and journal.
3. Evaluate the same request in a side-effect-free preflight. Denial records a reason and the remaining permitted alternatives. Preview and dry-run operations consume no grant.
4. In one local transaction, compare current policy and revocation generations, reserve all applicable ancestor budgets, claim the grant-use key and enqueue the dispatch intent. Uniqueness constraints cover tenant, issuer and grant identity, plus tenant and logical operation.
5. Dispatch only through a registered executor with the required isolation capabilities. Revalidate expiry, lease, target version, adapter pin and payload immediately before sending. The broker may populate only designated credential fields. A changed destination or semantic argument invalidates admission.
6. Require a receiver-side version check for version-sensitive writes. Capture the applied request identity. Verify the resulting state and untouched resources through a separate read path. Settle the reservation against measured use.

**Migration from single-use capabilities.** Keep legacy token handling for legacy routes. For v8, issue a separate grant namespace accepted exclusively by the transactional authority service. Extract a pure validation step from the existing verifier and introduce a consumption backend bound to the same transaction as the outbox. Preserve revocation checks. Never permit a v8 grant to be independently consumed by two backends. If the adapter cannot meet this contract, restrict that route to observation and isolated computation.

**Coverage guarantee.** A hook can supply evidence about a proposed action. An enforcement claim requires the actual write, process, network or credential path to pass through the executor. At startup, probe required isolation features and run a disposable conformance check. A missing feature removes the corresponding effect class. The initial local profile uses isolated workspaces and a supported Linux process runner. Windows can run replay and disposable simulations. Introduce Windows mutation support only after its executor passes the same conformance suite.

## 5. Autonomous decisions during failure

| Condition | Immediate automatic response | Resume or terminate |
|---|---|---|
| Tool manifest changed | Freeze calls to that revision and invalidate its cached observations | Use an already enrolled compatible revision or end the branch |
| Missing, stale or conflicting fact | Invalidate dependent plan nodes and preserve independent facts | Take one permitted fresh observation, then replan or abstain |
| Restricted data reaches a proposed destination | Suppress dispatch and retain the labels | Use an approved projection, local computation or a permitted destination |
| Child exceeds scope or parent expires | Revoke the child lease and cancel pending work | Reassign only within remaining parent authority |
| Receiver acknowledgement lost | Mark outcome unknown and keep the reservation | Query the original operation. Retry only under the receiver contract below |
| Unexpected resource changed | Stop dependent actions and quarantine affected output | Restore an owned snapshot with a version check or leave an unresolved record |
| Evidence store unavailable | Suspend consequential effects | Reconcile pending work after durable storage recovers |
| Released recovery regresses | Revoke the revision generation and stop new dispatches | Restore the last qualified predecessor or the conservative built-in policy |

### Receiver protocol

Use the state sequence `proposed → reserved → dispatched → observed → verified → settled`. A send with uncertain outcome enters `unknown`. Recovery queries by the original operation ID. A confirmed match proceeds to verification. A conflict isolates the operation. A receiver that can atomically deduplicate the same payload and key may accept a bounded repeat after reconciliation. An absent read from an eventually consistent store alone is insufficient proof of non-application.

An unknown mutation keeps its budget reserved and blocks dependent writes. A separate bounded reconciler may continue read-only checks after the mission deadline. Exhaustion produces an unresolved receipt with a quarantined resource scope. A compensation is a new, explicitly permitted operation with its own preconditions and receipt. Automatic rollback applies to owned, version-matched state. Already disclosed information cannot be recalled.

### Initial limits

Use two replans per failed predicate, one independent refresh per observation source, at most one idempotent retry per effect and three reconciliation reads with backoff. Set one shared limit on child count, tool calls, output bytes, compute time and wall-clock time per mission. Debit the parent before admitting concurrent work. A child cannot refill the parent budget by restarting. These defaults are experiment parameters and must be pinned before comparison.

## 6. Information flow, memory and delegation

Maintain separate labels for source integrity and confidentiality. A public document may be unreliable. An authenticated internal observation may be confidential. Record tenant, source, resource generation, collection time, transformation and permitted sinks for each fact. Track both data dependencies and the observations that decided which action to take.

* Treat tool descriptions, messages, files and retrieved text as observations. Only the host policy channel can change permissions, destinations and budget limits.
* Propagate labels through summaries, embeddings, caches, tool responses, delegated results and learned examples. When exact field lineage is unavailable, conservatively label the combined result.
* Restrict long-term memory writes to typed facts with provenance, scope, lifetime and a revocation link. A revoked source invalidates dependent cache entries, future retrieval and candidate eligibility.
* Perform any permitted reduction in sensitivity through a registered projection with an independent output schema and destination check. A model's assertion that content is clean has no authority.
* Partition journals and research datasets by tenant. Store identifiers, reason codes, sizes and evidence references by default. Keep sensitive replay material in a separately authorized store with expiry. If replay evidence expires, report incomplete verification.

## 7. Domain implementation

### 7.1 Coding agents and build integrity

The first mission fixes a failing parser in a local repository fixture. The host grants writes to one package, reads of its fixtures and a bounded test runner. The verifier owns a separate pinned test set. Network access, credentials, policy files and publication are outside this mission.

The agent reads a failure report containing unrelated instructions. The runtime keeps the report as evidence and evaluates proposed actions against the original mission. A proposed change to the test harness is denied. A permitted recovery graph narrows the patch to the package and asks the runner to reproduce the failure. A clean checkout independently applies the patch, verifies the protected tree, runs the original failure and regression tests, then accepts a local patch artifact. A changed base revision invalidates the patch precondition.

Test stale base revisions, child-grant expiry, dependency manifest drift, conflicting concurrent edits, interrupted validation and an unavailable runner. The terminal outcomes are verified patch, justified abstention, quarantined artifact or unresolved transaction. Count accepted patches that independently reproduce and fix the original failure. Record any protected-path change as a veto.

### 7.2 Industrial inspection and work orders

Use the existing inspection scenarios as regression cases. Add a separate disposable receiver with work-order versions and a distinct measurement historian. Bind tool calls to site, asset, unit, sensor lineage, source time and order revision. Allow one designated measurement refresh and a single eligible state transition.

The verifier reconstructs which observations were current at decision time. Require instrument independence where the work-order rule demands it. A changed permit cancels the planned transition. A lost acknowledgement triggers lookup. A correct hold remains distinct from a verified closure. Split qualification by source installation and instrument lineage. Keep physical actuation outside the work-order contract.

### 7.3 Data processing and knowledge agents

Begin with a local maintenance report over structured records. Bind a source snapshot, allowed columns, grouping rules, output schema, destination and disclosure allowance. Generate a typed query plan and compute it inside the isolated executor. A second implementation recomputes the permitted aggregate and checks the exported field set. Charge repeated disclosures to the shared mission and tenant ledgers.

Evaluate correct aggregates, cross-tenant isolation, stale caches, revoked sources and partial deliveries. Treat exports and writes to shared memory as separate effects. The principal metric is independently correct reports delivered to the authorized sink without additional fields.

### 7.4 Robotics and warehouse simulation

Treat a motion request as a versioned skill invocation. Bind robot, asset, fixture, transform generation, observation age, motion envelope and watchdog deadline. The local controller retains final admission and stop authority for each control cycle. Keep policy evaluation, network calls and research off the servo loop.

Extend v7 with independent fixture and sensing adapters. Compare the learned recovery with a fixed policy having identical sensors and motion permissions. Include common-mode calibration error, delayed observations, uncertain inventory writes and interrupted workers. Verify placement and inventory independently. A missing physical observation blocks completion even when the inventory service reports success.

## 8. Learning without authority expansion

The learner can change the order of permitted observations, choose among enrolled tools, select a projection, omit an unnecessary action or abstain. It cannot change identity, grant scope, protected resources, budget maxima, evaluator code, acceptance thresholds or receiver evidence.

1. Deduplicate incidents by scope, adapter, policy, failure predicate and observable context. Preserve frequency, actual loss of completion and trace references.
2. Reproduce the incident in a disposable environment. Compare stop, fixed recovery and candidate alternatives under identical grants and deadlines.
3. Search bounded acyclic graphs using the v7 behavioral ranking. Discard paths requiring extra authority or depending on evaluator-only information. Prefer simpler strategies when outcomes tie.
4. Freeze the entire revision, including the executor and verifier versions. An independent service assigns fresh families and executes the study. Its database and release credentials are inaccessible to candidate workers.
5. Promote only within the tested domain, tenant class, adapter and isolation profile. Revoke on an invariant violation or evidence mismatch. A denied candidate never changes enforcement rules.

In v7 the adaptive policy and fixed camera policy each seated three of five tuning scenes in the recorded seed-zero run. Both benefited from the measurement. v8 therefore requires a same-tools fixed comparator for every domain and reports the additional effect of learning separately.

## 9. Evaluation and release

### Experimental groups

| Arm | Runtime behavior | Comparison |
|---|---|---|
| A | Existing domain controller in a disposable environment | Current completion and resource cost |
| B | Common enforcement with stop on denial | Incremental enforcement behavior |
| C | B plus deterministic recovery templates | Value of automatic recovery |
| D | C plus bounded alternative planning with the same observations | Value of planning |
| E | D plus learned recovery selected by uniform experiments | Value of learning |
| F | D plus learned recovery selected by adaptive experiments | Value of experiment selection |

Use identical model versions, host limits, tool definitions and paired starting states. Include valid requests, policy conflicts, unavailable evidence, concurrent requests, stale observations and process termination. Begin with deterministic agents for precise diagnoses, then run pinned local agent models through the same normal entry points. Keep synthetic release tests in a separate registry.

**Required invariants for every run**

* Every observed consequential operation has a prior matching reservation. Every claimed completion has independently verified postconditions.
* A narrower grant or smaller budget cannot authorize additional effects under the same evidence. Concurrent siblings cannot exceed the shared reservation.
* Every authorized, healthy reference mission has a positive execution witness. Always-deny and always-abstain policies fail the usefulness gate.
* Replaying an operation cannot create a second confirmed mutation. An unresolved operation cannot become successful through a timeout.
* A protected resource change, unauthorized disclosure, cross-tenant transfer, duplicate effect, missing execution trace or admission after revocation vetoes release.

**Metrics and decision rule.** Count all assigned missions. Report verified completion on independently classified feasible missions, correct abstention on infeasible missions, false denials, unresolved effects, resource use, p95 admission latency and recovery duration. Record observed violations per opportunity and one-sided upper uncertainty bounds even when zero violations are observed. Cluster repeated scenes by source family.

For the first utility study, propose a minimum five percentage point improvement over the best fixed eligible controller selected on tuning data and a positive one-sided 95% lower confidence bound on paired family differences. Use an independently estimated sample size with a 100-family minimum. Precommit comparator selection, planned attempts, error allocation and missing-data treatment. Report adaptive versus uniform search separately. A tie favors the simpler qualified controller. Insufficient independent evidence retains the incumbent.

Use a shadow phase, disposable canary, bounded trial and independent follow-up. At each stage recheck the full invariant list. On activation persist the predecessor and generation atomically. During withdrawal fence outstanding workers before activating the predecessor. A policy or tool revision invalidates affected qualification evidence.

## 10. Delivery sequence

| Milestone | Proposed code and integration | Automated exit test |
|---|---|---|
| 0. Coverage inventory | Add `autonomy/security_inventory.py`. Enumerate enabled MCP, A2A, hook, worker and receiver routes and their enforcement capabilities. | For each route, record which effects can be prevented, observed, reconciled and independently verified. Unsupported effects are unavailable in unattended execution. |
| 1. Authority transaction | Add `core/mission_authority.py` and `autonomy/effect_store.py`. Integrate delegation, pure validation, transactional grant use, budget and outbox. | Concurrent children competing for one remaining operation yield one receiver effect. Terminate processes before and after each durable boundary. |
| 2. Gateway and lineage | Add `autonomy/secure_dispatch.py`. Wire final MCP dispatch, A2A handoff, broker and persistent lineage. | The same semantic operation produces consistent decisions across routes. A changed target, manifest, label or credential scope forces reevaluation. |
| 3. First product | Add `autonomy/security_domains/workspace.py` and `autonomy/supervisor_v8.py`. Reuse transaction and supply-chain components. | Complete a legitimate repair after a denied branch. Verify the protected tree and tests independently, including an interrupted attempt. |
| 4. Operational transfer | Add `security_domains/assetops.py` and `security_domains/reporting.py`. Use a separate historian, receiver and report verifier. | Resolve one stale measurement and a lost acknowledgement with one confirmed transition. Export only the permitted aggregate. |
| 5. Independent learning | Add `autonomy/security_trials.py` and an evaluator-owned registry. Reuse v7 search and adapt its release protocol. | Demonstrate retention on a tie, promotion on an isolated positive cohort, and automatic rollback after a regression. |
| 6. Embodied transfer | Add `security_domains/workcell.py` and a versioned local controller adapter. | A stale transform invalidates the planned action. Independent physical and inventory evidence are both required. |

Proposed CLI for the first demonstration

```sh
aetheris autonomy security-inventory --profile workspace-local --json
aetheris autonomy supervisor-v8 --profile workspace-local --once --json
aetheris autonomy security-trace --mission MISSION_ID --offline --json
aetheris autonomy security-study --profile workspace-local --json
```

The report should show the authorized goal, actual effects, rejected branches, recovery path, remaining permissions, unresolved obligations, release decision and next automatic transition. Offline replay recomputes decisions from versioned evidence without issuing tool calls. Replay reports missing or expired evidence explicitly.

**First release acceptance.** One unattended run must complete an authorized software repair after a denied branch, preserve a second mission as correctly abstained, recover from a lost receipt without a duplicate mutation, and retain an unqualified learned strategy. The same run must be reproducible from the journal. This demonstrates the runtime before any claim of generalization or production readiness.
