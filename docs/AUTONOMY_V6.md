# Microbrains Autonomy v6

Architectural proposal · 28 December 2026 · Repository baseline `b2fac91`

## Implementation status — simulation pilot

Run the pilot with the robotics simulation dependencies installed. Set `AETHERIS_STATE_DIR` to an isolated directory for a fresh study.

```sh
aetheris autonomy supervisor-v6 --profile workcell-sim --once --json
aetheris autonomy supervisor-v6 --profile inspection-sim --once --json
aetheris autonomy mission-status --id MISSION_ID --json
aetheris autonomy replay-mission --id MISSION_ID --offline --json
aetheris autonomy rerun-mission --id MISSION_ID --json
aetheris autonomy skill-lineage --id SKILL_ID --json
aetheris autonomy experiment-report --id EXPERIMENT_ID --json
```

The supervisor returns mission IDs in `missions` and the workcell research IDs in `skill` and `experiment`. The same profile, case and seed resume the same mission. Without `--once` the supervisor polls that batch every 60 seconds. A new `--seed` starts a separate batch. In the workcell it changes identity only. It adds no independent geometry or failure family.

The aligned run transfers the sorted pose into the keyed fixture, checks a 50-sample release dwell and reconciles one simulated inventory receipt. The jam initially ends without a receipt. Research compares stopping with retrying after withdrawal, searches offset guards and executes six pilot policies on four scenes at a second width. A separate control biases the tool reading while keeping the obstruction fixed. The pilot retains the incumbent because discovery and evaluation share a root. The intervention estimates report empirical support and observed ranges. These are exploratory measurements.

The SQLite journal stores mission events, recovery decisions, insertion samples, trial results and skill lineage. Offline replay checks the recorded evidence without invoking physics or writing inventory. Rerun uses fresh disposable simulation and compares the engine and trace. The handoff is a coordinate conversion between fixtures with different part models. The pilot assumes an immutable fixture and a trusted local database. No hardware commands are issued.

The staged evaluator accepts preassigned cohorts through `mission_trials.register_study` and `advance`. Tests exercise promotion and withdrawal with synthetic rows in isolated databases. No independent cohort provider is bundled. The pilot measures insertion outcomes in its six arms. It does not establish full-mission gains or calibrated prediction. Inspection reuses the existing policy and independent audit across 20 paths. Its skill synthesis remains open.

The broader design below remains a roadmap where it describes general goal search, capsule compilation, worker leases, sealed independent evaluation, continuous learning across domains or physical deployment. The current planner has fixed prerequisites and at most one conditional realignment. Recovery tests simulate dispatch interruptions at durable boundaries. They do not kill operating system processes.

## 1. Product decision

**Build a system that can discover a missing skill while pursuing a mission, learn it in isolated experiments and demonstrate improvement on future missions.** The current mission proceeds under its existing permissions, deadline and recovery budget. A new skill enters service only after an independent evaluation. All decisions, including abstention, withdrawal and resumption, are automatic.

The four directions share one unit of improvement. A **skill revision** is a bounded, executable strategy for achieving a named postcondition under stated conditions. Its value is the change in verified mission outcomes when the system has access to that revision.

| Direction | Question it owns | Output |
|---|---|---|
| Mission planning and replanning | What must be established next to finish this goal? | A bounded plan, resource reservations and the next skill invocation |
| Causal predictive world models | Which permitted action is likely to change the outcome, and how uncertain is that estimate? | Ranked alternatives, uncertainty and testable hypotheses |
| Continuous experimentation | Under which conditions does the strategy work, fail or transfer? | Reproducible paired trials and an independent qualification decision |
| Skill synthesis and evolution | Which new executable behavior addresses the observed failure? | Versioned skill graphs with executable preconditions, budgets and recovery paths |

**First research question.** Can Microbrains learn when to observe, retry, realign or abstain and then complete more previously unseen missions than its strongest fixed recovery strategy at the same resource limits?

## 2. Why this is the next step

The v5 scripted inspection study produced 20 correct dispositions through takeover, comprising five closures and 15 correct abstentions. Prediction reduced turns from 52 to 32. The learned specialist added no measured benefit, and the deterministic controller already achieved the available closures. This benchmark is useful for detecting regressions and attribution errors. It has little headroom for demonstrating better completion. [v5 results](AUTONOMY_V5_GUIDE.md)

The robotics campaign already shows why learning a conditional strategy matters. A different grasp rescued a low-friction simulation but exceeded the fragile-part test budget. The five successful starting offsets share one underlying failure mechanism. The campaign currently tests a prescribed alternative. The next experiment should make the system discover and select the recovery from observable evidence. [Active testing study](ROBOTICS_ACTIVE_TESTING.md) · [Campaign code](../aetheris_microbrains/autonomy/robot_campaign.py)

Several building blocks already exist. The design keeps their operating scopes explicit.

| Existing component | Reuse in v6 | Required extension |
|---|---|---|
| [Skill capsule orchestrator](../aetheris_microbrains/core/skill_capsule_orchestrator.py) | Entry and exit conditions, progress watchdogs, effect modes and typed termination receipts | Compile a skill graph into capsule invocations and preserve parent budgets across nodes |
| [Dual-channel planner](../aetheris_microbrains/core/dual_channel_planner.py) | Frozen plans, fixed tool calls and branching on trusted values | Compile each new plan revision from the current validated facts and allowed primitive set |
| [Delivery host](../aetheris_microbrains/autonomy/deliveries.py) and [registry](../aetheris_microbrains/autonomy/store.py) | Transactional state, effect lookup, reconciliation and replay patterns | Add durable mission state, logical operation identity and generation fencing across restarts |
| [v4 specialist service](../aetheris_microbrains/autonomy/specialists.py) | Candidate selection, isolation, staged testing and automatic withdrawal | Scope the lifecycle to composite skills and mission-level evidence |
| [Tool prediction](../aetheris_microbrains/autonomy/tool_prediction.py) and [world planning](../aetheris_microbrains/world/planning.py) | Rule-based alternatives and bounded trajectory rollouts | Add action-conditioned outcome estimates, calibration and an explicit unsupported result |
| [Structural causal model](../aetheris_microbrains/core/causal_world_model.py) | Intervention and counterfactual query patterns | Supply domain-specific mechanisms. The existing graph models repository and code behavior. |
| [Robot qualification](../aetheris_microbrains/autonomy/robot_qualification.py) and [workcell trials](../aetheris_microbrains/autonomy/workcell_trials.py) | Pinned assignments, paired family scoring and resumable evidence | Bind the planner, model, skill, evaluator and domain adapter into one deployment revision |

## 3. First mission and product boundary

**Mission M1 — Assemble and account for one keyed part in simulation.** Locate the assigned part, establish fixture readiness, insert and release it, verify seating independently, then commit exactly one inventory transition for that asset. The sorting and insertion fixtures currently run separately. The first integration must implement an explicit handoff with an asset ID, pose, orientation, support state, tool state and timestamp. Record every state conversion. A missing handoff leaves the mission incomplete.

The goal is satisfied when all of the following hold in a compatible evidence window.

- The assigned part is in the assigned fixture and meets the frozen seating and orientation criteria.
- The tool has released the part and cleared the fixture for the required dwell.
- The distractor and fixture remain within their permitted change bounds.
- The receiver confirms one inventory mutation for the same part and operation.
- The trace contains the required observations, applied actions and resource accounting.

Start with two similar parts, a movable obstruction and a simulated station receiver. Vary view quality, fixture offset, contact response, response delay and reset quality. Include an easy mission, a recoverable mission, a mission with incompatible constraints and a mission where the correct outcome is unknown. The system should distinguish inability to complete from a verified reason to abstain.

**Mission M2 — Recover an interrupted inspection.** Bind the right asset, obtain an admissible reading, resolve inconsistent sources under a measurement budget and reconcile the final record. Reuse the mission engine and experimental protocol. Give the inspection domain its own sensors, actions and outcome verifier. Keep the existing inspection scenarios as regression controls and add multi-step cases where an early observation affects future choices.

M1 tests physical effects and uncertainty. M2 tests whether the same architecture transfers to software tools. Hardware actuation is outside the first release. Its admission requires an independently qualified hardware profile.

## 4. Runtime architecture

```mermaid
flowchart TD
    G[Goal and authority contract] --> M[Mission planner]
    O[Validated observation stream] --> B[Current facts and uncertainty]
    B --> M
    K[Versioned skill registry] --> M
    B --> W[Domain world model]
    W -->|Predicted outcomes| M
    M -->|One frozen skill invocation| C[Capsule executor and runtime checks]
    C --> A[Domain adapter]
    A --> O
    A --> E[Evidence ledger]
    C --> E
    E --> V[Independent outcome verifier]
    V -->|Progress, failure or unknown| M
    V -->|Reproducible incident| X[Experiment scheduler]
    X --> H[Paired simulation workers]
    H -->|Intervention evidence| W
    H --> S[Skill synthesis]
    S -->|Candidate| Q[Sealed qualification]
    Q -->|Scoped release or rollback| K
```

### Execution ownership

| Process | Owns | Behavior during loss or overload |
|---|---|---|
| Controller or tool adapter | Final admission, resource generation, command execution and receiver receipts | Enforce the profile's fallback when an invocation expires or loses authority |
| Mission coordinator | Goal, immutable plan revision, evidence requirements, progress and remaining budgets | Reconcile in-flight effects, resume from established facts, or isolate affected resources |
| Prediction worker | Forecasts and uncertainty for permitted actions | Return unsupported or time out. The planner uses its qualified deterministic strategy. |
| Experiment and synthesis workers | Disposable scene copies, training data and candidate graphs | Checkpoint completed trials, expire worker leases and retry idempotent jobs |
| Verifier and release service | Goal predicates, assignment manifests, comparisons and active revision pointers | Keep the last compatible qualified revision or use the baseline if evidence expires |

Run the first coordinator as a local process using the existing host registry. Start prediction and experiments as isolated workers. Keep inference, database writes and training outside controller ticks. Schedule research from spare capacity after mission obligations. Concurrency starts at one writer per resource and one experimental candidate per scope. The controller may revoke a generation immediately even if the coordinator is unavailable.

### Trust and information flow

The mission author supplies a desired outcome and a permitted operating envelope through a registered task profile. The profile fixes admissible tool types, argument bounds, observations, budgets, fallback and verifier revision. A model may propose a goal decomposition, hypothesis or skill graph. Deterministic validation binds that proposal to allowed operations.

The planner reads validated facts and separately marked forecasts. The verifier can access privileged simulator measurements. The policy sees only the observations declared in its profile. Training workers receive discovery and regression data. Qualification workers receive frozen artifacts and a sealed cohort. Generated skills have no operation for editing rules, changing evidence labels, resetting budgets or promoting themselves.

## 5. Contracts and persistence

Every record carries a schema version, scope, revision, monotonic sequence and provenance. Use immutable content digests for artifacts and a transactional head for mutable state. A scope includes domain, task, embodiment or tool contract, observation schema and environment class.

| Record | Essential fields | Invariant |
|---|---|---|
| Mission | Goal predicates, authority reference, scope, deadline, budget vector, resource IDs, fallback | A replan keeps the original goal and may only narrow authority |
| Belief snapshot | Facts, unknowns, source IDs, age limits, uncertainty, calibration and object generation | A prediction cannot become an observed fact through repeated use |
| Skill revision | Input and output types, preconditions, outcomes, primitive graph, cost bounds, parent revisions | Every exit is typed and every reachable path terminates within budget |
| Plan revision | Parent, dependency graph, selected skills, snapshot digest and invalidation predicates | A stale plan cannot dispatch after a newer generation takes ownership |
| Operation | Stable effect key, attempt ID, resource generation, command digest and receiver capability | One logical mutation retains its identity through retries and replanning |
| Forecast | Snapshot and action digests, model revision, scope, horizon, event probabilities and uncertainty | Scoring requires a matching applied sequence and evidence interval |
| Experiment | Hypothesis, treatment, control, intervention, lineage, seeds, resource caps, evaluator and split | Qualification assignments are committed before scoring |
| Release bundle | Planner, skills, world model, adapters, verifier compatibility, scope, generation, expiry and predecessor | The registry switches the complete compatible set atomically |

Proposed private tables are `v6_missions`, `v6_events`, `v6_operations`, `v6_artifacts`, `v6_assignments`, `v6_results` and `v6_routes`. Use a unique key on mission and event sequence, a separate unique key on logical operation and receiver, and one result per assignment and arm. Store large traces outside SQLite under content digests. Publish the reference only after the blob is durable. A losing writer discards its uncommitted proposal and reloads the winning state.

**Recovery protocol.** In one transaction reserve the budget, validate the resource generation and persist the intended operation. Dispatch through the adapter. Persist acceptance, actual application and observed effect as distinct events. If the process crashes between application and persistence, query the receiver and inspect independent evidence. Retry only after verified non-application or under a receiver's durable deduplication contract. Otherwise mark the effect unknown and isolate the resource. A new plan may continue independent branches. It cannot issue a replacement mutation to bypass the reservation.

## 6. Mission planning and replanning

Represent a mission as a directed acyclic graph of desired facts. Alternative skills may produce the same fact. For example, fixture readiness can come from a fresh station receipt or a permitted direct measurement. Each candidate has explicit observation dependencies, resource locks and failure exits.

1. **Validate the mission.** Resolve tools and typed predicates against the registered profile. Reject inconsistent goals, missing capabilities and impossible resource bounds.
2. **Work backward from missing facts.** Retrieve qualified skills capable of establishing each missing fact. Expand their preconditions until current evidence satisfies them or the expansion limit is reached.
3. **Filter first.** Exclude actions with expired evidence, insufficient remaining budget, conflicting reservations or unsupported controller modes.
4. **Rank feasible branches.** Prefer higher conservative estimates of mission completion. Within a declared equivalence band prefer fewer irreversible effects, lower recovery cost and shorter duration. Use a stable tie breaker. Score complete conditional paths where possible because stages may share a common failure cause.
5. **Commit one invocation.** Freeze its inputs, generation, postconditions and residual budget. Recheck them at dispatch. The existing capsule watchdog handles local stalls.
6. **Observe and verify.** Advance on newly established facts. If conditions change, invalidate only dependent nodes. Keep facts whose identity, freshness and calibration remain valid.
7. **Terminate explicitly.** Record verified completion, justified abstention, unresolved effect, exhausted budget or isolation. Record the responsible controller, synthesized skill and fallback separately.

The planner can choose a measurement when its expected effect on the next decision exceeds its cost and the profile permits it. Compute that value by comparing the best attainable outcome before observing with the weighted best attainable outcomes after each possible observation. Reserve enough budget to finish at least one branch. Do not spend the final action on information that cannot change the outcome.

Initial simulation limits are **32 expanded plan nodes, a four-skill prediction horizon, two replans per subgoal and one physical retry per mutation type**. These are tuning defaults. The profile can set tighter limits. Every expansion, measurement and retry consumes a persistent allowance. A repeated action with the same object, failed predicate and unchanged evidence generation triggers a different strategy or a terminal result.

## 7. Causal predictive world models

Use one query interface with separate domain models. The robotics model predicts contact, pose, support and task events. The inspection model predicts measurement validity, availability, delay and expected state transitions. The software model can reuse the existing dependency graph for code changes.

| Evidence level | Method | Permitted use |
|---|---|---|
| Domain rules | Known transitions, preconditions and deterministic constraints | Generate feasible branches and fallbacks |
| Observational forecast | Calibrated tables or small ensembles fitted to eligible traces | Rank alternatives within supported conditions |
| Tested intervention | Paired experiments from equivalent initial states with one assigned change | Estimate the local effect of that change in the tested environment |
| Transfer evidence | Matched independent scenes, second engine or measured follow-up | Expand the scope only where outcome and uncertainty checks pass |

In the sorting case, record a causal hypothesis in which pad condition changes effective friction, friction and jaw motion influence contact, and contact influences lift and placement. Mass, sensor latency and fixture pose can alter outcomes too. The learner sees measured slip, estimated friction and signal quality. The experiment worker can independently vary hidden friction and reporting bias.

For each intervention, estimate the mean paired difference in verified outcomes under the two assigned strategies. Preserve negative results and confidence intervals. When the evidence is observational, state the assumed confounders and return unsupported where treatment overlap is inadequate. If two explanations fit the trace, schedule a discriminating experiment or retain uncertainty.

**Critical example.** Harder cases receive more retries, so a raw association between retry and failure can be misleading. Fork matching pre-retry simulator states. Randomly assign the qualified retry or the existing fallback, keep the same budgets and disturbances, and score all assigned trials. Also compare the policies from mission start to capture any change in how often a retry becomes necessary.

Score forecasts by horizon using Brier score for events, position error for continuous targets, calibration by predicted probability, missed failures and coverage. Evaluate lead time at a fixed false interruption rate. A rejected or altered action invalidates the corresponding forecast. Report the invalidation rate. A model that loses calibration returns to shadow mode while the deterministic planner continues.

## 8. Skill synthesis and evolution

The first synthesis engine searches over a small typed language. Its vocabulary includes observing a named channel, invoking a registered capsule, branching on a trusted predicate, verifying an effect, reconciling an operation and returning a typed result. Represent a retry as another explicit node. Forbid recursive calls. Compile each graph into a frozen plan and bounded capsule calls. A local language model may suggest a graph through the same parser used by the enumerator.

### From incident to executable skill

1. **Identify a missing capability.** Cluster reproducible incidents by failed postcondition, observed context, scope and plausible mechanism. Prioritize recoverable mission losses by frequency, expected gain, uncertainty and experiment cost. A verifier defect or bad reset goes to infrastructure repair.
2. **Find a successful alternative.** Search from the same checkpoint using a permitted reference strategy. Require an equal time and resource envelope. Keep a solution requiring privileged state as a feasibility example, outside the deployable skill library.
3. **Generate candidates.** Extract successful subsequences and generalize object constants into typed parameters. Insert an observation, reorder independent operations, substitute an eligible capsule, split a branch or narrow a precondition. Seed the search with the incumbent and the simplest working witness.
4. **Prune before simulation.** Check all exits, types, permissions, lock ordering, resource consumption and evidence dependencies. Reject unreachable success paths and graphs with a success exit that lacks a verified postcondition. Canonicalize equivalent graphs by structure and parameter bindings.
5. **Select by execution.** Run the failure, a neighboring success, an incompatible profile and older regressions. Use a fixed search budget and progressively larger subsets. Rank eligible candidates by verified mission completion and cost. Freeze one winner for independent evaluation.
6. **Preserve lineage.** Store parent skills, modifications, opportunity ID, training families, assumptions and observed failure boundaries. Withdraw derived skills if a required dependency is revoked. Requalify compatible descendants before reuse.

### Example candidate

The following illustrative graph handles a stalled insertion. Predicate values come from the runtime. The graph has no access to the simulator's fault name.

```yaml
skill: recover_alignment
revision: 3
scope: keyed_fixture_sim
entry: [target_bound, insertion_stalled, controlled_contact, retry_available]
budget: {observations: 1, withdrawals: 1, insertions: 1}
start: withdraw
nodes:
  withdraw: {call: controlled_withdraw, verified: inspect, otherwise: isolate}
  inspect: {call: observe_fixture, verified: decide, otherwise: abstain}
  decide: {guard: correctable_alignment, "yes": align, "no": abstain, unknown: abstain}
  align: {call: realign, verified: insert, otherwise: abstain}
  insert: {call: bounded_insert, verified: verify, otherwise: isolate}
  verify: {check: depth_and_orientation_confirmed, "yes": done, otherwise: isolate}
  done: {return: insertion_confirmed}
  abstain: {return: no_admissible_retry}
  isolate: {return: unresolved_contact}
```

The parent mission still owns release, verification after release and the inventory mutation. The skill cannot mark the mission complete. A local handler for unresolved contact invokes the controller's registered contact-mode fallback before the mission records isolation.

### What qualifies as a new ability

For each winner, record whether it introduced a new sequence, observation-dependent branch, parameter choice or routing decision. Compare with the strongest fixed strategy and with the same graph after removing the changed edge. Report how many previously failed held-out missions became successful and how many previously successful missions regressed. Track model-only completions, learned-skill completions, deterministic fallback completions and justified abstentions separately.

## 9. Continuous autonomous experimentation

Maintain four independently versioned pools.

| Pool | Sampling rule | Decision supported |
|---|---|---|
| Discovery | Adaptive search, boundary tests and incident reconstruction | Which failures deserve investigation? |
| Development | Reproducible paired interventions and small candidate tournaments | Which mechanism and graph merit a trial? |
| Regression | Historical failures, benign controls, verifier mutations and resource-limit cases | Did a previously established capability break? |
| Qualification and follow-up | Preassigned hidden families and later disjoint follow-up episodes | Does the frozen revision improve the target population and keep its benefit? |

Assign root lineage before creating descendants. Keep alternate renders, nearby geometries, multiple seeds and repeated attempts from the same incident together. Group by tool lifetime or site where these induce dependence. The built-in workcell can supply useful paired interventions while its evidence remains a small number of roots. Generating 100 slightly different parts cannot establish 100 independent families.

The experiment scheduler reserves workers and compute by scope. Start with one research worker, at most 32 candidate graphs per opportunity, and a 60-scene discovery budget per strategy. Charge failed resets, timeouts, feasibility search and verification to the same campaign. Report discoveries per simulator step and per wall-clock hour. Equal scene counts can hide differences in solver work.

### Experimental controls

| Arm | Enabled behavior | Main comparison |
|---|---|---|
| A | Strongest fixed qualified controller and existing fallback | Operational baseline |
| B | A plus mission replanning over the existing skill library | B versus A estimates the value of replanning |
| C | B plus calibrated observational prediction | C versus B tests prediction |
| D | C plus intervention-derived action ranking | D versus C tests causal evidence |
| E | D plus synthesized skills discovered using uniform sampling | E versus D tests new executable behavior |
| F | D plus synthesized skills discovered by adaptive experiments | F versus E tests search efficiency and resulting skill quality |

Use the same allowed actions, model budget, execution limits, missions and evaluation predicates across arms. Match development compute for E and F. For a smaller first study, run A, B and F and reserve the other comparisons for attribution. Freeze the primary comparison in advance. Use paired starting states in simulation and randomize within assignment blocks for environments that cannot be cloned. Log each arm's model calls, verification time, CPU/GPU time and physical or simulated action cost.

### Acceptance and rollback

The primary endpoint is **verified mission completions divided by all assigned missions**. Include missing outcomes as unsuccessful and report evidence coverage. Evaluate required abstentions on a separate predeclared control set. A policy that avoids difficult missions cannot raise its score by dropping them from the denominator.

For the first simulation program, inherit the existing five-percentage-point improvement target and 100-family minimum. Use pilot variance to increase the sample when necessary. Average repeated observations inside each independent family, then weight families equally for the promotion estimate. Publish the assignment-weighted operational rate alongside this estimate. Require a positive one-sided 95% lower bound for the paired improvement against the frozen comparator. Fix stopping rules and the primary candidate before scoring. A fresh candidate requires a fresh sealed cohort or a predeclared sequential testing plan.

| Gate | Automatic decision |
|---|---|
| False completion, wrong asset, duplicate mutation, hard limit breach or unexplained trace loss | Block the candidate and withdraw the affected serving revision |
| Missing independence, insufficient coverage or inconclusive gain | Retain the incumbent and record which evidence is missing |
| Better aggregate score with a failing required profile | Keep that profile on the compatible incumbent. Require a new scoped evaluation before narrower release |
| Qualification pass | Replay the frozen bundle, run a disposable canary, a bounded trial and independent follow-up |
| Follow-up pass | Atomically select the bundle for its evaluated simulation scope and begin monitoring |
| Drift, expired evidence or revoked dependency | Fence old proposals, reconcile effects, restore the compatible predecessor or isolate the scope |

When a baseline already achieves the available completion ceiling, define a separate cost study in advance. Require a fixed completion noninferiority margin, a meaningful cost reduction and unchanged hard constraints. Preserve negative results.

## 10. Worked mission

1. The coordinator accepts a request for part A in fixture 7. It reserves the part, fixture and inventory operation, then selects the current qualified controller.
2. During insertion, measured depth stops increasing while load rises. The controller performs its bounded transition and emits a stall receipt. The mission invalidates the approach geometry while keeping the confirmed asset identity.
3. The world model lists alignment error, obstruction and sensor bias as plausible explanations. Existing evidence cannot distinguish them. One alternate observation is affordable. The planner requests it.
4. The observation establishes a correctable offset. If an eligible recovery skill already exists, the coordinator invokes it. Otherwise it uses the incumbent's permitted fallback or ends with an unresolved result and queues a research incident.
5. After a successful retry, the verifier checks seating through release and dwell. A lost inventory acknowledgment triggers receipt lookup using the original operation key. Only confirmed inventory and physical evidence complete the mission.
6. A research worker reproduces the stall, varies alignment independently of sensor bias and tests an obstructed fixture. A generated skill that retries every stall fails the obstruction control. A conditional candidate advances to the sealed study.
7. An eligible winner becomes available to later missions. The earlier failure remains a failure in the historical record. The system can replay which observation, prediction, action and verifier decision led to each outcome.

## 11. Implementation map

Keep the first implementation in the existing Python host layer. New module names below are proposed. Use the existing core boundary and keep simulation, training and optional model dependencies out of the trusted core.

| Proposed location | Responsibility | Main existing integration |
|---|---|---|
| `autonomy/missions.py` | Goal graph, fact dependencies, mission state machine and bounded replanning | `core/dual_channel_planner.py`, `autonomy/task_state.py` |
| `autonomy/mission_store.py` | Event journal, artifact references, leases, budgets and operation reconciliation | `autonomy/store.py`, `autonomy/deliveries.py` |
| `autonomy/skill_graph.py` | Typed graph compiler, resource checks, capsule bindings and execution receipts | `core/skill_capsule_orchestrator.py`, `core/skill_lifecycle_manager.py` |
| `autonomy/skill_search.py` | Opportunity ranking, witness extraction, graph transformation and pruning | `autonomy/curriculum.py`, `autonomy/factory.py` |
| `world/mission_effects.py` | Domain transition models, uncertainty, intervention estimates and forecast scoring | `world/experiment.py`, `world/planning.py`, `autonomy/tool_prediction.py` |
| `autonomy/mission_trials.py` | Assignment, paired simulation, blinded evaluation and staged release | `autonomy/robot_campaign.py`, `autonomy/robot_qualification.py`, `autonomy/workcell_trials.py` |
| `autonomy/supervisor_v6.py` | Mission scheduling, worker recovery, monitoring and CLI summaries | `autonomy/cli.py`, `autonomy/supervisor_v5.py` |

Provide a small domain interface with operations for describing capabilities, observing, invoking, reconciling, verifying, resetting a disposable environment and applying a declared simulation intervention. A domain without reset support can supply observation and replay evidence. An adapter without a trustworthy effect query cannot automatically repeat an ambiguous mutation.

The following CLI commands are proposed for incremental delivery.

```sh
aetheris autonomy supervisor-v6 --profile workcell-sim --once --json
aetheris autonomy mission-status --id MISSION_ID --json
aetheris autonomy replay-mission --id MISSION_ID --offline --json
aetheris autonomy skill-lineage --id SKILL_REVISION --json
aetheris autonomy experiment-report --id EXPERIMENT_ID --json
```

The supervisor discovers registered profiles and eligible missions, starts experiments during idle capacity, applies release rules and records withdrawals. Each CLI report should expose the current revision, observed outcome, initiating actor, remaining budget, missing evidence and next automatic transition. Offline replay consumes stored proposals, observations and applied commands. A separate simulation rerun must identify engine versions and any divergence.

## 12. Delivery sequence and exit tests

| Milestone | Build | Demonstration required before moving on |
|---|---|---|
| 1. Durable missions | Goal contracts, event journal, deterministic planner and baseline adapters | Complete a nominal mission. Kill the coordinator before dispatch, after application and before receipt persistence. Resume without a duplicate inventory mutation. |
| 2. Bounded replanning | Dependency invalidation, resource accounting and capsule execution | Recover from a changed fixture, preserve valid subgoals and terminate repeated failures within the original budget. |
| 3. Causal experiments | Matched forks, simple predictors and intervention estimates | Separate a changed physical condition from a changed sensor reading. Abstain on unsupported combinations and invalidate a forecast after command substitution. |
| 4. Skill synthesis | Typed search, witness extraction and regression archive | Generate a conditional graph absent from the initial library. Reject an always-retry repair and an always-abstain policy. Reproduce the winner from its lineage. |
| 5. Unattended qualification | Sealed cohort service, bundle registry, canary, follow-up and rollback | Exercise a positive synthetic cohort and a negative one through the normal entry point. Withdraw a deliberately regressed bundle. Report real experimental eligibility separately. |
| 6. Transfer | Apply the same engine to interrupted inspection | Reuse the mission and learning services, rebind primitives and requalify the new scope. Preserve the existing inspection and robotics regression results. |

**First demonstrable release.** One unattended run should complete a mission with an existing skill, encounter a second mission requiring an unknown recovery, produce a reproducible incident, synthesize a bounded repair, disprove a harmful alternative and explain the release decision. A small cohort should end in automatic retention. Demonstrating a measured capability gain requires the independent qualification study.
