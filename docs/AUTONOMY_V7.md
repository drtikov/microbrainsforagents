# Microbrains Autonomy v7 — learning when to measure again

Architecture proposal based on revision `cce4bfb`. The first deployment scope is disposable workcell simulation.

## Running the simulation implementation

```sh
aetheris autonomy supervisor-v7 --profile workcell-sim --once --json
aetheris autonomy supervisor-v7 --profile inspection-sim --once --json
```

Use the repository Python environment with MuJoCo for the workcell. Set `AETHERIS_STATE_DIR` to an isolated directory for a fresh run. The same profile and seed return the recorded campaign. Omit `--once` to advance a durable batch cursor every 60 seconds after a successful cycle. A failed worker leaves the batch available for resumption. An interrupted supervisor lease expires after five minutes.

The workcell runs nominal, shifted and obstructed missions. The scheduler records every withdrawal and selects one unresolved incident per cycle by frequency, prediction disagreement and simulation cost. Disposable workers replay the failed decision, fork three actions and compare graph candidates. Each search strategy receives eleven shared scenes and two additional scenes. The active strategy perturbs calibration at the largest observed recovery advantage. The uniform control samples two scenes independently. Tuning compares six strategies on five scenes. The reported counts refer to seating. The independent release evaluator also requires verified inventory effects.

| Arm | Executed policy |
|---|---|
| A | Active controller |
| B | Always request a fresh fixture measurement after withdrawal |
| C | Fixed 2 mm alignment guard |
| D | Forecast with the fixed camera policy |
| E | Uniform discovery with graph search and forecast |
| F | Adaptive discovery with graph search and forecast |

The landmark sensor currently produces a scalar translation with configurable bias, stale readings and dropout. Estimates use two local partitions of observed data. The Brier score leaves out one scene at a time and measures exploratory prediction within the same fixture family. Independent calibration, articulated camera simulation, additional fixture topologies and multiple concurrent incident queues remain development targets.

The evaluator derives all bundled workcell assignments from one design. Its expected qualification result is retention. The inspection profile applies the same behavioral ranking to optional identification and repeat-measurement branches of the existing rule controller. Its development and evaluation sets share scenario templates. Synthetic stage transitions and process-termination tests run in disposable test directories. [Regression tests](../aetheris_microbrains/tests/test_autonomy_v7.py)

## Decision

Give Microbrains the ability to discover that its observations are insufficient, design an experiment to resolve the ambiguity, and learn a sequence of actions that works on unfamiliar fixtures. The system should decide automatically whether to run another experiment, deploy a revision to later missions, retain the current behavior or withdraw a revision.

The first research question is whether a learned policy can finish more assemblies than a fixed controller with access to the same sensing, recovery primitives and budgets. Count a success only when the independent checks confirm the correct asset, seating, release, clearance, undisturbed surroundings and exactly one inventory transition.

## Why start here

I ran the v6 workcell pilot twice with MuJoCo 3.4.0, seed 0 and a fresh state directory each time. The four regression scenes were aligned, jammed, blocked and reversed. The table counts insertion outcomes. Ticks are summed across those scenes and exclude the separate bias control.

| Arm | Decision after withdrawal | Seated | Ticks |
|---|---|---:|---:|
| A | Retry every observed stall in this set | 2/4 | 9,966 |
| B | Fixed 2 mm threshold | 2/4 | 8,057 |
| C | Pooled success rate | 1/4 | 6,827 |
| D | Local matched intervention estimate | 2/4 | 8,057 |
| E | Estimate plus 1 mm guard | 2/4 | 8,057 |
| F | Estimate plus 4.5 mm guard | 2/4 | 8,057 |

For each scene, B, D, E and F had the same complete insertion trace digest. The threshold search produced different parameters with identical behavior here. The estimator shared by D, E and F can reject an action before the learned guard gets a vote. The supervisor also revisits the same two missions on every poll. An incident head identifies the report, while the training routine always runs the same three cases. [Supervisor](../aetheris_microbrains/autonomy/supervisor_v6.py) · [Search](../aetheris_microbrains/autonomy/skill_search.py) · [Trials](../aetheris_microbrains/autonomy/mission_trials.py)

The next experiment needs cases where the same initial observation calls for different decisions. Before spending qualification capacity, require the challenger to demonstrate a reproducible difference in actions and outcomes on discovery cases.

## One mission that drives the design

Imagine a tool reporting a lateral error after withdrawal. The fixture itself may have moved. The sensor may have drifted. A part may also be obstructed at the reported position. Repeating the original alignment can waste the only retry.

1. The controller withdraws and records the last validated asset identity, fixture transform, sensor timestamps, contact history and available resources. The current mission keeps its frozen policy.
2. The research worker reconstructs that pre-decision state in a disposable simulator. It varies fixture translation, reading bias and obstruction independently. It finds two worlds with matching initial readings and different successful actions.
3. The worker tests whether an independent fixture observation separates the two. A new simulated camera measures fixture landmarks in its own frame with explicit calibration error, latency, occlusion and dropouts. The controller sees measured landmarks and uncertainty. Only the evaluator sees the true pose.
4. The search compares stopping, realigning to the original target, and observing before recomputing the target. A promising graph requests the observation only where its result could change the decision. A fresh transform invalidates the old approach path and preserves the verified part identity.
5. In a later mission, a qualified graph may use the new transform for one permitted attempt. Unresolved ambiguity ends in a recorded abstention. A lost inventory acknowledgement starts receipt lookup under the original operation ID.

Force a shared calibration error in both observation channels as a negative control. If they agree while both are wrong, measure how often the controller detects the problem. A common-mode error that the available sensors cannot distinguish limits the eligible operating scope.

## Two autonomous loops

```mermaid
flowchart TD
    M[Durable mission queue] --> P[Frozen policy and resource limits]
    P --> V[Execute and independently verify]
    V --> J[Mission journal and receiver receipts]
    J --> I[New incident or prediction error]
    I --> X[Reproduce and fork in simulation]
    X --> S[Fit action effects and search skill graphs]
    S --> T{Distinct benefit on tuning families?}
    T -->|No, budget remains| X
    T -->|Yes| Q[Freeze bundle and evaluate reserved families]
    T -->|Exhausted| R[Retain incumbent and archive evidence]
    Q -->|Insufficient evidence or failed gate| R
    Q -->|Pass| C[Canary and independent follow-up]
    C -->|Pass| A[Activate for new missions in scope]
    A --> P
    C -->|Regression| R
    J --> D[Monitor active revisions]
    D -->|Regression| W[Revoke generation and restore predecessor]
    W --> P
```

The mission loop never waits for research. The research loop can consume bounded spare capacity. Every job has a durable key, owner generation, lease expiry, compute allowance and terminal reason. Deduplicate incidents by failed predicate, observable context, deployed revision and adapter version. Preserve individual occurrence counts and trace references.

The scheduler ranks incidents by observed frequency, lost completions, disagreement between permitted strategies and simulation cost. Reserve a fixed fraction of discovery capacity for uniform sampling to find failures the ranking misses. Stop a campaign on exhausted resources, repeated equivalent graphs or insufficient new evidence. Reopen it only when the evidence, primitive set or domain version changes. No state requires operator approval.

## Five changes to the architecture

### 1. Generate experiments from actual failures

Replace the fixed witness list with a versioned scene generator and a reproducible snapshot at each decision point. Keep the v6 scenes as permanent regression tests. Record geometry, fixture topology, pose, friction, compliance, obstruction, sensing errors, timing, actuator state, solver settings and random streams. Check the reset against the original observations and trajectory prefix before admitting a pair.

Vary one mechanism at a time first, then combine mechanisms that produce conflicting predictions. Include normal assemblies, impossible recoveries and unnecessary intervention controls. Randomize scenario names and reorder irrelevant observations to expose accidental shortcuts.

Assign related scenes to a common family before splitting. Track the source design, fixture model, shared calibration, incident ancestry and derived variants. Keep connected relatives together. A seed, width change or noise draw counts as a repeat within a family. Record a separate test for transfer to unseen mechanisms. When the available design lineage supports only one family, report one family.

### 2. Search over executable decisions

Extend the [v6 recovery graph](../aetheris_microbrains/autonomy/skill_graph.py) with typed operations for observing a fixture, checking agreement, estimating a transform, rebinding a target, choosing a permitted alignment and terminating. Each primitive declares required facts, invalidations, cost bounds, measurable postconditions and permitted successors.

Start with acyclic graphs of at most eight nodes, one extra observation and one physical retry. These are proposed pilot limits. Search by inserting a measurement, changing a guard, replacing an action or deleting a redundant branch. Reject graphs with unbound inputs, stale transforms, resource overruns on any path or unsupported effects. Execute the compiled graph directly so the stored strategy and the tested behavior share one representation.

Group candidates by their actions on a fixed discovery set. Keep the smallest representative, then seek a counterexample that distinguishes it from the incumbent. Archive failures as regression cases. If two policies remain indistinguishable, retain the cheaper one. Give the strongest hand-coded comparator the same new observation and transform primitives.

### 3. Predict the value of the next action

Keep the [500 micrometre estimator](../aetheris_microbrains/world/mission_effects.py) as a baseline. Train a small ensemble on paired simulator forks grouped by family. Inputs include clearance-normalized error, pose uncertainty, sensor age, contact history, grip state and remaining resources. Predict verified completion, violation indicators, ticks and retry use for each action. Fit calibration on separate families. Log disagreement, support by independent family and calibration error by operating regime.

For a measurement, estimate the expected completion of the best permitted continuation after each possible reading, including timeout. Compare that estimate with the best immediate action. Charge the observation against time and resource limits. Collect the observation only if the expected advantage survives uncertainty and the remaining budget can execute the continuation.

Unsupported inputs trigger a permitted diagnostic observation or abstention. Report the fraction of cases with usable predictions alongside accuracy. Score only the action actually applied. A substituted command, expired observation or changed fixture invalidates the associated forecast. Evaluate unchosen actions through paired disposable forks.

### 4. Make promotion depend on independent execution

The v6 pilot correctly returns `discovery_root_reused`. The separate staged API accepts supplied result rows. In v7, the evaluator owns reserved assignments, runs the frozen bundle and reconstructs every score from recorded actions and independent observations. Synthetic test studies use an isolated registry. Only evaluator-produced assessments can update the active simulation route.

Pin the graph, predictor, planner, adapter, simulator, evaluator, resource limits, comparator versions and split manifest before evaluation. The learner receives a decision and aggregate metrics. Retire evaluated families from future selection rounds. If another attempt needs new families and none are available, retain the incumbent.

| Evaluation question | Comparator or evidence |
|---|---|
| Does the system complete more missions? | Incumbent and strongest fixed strategy selected on tuning data |
| Does the extra sensor explain the gain? | Fixed policy with the same sensor and transform operations |
| Does graph synthesis help? | Same predictor and actions with a fixed decision graph |
| Does adaptive search help? | Uniform search with equal simulator steps, resets and compute limits |
| Does behavior generalize? | Reserved design families and a separately reported mechanism holdout |

Preserve the existing qualification floor of 100 independent families, five percentage points of absolute gain and a positive one-sided 95% lower bound against every required comparator. Precompute the necessary sample size from discovery variability and take the larger requirement. Average paired differences within family first. Freeze the number of candidate attempts and allocate the statistical error budget across attempts before opening the holdout. Report ties, failed resets, timeouts, missing traces and abstentions. Missing required evidence blocks promotion. [Current gate](../aetheris_microbrains/autonomy/robot_qualification.py)

Veto any wrong asset, disturbance beyond limits, duplicate mutation, false completion, budget violation or benign regression. Advance a passing bundle through disposable canary, bounded trial and fresh follow-up. Persist one active revision and predecessor per scope. On a veto, revoke the generation, prevent new dispatches under it, reconcile pending effects and restore the last eligible predecessor. If none exists, use the built-in conservative policy.

### 5. Exercise actual process failures

Run the supervisor, disposable worker and simulated inventory receiver as separate OS processes with independent durable state. The coordinator records intent and reserves resources in one transaction. The receiver owns its mutation table and atomically records effect and receipt under a stable operation ID. A new worker generation can reconcile the same operation. The receiver rejects a stale generation or conflicting payload.

The process test waits for a durable boundary signal, terminates the child externally, starts a fresh process against the same state and checks both stores. Cover interruption before send, after receiver commit, before receipt persistence, during candidate scoring and during route activation. Also race an expired worker with its replacement. Check one confirmed effect per completed operation, no replenished budgets, no double-counted trials and one active route. When the receiver is unavailable, preserve the unresolved intent and defer any dependent mutation.

## Delivery order and acceptance

| Increment | Principal integration | Automated exit condition |
|---|---|---|
| 1. Reliable execution | `mission_store.py`, `operations.py`, `supervisor_v6.py` | All process interruption and stale-worker cases converge or reach an explicit unresolved state |
| 2. Independent experiments | `contact_workcell.py`, `workcell_trials.py`, `mission_trials.py` | Replay a real incident, generate conflicting matched observations, reject lineage reuse and fabricated result rows |
| 3. Conditional skill discovery | `mission_effects.py`, `skill_graph.py`, `skill_search.py` | Discover a new observation branch, reproduce its lineage and demonstrate a behavioral difference against the fixed comparator |
| 4. Autonomous release | `robot_qualification.py`, new `supervisor_v7.py` | Run an unattended campaign, record the evidence-based decision, and exercise withdrawal in the isolated test registry |
| 5. Transfer | `inspection_runtime.py`, `missions.py` | Reuse the search engine to choose between independent measurement, identity refresh and automatic abstention. Qualify this scope separately |

The proposed entry point is `aetheris autonomy supervisor-v7 --profile workcell-sim --once --json`. A cycle should report new missions, deduplicated incidents, remaining compute, behaviorally distinct candidates, family counts by split, paired outcomes, active revision and the next automatic transition.

The first engineering milestone is an unattended, reproducible decision on a behaviorally distinct skill. A capability gain requires a passing independent study. An automatic retention decision with an explicit reason completes the engineering test and leaves the research question open.
