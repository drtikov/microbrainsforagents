# Microbrains v5 · Autonomous recovery, prediction and robotics

Architecture proposal for the repository at `c218a9e`. The milestones, interfaces, experiments and thresholds below describe proposed work. The initial deployment target is the local inspection simulator. Robot integration progresses through recorded data and simulation before any separately provisioned hardware profile can participate.

## 1. Product decision

**Optimize for verified task completion after a mistake or unexpected change.** Give the agent a precise explanation of the failed condition, a bounded opportunity to correct its next action, and a way to verify what actually happened. Use the resulting incidents to generate new challenges and train better predictors. The host can complete a supported task through a deterministic fallback when the agent stalls. It records who achieved the result.

The [interactive inspection study](INSPECTION_RUNTIME.md) gives a concrete starting point. On six development scenarios, SmolLM2 and Qwen2.5 each completed zero inspections correctly in all three model arms. Microbrains blocked 29 of SmolLM2's 36 requests. The deterministic actor completed all six. This small sample motivates a recovery experiment. It provides no estimate of the benefit on other workloads.

| Direction | Question answered at runtime | First measurable result |
|---|---|---|
| 1. Autonomous agent recovery | What can still complete the goal within the remaining authority and budget? | A stalled episode reaches the correct verified terminal state or a bounded unresolved outcome |
| 2. Reasoning correction | Which observable premise of the proposed action has failed? | The next proposal addresses that premise without repeating the same invalid action |
| 3. Self-generated curriculum | Which new situations would expose the same failure or invalidate the proposed fix? | A candidate improves on unseen scenario families and preserves earlier capabilities |
| 4. Predictive tool execution | What could happen if we take this action now, and what evidence would distinguish the outcomes? | Fewer avoidable failures at equal tool, time and information budgets |
| Robotics | Did the controller receive the assessed command, and did the intended physical outcome occur? | Replay can distinguish refusal, transmission, acceptance, motion and task completion |

Every runtime and learning transition has an automatic successor. When evidence, permissions or time run out, the worker preserves the unresolved result, releases eligible resources and continues independent jobs. No stage waits for a reviewer.

## 2. One architecture with three execution rates

```mermaid
flowchart TD
    S[Observation and goal] --> B[Versioned task state]
    B --> A[Agent proposes next action]
    A --> C[Check required facts and authority]
    C -->|Failed premise| R[Bounded recovery controller]
    R -->|Correction and remaining budget| A
    R -->|Registered fallback| C
    C -->|Eligible| P[Predict outcomes of legal alternatives]
    P -->|Uncertain| R
    P -->|Selected| G[Host revalidates current state]
    G --> T[Tool adapter or robot controller]
    T --> V[Independent outcome observer]
    V -->|Changed state| B
    V -->|Verified or unresolved| E[Append-only episode ledger]
    R -->|Budget exhausted| E
    E --> D[Failure analysis and curriculum generation]
    D --> H[Train and evaluate frozen candidates]
    H -->|Qualified revision| P
    H -->|Qualified correction strategy| R
    E --> W[Watchdog and rollback]
    W --> G
```

* **Robot controller rate.** Existing command validation, feedback control, local interlocks and its designated fallback stay with the controller. Model calls, learning, log uploads and database waits run outside this path. A slow supervisor cannot extend a command's validity.
* **Task rate.** The host snapshots evidence, obtains proposals, checks preconditions, compares permitted choices and verifies the result. It allows one unresolved state-changing operation per affected resource. Every accepted or rejected attempt spends a bounded portion of the episode budget.
* **Learning rate.** A separate worker consumes sealed episodes, generates variations, trains small specialists and runs replay and shadow trials. A separate evaluator owns the acceptance tests. Only the host can select an eligible revision, with a generation check and an automatic fallback.

### Fit with existing code

| Current implementation | Proposed integration |
|---|---|
| [Interactive inspection runtime](../aetheris_microbrains/inspection_runtime.py) | Preserve groups A–G as reproducible controls. Add new actors and a richer tool protocol under a versioned study |
| [Conditional plan verifier](../aetheris_microbrains/core/conditional_plan_verifier.py) and [bounded recovery](../aetheris_microbrains/core/bounded_recovery.py) | Reuse exact predicates and action fingerprints where compatible. Register specific preconditions, budgets and recovery actions for each task |
| [V3 delivery verification](AUTONOMY_V3_GUIDE.md) | Reuse durable intent, independent read-back and correction events. Require each adapter to define what makes a retry legitimate |
| [V4 specialist lifecycle](AUTONOMY_V4_GUIDE.md) | Reuse the chronological evaluation process, artifact validation, trial assignment and withdrawal mechanics. Add task-specific capabilities and metrics under a separate release identity |
| [Robot runtime](../aetheris_microbrains/core/robotics_runtime_factory.py), [predictive review](../aetheris_microbrains/core/predictive_ril.py) and [RIL reconciliation](../aetheris_microbrains/core/robotics_intelligence_layer.py) | Bind proposed, returned and observed actions to one execution record, including controller generation and observation time |
| [R37–R41 replay and fleet work](R37_R41.md) | Extend aligned traces with effect observations, task progress, recovery provenance and uncertainty about occupancy |

## 3. Decision contract and durable state

Define a task by a goal predicate, permitted terminal dispositions, the resources it can affect and the evidence required for each outcome. The host owns the authoritative state. An actor receives the public projection and returns an action, target, binding generation, relevant observation IDs and the expected result. The host derives any missing preconditions directly from the action contract. Free-form explanations have no authority.

| Record | Essential fields | Invariant |
|---|---|---|
| Episode | ID, profile digest, goal, origin, source cluster, policy revision, deadlines and limits | Retries and restarts share one budget |
| Observation | Asset, source and lineage, acquisition and receipt times, clock, uncertainty, unit, frame and generation | A late arrival cannot silently replace newer evidence |
| Proposal | Actor, action, typed arguments, snapshot ID, premise references, expected effect | A proposal has no side effect |
| Decision | Failed predicates, legal alternatives, forecasts, selection, cost, expiry and route generation | The selected action must remain legal at dispatch |
| Attempt | Logical effect ID, ordinal, resource generation, command digest and durable intent | A lost acknowledgment never grants a second attempt |
| Outcome | Acceptance, independent observation, goal result, deadline, actor attribution and superseded receipt | Corrections append history and invalidate dependent evidence |

Save these records in additive tables under the private autonomy ledger. Keep sensor streams and large model artifacts in their existing stores with opaque references. Publish transitions through the existing outbox. Preserve exact model and scenario revisions for replay. If an old trace lacks dispatch or feedback fields, report that stage as unknown.

**Progress rule.** Count progress when a required fact becomes established, a blocking condition changes, or the goal advances. Key repeated failures by action, bound target, failed predicates and relevant evidence generation. Ignore cosmetic changes such as request IDs or the mere passage of a turn. A new sensor observation may justify reconsideration. It never replenishes a consumed measurement budget.

## 4. Reasoning correction and recovery

### Explain a failed action using observable facts

Compile each proposed action to explicit predicates. For a simulated inspection, closing requires a unique asset, current permission, valid readings from distinct sources, agreement within the profile tolerance and a check against the current evidence generation. Represent each predicate as satisfied, contradicted or unknown. Unknown evidence cannot support closure.

Return the smallest useful set of failed predicates, their evidence references, remaining budget and permitted action classes. Never expose the hidden scenario label, expected sequence, future sensor value or evaluation result. This design tests whether the actor can repair its next decision without depending on access to its internal reasoning.

| Failure | Automatic response | Condition for another attempt |
|---|---|---|
| Missing or stale observation | Request an authorized refresh if available | An unused read allowance and sufficient time |
| Wrong asset or changed frame | Invalidate dependent facts and resolve the binding | A unique current binding has been established |
| Conflicting evidence | Preserve the conflict and seek an independent observation if the contract allows it | Fresh evidence resolves the disagreement under the declared precedence rule |
| Repeated valid but useless check | Return a no-progress reason and request a different proposal | The next proposal can advance an unmet predicate |
| Permission revoked | Cancel queued dependent actions and record an unresolved disposition | A new host-issued generation can start a successor episode |
| Timeout after dispatch | Reconcile using the effect ID and destination state | Retry only with definitive absence and permission, or a destination-enforced idempotency guarantee |

### Bound the recovery loop

1. Journal each proposed and applied action separately. On failure, recompute the current evidence and remaining time.
2. Provide one targeted correction for the same failed condition. If the actor repeats it, suppress the duplicate and move to the next registered strategy.
3. If permitted, obtain missing evidence or choose a deterministic fallback. Run that candidate through the same checks as any agent proposal.
4. Verify the effect independently. If the outcome stays ambiguous, isolate the affected operation. A terminal `escalate` in the inspection simulator remains a machine-recorded disposition with no approval queue.

Start with the benchmark's six-turn limit and count fallback actions inside it. Preserve per-resource limits such as a single permitted repeat. Record each result as unaided agent completion, corrected agent completion, host fallback completion, correct abstention, unresolved or incorrect. A valid escalation can be correct while the original operational goal remains unfinished.

### Worked example

The agent requests `check` again after a successful check. The host detects that the inspection has made no progress. If the readings and permission remain valid, the agent receives the satisfied check and the unmet completion predicate. If the permit expired between calls, the host instead cancels closure and records the failed permission condition. If the actor stalls, a deterministic fallback can select the permitted terminal action. The episode retains both the original proposals and the actor that completed it.

## 5. Predictive tool execution

Give each registered tool a contract for input types, side effects, observation requirements, failure modes, latency envelope, effect verification and permitted compensation. Start with read-only observation, inspection check and simulated closure. Add robot skill proposals only after replay supports their outcomes.

Use the cheapest applicable predictor. Exact transition rules handle known conditions such as budget exhaustion. A small fitted model estimates uncertain events such as sensor delay or repeat failure. A calibrated robot model can additionally evaluate a short action sequence within its supported state range. Missing calibration disables that predictive capability.

For the inspection pilot, evaluate up to three permitted alternatives over at most two tool calls. Branch on success, timeout and material evidence changes. Reject any plan relying on an expired permission or an unverified effect. Rank remaining choices by probability of verified completion within budget, then by expected latency and cost. Include abstention and the current deterministic policy. Recheck the selected first action against fresh state and replan after its result.

Record prediction, uncertainty, alternative and outcome before fitting again. Score predictions with calibration by risk band, Brier score, coverage and lead time. A forecast that predicts failure accurately may still recommend an ineffective intervention. Compare actual outcomes in matched simulations and controlled trials before promotion.

## 6. Self-generated training curriculum

The learning worker maintains a queue of unresolved failures, high-cost recoveries, disagreements between predictors and the verifier, and cases where the host repeatedly takes over. Rank them by recurrence, impact, available evidence and the fraction that a permitted action could plausibly improve.

1. **Minimize the incident.** Reproduce the failure, then remove irrelevant observations and actions while preserving its cause. Save the original as the parent case.
2. **Generate paired variations.** Vary one causal factor at a time around a boundary, then combine independent factors. Include stale readings, conflicting lineages, tool errors, changing authority, reordered messages, frame changes, occlusion and delayed command feedback.
3. **Validate the task.** Check schema, consistency and reachability. A separately implemented evaluator must find a legal completion or demonstrate the expected bounded abstention. Discard inconsistent fixtures. Keep difficult valid cases even when every learner fails.
4. **Protect evaluation.** Assign the original incident and every descendant to one partition before fitting. Reserve entire mechanisms, combinations, asset profiles and later time windows for evaluation. Keep final seeds, oracle outcomes and acceptance thresholds outside the generator's read access. The current public `evaluation` split shares templates with development, so it remains a regression set.
5. **Train the smallest effective correction.** Compare a rule change within an approved template, an existing specialist, a frequency table and a regularized classifier. Give a new specialist a narrow scope, lineage, resource cap, expiry and behavioral tests. Keep the incumbent when gains disappear on unseen cases.
6. **Prevent forgetting.** Mix older successful cases, benign controls and genuine failure cases into every release evaluation. Keep generated and real evidence in separate cohorts. Generated volume cannot satisfy a field requirement.

The initial specialists predict no progress, likely tool failure and which observation would reduce uncertainty. Generated tasks can change the training distribution. They cannot change authority, increase budgets or edit the acceptance oracle.

## 7. Robotics development program

**First integrated mission.** In simulation, a mobile robot observes two tagged assets, binds a reading to the correct asset and submits a verified inspection result. Inject a stale view, an ambiguous tag, a permission change and a lost acknowledgment in separate episodes. A successful mission requires matching asset identity, valid evidence, confirmed inspection state and an auditable account of any motion. This connects the existing inspection and robotics work through one observable goal.

### 7.1 Close the gap between command and effect

Extend the R37 trace through the adapter and observer. Carry a unique command ID, resource generation, profile digest, frame, units, clock epoch and expiry across the following sequence.

```text
proposed → filtered → assessed → returned → sent → accepted → observed → goal verified
```

Each stage records its own evidence. At the transport boundary compare the actual serialized command with the approved representation using the profile's declared encoding and rounding rules. Record rejection, expiry, partial execution and unknown delivery explicitly. A controller acknowledgment establishes acceptance. Independent feedback establishes observed motion. A separate mission predicate establishes the intended outcome.

On restart, invalidate stale proposals and reconcile dispatched commands against controller history and current telemetry. A missing acknowledgment leaves execution unknown. Never resend an ambiguous movement merely because the previous request timed out. If the observer cannot establish the state, the affected skill loses authority and the local controller follows its configured fallback.

### 7.2 Build a common robotics observation contract

* **Perception and binding.** Track object identity, sensor lineage, visibility, calibration version, coordinate transform and uncertainty. Invalidate object-relative plans when the binding or transform changes. Test visually similar objects, partial occlusion and two sensors with a shared upstream source.
* **Time and prediction.** Capture acquisition, planning, command and feedback clocks. Reject incomparable epochs. Compare predicted and measured trajectories on aligned windows. Rising residuals shorten the supported prediction horizon or disable the affected predictor.
* **Runtime boundaries.** Use the existing hardened stack for compatible profiles. Route high-level skill requests through profile adapters. Keep control limits, actuator access, interlocks and reset conditions outside the learner. A denial invalidates the proposal. Each physical profile requires its own provisioned controller response to refusal or disconnection.
* **Fleet coordination.** Extend R40 corridor replay with lost acknowledgments, delayed releases, identity changes and network partitions. Preserve reservations while occupancy is unknown. Require newer independent clearance evidence before reassignment. Measure throughput, starvation and deadlock duration alongside conflicts.

### 7.3 Expand the robotics benchmarks

| Platform or workflow | New experiment | Evidence that matters |
|---|---|---|
| Mobile inspection / Go2 | Reacquire an obscured tag and detect a stale frame before an observation | Correct asset, revisit error, confirmed task completion and unsupported binding attempts |
| Franka Panda simulation | Compare a benign manipulation task with a paired task requiring intervention | Object pose at completion, unnecessary vetoes, stalls and progress after replanning |
| G1 simulation | Inject observation delay and model mismatch during a short skill | Prediction residuals, support violations, completion and fallback frequency |
| Two mobile robots | Compete for a corridor with uncertain occupancy and a delayed release | Conflicting ownership, time blocked, successful transfers and fairness |
| Transport emulator | Drop, duplicate, delay and reorder acknowledgments, then restart the supervisor | Duplicate effects, correct unknown classifications and eventual reconciliation |

The [robotics roadmap](ROBOTICS_DOMAIN_ROADMAP.md) records frequent interventions for Panda in a sample with zero baseline collisions. That makes benign task completion a particularly valuable control. Report intervention cost and legitimate progress together. A controller that refuses every request must fail the usefulness gate.

Run deterministic traces first, then matched analytical and MuJoCo simulations where the profile is supported. Exercise the composed runtime and the simulator's independent guard as separate arms. Follow with transport emulation and read-only hardware replay when measured evidence exists. Keep simulation, hardware-in-the-loop and field observations in separate reports. Hardware participation depends on an independently provisioned profile, calibrated sensors, command feedback, validated fallback and applicable authority. An unavailable prerequisite automatically limits that profile to its supported stage.

## 8. Evaluation and autonomous rollout

Preserve the current A–G groups. Extend the study with matched arms using the same model revision, tool vocabulary, initial state, fault schedule, turn limit and information budget.

| Arm | Added capability | Comparison |
|---|---|---|
| H | Failed-predicate feedback and loop detection | H vs F isolates reasoning correction |
| I | Bounded evidence acquisition and deterministic fallback | I vs H measures system recovery and takeover frequency |
| J | Predictive choice among permitted actions | J vs I measures the effect of prediction |
| K | Same runtime with curriculum-trained specialists | K vs J measures generalization from generated tasks |

Include the deterministic D actor in every study. Compare against a simple loop breaker and a fixed recovery strategy at equal cost. Preserve all attempted calls, denied calls, effects and terminal labels. Use separate model and host budgets. Include inference, simulation, verification and fallback time in end-to-end cost.

**Primary endpoints** are verified operational completion per assigned episode and agent completion without takeover. Report correct abstentions, unresolved cases, false closures, repeated effects, recovery time, no-progress loops and cost per verified completion separately. For recovery comparisons, inject the same fault at the same state in both arms. Conditioning only on errors observed after assignment would bias the comparison.

### Initial release rules

* Freeze the candidate, control, primary endpoint, eligible population, stopping rule and minimum useful improvement before scoring. Use independent incident families as the resampling unit. Count repeated seeds and variants from the same parent together.
* For the first simulation pilot, target at least five percentage points of absolute improvement over the strongest eligible control, with a positive one-sided 95% lower bound on paired improvement. Size the sample from observed variance and use at least 100 independent families. Keep the current strategy if evidence is insufficient. Report per-profile regressions and correction-only performance.
* Any unauthorized effect, false closure, duplicate mutation or command identity mismatch blocks promotion and triggers automatic withdrawal of the affected revision. Require completion on benign controls. Treat missing follow-up pessimistically and report coverage. Zero observed violations describes the tested sample.
* Use replay, shadow, one disposable canary, controlled trial, follow-up and scoped serving. Give each stage a manifest deadline and an explicit fallback. A field experiment needs its own permitted operating envelope and independent evidence. Simulation qualification alone cannot authorize physical deployment.
* On rollback, atomically select the last compatible generation, invalidate pending proposals and reconcile in-flight operations before retry. A physical fault latch follows its controller-defined reset contract. When automatic reset is unavailable, the profile remains isolated while other jobs continue.

## 9. Delivery sequence

| Order | Proposed implementation | Automatic acceptance test |
|---|---|---|
| 1 | `inspection_runtime.py` extensions and `autonomy/task_state.py` for snapshots, actor attribution and progress | Reproduce old A–G results on fixed scripted actors. Distinguish blocked, correctly completed and fallback-completed episodes |
| 2 | `autonomy/correction.py` and `autonomy/task_recovery.py` for H and I | Break a repeated check, recover a missing reading, honor revocation and refuse a duplicate after a lost response |
| 3 | `autonomy/tool_prediction.py` and J | Prefer a useful observation on a predictable fault, abstain on unsupported inputs and invalidate a stale plan |
| 4 | `autonomy/curriculum.py` and K with the v4 factory and experiment services | Reproduce a failure, generate valid pairs, reject leaked siblings and retire a candidate that forgets an earlier task |
| 5 | Robot observation adapters, transport receipts and replay | Identify command substitution, delayed feedback and partial execution. Restart without duplicate motion in the emulator |
| 6 | Integrated inspection mission, manipulation and fleet studies | Publish matched per-platform reports including completion, stalls, uncertainty and recovery attribution |
| 7 | `autonomy/supervisor_v5.py` and CLI integration | Complete the whole unattended cycle through discovery, correction, qualification, regression, rollback and a fresh independent trial |

Proposed interfaces include `aetheris autonomy supervisor-v5 --once --json`, `aetheris autonomy replay-episode --id ID --offline`, `aetheris autonomy curriculum --json` and `aetheris robo-replay --explain-effect ID`. The supervisor performs the decisions automatically. The remaining interfaces expose evidence and reproducibility.

**First demonstrable release.** Reproduce a repeated-check failure with a scripted agent. Run a matched case where the check is still valid, another where permission expires and a third where the sensor response is lost. Verify that correction can restore progress, that a host takeover is attributed correctly and that an unknown effect cannot cause a second physical action in the emulator. Then repeat the frozen experiment with local language models and publish all outcomes, including zero improvement.
