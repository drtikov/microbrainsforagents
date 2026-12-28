# Robotics after v5 · Autonomous manipulation, mobile inspection and recovery

Architectural proposal · 28 December 2026 · Simulation first, autonomous evaluation and release

## Local implementation and scope

With MuJoCo and NumPy installed, run the study or include it in the v5 supervisor. Use the returned study ID to reproduce the physics from stored end-effector commands and compare joint path digests and goal outcomes. Reuse the same state directory.

```sh
aetheris autonomy robot-study --seed 0 --json
aetheris autonomy robot-study --id STUDY_ID --json
aetheris autonomy supervisor-v5 --sorting --once --json
```

Omit `--once` on the supervisor for repeated unattended studies. A missing physics dependency leaves the inspection supervisor available. The [scene](../aetheris_microbrains/autonomy/sorting_scene.py) applies kinematic checks for a planar Panda path through the existing vectorized shield. MuJoCo simulates moving parallel jaws, a target, a distractor and one receiving bin. The simulated sensor reads ideal poses with injected observation faults. The arm dynamics, optical perception and deformable tactile sensors remain future work.

The [study](../aetheris_microbrains/autonomy/robot_study.py) compares a scripted controller, a linear fit to demonstration coordinates, contact monitoring, geometric lift prediction, a fitted mean lift height and selection between two fixed recovery strategies. Seed 0 completed 4, 4, 5, 5, 5 and 6 of eight cases respectively. Recovery consumed 28.14 simulated seconds versus 22.94 for the scripted arm across all assignments. Wrong identity and blocked motion remained unresolved. These cases share one physical layout and include development fault types. Treat them as regression checks. They cannot qualify a new revision. Replay checks the physics outcome. It does not rerun training or verify external sensor provenance.

The [transfer simulator](../aetheris_microbrains/autonomy/robot_transfer.py) exercises generation-based ownership, a grid route, a lift, a dock with discrete energy accounting and a persistent station receipt. Go2 and G1 are resource clients here. Full mobile robot dynamics, bimanual manipulation and real station metrology are outside this fixture.

Use `robot-study --recordings PATH` for offline JSON input. The root has schema `robot-recordings/1` and an `episodes` array. Each entry supplies `source` (cosmos, gr00t, isaaclab, newton, measured or mujoco), `episode_id`, `scene`, `controller`, `revision`, `calibration`, `clock`, `acquired_ns` at 20 ms intervals and corresponding seven-axis Panda `actions` in radians. Optional boolean `completed` labels on non-Cosmos sources are compared across matching scene, controller and episode IDs. Optional `predictions` carry `planned_digest` from the local action-array digest, `acquired_ns`, `predicted_xyz` and `observed_xyz` in metres in the same frame. The adapter audits recorded actions. Online provider inference, GPU training, independent measured follow-up and hardware deployment still require integration and validation.

## 1. Decision

Build a robot that can **discover that an apparently successful action failed, recover from the observed state and demonstrate that the task is complete**. Start with a fixed Panda arm sorting two similar parts. Then send a Go2 to verify the receiving station. Add a G1 mobile manipulation experiment once both tasks work independently.

The first research question is whether a prediction of the next scene helps Microbrains recover sooner than a strong controller with ordinary sensor feedback. A second question is whether automatically learned recovery skills improve completion on previously unseen failures at the same intervention budget. Both questions admit a negative result. The best deterministic controller should stay in service if it wins.

The first deliverable should run locally with a scripted planner, a simulated arm and an independent task evaluator. NVIDIA models enter through replaceable adapters. Every transition from training to retirement runs automatically. An unsupported profile exits with a recorded reason while other profiles continue.

## 2. What the current system can establish

| Repository evidence | Consequence for the design |
|---|---|
| In the recorded Panda exercise, the guarded trajectory reached 0 of 3 joint targets on both backends. Each baseline reached 2 of 3. These are milestones within one tracking task. [R38 results](R37_R41.md) | Diagnose tracking, time horizon and intervention separately. Add object-level completion before ranking policies. |
| The GR00T proxy captures time before inference. Its optional splicer can produce new rows, but the publication path updates the length and flattens the original chunk. The helper also pads or truncates vectors. [Proxy](../aetheris_microbrains/hosts/groot_policy_proxy.py) · [Splicer](../aetheris_microbrains/core/passivity_and_chunk_splicer.py) | Make the final trajectory a single immutable value shared by validation, publication and replay. Recheck observation age after inference. |
| The hardened stack already tracks assessed and returned command identity. The v5 emulator exercises duplicates, partial effects and lost replies using a simulated stand command and constructed feedback. [Runtime](../aetheris_microbrains/core/robotics_runtime_factory.py) · [Emulator](../aetheris_microbrains/autonomy/robot_effects.py) | Preserve the emulator for fault injection. Obtain the next observation from a separately stepped scene whose object state persists through retries. |
| The v5 recovery arms resolved all 20 scripted cases through takeover. Five closed and 15 correctly abstained. The learned specialist added no measured benefit in that run. [Study](AUTONOMY_V5_GUIDE.md) | Count completed physical tasks per assigned episode, who performed the recovery and what it cost. Keep correct abstention visible. |
| Existing NVIDIA integrations cover policy filtering, vectorized shielding, synthetic trajectory auditing and workflow generation. [Earlier integration proposal](V013_NVIDIA_ISAAC_PHYSICAL_AI_PROPOSAL.md) | Reuse these boundaries. Require a recorded execution on each actual backend before reporting compatibility for that combination. |

## 3. NVIDIA research translated into experiments

| Research direction | Proposed Microbrains experiment | Evidence that would justify keeping it |
|---|---|---|
| **GR00T 2** predicts future observations alongside actions and supports visually directed manipulation. [Research and technical report](https://research.nvidia.com/labs/gear/gr00t-2/) | Compare the expected object pose, visibility and contact phase with subsequent sensor estimates. Bind a visual target to a tracked object and camera calibration revision. | Earlier detection of dropped or displaced objects at a fixed false interruption rate. |
| **ASPIRE** uses execution traces to discover and reuse recovery programs. [Research](https://research.nvidia.com/labs/gear/aspire/) | Mine failed skill transitions, generate bounded repairs and test them on related and unrelated scenes. Store each successful repair with its applicability conditions. | More verified recoveries on unseen layouts than the best fixed repair library at equal retry cost. |
| **Cosmos simulation** supports streaming, action-conditioned sensor generation, including a bimanual example. [NVIDIA Cosmos Lab](https://research.nvidia.com/labs/cosmos-lab/blog/cosmos-simulation-distillation/) | Vary appearance and occlusion offline. Test whether a predicted scene distinguishes different actions from an identical starting image. | More reproducible perception failures per GPU-hour and higher held-out recovery after training. |
| **Scaling Touch** couples physical contact with tactile deformation in Newton. [NVIDIA Dex research](https://research.nvidia.com/labs/dex-robotics/) | Compare vision, vision plus wrench, and vision plus wrench plus calibrated touch during grasp and release. | Fewer dropped parts at matched task duration, with sensor drift and dropout included. |
| **Alpamayo 2 Edge** provides a navigation approach using predicted waypoints and a separate locomotion controller. [Navigation workflow](https://developer.nvidia.com/blog/enable-reasoning-based-robotic-navigation-with-nvidia-alpamayo) | Compare a learned waypoint proposer with a classical route planner when the intended inspection viewpoint becomes obstructed. | More usable observations of the correct asset per trip, with the same route permissions and energy budget. |
| **Isaac Lab 3.0 and Newton** support parallel training and simulation across physics backends. [Platform announcement](https://nvidianews.nvidia.com/news/nvidia-advances-isaac-platform-for-general-purpose-robotics-with-new-reference-humanoid-frameworks-simulation-pipelines-and-data) | Scale fault discovery after a local reference task works. Replay matched initial states in MuJoCo and Newton and quantify ranking disagreement. | Faster discovery of distinct failures that reproduce outside their originating simulator. |

Use the public [Isaac-GR00T N1.7 repository](https://github.com/NVIDIA/Isaac-GR00T) as the first model integration target. Treat GR00T 2 as an optional research adapter until the exact checkpoint, supported embodiment, action decoder and exposed prediction outputs pass local conformance tests. The published research describes joint prediction. A particular inference endpoint may expose actions alone. Record that distinction for every run. Panda is a task fixture here. Each model needs a compatible embodiment mapping or its own supported evaluation scene.

## 4. Architecture and ownership

```mermaid
flowchart TD
    M[Mission and bounded skill graph] --> P[Policy or motion planner]
    O[Time-aligned sensor observations] --> M
    O --> P
    P -->|candidate trajectory| V[Decode, splice and validate final prefix]
    P -->|optional forecast| B[Compare predicted and observed state]
    V --> C[Local controller and runtime checks]
    C --> S[Stateful simulator]
    S -->|sensor streams| O
    O --> B
    B -->|disagreement or missing evidence| M
    S -->|privileged scene state| J[Independent evaluator]
    O --> E[Effect ledger]
    C --> E
    E --> M
    E --> J
    J --> L[Offline repair search and paired trials]
    L -->|qualified version at episode boundary| M
```

**Controller process.** Own the device or simulator connection, current generation and fallback. Consume bounded buffers, check expiry and applicable constraints at each tick, and emit the actual command sequence. Keep model calls, Python database writes, image encoding and remote requests outside this loop. Each controller profile declares its update period, allowed jitter, observation limits and behavior on loss of input. Measure deadline misses under load before enabling that profile.

**Mission process.** Own asset identity, goals, evidence, resource reservations and the finite recovery budget. Request a new plan on a changed contact mode, invalidated target, expired prefix or confirmed failure. Only one generation may control an effector at a time. A navigation-to-manipulation handoff requires a stationary base, valid localization and a matching scene revision.

**Research workers.** Execute simulation batches, score episodes, reconstruct incidents, fit predictors and search for repairs. Serve an immutable revision to each episode. During overload, discard speculative forecasts first, reduce offline concurrency second and isolate an unresponsive worker. A missed controller deadline invokes the controller profile's own fallback.

### Interfaces to implement

All records carry schema version, run ID, episode ID, monotonic sequence, clock domain and provenance. Use typed fields for units, coordinate frames and action modes. Keep large image and tactile arrays in immutable blobs referenced by digest.

| Record | Essential fields | Consumer rule |
|---|---|---|
| Observation | Sensor acquisition interval, synchronization error, frame tree revision, calibration, track ID and generation, pose uncertainty, visibility, joint and contact state | Reject ambiguous identity, incompatible clocks and missing required channels. Treat occlusion as unknown. |
| Skill request | Goal predicate, target, permissible resources, required observations, deadline, retry and energy budgets, policy revision | A child skill may spend only the resources reserved by its parent. |
| Proposal | Source observation IDs, model and decoder revisions, ordered modalities, trajectory samples, step duration, optional forecast and horizon | Reject unsupported dimensions, units and control modes. Invalidate predictions when the executed action differs. |
| Validated prefix | Final serialized rows, start and expiry, state and map revisions, controller mode, generation, constraint report, payload digest | Publish exactly the checked rows. The controller rejects an obsolete generation. |
| Effect record | Operation ID, attempt ID, accepted sequence range, applied sequence range, sensor evidence, unresolved intervals, resulting state | Transmission, acceptance, motion and task success are separate events. |
| Evaluation | Frozen goal definition, evaluator revision, evidence source, outcomes, intervention owner, costs, failure family | Privileged simulator state stays on the scoring side of the process boundary. |

## 5. First engineering priority · Preserve the final command

1. Capture acquisition time and frame identity. Normalize device clocks using a recorded offset with an error bound. Sample a monotonic clock again on inference return and just before publication. Reject an unknown time conversion.
2. Decode modality names into an explicit robot profile. Require matching row counts and a complete joint map. Reject implicit padding, dropped axes and position-to-torque reinterpretation. Use a separate tested tracking controller for position targets.
3. Trim obsolete samples, blend the boundary if permitted and construct one canonical final trajectory. Recompute the applicable limits, collision margins, derivatives and contact constraints on the changed trajectory, including the transition from the current state. Drop unsupported tails.
4. Choose the largest validated prefix that fits the slot and deadlines. For a prefix of length `k`, require `start + k × dt + jitter_margin ≤ min(observation_expiry, plan_expiry, reservation_expiry)`. Account for clock uncertainty in each expiry. Reject an empty prefix. Recheck state drift before use.
5. Bind the validated payload, mode, expiry and generation in one versioned publication. The existing [shared-memory slot](../aetheris_microbrains/core/shm_sensorimotor_bus.py) has a fixed layout. Introduce a separate negotiated version for extra fields. Keep legacy readers on their original layout. Verify the consumer's decoded values and sequence against the published record.
6. Preserve both identities when a tracking controller converts a target into torque. Link each emitted torque to its target range, measured state and final runtime decision. Any subsequent change requires reassessment at that layer.

**Acceptance cases.** Force a quintic bridge whose first row differs from the original, a trim without a bridge, an inference delay crossing expiry, a reordered modality, a replaced scene during inference and a consumer restart during publication. Read back the slot and compare every sample. Inject an invalid intermediate waypoint between two valid endpoints. Require a refusal or a separately validated shorter prefix.

## 6. First mission · Sort, release and verify

Create a rigid-body scene with two visually similar, individually identifiable parts, two bins, a distractor and a camera whose view can be obstructed. Use the same initial physical state and disturbances across control arms. The policy sees camera and proprioceptive observations. The evaluator reads simulator object IDs, poses and contacts through a separate interface.

| Skill | Evidence needed to advance | Automatic recovery |
|---|---|---|
| Locate the requested part | One persistent track matching the requested ID across views | Obtain a second view. End as unresolved if ambiguity persists. |
| Approach and grasp | Target remains valid, predicted approach volume is clear, contact agrees with gripper state | Replan from the current pose or abandon that grasp candidate. |
| Lift and transport | Part moves with gripper, observed slip within the profile, receiving bin available | Invalidate the remaining prefix on unexpected contact loss. Reobserve and classify the new state. |
| Release | Gripper disengaged and target observed inside the destination volume | Reconcile delayed observations before issuing any new operation. |
| Verify | Correct part settled inside the correct bin for a predeclared dwell interval, tool clear and distractor undisturbed | Obtain another observation if hidden. Record a wrong placement separately from uncertainty. |

Define containment using the complete object geometry in the bin frame. Freeze the tolerance, settling speed, dwell interval, distractor displacement limit and maximum duration in the scene manifest. Test an object perched on the rim, a gripper still supporting the part, and a wrong part at the correct coordinates. A successful command reply alone satisfies none of these predicates.

### Example incident

The planner predicts that part A will remain attached during transport. The wrist camera becomes occluded and gripper feedback suggests an early release. Cancel the remaining transport prefix. The controller executes its validated transition for that contact mode. Request a fresh external view and reconcile the original operation. If A is already settled in the destination, finish without repeating release. If A lies in a reachable staging area, allocate a new attempt to reacquire it. Otherwise terminate the episode with the unresolved state and preserve the original operation ID.

### Durable recovery

Persist the operation reservation before dispatch. Store an idempotency key and generation at the receiving adapter where supported. On restart, query the receiver and compare the latest independent observations. A timeout leaves the application state unknown. Retry a mutation only after confirmed non-application or under an explicit receiver deduplication contract. A new task ID cannot clear an unresolved resource reservation. Revoke stale writers and continue unrelated jobs.

Extend [v5 effect replay](../aetheris_microbrains/autonomy/robot_effects.py) with process termination before send, after apply and before local persistence. Hide the emulator's true application count from the recovery process. Test both a receiver with durable deduplication and one with no query interface.

## 7. Learn when a prediction is useful

Start with a kinematic baseline. During transport it predicts a fixed object-to-gripper transform. Compare it with an action-conditioned forecast and with a detector using current sensors alone. For video predictions, estimate object pose, visibility and contact events using a frozen perception pipeline. Store the generated images separately from observations. Score the extractor against simulator labels on real scene renders before interpreting forecast errors.

Match forecast and observation by acquisition time, target generation, frame and applied action interval. Express translation error in the same frame and rotation error as the angle of the relative rotation. Use per-skill calibration data to choose thresholds and persistence windows. Give a missing forecast, unobservable target and changed action separate labels. If a trajectory was modified, request a forecast for the modified action or fall back to the baseline. Excluding modified actions silently would bias the sample toward easy cases.

Measure time from actual contact loss to detection, unnecessary interruptions per successful transport, missed events, forecast coverage and added inference latency. For probabilistic outputs, include calibration by horizon. A warning can trigger observation or invalidate a plan. The independent verifier owns completion.

**Counterfactual test.** Fork an identical scene before closure of the gripper. In one branch the controller closes on the part. In another it stops short. Reject a predictor for this skill if it routinely forecasts successful lifting in both branches. Repeat with a changed camera background and identical physics to test sensitivity to irrelevant visual changes.

### Tactile and contact extension

Reuse [TactileSlipAndSim2RealGuard](../aetheris_microbrains/core/passivity_and_chunk_splicer.py), [EnergyTankPassivityFilter](../aetheris_microbrains/core/hybrid_contact_passivity.py) and [wrench verification](../aetheris_microbrains/core/contact_wrench_and_bimanual.py). Introduce a sensor adapter that records contact patch location, normal and tangential load, saturation, bias, sample age and calibration revision. Run three progressive tasks, starting with rigid pick-and-place, then a compliant object and finally a two-handed transfer.

Keep the receiving and giving grippers on one shared transfer record. Advance ownership only after stable support and evidence of release. Test a stalled receiver, stale tactile frames and slip during overlap. Newton-derived tactile and force channels can share a contact model. Mark that common origin explicitly and use a second backend or recorded sensor traces to test correlated errors.

## 8. Autonomous skill discovery and qualification

Extend the [v5 curriculum](../aetheris_microbrains/autonomy/curriculum.py) with a robotics-specific evaluator. Keep its failure-family accounting and explicit fallback attribution. The inspection frequency table provides a baseline for deciding when to intervene. Robot recovery needs a representation of what to do next.

1. **Capture.** Save the last reproducible scene checkpoint before a failed predicate, the applied command history, sensor frames, controller state, outstanding reservations and random generator states. Verify replay against the original failure before generating variants.
2. **Generate.** Vary one cause at a time, then add combined disturbances. Use physical parameters for friction, joint lag and contact. Use Cosmos for appearance changes and candidate visual failures. Require a reconstructible physics case before counting a generated incident toward task qualification.
3. **Propose.** Search over a typed skill graph with finite branching, attempt limits and a total duration budget. Example repairs include observing from a second viewpoint, choosing another grasp and replanning to an available bin. Each node declares preconditions, expected effects, allowed controller modes and resource consumption. Reject graphs that change the verifier, expand permissions or contain unbounded cycles.
4. **Select.** Run each repair against the failing case, a nearby benign case, historical regressions and unrelated tasks. Discard any repair that violates a hard invariant. Rank the survivors by verified completion, then interventions, energy and time. Limit search by a frozen batch budget.
5. **Generalize.** Store the winning graph with its applicability region, parent incidents and evidence. Train a small selector to choose a validated repair or abstain. A new model, calibration, tool or controller revision creates a new evaluation scope. Transfer skill structure across robots only after rebinding its observations and actions.
6. **Release.** Progress through replay, shadow scoring, one disposable simulation canary, a paired trial, follow-up and scoped simulation service. Give each stage an expiry and a minimum evidence count. On regression, atomically restore the previous qualified revision, fence obsolete proposals and reconcile pending effects. If no compatible revision exists, isolate the profile.

An inconclusive result automatically retains the incumbent. A failed trial produces a new development incident while the sealed evaluation cohort is retired from future claims. The supervisor never waits for a human decision.

### Experimental design

| Arm | Policy and recovery | Question |
|---|---|---|
| A | Classical planner and fixed state machine | What can a deterministic system achieve? |
| B | Learned policy and the same fixed recovery | Does the policy improve task completion? |
| C | B plus sensor-based discrepancy detection | What does direct monitoring add? |
| D | C plus kinematic prediction | Does a simple prediction suffice? |
| E | C plus learned world prediction | Does learned prediction beat D at comparable cost? |
| F | Strongest frozen detector plus discovered repairs | Do learned repairs transfer to new failures? |

These letters are local to the robotics study. Keep the existing inspection study identifiers intact. Give every arm the same runtime constraints, deadline and recovery budget. Freeze the comparator using development data. Pair external disturbances by scene and physical event, such as first stable grasp. Include episodes that never reach the trigger in the primary denominator and report trigger coverage.

**Primary endpoint** is independently verified completions divided by all assigned episodes. Report unaided, repaired and fallback completions separately. Also report false completions, duplicate effects, missing outcomes, resource violations, stalls, energy per success, intervention duration, tail latency and GPU time per success. A stationary control must fail completion. A solvable benign case must succeed before a study can qualify a candidate.

**Proposed initial promotion rule.** Carry forward the v5 floor of 100 independent families and five percentage points of absolute improvement over the strongest eligible control. Plan a larger sample if pilot variance requires it. Freeze the sample size and analysis before scoring. Compute paired differences within families, weight families equally and resample whole families for a one-sided 95% lower bound above zero. A parent scene, its cosmetic variants and repeated seeds stay in the same split and statistical cluster. Keep entire asset sets and layouts unseen. Fewer independent families yield an exploratory result.

Block promotion on any observed false completion, duplicate mutation, wrong-object intervention, command mismatch or unauthorized motion. Count missing outcomes as unsuccessful and block release when audit evidence is missing. Require per-profile benign performance and latency within predeclared limits. When baseline completion is already at ceiling, predeclare a separate cost-reduction study with a completion noninferiority margin before collecting fresh data. Never switch endpoints after reading the results.

## 9. Mobile inspection and adjacent domains

The order below prioritizes reuse of verified outcomes and availability of an independent evaluator.

| Priority | Domain and first mission | New capability | Independent success evidence |
|---|---|---|---|
| 1 | Industrial inspection. Go2 visits two similar pump stations and obtains a valid reading for the requested pump. | Active viewpoint selection, sensor-to-asset binding, navigation recovery | Correct station and sensor footprint, valid acquisition window and matching inspection record. |
| 2 | Warehouse logistics. A mobile base transfers a tote to a Panda sorting cell. | Corridor ownership, handoff and capacity reservations | Tote identity, station occupancy, inventory transition and cleared source. |
| 3 | Manufacturing quality. Inspect a fixture after simulated assembly. | Geometric tolerances, tactile settling and defect localization | Independent simulated metrology confirms seating and identifies missing or misaligned parts. |
| 4 | Fleet charging and maintenance. Allocate a simulated dock to a returning robot. | Energy-aware routing, charger contention and health forecasts | Dock occupancy, independent energy increase and consistent reservation release. |
| 5 | Facility automation. Coordinate a delivery through a shared door and lift in a building twin. | Distributed state reconciliation and occupancy constraints | Destination arrival, cabin occupancy, door state and released reservations agree. |

### First combined demonstration

The Panda places a tagged inspection sample in a receiving tray. The mission service records the tray and expected station. Go2 reserves a route using the [fleet adapter](../aetheris_microbrains/hosts/rmf_fleet_adapter.py), visits the tray and acquires a second observation. The [inspection runtime](../aetheris_microbrains/inspection_runtime.py) checks observation validity and commits the result. A delayed handoff message, swapped tray or stale image must prevent closure until the discrepancy is resolved. A second robot competes for the corridor. Measure blocked time, fairness and completion under delayed release.

Upgrade the existing read-only corridor replay to an executable **simulation** resource manager with generation-fenced reservations. An expired lease removes permission to enter. Occupancy stays unknown until fresh evidence clears the resource. If the route is blocked, replan around it or terminate within budget. A robot can give up its destination reservation without falsely declaring its current corridor empty.

For G1, split movement into navigation, stable stance, reach and transfer. An embodiment-specific controller owns balance and support transitions. A changed support state invalidates pending manipulation targets. Start with delivery to a stationary tray before combining walking and manipulation. Compare task time and object stability with the two-robot arrangement above.

## 10. Delivery plan and compute boundaries

| Order | Proposed change | Automated exit condition |
|---|---|---|
| 1 | Fix the proxy publication path and add a versioned prefix contract in `hosts/groot_policy_proxy.py` and `core/shm_sensorimotor_bus.py`. | Exact readback after trimming and blending, expiry and restart tests pass. |
| 2 | Add a stateful Panda scene and separate evaluator under `robotics/`. Retain the R38 tracking diagnostic. | Benign task completes with a classical planner. Stationary, wrong-object, dropped and rim-balanced cases fail the goal. |
| 3 | Extend `autonomy/robot_effects.py` and add a mission coordinator beside `supervisor_v5.py`. | Crash injection and lost replies yield either a reconciled outcome or an isolated resource with no duplicate application. |
| 4 | Add policy, observation and forecast adapters under `hosts/`. Implement arms A–E. | Each backend reports its actual model, version and capabilities. The paired study measures forecast value and cost. |
| 5 | Add repair search and robot-specific qualification under `autonomy/`. Implement F. | A known regression is automatically withdrawn. A no-gain candidate stays offline. Family leakage tests pass. |
| 6 | Add Isaac Lab and Newton workers, tactile observations and offline Cosmos variants. | Reproduce selected failures across engines, quantify disagreement and record unsupported combinations. |
| 7 | Integrate Go2, the station handoff, then G1 and shared facilities. | Complete a combined mission, recover from a changed viewpoint and prevent stale ownership under contention. |

**Local development** uses recorded traces, scripted policies and MuJoCo. Run schema, replay, identity and fault tests in ordinary CI. Use analytical fixtures for plumbing and timing tests. Score physical interactions only on backends that represent those interactions.

**GPU evaluation** uses isolated workers pinned to model, runtime, robot description, asset and driver revisions. Reuse the [Newton bridge](../aetheris_microbrains/hosts/isaac_newton_bridge.py) and [Cosmos and OSMO workflow generator](../aetheris_microbrains/hosts/cosmos_osmo_bridge.py). Start with one reproducible worker per backend. Scale out after a recorded batch can be replayed. Track memory high-water mark, queue delay, job failures and useful episodes per GPU-hour.

**Measured replay** consumes timestamped sensor and command logs with provenance and calibration. Compare simulation and measured traces by skill, failure class and policy ranking. Repeated disagreement suspends use of that twin for selection. Any physical execution profile requires independent controller, fallback, timing and transport evidence for its own operating envelope. Simulation promotion grants simulation scope only.

The first release is complete when a single unattended study can show the exact published trajectory, observe a misplaced part, recover or abstain within budget, reproduce the outcome offline and explain why the candidate advanced or was retained. Publish zero gains and failed transfers alongside successful trials.
