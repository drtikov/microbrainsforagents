# Microbrains Autonomy v9 — autonomous inspection and recovery on Jetson

Architecture proposal · 29 December 2026 · Repository baseline `7937f8e`

## Running the pilot

The implementation adds an autonomous simulation pilot. The numbered sections below describe the target architecture. The following commands run without NVIDIA hardware, ROS, model weights, a network connection or additional Python packages.

```sh
aetheris autonomy robot-inventory --json
aetheris autonomy supervisor-v9 --once --json
aetheris autonomy robot-trace-v9 --mission MISSION_ID --offline --json
aetheris autonomy robot-study-v9 --json
```

Use the `mission` field of a supervisor result as `MISSION_ID`. Omitting `--once` runs successive batches with a 60-second pause. A supervisor restarts from the last durable batch. Repeating the same one-shot assignment reads its existing terminal record. Use a fresh `--seed` for another assignment and a distinct `AETHERIS_STATE_DIR` per deployment revision, device or provider. The state directory holds the mission journal, effect ledger and local work-order database. Retain all three for offline verification. Each simulated order starts at version zero. Runs never command a physical device.

The supervisor permits one front view and two additional observations. Each request expires after 150 simulated milliseconds. An uncertain command isolates that assignment. After a restart a recorded request without a response stays isolated. A confirmed digital effect can be reconciled by its original operation ID. Contradictory readings, repeated ambiguity and revoked authority prevent completion. An audit can be consistent for an isolated mission. Only `verified` indicates a completed order.

The study freezes 14 assignments, fits view choices on two sets of 12 discovery probes, and scores 98 paired assignments. The built-in replay uses synthetic hints and estimated energy. The discovery and evaluation assignments share one fixture family. In the seed-zero pilot both the fixed sweep and adaptive strategy completed seven of seven feasible cases. The release decision was `retained`. The automatic rollback exercise uses a separate test registry. It grants no deployment authority. Missing or partial cost observations suppress hourly and energy efficiency estimates.

### Optional backends

| Selection | Requirements and evidence |
|---|---|
| `inspection-replay` | Default analytical fixtures. The 14 cases cover ambiguity, stale timestamps, glare, occlusion, delayed hints, pressure, source conflicts, revocation, loss of a receipt, resets, partition and missing feedback. |
| `isaac-inspection` | Explicit opt-in with an Isaac Sim Python environment. The headless adapter builds a two-pump USD stage, positions a camera and evaluates geometric visibility through a screen. Gauge values, timing and faults remain synthetic. No RTX image interpretation or measured actuator feedback is claimed. |
| `orin-isaac-hil` | Explicit opt-in on a detected Orin Nano. The client exchanges bounded messages with the simulator over mutual TLS. It records transport latency separately from the simulator clock. The built-in temperature and memory probe leaves throttling unknown. Optional inference stays disabled until a provider supplies complete health evidence. |
| `orin-nano-8gb` | Inventory only. Device identification and import discovery do not qualify a memory budget, driver or deployment. |

Use `robot-inventory --profile PROFILE` before selecting a backend. The inventory reads metadata without starting a GPU runtime. A missing explicit backend returns exit status 2. Invalid offline evidence returns 1. An inventory report is a prerequisite check only.

For the HIL transport, provision a dedicated CA and separate workstation and device certificates. Set `AETHERIS_HIL_CA`, `AETHERIS_HIL_CERT` and `AETHERIS_HIL_KEY` to local file paths on each host. On the workstation set `AETHERIS_HIL_BIND` to the lab interface address and run `python -m aetheris_microbrains.hosts.inspection_hil` in the Isaac environment. On the Nano set `AETHERIS_HIL_HOST` to the certificate hostname and port, for example `sim.lab:8443`. Run `aetheris autonomy supervisor-v9 --profile orin-isaac-hil --once --json`. A session accepts at most three ordered observations. A disconnect or expired session stops that attempt.

### Integrating a deployment

An optional trusted Python distribution can register an entry point in `aetheris.inspection_v9` named for the selected advanced profile. Set `AETHERIS_INSPECTION_PROVIDER` to its exact `module:factory` value to opt in. The factory takes `(seed, case)` and returns a simulation session with `manifest`, `observe(request)` and `close()`. Providers run in process and need the same trust as the host. The manifest and packet examples are in [the replay adapter](../aetheris_microbrains/hosts/isaac_inspection.py). Supply bounded structured observations and keep large media outside the journal. Keep evaluator labels inside the simulator.

* A Cosmos or other visual provider may attach a view suggestion bound to epoch, sequence, pose, asset and calibration. The selector discards expired hints. A hint cannot satisfy either measurement. [The model adapter](../aetheris_microbrains/hosts/cosmos_edge.py) also scores held-out forecasts and checks the first prefix of a proposed action against an embodiment contract.
* A Jazzy ROS or NITROS provider must supply a position-interface graph with a single enrolled publisher for `/inspection/view`. This is a configuration check. The existing Humble controller is unchanged.
* [Transfer checks](../aetheris_microbrains/autonomy/inspection_transfer.py) cover inventory stop and count evidence, ownership handoff, manipulation prefixes and paired engine divergence in shadow mode. [The OSMO helper](../aetheris_microbrains/hosts/cosmos_osmo_bridge.py) builds two batch tasks for a pinned image containing the CLI. It does not submit jobs.

The [v9 tests](../aetheris_microbrains/tests/test_autonomy_v9.py) cover CPU replay, a mock provider, gateway session logic, offline evidence, interrupted writes and fault handling. The recovery test terminates a subprocess immediately after a receiver commit. The optional TLS test uses a temporary certificate and a loopback connection with the analytical simulator. Hardware timing, live TLS interoperability on the Nano, rendered perception, Cosmos inference, Isaac Lab training, live ROS transport, multi-engine physics, fleet deployment and independent-family qualification remain unverified. No physical deployment, real model performance or hardware compatibility certification follows from this pilot.

## 1. Investment decision

Build a robot that can **notice an ambiguous observation, choose where to look next, verify the result and finish an industrial inspection autonomously**. Run the application on a Jetson Orin Nano Super against a robot and plant simulated on an RTX workstation. Start with a stationary inspection head, then reuse the same interfaces on a mobile platform and in a manipulation cell.

The first technical question is whether a robot with a limited observation budget can complete more correct inspections than a fixed camera sweep with the same sensors, movement permissions, time and compute. The business measure is verified inspections per operating hour, including travel, retries, failed visits and downtime. Track watt-hours per verified inspection alongside it.

This direction joins three pieces Microbrains already has. The [v7 learner](AUTONOMY_V7.md) can compare conditional recovery graphs. Its adaptive strategy and fixed camera policy both seated three parts in the same five tuning scenes. The [v8 runtime](AUTONOMY_V8_AGENT_SECURITY.md) can reserve authority and reconcile a receiver effect. The [inspection evaluator](../aetheris_microbrains/inspection_runtime.py) can reconstruct the decision from sensor history. V9 makes a new view a real intervention with a cost, a changed camera pose and independently measurable consequences.

| Priority | Domain | What makes it worth pursuing | First verifiable outcome |
|---|---|---|---|
| 1 | Industrial visual inspection | An additional viewpoint can resolve identity, occlusion or glare. The existing operational audit supplies a separate check. | Correct asset, supported measurement, correct disposition and one matching work-order receipt where authorized |
| 2 | Warehouse inventory and mobile inspection | Reuses the same perception, identity, route reservation and receipt logic across many locations. | Correct shelf and item, independently verified count, no repeated inventory entry |
| 3 | Contact-rich assembly and machine tending | Existing MuJoCo stalls can be reproduced under different renderers and fixture models. | Verified grasp, insertion, release, clearance and protected surroundings |
| 4 | Multi-robot inspection and handoff | A second robot can supply an independent observation when the first loses coverage. | One active task owner, verified handoff and a single final disposition |

Make domain 1 the release target. Keep the others as specific transfer tests. A successful inspection policy earns authority only within its tested scope.

## 2. First unattended mission

The scheduler assigns a pump, an inspection window, a permitted camera workspace and a work-order transition. Two similar pumps are visible. A tag is partly hidden and glare obscures the dial. The workstation owns the hidden asset map, actual gauge value, occluders and fault schedule. The edge process receives only the robot's camera streams, encoders, authorized observations and task contract.

1. Establish the initial camera transform, calibration revision and timestamp uncertainty. Bind the asset using the registered landmark geometry and asset identifier. Preserve multiple hypotheses while a binding is ambiguous.
2. Obtain a geometric reading and uncertainty interval. A small visual model can propose a dial region. Cosmos may identify ambiguous visual evidence or suggest which view could disambiguate it. A typed validator checks the candidate against the asset schema.
3. If identity or the reading remains uncertain, score the allowed actions. These initially comprise a fresh frame, a different prevalidated view, an independent instrument query and abstention. A second exposure can improve visibility while retaining the same source lineage.
4. Reserve an observation slot and, for movement, a separate motion slot. Check the current transform and workspace. After motion, verify the applied pose and capture a fresh frame. Invalidate image-space facts tied to the old view.
5. Compare the reading with a separately sourced instrument observation under the domain's unit, time and uncertainty rules. If the observations disagree, preserve the conflict. A second model reading the first image is still one source.
6. Submit the permitted transition against the expected order version. A missing acknowledgment triggers lookup by the original operation ID. Verify receiver state and unmodified neighboring orders before declaring completion.
7. End in verified completion, justified abstention, resource isolation or unresolved effect. The scheduler continues independent missions. A blocked asset stays unavailable until a machine-verifiable recovery condition is satisfied.

No runtime transition waits for human approval. The host supplies the enrolled policy, instrument identities and permitted operating envelope. An external interlock, expired authority or an unverified reset prevents automatic resumption of the affected operation. The supervisor may proceed with other eligible work.

## 3. Hardware and software placement

NVIDIA's December [Microduck demonstration](https://huggingface.co/blog/nvidia/from-prompt-to-action-agentic-control-of-microduck) is a close reference for the first hardware-in-the-loop experiment. Isaac Sim runs on a workstation while the application and controller run on Jetson. The [project's Cosmos recipe](https://github.com/NVIDIA-AI-IOT/Microduck-with-Jetson/blob/main/docs/cosmos3-edge.md) specifically uses INT4 image understanding. This is the workload to reproduce first. Keep the existing Microbrains planner as the baseline and add a compact language planner only as an experimental arm.

| Compute location | Initial assignment | Resource and compatibility gate |
|---|---|---|
| Jetson Orin Nano Super 8 GB | Mission state, camera ingestion, lightweight geometry and detection, local evidence buffer and optional Cosmos reasoning | Verify peak shared memory, camera continuity, inference p99, sustained clocks, temperature and power together. The board has 8 GB LPDDR5 and a 7–25 W power range. [NVIDIA specifications](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/) |
| Linux RTX workstation | Omniverse Isaac Sim, OpenUSD assets, RTX sensors, hidden truth, fault injection and headless simulation | Start with the Isaac Sim 6.2 minimum of an RTX 4080 class GPU, 16 GB VRAM and 32 GB RAM. Prefer 64 GB system RAM for the lab. Schedule large models separately until measured headroom permits concurrency. [Requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html) |
| Local control host or existing robot controller | Synchronous reference producer, controller checks, driver feedback and independent stop handling | Match the controller interface, scheduling model, measured latency and stopping behavior of that device. The Nano may emulate the application side during HIL. |
| Optional Jetson AGX Orin or Thor | Larger perception pipelines, local action-model experiments, multi-camera and mobile manipulation workloads | Benchmark the exact model and embodiment. NVIDIA reports 15 Hz for a post-trained Cosmos 3 Edge action workload on Thor. Treat it as a separate experiment. [NVIDIA results](https://huggingface.co/blog/nvidia/cosmos3edge) |
| Optional GPU infrastructure | Batch replay, Isaac Lab experiments, larger Cosmos teachers, distillation, GR00T adaptation and held-out evaluation | Use distinct GPU pools for rendering, training and evaluation. Require an RTX-capable rendering worker where the scene needs it. [Cosmos model matrix](https://docs.nvidia.com/cosmos/latest/cosmos3/model_matrix.html) · [OSMO architecture](https://nvidia.github.io/OSMO/main/user_guide/architecture.html) |

### Compatibility strategy

* **First integration.** Candidate versions are Isaac Sim 6.2.0, Ubuntu 24.04 and ROS 2 Jazzy on the workstation. Use the Isaac Lab `release/3.0.0` line for the corresponding simulator experiments. Pin a tested commit, Python version, container digest, driver and scene assets. [Simulator ROS installation](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_ros.html) · [Isaac Lab compatibility table](https://github.com/isaac-sim/IsaacLab)
* **Edge.** Reproduce the [Microduck Jetson configuration](https://github.com/NVIDIA-AI-IOT/Microduck-with-Jetson) on JetPack 7.2 and L4T 39.2 first. Test each subsequent maintenance image separately. The [JetPack archive](https://developer.nvidia.com/embedded/jetpack-archive) lists Orin support and corresponding Linux versions. Rebuild TensorRT engines for the qualified device and runtime. Keep known-good engines in a separate immutable slot.
* **Acceleration.** Qualify Isaac ROS 5.2 packages individually against a recorded camera stream and live HIL traffic. Pin camera driver, middleware and negotiated formats. Check for missing disparity, stale transforms and silent point-cloud loss even when nodes report healthy. The [December release notes](https://nvidia-isaac-ros.github.io/v/release-5.2/releases/index.html) document package-specific fixes and limitations. A plain ROS image path remains the reference.
* **Controller compatibility.** The repository's [canonical chainable controller](../ros2_ws/src/aetheris_safety_controller/README.md) targets Humble. Maintain its existing test lane. Build a Jazzy adapter and prove the same command and lifecycle behavior before combining it with the workstation stack. Start HIL with a simulator-native inspection adapter. Never bridge raw effort references across ROS distributions.

### Three Cosmos workloads

| Mode | Data path | Required test |
|---|---|---|
| Edge vision | One selected crop or frame → structured object candidates, ambiguity class and suggested view | Compare INT4 with a reference model and geometry-only control on identical scenes. Record abstentions, wrong identities, timeouts and memory pressure. |
| Offline world prediction | Recorded initial observations and candidate actions → possible future observations | Evaluate against withheld real simulator transitions. Compare with persistence and the existing paired estimator. Generated frames remain synthetic evidence. |
| Action proposals | Embodiment-specific observations → bounded trajectory candidates on a separately provisioned worker | Require an explicit action-space decoder, joint order, units, reference frames, horizon, gripper semantics and controller validation before simulation. |

The [Cosmos 3 Edge model card](https://huggingface.co/nvidia/Cosmos3-Edge) specifies embodiment-dependent action dimensions and reports BF16 testing. The Microduck INT4 deployment is a distinct reasoning configuration. Treat each precision, model component and runtime as a different bundle. A compatible tensor shape alone cannot establish compatible action semantics.

## 4. Processes, trust and timing

```mermaid
flowchart LR
    subgraph W[RTX workstation]
        S[Isaac Sim and OpenUSD]
        T[Hidden world state and evaluator]
        S --> T
    end
    subgraph J[Jetson]
        F[Sensor synchronization]
        V[Geometry and optional Cosmos]
        P[Mission planner and skill graph]
        G[Authority and effect reservation]
        F --> V --> P --> G
    end
    subgraph C[Control boundary]
        D[Local trajectory validator]
        A[Single command producer]
        D --> A
    end
    S -->|Robot observations| F
    G -->|Expiring skill request| D
    A -->|Applied command| S
    A -->|Feedback| F
    G -->|Work order| R[Idempotent receiver]
    R --> T
    T --> Q[Independent qualification]
    Q -->|Scoped revision| P
    F --> L[Flight recorder]
    L --> B[Replay and experiments]
    B -->|Frozen candidate| Q
```

**Control boundary.** The planner proposes a skill. The executor checks target, current state, remaining authorization, collision geometry, trajectory continuity and stop feasibility. The local controller owns actual execution. Preserve `sequenced_stop_v2` for compatible effort-controlled systems with one synchronous in-process writer. Use a distinct adapter for position-controlled inspection hardware. The existing controller requests zero effort under its stop conditions. Verify the actual stopping response separately for each platform. Keep a hardware protective stop independent of the model, network and host scheduler. Industrial cell deployment requires application-specific integration and validation. [Controller contract](../ros2_ws/src/aetheris_safety_controller/README.md) · [ISO 10218-2:2025 scope](https://www.iso.org/standard/73934.html)

**Clock boundary.** Record device acquisition time, source clock ID, sequence, converted local steady time, synchronization uncertainty, arrival time and simulator epoch. A bridge maintains a bounded clock mapping and rejects samples when the mapping expires. For admission use the oldest required input and add clock uncertainty to its age. A simulation reset, rewind or clock discontinuity starts a new epoch, invalidates queued commands and requires a fresh coherent observation. Never renew a timestamp merely because inference finished.

**Starting experiment budgets.** Use 15–30 Hz camera acquisition, a bounded queue of two frames per stream, one outstanding visual reasoning request and up to two extra observations per inspection. Run the first vision benchmark with a stationary camera and a two-second advisory timeout. A completed inference must still match the active scene, pose and calibration. Derive controller deadlines from measured device behavior and the motion envelope. The vision timeout grants no motion authority.

**Resource degradation.** Measure a geometry-only baseline, then add detection, recording and INT4 inference one at a time. Hold each profile under sustained load, inject contention and log memory high-water marks, frame gaps, p50/p95/p99 latency, missed control deadlines, thermals and energy. Reject a configuration on out-of-memory termination, a lost mandatory input or a deadline violation. Disable optional inference first. Use an enrolled remote route only when its data policy and latency permit it. Otherwise switch to the qualified local fallback or abstain. Restore the richer profile after a healthy observation window and a successful probe.

## 5. Evidence and operation contracts

The current [v8 workcell adapter](../aetheris_microbrains/autonomy/security_domains/workcell.py) calls the simulator again during verification. A fresh rollout answers whether a result is reproducible. To establish what happened in one mission, capture the original driver feedback and independent sensor observations. A verifier must be able to decide that case with the robot disconnected.

| Versioned record | Required contents | Rejection condition |
|---|---|---|
| Deployment manifest | Robot and sensor serials or simulation IDs, calibration, software and model hashes, engine build, runtime, power profile, allowed skills, controller contract | Device, calibration, tool or model differs from admission |
| Observation set | Mission, epoch, frame IDs, acquisition intervals, sequence, transforms, uncertainty, source lineage, references to retained data | Missing source, stale timestamp, unknown transform or mismatched epoch |
| Visual hypothesis | Input IDs, model revision, proposed asset candidates, supporting regions, ambiguity and abstention reason | Unknown asset, malformed region, unbound frame or expired evidence |
| Skill request | Stable operation ID, target, preconditions, state generation, permitted motion envelope, budget, expiry and expected postcondition | Changed world state, exhausted grant, conflicting payload or uncontrolled command path |
| Execution record | Proposed, admitted and actually applied commands, local sequence range, interventions, termination reason and observed final state | Missing applied interval, stale lease or command outside the admitted envelope |
| Mission outcome | Independent sensor checks, receiver version, untouched-resource checks, final disposition, remaining obligations and evidence digest | Any required fact remains unsupported |

Use the [flight recorder](../aetheris_microbrains/core/flight_recorder.py) for bounded event capture and MCAP export. Keep images in a retention-controlled store referenced by digest. Record synchronization metadata before frame selection. Drop optional video before mandatory control records. Correlate every evidence stream by mission, epoch, operation and attempt. On a recorder gap that prevents verification, suspend further consequential effects and report incomplete evidence.

### The two kinds of recovery

**Physical action.** If the controller disconnects after accepting a movement, reserve the affected workspace and mark the outcome unknown. Query the controller's last accepted sequence and collect a fresh independent pose. When both confirm the postcondition, continue from that state. If they disagree, isolate the resource. If the operation definitely did not begin, a new motion still requires fresh admission. Never replay a physical command because a network acknowledgment was lost.

**Digital mutation.** Reuse the [v8 effect store](../aetheris_microbrains/autonomy/effect_store.py) and [dispatcher](../aetheris_microbrains/autonomy/secure_dispatch.py). Keep the original operation key and expected resource version. A read-back must confirm the same asset and payload. Permit bounded redispatch only when the receiver contract supports atomic deduplication. Preserve unknown outcomes across process and power loss. Fence stale workers at the receiver as well as in the journal.

### Security and autonomy

* The mission service grants typed actions such as observing a named sensor, requesting an enrolled view or committing an eligible work-order transition. Child agents debit their ancestor's budget. A model cannot add tools, raise limits, alter the evaluator or clear a protective stop.
* Keep camera text, labels, QR contents, voice, network messages and model responses in the observation channel. Reject instructions embedded in those inputs as sources of authority. Bind any agent tool call to the original mission, site, target and audience using the v8 gateway hooks.
* Separate simulation, HIL, shadow and physical identities. Use authenticated, scoped ROS communication and process isolation. Restrict command publication to the local enrolled producer. Verify the running topology and exercise a disposable conformance test before granting a motion route. A graph description alone establishes configuration intent.
* Permit read-only shadow evaluation on recorded hardware observations. A new research revision can automatically enter previously authorized simulation or HIL experiments. It cannot broaden its deployment class. Physical operation requires an independently commissioned envelope and machine-verifiable prerequisites. A latched condition that requires an external reset remains isolated.

## 6. Omniverse and Isaac development pipeline

### Digital twins and independent evidence

Build an OpenUSD asset package per installation. Separate immutable equipment geometry, physical materials, sensor calibration, lighting, randomized changes and evaluator-only truth into layered assets. Resolve and hash all dependencies. Keep ground-truth annotations, unoccluded segmentation, scene graph names and fault labels off the agent transport. Check that the same application can run against recorded observations without access to the stage.

Use [Isaac Sim Replicator](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/replicator_tutorials/tutorial_replicator_isaac_randomizers.html) for pose, illumination, material and occlusion variations. Add camera-specific exposure, timestamp jitter, imaging artifacts, missing depth, lens contamination and correlated calibration errors. Calibrate these distributions against independent recordings when available. Gate each scene on geometry, scale, camera intrinsics, exposure and a reproducible initial observation before scoring.

Use MuJoCo as the fast regression reference, Isaac Sim with RTX sensing for the visual experiment, and a compatible Newton or PhysX configuration for a separate contact study. State which physics and rendering backends each job actually used. Replay the same initial conditions and control intentions across engines. Compare contact order, dwell, slip, applied-action deviation and policy ranking with tolerances fixed before evaluation. Disagreement creates a new research incident. Two engines rendering one asset still share a design family.

### Learning the value of an observation

For each ambiguous snapshot, fork every feasible observation under matched world conditions. Estimate the probability of a verified outcome after each possible continuation, including sensor failure, stale results and timeout. Subtract the baseline completion probability, then charge measured time, energy and additional observation cost. Reject inadmissible actions before ranking. Choose an extra view only when the conservative estimated benefit exceeds the configured cost and the remaining budget can execute the continuation.

Start with a tabular or small calibrated estimator grouped by ambiguity, viewing direction, visibility, measurement disagreement and resource state. Predict which observation could change the decision. Compare with the [existing local predictor](../aetheris_microbrains/autonomy/adaptive_skills.py) and a blind fixed sweep. Track Brier score, calibration by source family, coverage, wrong confident answers and cost per resolved ambiguity. Treat missing independent calibration as an explicit limitation of the bundle.

Introduce Cosmos at three separate points. First, compare its semantic suggestions with the geometric pipeline on frozen observations. Second, use offline predictions to prioritize experimental forks, while retaining a uniform exploration budget. Third, evaluate learned proposals only where a compatible embodiment decoder exists. Validate all three contributions independently and deploy the smallest qualified combination.

### AI infrastructure

| Job | Artifact | Execution rule |
|---|---|---|
| Capture and minimize | Redacted incident, initial snapshot and reproduction recipe | Keep original evidence local unless an explicit data route permits transfer |
| Generate variants | Versioned USD layers, seeds, source lineage and sensor traces | Reuse immutable assets and reserve held-out families before training |
| Train and compare | Policy, estimator, calibration report and compute ledger | Use Isaac Lab and [Isaac Lab-Arena](https://github.com/isaac-sim/IsaacLab-Arena) where benchmark adapters exist |
| Build for deployment | Target-specific TensorRT engines, schema, golden inputs and rollback bundle | Recheck output agreement and timing on the actual device |
| Qualify | Paired mission outcomes, invariant checks and per-device measurements | Independent evaluator owns hidden assignments and all promotion records |
| Activate and monitor | One active generation per scope and a named predecessor | Switch between missions, reconcile in-flight work first and automatically withdraw failed revisions |

Use a local job queue on a single workstation initially. Add NVIDIA OSMO once jobs span machines or compete for separate GPU pools. Extend [the existing Cosmos and OSMO bridge](../aetheris_microbrains/hosts/cosmos_osmo_bridge.py) so each workflow step launches a real workload, validates its output schema and records the executing hardware. A printed workflow, imported class or successful container startup cannot satisfy a training or HIL gate. Keep the evaluator's credentials and held-out assets separate from training workers.

## 7. Transfer to adjacent robotics domains

**Mobile inventory.** Add a wheeled robot with local odometry, camera and depth. Evaluate visual SLAM and nvblox mapping against a recorded reference before enabling route proposals through Nav2. Preserve unknown space as unknown. Invalidate affected routes after relocalization or a map generation change. Verify the stop position and shelf identity before taking stock. Reuse [fleet reservations](../aetheris_microbrains/hosts/rmf_fleet_adapter.py) for shared resources. A timed-out reservation does not establish that a corridor is empty.

**Manipulation.** Add a calibrated overhead and wrist camera, measured gripper state and force observations to the [keyed insertion task](ROBOTICS_CONTACT_WORKCELL.md). Compare a deterministic planner with cuMotion using the same obstacle map. Check XRDF spheres, joint mapping, scene age and collision margins independently. Evaluate [GR00T action chunks](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/policy.md) as another proposal source. Revalidate each executed prefix and discard the remainder after a changed transform, unexpected contact or controller intervention. [Isaac ROS manipulation components](https://nvidia-isaac-ros.github.io/v/release-5.1/concepts/manipulation/index.html)

**Fleet cooperation.** A second robot may be sent to inspect a different viewpoint only if its sensors provide useful additional evidence and shared resource leases permit travel. Track common calibration, map, model and training ancestry. Correlated observations cannot count as independent confirmations. During a network partition, stop assigning contested resources. Reconcile ownership, physical occupancy and work-order receipts before dispatch resumes.

## 8. Evaluation, release and rollback

### Precommitted experiment

| Arm | Policy | Question |
|---|---|---|
| A | Fixed single view with geometric checks | How much ambiguity exists? |
| B | Fixed multi-view sweep | What do extra observations buy? |
| C | Deterministic conditional views | How far do simple rules get? |
| D | Learned view selection using geometry | Does learning improve view choice? |
| E | D plus Cosmos visual evidence | Does semantic reasoning add value? |
| F | E plus Cosmos-guided experiment selection | Does guided discovery outperform uniform sampling at equal compute? |

Give all arms the same mission permissions, maximum observation slots and deadline. Also run a deterministic selector with the same Cosmos inputs as E to isolate the effect of learning. Freeze the best eligible fixed comparator on tuning data. Count all assigned missions including unavailable sensors and resets. Use verified completion on feasible missions as the primary endpoint. Report justified abstentions on infeasible missions separately.

Group scenes by connected ancestry of installation, equipment design, camera calibration and source recordings. Hold out entire groups and maintain an additional mechanism-shift study. Different seeds, renders, simulator engines or synthetic variations of the same recording count as repeats. Retire evaluated families from future selection rounds. Publish the exact independent family count, paired deltas, uncertainty and reasons for missing evidence.

**Proposed promotion criteria.** Preserve the v7 floor of 100 independent families for generalization, increase it when a prespecified paired power analysis requires more, and require at least five percentage points of verified completion gain with a positive one-sided 95% lower confidence bound against the frozen comparator. Set the number of candidate attempts and error allocation before evaluation. Measure a separate efficiency result at equal completion with a predeclared equivalence margin. A tie favors the simpler qualified policy. A small HIL experiment can qualify the integration path while a capability claim remains pending.

Any wrong-asset mutation, unauthorized command, missing mandatory command interval, duplicate effect, unsafe continuation after revoked authority or false completion blocks the revision. Report exposure counts and uncertainty even when no such events were observed. On regression, invalidate the revision generation, fence pending dispatches, reconcile effects and restore the predecessor at a verified boundary.

### Required fault campaigns

| Injected condition | Expected autonomous behavior | Evidence |
|---|---|---|
| Stale photograph or delayed Cosmos reply | Discard mismatched evidence and obtain a fresh observation if affordable | Frame sequence, pose and epoch |
| Glare, blocked tag or conflicting instrument | Choose another view, request an independent source or abstain | Original hypotheses and view-selection record |
| Shared calibration drift | Detect using an independent reference or declare insufficient support | Calibration lineage and withheld reference |
| Jetson memory pressure or thermal throttling | Shed optional model load and retain the qualified fallback | Power, temperature, frame gaps and deadline distribution |
| Network partition during movement | Controller follows the commissioned local protective response and blocks ambiguous retries | Last applied sequence and observed final pose |
| Simulator reset or engine divergence | Reject old commands and isolate the affected evidence | Epoch transition and paired trace |
| Lost receiver acknowledgment or terminated coordinator | Resume receipt lookup without duplicate mutation | Independent receiver query and budget ledger |
| Release interrupted during activation | Select one durable generation and reject stale workers | Registry history and actual executor generation |

## 9. Implementation map and delivery order

| Stage | Proposed implementation | Exit test |
|---|---|---|
| 1. Replay and authority | Add `autonomy/robot_missions.py` and `autonomy/robot_evidence.py`. Reuse v8 reservations, flight recorder and independent inspection audit. | Replay a complete recorded mission offline. A missing command interval or swapped asset invalidates completion. |
| 2. Live simulator | Add `hosts/isaac_inspection.py` and a small USD scene. Extend [Isaac adapters](../aetheris_microbrains/hosts/isaac_adapter.py) and [Newton bridge](../aetheris_microbrains/hosts/isaac_newton_bridge.py). | Headless runs resolve opposed viewpoints and reproduce timeout, occlusion and reset cases without exposing hidden truth. |
| 3. Edge HIL | Add `hosts/jetson_orin_runtime.py`, device admission, clock mapping and a bounded frame transport. Reuse [frame freshness checks](../aetheris_microbrains/hosts/jetson_thor_runtime.py) with an Orin-specific profile. | The actual Nano controls a simulated inspection session through a network interruption, cold restart and sustained-load experiment. |
| 4. Vision and planning | Add `hosts/cosmos_edge.py` and `world/view_selection.py`. Extend [v7 behavioral search](../aetheris_microbrains/autonomy/adaptive_skills.py). | Evaluate A–E, including unsupported inputs, the fixed Cosmos comparator and loss of model service. |
| 5. Controller and transport | Extend [NITROS checks](../aetheris_microbrains/hosts/isaac_ros_nitros.py), the Jazzy test lane and the canonical controller adapter. | Demonstrate one producer, original timestamps, accepted versus applied commands and stale-generation rejection in simulation. |
| 6. Independent research | Add `autonomy/robot_trials_v9.py` and `autonomy/supervisor_v9.py`. Extend [qualification](../aetheris_microbrains/autonomy/robot_qualification.py) and the OSMO bridge. | Execute the paired campaign, retain on insufficient evidence and exercise automatic withdrawal in a separate test registry. |
| 7. Transfer | Add one mobile inventory adapter followed by a manipulation adapter. Reuse [GR00T policy validation](../aetheris_microbrains/hosts/groot_policy_proxy.py) and [robot capability profiles](../aetheris_microbrains/core/robot_capability_registry.py). | Requalify each embodiment and sensor combination independently. |

Proposed commands for an incremental implementation

```sh
aetheris autonomy robot-inventory --profile orin-nano-8gb --json
aetheris autonomy supervisor-v9 --profile inspection-replay --once --json
aetheris autonomy supervisor-v9 --profile isaac-inspection --once --json
aetheris autonomy supervisor-v9 --profile orin-isaac-hil --once --json
aetheris autonomy robot-study-v9 --profile orin-isaac-hil --json
aetheris autonomy robot-trace-v9 --mission MISSION_ID --offline --json
```

The first demonstration should show a correct single-view completion, a second inspection rescued by a different view, an unresolved identity that ends in abstention, a delayed model response that is discarded, and a lost work-order receipt reconciled after process restart. The evaluator should explain which route ran, what changed, how much time and energy it cost and why the active policy was retained or replaced.

## 10. Verification status at proposal time

The local Python environment passed 46 selected tests across the NVIDIA physical AI, Isaac integration, GR00T/cuMotion, v7, v8 and robot campaign suites. Its available simulation backend was MuJoCo. Isaac Sim, Isaac Lab, ROS Python, TensorRT, Warp and Newton were unavailable in that interpreter. The hardware profiles, performance budgets, release thresholds and proposed commands above require implementation and measurement. No Jetson or physical-robot performance result is claimed.
