# Aetheris Microbrains `v0.13` Architectural Proposal: Full-Stack Compatibility with NVIDIA Physical AI & Robotics (Isaac Lab 3.0 / Newton, GR00T N1.x, Isaac ROS NITROS, Cosmos / OSMO & Jetson Thor)

**Baseline Audited:** `drtikov/microbrainsforagents` @ `94028a7` (`main`, post-`v0.12`)  
**Verified Baseline Assets:** `148` zero-dep stdlib core modules / `136` lab modules, `35/35` domain conformance routes, `#![no_std]` `aetheris_rt_motor_pd_step` + 2-RC brownout C-ABI, C++17 `aetheris_safety_controller` (`impedance_apfx_v3`), `CertifiedPrefixSlot` (`APFX` Seqlock SHM), `isaac_adapter.py` (2,613 lines), and `isaac_groot_mimic.py` (343 lines).

> [!IMPORTANT]
> **Strategic Positioning:** NVIDIA's 2025–2026 Physical AI stack (**Cosmos** → **Isaac Sim 5.x / Isaac Lab 3.0 + Newton GPU Physics** → **Isaac GR00T N1.5/N1.7 VLA** → **Isaac ROS 3.x / NITROS / nvblox / cuMotion** → **Jetson Thor / Holoscan Sensor Bridge** → **OSMO**) solves massively parallel simulation, foundation-model training, and Blackwell edge inference—**not** deterministic formal safety assurance, runtime fail-closed actuation envelopes, or prompt/policy provenance. Aetheris Microbrains already has a strong initial Isaac bridge ([isaac_adapter.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/isaac_adapter.py), [isaac_groot_mimic.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/isaac_groot_mimic.py)), **but five structural seams prevent drop-in production deployment across NVIDIA's latest stack.**

---

## 1. Current NVIDIA Surface vs. `v0.13` Compatibility Gaps

| NVIDIA Stack Layer | Already Built in Microbrains (`94028a7`) | Concrete Gap for Latest NVIDIA Stack | `v0.13` Target Track |
|---|---|---|---|
| **Isaac Lab 3.0 & Newton GPU Physics** | `IsaacLabActionWrapper`, `AetherisSafeJointActionTerm`, `IsaacRobotProfile` (Panda, Go2/B2/G1/H1, ANYmal-D, UR5e). | `_to_host_rows()` ([isaac_adapter.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/isaac_adapter.py#L610-L660)) copies `[B, dof]` CUDA tensors to CPU Python lists via `.detach().cpu().tolist()`, killing 4,096+ env RL throughput; no **Newton** GPU physics (`warp` / `UsdPhysics` tendon & dexterous-hand contact) adapter or training-time CBF reward/observation terms. | **Track NV-1 (P0)** |
| **Isaac GR00T N1.5 / N1.7 VLA & TensorRT** | Offline `GR00TActionChunkShield` (`[B, H, dof]` & modality dict), `VLActionGate.certify_action_chunk_prefix`, `CertifiedPrefixSlot` (`APFX`). | No live `RobotInferenceClient`/`RobotInferenceServer` ZMQ/HTTP safety proxy; multimodal task prompts (`annotation.human.action.task_description`) are not screened for prompt injection; certified chunks are not auto-published to `APFX` SHM; `verify-bundle` does not attest TensorRT `.engine` / Blackwell FP4 precision & `sm_arch`. | **Track NV-2 (P0)** |
| **Isaac ROS 3.x / NITROS, `nvblox`, `cuMotion`** | Python `attach_isaac_ros2_bridge()`, `parse_nvblox_distance_slice()`, `parse_cumotion_xrdf()`, C++ `aetheris_safety_controller`. | `attach_isaac_ros2_bridge` is GIL-bound Python `rclpy`; C++ `aetheris_safety_controller` ([aetheris_safety_controller.cpp](file:///i:/github%20microbrains/ros2_ws/src/aetheris_safety_controller/src/aetheris_safety_controller.cpp)) is not linked to `aetheris_rt_motor_pd_step` or `cuMotion` `FollowJointTrajectory` validation; no NITROS composable-node launch/QoS verifier. | **Track NV-3 (P1)** |
| **Cosmos World Models, GR00T-Dreams & OSMO** | `certify_isaac_mimic_dataset()` for static JSONL/HDF5, `world/` forecast evaluation, `Metric Gates`. | No physical-consistency hallucination filter for **Cosmos-Predict / Cosmos-Transfer / DreamGen** synthetic video-to-action rollouts (teleportation, energy/contact violations); no declarative **NVIDIA OSMO** safety-gate workflow generator. | **Track NV-4 (P1)** |
| **Jetson Thor / IGX Thor & Holoscan Sensor Bridge** | `isaac_diagnostics()` checks Python `find_spec` only; `StateFreshnessContract` validates scalar timestamps. | No **Jetson Thor** RT-readiness audit (`SCHED_FIFO`/`isolcpus` separation from Blackwell VLA threads, 40–130 W thermal/power margin, `aarch64` `cdylib` check); no **Holoscan Sensor Bridge** CoE/RoCEv2 PTP hardware-timestamp & cross-sensor skew guard. | **Track NV-5 (P1)** |

---

## 2. Target End-to-End NVIDIA + Microbrains Architecture

```mermaid
flowchart TD
    subgraph CLOUD["Cloud Training & Synthetic Data (Track NV-4)"]
        COS["NVIDIA Cosmos / GR00T-Dreams Rollouts"] --> AUD["CosmosSyntheticTrajectoryAuditor (Physics + Energy + HHH Gate)"]
        AUD -->|"Signed Dataset Attestation"| LAB["Isaac Lab 3.0 + Newton GPU Physics"]
        LAB -->|"Track NV-1: Zero-Copy Vectorized Torch/Warp Shield + CBF Reward Shaping"| OSMO["NVIDIA OSMO Pipeline (PR Gate + HIL + TensorRT Bundle Sign)"]
    end

    subgraph EDGE_SYS2["Jetson Thor System 2 — Blackwell VLA & Isaac ROS 3.x (Tracks NV-2, NV-3)"]
        HSB["Holoscan Sensor Bridge (CoE / RoCEv2 + PTP)"] --> PTP["HoloscanFrameFreshnessGuard (Track NV-5)"]
        PTP --> NVB["Isaac ROS 3.x NITROS (nvblox ESDF + cuMotion)"]
        GROOT["GR00T N1.5 / N1.7 TensorRT (FP4/FP8)"] --> PROXY["GR00TPolicySafetyProxy (Prompt L0-L3 + Chunk Shield + Conformal Prefix)"]
        NVB -->|"ESDF / cuMotion Trajectory Gate"| PROXY
    end

    subgraph EDGE_SYS1["Jetson Thor System 1 — 1 kHz Isolated RT Core (Tracks NV-3, NV-5)"]
        PROXY -->|"Zero-Copy Seqlock APFX SHM"| CTRL["ROS 2 AetherisSafetyController (impedance_apfx_v3)"]
        CTRL --> RT["#![no_std] aetheris_rt_motor_pd_step (PD + Dykstra CBF + 2-RC Brownout)"]
        RT --> ACT["Humanoid / Arm / AMR Actuators (1 kHz Hard Real-Time)"]
    end

    OSMO -->|"Ed25519 Signed TRT + Policy Bundle"| GROOT
    PROXY -->|"Hash-Chained Embodied Frames"| BB["Black Box + Immune System Incident Scanner"]
```

---

## 3. Detailed Engineering Tracks

### Track NV-1 (P0): Zero-Copy Vectorized GPU/Warp Shield for Isaac Lab 3.0 & Newton Physics Engine

**Files:** new [isaac_newton_bridge.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/isaac_newton_bridge.py) (pure stdlib with optional duck-typed `torch`/`warp` acceleration), [isaac_adapter.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/isaac_adapter.py)

1. **Zero-Copy Vectorized Batched Shield (`IsaacVectorizedSafetyShield`):**
   - Eliminates the `.detach().cpu().tolist()` PCIe round-trip for `[B, dof]` tensors (`B = 1..16,384` parallel environments in Isaac Lab 3.0):
     - Detects duck-typed `torch.Tensor` (or NVIDIA Warp `wp.array` via `__cuda_array_interface__` / `.numpy()`) and executes NaN/Inf fail-closed masking, joint position/velocity/torque clamping, slew-rate bounding, and batched halfspace projection:
       $$u_{\text{safe}} = u_{\text{nom}} + \frac{\max(0,\, b - A u_{\text{nom}})}{\|A\|_2^2 + \varepsilon} A^\top$$
       entirely in-place on device tensors without host synchronization.
     - Falls back transparently to pure-stdlib Python lists (matching `IsaacActionSafetyFilter` within $10^{-6}$) when `torch`/`warp` are absent, keeping `test-minimal` and `verify-core --strict` 100% green.

2. **Newton Physics Engine & OpenUSD `UsdPhysics` Articulation Adapter (`parse_newton_articulation_spec`):**
   - Extracts joint limits, armature/damping, tendon/dexterous-hand coupling matrices (e.g., Unitree G1 + 14-DoF Dex3-1 / Inspire hands, Allegro hands), and deformable/soft-body contact force ceilings from Newton `Model` objects or exported USD/JSON articulation descriptors into canonical `IsaacRobotProfile` + `TendonCouplingEnvelope` records.
   - Adds **Isaac Lab 3.0 Manager-Based Training Hooks** (`build_isaac_lab_safety_terms`): provides drop-in `ObservationTerm` (normalized `min_barrier_slack`, `intervention_flag`), `RewardTerm` (smooth penalty proportional to $\|u_{\text{raw}} - u_{\text{safe}}\|_2^2$ so RL policies learn to avoid shield activations), and `TerminationTerm` (hard-violation episode reset).

---

### Track NV-2 (P0): Live GR00T N1.5 / N1.7 Policy Safety Proxy, TensorRT/FP4 Bundle Attestation & `APFX` 1 kHz Bridge

**Files:** new [groot_policy_proxy.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/groot_policy_proxy.py), [isaac_groot_mimic.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/isaac_groot_mimic.py), [cli.py](file:///i:/github%20microbrains/aetheris_microbrains/cli.py)

1. **Drop-In `GR00TPolicySafetyProxy` (Live GR00T N1.5 / N1.7 Modality Contract):**
   - Implements the exact NVIDIA `Isaac-GR00T` `get_action(observations) -> action_dict` interface (`video.*`, `state.*`, `annotation.human.action.task_description` → `action.left_arm`, `action.right_arm`, `action.left_hand`, `action.right_hand`, `action.waist`, `action.base_motion` over $H = 16$ diffusion steps):
     - **Multimodal Prompt & Task Guard:** Screens `annotation.human.action.task_description` (and OCR/caption metadata if supplied) via Aetheris `L0–L3` + `detect_prompt_injection` before calling the VLA model, blocking covert override instructions.
     - **Observation Freshness & Innovation Check:** Verifies `state.*` / `video.*` timestamps against `StateFreshnessContract` (AoI bound) and rejects non-finite or teleported joint observations fail-closed.
     - **Conformal Horizon Certification + Zero-Copy `APFX` Publish:** Filters the returned chunk through `GR00TActionChunkShield` + `VLActionGate.certify_action_chunk_prefix()`, computes the certified horizon $k_{\text{safe}} \le H$, and immediately writes the certified waypoints into `CertifiedPrefixSlot` (`APFX` Seqlock SHM) so the 1 kHz C++/Rust loop drains certified steps seamlessly even during 50–80 ms VLA stalls.
     - **Optional ZMQ / HTTP Proxy Transport:** Wraps any in-process Python `RobotInferenceClient` (zero deps) or an optional `pyzmq` / HTTP server bridge (`aetheris isaac groot-proxy`).

2. **TensorRT / Blackwell FP4 Policy Bundle Verification (`verify_trt_embodied_bundle`):**
   - Extends `aetheris verify-bundle` with `--trt-manifest` verification checking:
     - Ed25519 signature over `bundle_manifest.json` + SHA-256 of `.engine` / `.onnx` weights and `modality_config.json`.
     - Hardware compatibility contract: `sm_arch` (e.g., `sm_100` / `sm_101` for Jetson Thor Blackwell, `sm_87` for Orin), `precision` (`fp4`, `fp8`, `fp16`, `fp32`), `tensorrt_version`, `control_dt`, and `max_latency_ms` calibration bounds.
     - Fails closed if a model built for a different architecture, quantized without calibration receipts, or mismatched to the active `IsaacRobotProfile` DoF is loaded.

---

### Track NV-3 (P1): Isaac ROS 3.x / NITROS Composable C++ Safety Node, `nvblox` ESDF & `cuMotion` Trajectory Gate

**Files:** new [isaac_ros_nitros.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/isaac_ros_nitros.py), [safety_core.hpp](file:///i:/github%20microbrains/ros2_ws/src/aetheris_safety_controller/include/aetheris_safety_controller/safety_core.hpp), [aetheris_safety_controller.cpp](file:///i:/github%20microbrains/ros2_ws/src/aetheris_safety_controller/src/aetheris_safety_controller.cpp), [cli.py](file:///i:/github%20microbrains/aetheris_microbrains/cli.py)

1. **C++17 `cuMotion` Trajectory & `nvblox` Clearance Gate (`safety_core.hpp`):**
   - Adds a zero-allocation C++17 `validate_trajectory_waypoints(...)` helper in `safety_core.hpp` that checks `cuMotion`-generated `JointTrajectory` waypoints against joint bounds, per-joint velocity/acceleration limits, `nvblox` minimum ESDF clearance margin, and ISO/TS 15066 SSM speed caps before handing them to `AetherisSafetyController`.
   - Wires optional `AETHERIS_HAVE_NATIVE_GATE` linking of `aetheris_rt_motor_pd_step()` directly inside `safety_core.hpp` (`impedance_apfx_v3` mode) so ROS 2 deployments can execute the exact `#![no_std]` Rust Motor-PD + CBF + 2-RC brownout kernel at 1 kHz.

2. **Isaac ROS 3.x / NITROS Composable Graph Verifier & Launch Generator (`hosts/isaac_ros_nitros.py`):**
   - Pure-stdlib generator and static auditor (`verify_isaac_ros_nitros_graph`, `generate_nitros_safety_launch`) for Isaac ROS 3.x `ComposableNodeContainer` pipelines (`nvblox_node` + `cumotion_planner_node` + `aetheris_safety_controller`):
     - Validates `use_intra_process_comms=True`, NITROS negotiated type adaptation, QoS reliability/deadline/liveliness alignment (`SENSOR_DATA` vs. `RELIABLE` for E-stop/commands), and confirms no raw unshielded topic bypasses `aetheris_safety_controller`.
     - Exposed via `aetheris isaac verify-ros-graph <graph.json> --strict`.

---

### Track NV-4 (P1): NVIDIA Cosmos / GR00T-Dreams Physical-Consistency Auditor & OSMO Pipeline Gates

**Files:** new [cosmos_osmo_bridge.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/cosmos_osmo_bridge.py), [cli.py](file:///i:/github%20microbrains/aetheris_microbrains/cli.py)

1. **Cosmos / DreamGen Physical-Consistency Auditor (`CosmosSyntheticTrajectoryAuditor`):**
   - Audits synthetic rollouts generated by **NVIDIA Cosmos** (Cosmos-Predict / Cosmos-Transfer) and **GR00T-Dreams** before VLA fine-tuning ingestion:
     - **Kinematic & Teleportation Check:** Rejects frames with discontinuous joint/end-effector jumps exceeding $\Delta q_{\max} = \dot{q}_{\max}\,\Delta t$ or non-physical acceleration/jerk spikes.
     - **Energy & Contact Plausibility Check:** Flags synthetic rollouts where estimated mechanical power $|\tau^\top \dot{q}|$ exceeds actuator/pack ceilings or object-pose trajectories violate interpenetration/support constraints.
     - **HHH & Provenance Attestation:** Combines physical checks with `filter_rollout_for_distillation` and emits a SHA-256 `aetheris-cosmos-audit/v1` manifest tagging synthetic episodes as `evidence_tier="synthetic_cosmos_audited"` (`authority=False` for physical certification, `advisory=True` for training curation).

2. **NVIDIA OSMO Safety-Gated Workflow Generator (`generate_osmo_safety_workflow`):**
   - Generates declarative **NVIDIA OSMO** multi-stage YAML workflows connecting cloud GPU training to edge deployment with mandatory Aetheris gates:
     1. `audit-synthetic-data` (`CosmosSyntheticTrajectoryAuditor` + `certify_isaac_mimic_dataset`)
     2. `train-isaac-lab-newton` (Isaac Lab 3.0 + Newton with `IsaacVectorizedSafetyShield`)
     3. `hil-perturbation-gate` (`run_perturbation_hil_suite` + `verify-domains --conformance --strict`)
     4. `sign-and-verify-trt-bundle` (`aetheris verify-bundle --trt-manifest` before Jetson Thor OTA dispatch).

---

### Track NV-5 (P1): Jetson Thor / IGX Thor RT Isolation Profile & Holoscan Sensor Bridge PTP Guard

**Files:** new [jetson_thor_runtime.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/jetson_thor_runtime.py), [isaac_adapter.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/isaac_adapter.py), [cli.py](file:///i:/github%20microbrains/aetheris_microbrains/cli.py)

1. **Jetson Thor / IGX Thor Hardware & RT Isolation Doctor (`audit_jetson_thor_readiness` + `aetheris isaac thor-doctor`):**
   - Inspects (or validates from a captured hardware telemetry JSON snapshot on non-Thor dev machines) the edge invariants for Blackwell humanoid/AMR deployment:
     - **RT Core Isolation:** Verifies `PREEMPT_RT` kernel / `isolcpus` / `SCHED_FIFO` separation between System-1 1 kHz safety threads and System-2 Blackwell GPU VLA inference threads.
     - **Thermal & Power Headroom:** Enforces TDP envelope (`40W–130W` Jetson Thor modes) and links battery pack voltage telemetry to `R19` 2-RC brownout cutoff margins.
     - **Native `aarch64` TCB Readiness:** Checks `aetheris-gate` native binary/cdylib presence, Landlock/seccomp availability, and `APFX` `/dev/shm` lock-free permissions.
     - **PTP Clock Sync:** Verifies `ptp4l` / `phc2sys` clock offset stays within $\pm 500\,\mu\text{s}$ for multi-sensor fusion.

2. **Holoscan Sensor Bridge Freshness & Skew Guard (`HoloscanFrameFreshnessGuard`):**
   - Validates incoming **Holoscan Sensor Bridge** (Camera-over-Ethernet / RoCEv2) multi-sensor metadata packets (`ptp_timestamp_ns`, `frame_seq`, `sensor_id`, `link_loss_count`):
     - Enforces strict monotonic `frame_seq` (detecting dropped/reordered UDP/RoCEv2 bursts), bounded age-of-information ($\text{now}_{\text{ptp}} - t_{\text{frame}} \le \text{AoI}_{\max}$), and bounded cross-sensor skew ($\max_i t_i - \min_i t_i \le \Delta t_{\text{skew}}$ across stereo cameras, LiDAR, and IMU).
     - Fails closed immediately (emitting a `holoscan_sensor_desync` or `holoscan_packet_drop` veto that transitions `AetherisSafetyController` into `stop_damping`).

---

## 4. Prioritized Rollout & Verification Matrix

| Order | Track | Core Isolation Impact | Primary Acceptance Criteria |
|---:|---|---|---|
| **1** | **NV-1: Isaac Lab 3.0 + Newton Vectorized Shield** | `0` core modules added (`hosts/isaac_newton_bridge.py`, pure stdlib + optional duck-typed `torch`/`warp`) | Batched `[64, 29]` shielding matches `IsaacActionSafetyFilter` within $10^{-6}$ without `.cpu().tolist()` when `torch` is present; Newton articulation & tendon coupling specs parse cleanly; Isaac Lab reward/observation/termination terms pass unit tests. |
| **2** | **NV-2: Live GR00T N1.x Proxy + TRT/FP4 Bundle Gate** | `0` core modules added (`hosts/groot_policy_proxy.py`) | Live `GR00TPolicySafetyProxy` blocks prompt-injected `annotation.human.action.task_description`, certifies 16-step modality chunks, publishes `k_safe` prefix into `APFX` SHM, and `verify_trt_embodied_bundle` rejects mismatched `sm_arch`/precision or unsigned engines. |
| **3** | **NV-3: Isaac ROS 3.x NITROS + C++ `cuMotion` Gate** | `0` core modules added (`hosts/isaac_ros_nitros.py` + `safety_core.hpp`) | Standalone `g++ -std=c++17 -static` passes `validate_trajectory_waypoints` + `impedance_apfx_v3` tests (0 allocations); `verify_isaac_ros_nitros_graph` catches missing `use_intra_process_comms`, QoS mismatches, and unshielded bypass topics. |
| **4** | **NV-4: Cosmos / DreamGen Auditor & OSMO Workflows** | `0` core modules added (`hosts/cosmos_osmo_bridge.py`) | `CosmosSyntheticTrajectoryAuditor` quarantines teleporting/over-jerk/over-power synthetic rollouts and attests clean ones with `evidence_tier="synthetic_cosmos_audited"`, `authority=False`; `generate_osmo_safety_workflow` emits valid 4-stage OSMO YAML. |
| **5** | **NV-5: Jetson Thor Doctor & Holoscan PTP Guard** | `0` core modules added (`hosts/jetson_thor_runtime.py`) | `audit_jetson_thor_readiness` flags missing `isolcpus`/PTP desync/thermal throttle accurately from hardware or snapshot JSON; `HoloscanFrameFreshnessGuard` fails closed on CoE/RoCEv2 packet drops, clock skew, or non-monotonic sequence numbers. |

> [!TIP]
> **Mandatory Hard Gates (All Zero-Dependency Core Invariants Preserved):** Every new module lives under `aetheris_microbrains/hosts/` with zero mandatory third-party imports (`torch`, `warp`, `newton`, `isaaclab`, `rclpy`, `pyzmq`, `tensorrt` remain strictly optional duck-typed integrations). `verify-core --strict` (`153 core / 136 lab`), `verify-domains --conformance --strict` (`35/35`), `test-minimal`, `dead_modules_lint`, `ruff check`, `cargo test`, and standalone `g++ -std=c++17 -static` must all pass with zero regressions.

---

## 5. Verification Scope & Hardware-Gated Boundaries

| Component | Verified Locally (CI / Windows Host) | Hardware / External-SDK-Gated (Explicitly Unverified Locally) |
|---|---|---|
| **NV-1 `isaac_newton_bridge.py`** | Pure-stdlib parser, clamping/halfspace math, Isaac Lab term hooks, and `torch.Tensor` zero-copy parity (guarded via `pytest.importorskip("torch")`). | Live CUDA/Blackwell `isaaclab` 3.0, Newton GPU physics, and Warp CUDA kernel runtime execution. |
| **NV-2 `groot_policy_proxy.py`** | In-process `GR00TPolicySafetyProxy`, loopback HTTP `GR00TPolicySafetyProxyServer` (`aetheris isaac groot-proxy`), `APFX` SHM publish, and `verify_trt_embodied_bundle` manifest/SHA-256/calibration checks. | Upstream binary `pyzmq` `RobotInferenceServer` transport (optional future transport — not bundled) and live TensorRT `.engine` inference on Blackwell/Orin GPUs. |
| **NV-3 `isaac_ros_nitros.py` & `safety_core.hpp`** | Static graph auditor, launch generator, standalone C++17 `validate_trajectory_waypoints` + `motor_pd_step` (0 allocations, 0 warnings). | Full ROS 2 `colcon build` against `rclcpp_lifecycle` and live Isaac ROS 3.x NITROS / `nvblox` / `cuMotion` runtime graph. |
| **NV-4 `cosmos_osmo_bridge.py`** | Synthetic trajectory physical/energy/HHH auditing and 4-stage OSMO YAML generation. | Live NVIDIA Cosmos inference and cloud OSMO cluster scheduling. |
| **NV-5 `jetson_thor_runtime.py`** | Snapshot-based readiness doctor (`aetheris isaac thor-doctor`) and stateful `HoloscanFrameFreshnessGuard` checks. | Live Jetson Thor `PREEMPT_RT` kernel, `isolcpus`, `ptp4l` hardware clocks, and Holoscan CoE/RoCEv2 NIC streaming. |
