# Aetheris Microbrains — Architectural Proposal: Unified Agentic Runtime & Dual-Rate Embodied Safety Kernel

**Evaluated baseline:** `drtikov/microbrainsforagents` @ `a14991f` (`main`, December 21, 2026 — CI run `50693799266` all green)  
**Verified repository state:** `147` pure-stdlib `core` modules · `136` `lab` modules · `315` live modules · `2` Rust crates (`aetheris-gate` + `#![no_std]` `aetheris-rt-core`) · `1` ROS 2 Humble C++17 `ros2_control` plugin · `22+` coding-agent host adapters · Unitree (Go2/B2/Z1/H1/G1) & NVIDIA Isaac (Panda/Go2/G1/UR5e/ANYmal + `nvblox` ESDF) robotics profiles.

> [!IMPORTANT]
> **Strategic Thesis (Post-`a14991f`):** With `e1b6988` and `a14991f` landed, Microbrains now possesses the core primitives for provenance-verified recall, monotonic guardrail vaccines, argument-level provenance, Linux/Bubblewrap UDS-bridged domain allowlists, and VLA action-chunk prefix certification. The highest-leverage next cycle is **closing the last-mile execution seams across both halves of the project**:
> 1. **In the Agentic Software Runtime:** Flip the new primitives on inside the live `hook.py` / `hook_daemon.py` / `mcp_proxy.py` hot path, bind `$SECRET:<NAME>` out-of-band credential injection to per-domain UDS egress, and achieve Windows AppContainer containment parity.
> 2. **In Embodied Robotics:** Bridge the **50 Hz chunked VLA layer** ([vla_gating.py](../aetheris_microbrains/core/vla_gating.py), [isaac_adapter.py](../aetheris_microbrains/hosts/isaac_adapter.py), [unitree_safety_bridge.py](../aetheris_microbrains/core/unitree_safety_bridge.py)) to the **1 kHz `#![no_std]` Rust / C++17 servo loop** ([aetheris_safety_controller.cpp](../ros2_ws/src/aetheris_safety_controller/src/aetheris_safety_controller.cpp), [rt_cbf.rs](../rust/aetheris-rt-core/src/rt_cbf.rs), [seqlock.rs](../rust/aetheris-rt-core/src/seqlock.rs)) over lock-free `ASMB` shared memory, fix the binary ISO 15066 speed-limit cliff in [safety_core.hpp](../ros2_ws/src/aetheris_safety_controller/include/aetheris_safety_controller/safety_core.hpp), and bring **Cognitive Immunity (`BlackBox` → `Incidents` → `Vaccines` → `Sealed Trials`)** to robotics flight logs.

---

## 1. Deep Technical Audit at `a14991f`: What Is Actually Missing or Broken

### 1.1 Robotics Findings (Concrete Code-Level Seams)

1. **The Binary ISO/TS 15066 Speed-Limit Cliff in [safety_core.hpp](../ros2_ws/src/aetheris_safety_controller/include/aetheris_safety_controller/safety_core.hpp#L114-L148):**
   - Look at how `limit` (the continuous maximum safe closing speed $v_{R,\max}$ in $\text{m/s}$ from `separation_speed` / `aetheris_rt_iso15066_ssm_speed`) is currently used in `Controller::tick`:
     - When `limit <= 1e-6`, it triggers `Status::stop` (now with optional `stop_damping`).
     - **When `limit > 1e-6`, `limit` is never referenced again!** Whether ISO/TS 15066 computes $v_{R,\max} = 0.03\text{ m/s}$ (human centimeters from the protective boundary) or $v_{R,\max} = 2.50\text{ m/s}$ (workspace clear), `output[i]` emits the **exact same unscaled `tracking` effort** until `limit` hits zero—at which point the controller slams into `Status::stop`, resets `dwell_ = fade_ = 0`, and incurs a 2-tick zero-output dwell + 20-step raised-cosine ramp on recovery.
     - This binary cliff both violates proportional Speed & Separation Monitoring (SSM) semantics and directly contributes to chatter and trajectory delay near separation boundaries.

2. **90% of `#![no_std]` `aetheris-rt-core` Is Disconnected from ROS 2 & Live Controllers:**
   - [lib.rs](../rust/aetheris-rt-core/src/lib.rs) already contains zero-heap-allocation, Kani-verified implementations of 64-DoF Dykstra & active-set CBF-QP (`rt_cbf.rs`), joint-space **Motor-PD CBF clamping** (`PdClampParams` / `pd_cbf_clamp` in [rt_cbf.rs](../rust/aetheris-rt-core/src/rt_cbf.rs#L27-L44)), electrical bus/thermal power CBFs (`power_cbf.rs`), centroidal momentum & fall detection (`momentum_and_fall.rs`), 3D ESDF queries (`perception_3d.rs`), and lock-free `ASMB` Seqlock shared-memory framing ([seqlock.rs](../rust/aetheris-rt-core/src/seqlock.rs#L11-L55)).
   - Yet [aetheris_safety_controller.cpp](../ros2_ws/src/aetheris_safety_controller/src/aetheris_safety_controller.cpp) only calls **three scalar functions** (`watchdog_scale`, `ssm_speed`, `raised_cosine_blend`) and accepts **only single-tick raw effort references**—whereas real quadrupeds, humanoids, and VLA policies (Unitree LowCmd, Franka impedance, Isaac Lab, LeRobot ACT/$\pi_0$/GR00T) command **Motor-PD impedance targets** $(q_{\text{des}}, \dot{q}_{\text{des}}, K_p, K_d, \tau_{\text{ff}})$ or **multi-step action chunks**!

3. **Three-Way Stack Divergence Across Simulation, Python Stack, and RT Controller:**
   - As documented in [R37_R41.md](R37_R41.md) and reproduced in [replay.py](../aetheris_microbrains/world/replay.py), [hil_robotics_bench.py](../aetheris_microbrains/core/hil_robotics_bench.py) drives MuJoCo/analytical simulations using its own inline RIL + target review, while [robotics_runtime_factory.py](../aetheris_microbrains/core/robotics_runtime_factory.py) (`HardenedRoboticsStack`) runs a separate pipeline (producing `23` intervention disagreements and `29` torque differences on 120-step Go2, and `0/3` vs `2/3` Panda short-horizon goals with `40%` intervention rate when baseline collisions were `0%`), and `aetheris_safety_controller` runs a third C++ pipeline.
   - Without a **single canonical dual-rate contract** shared by benchmark, Python VLA gate, and C++/Rust RT loop, passing one path does not validate the others.

4. **Robotics Flight Logs Stop Short of the Cognitive Immune System:**
   - [robotics_intelligence_layer.py](../aetheris_microbrains/core/robotics_intelligence_layer.py) has `RIL.reconcile()` (`DivergenceReport`) and `FlightDataRecorder`, and [mcp_server.py](../aetheris_microbrains/mcp_server.py) has `microbrain_blackbox_import_flight`, yet robotics near-misses (CBF infeasibility, energy-tank depletion, latency spikes, sim-to-real divergence, corridor deadlocks) never trigger `incident_scan.py`, never populate `Recall` with verified physical failure signatures, and never compile monotonic risk-modulation vaccines.

---

### 1.2 Agentic Runtime Findings (Post-`a14991f` Seams)

1. **Last-Mile Hot-Path Wiring in [hook.py](../aetheris_microbrains/hook.py) & `hook_daemon.py`:**
   - `hook.py:1069` still calls `IFCTaintLattice().check_pre_tool(...)` (session-wide flat taint bag) rather than `check_argument_provenance(...)` landed in `e1b6988`.
   - `SubagentStart` / [ouroboros_gate.py](../aetheris_microbrains/ouroboros_gate.py) do not yet invoke `IFCTaintLattice.delegate_to_child(...)` automatically when spawning subagents.
   - `hook.py` / `hook_daemon.py` do not yet enforce `.aetheris/incidents/active_vaccines.json` during `PreToolUse`, attach `advisory_failure_recall` on `PostToolUseFailure`, or flush lightweight hash-chained failure→fix episodes on `Stop`.
2. **Unconnected Credential Brokering in [egress_runtime.py](../aetheris_microbrains/core/egress_runtime.py) & Unsandboxed MCP Downstream:**
   - `a14991f` landed `egress_runtime.py` (Linux `bwrap --unshare-net` + UDS `DomainAllowlistProxy`) and `e1b6988` landed `DomainAllowlistProxy(header_injector=...)`, **but the two aren't wired to [secret_broker.py](../aetheris_microbrains/core/secret_broker.py) yet!** Connecting them enables zero-knowledge CLI authentication where `strip_secrets=True` strips all env tokens from the child and the host proxy injects domain-pinned credentials out-of-band.
   - Meanwhile, [mcp_proxy.py](../aetheris_microbrains/mcp_proxy.py#L412-L415) currently raises `SandboxUnavailableError` whenever a stdio MCP downstream server requests `allow_domains`, instead of launching the downstream server through `egress_runtime`.
3. **Cross-Platform Containment & Parser Differential Gaps:**
   - Windows [sandbox.rs](../rust/aetheris-gate/src/sandbox.rs) now enforces Job Object process/memory/CPU limits + `JOB_OBJECT_UILIMIT_ALL`, but still lacks **Windows AppContainer (`CreateAppContainerProfile`)** filesystem ACL and network capability-SID isolation.
   - macOS Seatbelt lacks mandatory runtime escape-corpus CI, and shell analyzers lack automated differential fuzzing against real shells (`bash`, `dash`, `powershell`, `cmd.exe`).

---

## 2. Unified Target Architecture: Dual-Pillar Runtime + Shared Immune Spine

```mermaid
flowchart TB
    subgraph AgenticPillar["Pillar I: Multi-Agent Software Runtime"]
        Orch["Parent Agent / Subagent Swarm"] -->|"Tool Call + Ed25519 DelegationChain"| HookGate["Live Hook / Daemon / Ouroboros Gate"]
        HookGate -->|"Argument Provenance + Active Vaccines"| Sandbox["OS Sandbox (Linux bwrap+Landlock | Win AppContainer+Job | macOS Seatbelt)"]
        Sandbox -->|"UDS Loopback Bridge (--unshare-net)"| Egress["DNS-Pinned DomainAllowlistProxy + Domain-Bound SecretBroker"]
    end

    subgraph RoboticsPillar["Pillar II: Dual-Rate Embodied VLA & RT Safety Kernel"]
        VLA["20-50 Hz Chunked VLA / Isaac / LeRobot Policy"] -->|"Action Chunk U[0..H-1] + PD Gains"| Shield["Python/Rust Prefix Certifier & RIL (k_safe, conformal tube, slack)"]
        Shield -->|"Lock-Free ASMB Seqlock SHM Slot"| RTCore["1 kHz C++17 / no_std Rust Controller (Proportional ISO-15066 SSM + Motor-PD CBF + Smooth Damping)"]
        RTCore -->|"Effort / Motor-PD LowCmd"| Plant["Actuators / ros2_control / Unitree DDS / MuJoCo / Isaac"]
    end

    subgraph ImmuneSpine["Shared Evidence, Memory & Immune Spine"]
        HookGate -->|"Tool Failures & Verified Repairs"| BB["Hash-Chained Black Box Episodes"]
        RTCore -->|"ASMB Flight Frames & RIL DivergenceReports"| BB
        BB --> Recall["Epistemically Invalidated Recall (FTS5)"]
        BB --> Scan["Offline/Daemon Incident Scanner"]
        Scan -->|"Operator-Confirmed Guardrail / Risk Vaccine"| HookGate
        Scan -->|"Monotonic Conformal Margin Vaccine"| Shield
        Recall -.->|"Untrusted Advisory Framing <= 180 tok"| Orch
        BB --> Trials["Preregistered Sealed Trials v2 (30+ Coding Families & MAP-Elites Robot Regimes)"]
    end
```

---

## 3. Proposed Engineering Tracks

### Pillar I — Agentic Runtime & Zero-Trust Containment (`A1`–`A3`)

#### Track A1 — Live Hot-Path Activation ("Closing the Last Mile in `hook.py` & `hook_daemon.py`") *(Priority: P0)*
1. **Opt-in / Profile-Default Argument Provenance in [hook.py](../aetheris_microbrains/hook.py) & `hook_daemon.py`:**
   - Replace coarse `check_pre_tool` on egress calls with `IFCTaintLattice.check_argument_provenance(...)` using per-tool `ToolDataPolicy` tables compiled in [policy_ir.json](../aetheris_microbrains/core/policy_ir.json) and workspace-configured `trusted_destinations` (e.g., pinned git remote `origin`), eliminating false-positive session taint lockups while blocking raw/base64/hex/URL-encoded secret-digest exfiltration.
   - Wire `SubagentStart` lifecycle event and [ouroboros_gate.py](../aetheris_microbrains/ouroboros_gate.py) child-worker spawning to `IFCTaintLattice.delegate_to_child(...)` + hierarchical `Coordinator` budget reservation slices.
2. **Live Vaccine Enforcement & JIT Failure Recall:**
   - Cache `.aetheris/incidents/active_vaccines.json` by `(mtime_ns, file_size, sha256)` in `hook_daemon.py` (`< 0.05 ms` lookup) to enforce operator-confirmed `deny`/`escalate` vaccines in `PreToolUse`.
   - On `PostToolUseFailure` (and non-zero test/build shell exits in `PostToolUse`), automatically attach `attach_advisory_recall(...)` into `additionalContext` (strictly `approved=True`, `<= 180` tokens, framed via `frame_tool_text`).
   - Add a pure-stdlib `FlightEpisodeBridge` on `Stop` that writes a compact hash-chained episode (`TOOL_CALL` → `FAILURE` → subsequent passing `TOOL_RESULT`) so `aetheris recall index` can ingest real coding sessions directly.

#### Track A2 — Domain-Bound Out-of-Band Secret Egress & Sandboxed MCP Downstream *(Priority: P0)*
1. **Domain-Pinned Credential Injection Across the UDS Egress Bridge:**
   - Wire [secret_broker.py](../aetheris_microbrains/core/secret_broker.py) into `DomainAllowlistProxy(header_injector=...)` inside [egress_runtime.py](../aetheris_microbrains/core/egress_runtime.py).
   - Capability tokens gain optional `domain_secrets: {"api.github.com": {"Authorization": "Bearer $SECRET:GH_TOKEN"}}`.
   - The sandboxed subprocess runs with `strip_secrets=True` and `--unshare-net`; when it talks HTTP through the UDS bridge to `api.github.com`, the **host** proxy injects the resolved header and audits the brokered use (`secret_egress_brokered`), while refusing to inject that secret on any other allowlisted domain (preventing cross-domain credential leakage).
   - *Note on HTTPS (`CONNECT`):* Document clearly that `CONNECT` tunnels end-to-end TLS from the client, so header injection applies either to explicit HTTP-to-HTTPS host-upgraded endpoints (`http://egress.local/<domain>/...` upgraded to verified TLS `https://<domain>/...` on the host side of `DomainAllowlistProxy`!) or MCP HTTP transports—avoiding any local MITM CA complexity!
2. **Enforced Domain Allowlists for Downstream MCP Servers ([mcp_proxy.py](../aetheris_microbrains/mcp_proxy.py)):**
   - Replace the `SandboxUnavailableError` stub at `mcp_proxy.py:412` on Linux/Bubblewrap by launching `StdioMCPDownstreamClient` subprocesses through `egress_runtime` when `allow_domains` is configured, giving third-party stdio MCP servers kernel-enforced domain allowlists.

#### Track A3 — Windows AppContainer Containment, macOS Seatbelt CI & Shell Differential Fuzzing *(Priority: P1)*
1. **Windows AppContainer & Restricted-Token Isolation in [sandbox.rs](../rust/aetheris-gate/src/sandbox.rs):**
   - Extend `win_job` with a sibling `win_appcontainer` module using direct Win32 FFI (`userenv.dll`: `CreateAppContainerProfile` / `DeriveAppContainerSidFromAppContainerName`; `advapi32.dll`: `SetNamedSecurityInfoW` for explicit workspace `--rw` directory ACEs; `kernel32.dll`: `InitializeProcThreadAttributeList` + `PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES` with `SECURITY_CAPABILITIES`).
   - Omit `WinCapabilityInternetClientSid` when `--deny-net` is set (enforcing kernel-level Winsock/AFD network denial on Windows without requiring administrator firewall rules!).
   - Update [os_sandbox.py](../aetheris_microbrains/core/os_sandbox.py) `sandbox_capabilities()` to report `appcontainer`, `filesystem_containment`, and `network_denial` on Windows when `--win-appcontainer` is active, and run the escape corpus on `windows-latest` CI.
2. **macOS Seatbelt CI & Shell Differential Fuzzing:**
   - Enable `test_os_sandbox_escape_corpus.py` on `macos-latest` (`sandbox-exec` Seatbelt).
   - Add a Hypothesis property/differential test comparing `lde_shell_analyzer` + Rust `layer1_shell.rs` tokenization/path extraction against real `bash -n` / `shlex` / Windows `CommandLineToArgvW` edge cases (quotes, `$IFS`, process substitution, UNC paths, NTFS `:stream` ADS, `8.3` short names).

---

### Pillar II — Embodied Robotics & VLA-to-1kHz Real-Time Safety Kernel (`R1`–`R3`)

#### Track R1 — Proportional ISO/TS 15066 Speed Scaling & Motor-PD CBF Unification in C++/Rust *(Priority: P0)*
1. **Fix the Binary Speed-Limit Cliff in [safety_core.hpp](../ros2_ws/src/aetheris_safety_controller/include/aetheris_safety_controller/safety_core.hpp) & [iso15066.rs](../rust/aetheris-rt-core/src/iso15066.rs):**
   - Extend `Config` (backwards-compatibly with defaults) with `nominal_cartesian_mps` (or per-joint conservative effective moment-arm radius $r_i > 0$ so $\dot{q}_{i,\max}(d) = v_{\text{limit}}(d) / r_i$).
   - Replace binary `limit > 1e-6 => 100% effort` with **continuous, passivity-preserving SSM authority & velocity envelopes**:
     $$\alpha_{\text{ssm}}(d) = \text{clamp}\!\left(\frac{v_{\text{limit}}(d)}{v_{\text{nom}}},\, 0,\, 1\right), \qquad u_i = \text{sat}_{\tau_{\max,i}}\!\Big(s \cdot \alpha_{\text{ssm}} \cdot u_{\text{track},i} - \big(1 - s \cdot \alpha_{\text{ssm}}\big) K_{d,i} \dot{q}_i - K_{\text{over},i}\,\big[\dot{q}_i - \text{sat}_{\dot{q}_{i,\max}(d)}(\dot{q}_i)\big]\Big)$$
   - When separation shrinks, the robot **smoothly decelerates** along the ISO/TS 15066 parabola instead of running at full torque until `0` and slamming into a hard stop + 2-tick dwell reset!
   - Replace fixed `dwell_ < 2` zero-torque recovery with **hysteretic separation recovery** ($d \ge d_{\text{stop}} + \Delta d_{\text{hyst}}$ and $\dot{q}$ bounded) to eliminate chatter at the protective boundary.
2. **Expose `#![no_std]` `pd_cbf_clamp`, `power_cbf`, and `momentum_and_fall` Across the C-ABI to `aetheris_safety_controller`:**
   - Add a second `command_contract = "impedance_cbf_v3"` mode in [aetheris_safety_controller.cpp](../ros2_ws/src/aetheris_safety_controller/src/aetheris_safety_controller.cpp) accepting `(q_des, dq_des, kp, kd, tau_ff)` + measured `(q, dq)` state interfaces, calling `aetheris-rt-core`'s zero-allocation `pd_cbf_clamp` + electrical power cap at 1 kHz!
   - Add Kani bounded proof harnesses for the continuous SSM velocity-clamp law (`v_limit == 0 => damped stop`, monotonicity in `distance`, finiteness under all IEEE-754 inputs).

#### Track R2 — Dual-Rate Lock-Free VLA Prefix Bridge (`50 Hz` VLA → `ASMB` Seqlock SHM → `1 kHz` RT Loop) *(Priority: P0)*

```mermaid
sequenceDiagram
    participant VLA as "20-50 Hz VLA (GR00T / OpenVLA / LeRobot)"
    participant PyGate as "VLActionGate + Prefix Certifier"
    participant SHM as "ASMB Lock-Free Seqlock Ring (no_std Rust/C++)"
    participant RT as "1 kHz RT Controller (safety_core / Unitree / ros2_control)"

    VLA->>PyGate: "Propose 16-step chunk U[0..15] (dt = 20 ms)"
    PyGate->>PyGate: "Certify robust prefix k_safe = 9 under conformal tube eps_k"
    PyGate->>SHM: "Atomic Seqlock write: (seq, t_mono, dt_chunk, k_safe=9, U[0..8], q_safe, kd)"
    loop "Every 1 ms RT Servo Tick"
        RT->>SHM: "Wait-free Seqlock read (<= 3 retries, 0 locks, 0 allocs)"
        alt "t_now within certified prefix [t_mono, t_mono + k_safe * dt_chunk] & separation safe"
            RT->>RT: "Interpolate waypoint u(t_now) + run 1 kHz pd_cbf_clamp & proportional SSM"
        else "Certified prefix exhausted OR AoI expired OR CBF infeasible"
            RT->>RT: "Engage smooth energy-dissipating posture damping (-Kd * dq)"
        end
    end
```

1. **Wire [seqlock.rs](../rust/aetheris-rt-core/src/seqlock.rs) (`ASMB`) Between Python `VLActionGate` and C++/Rust Controllers:**
   - Extend the `ASMB` binary slot format (`ASMB v2`) to hold a fixed-capacity **Certified Prefix Buffer** (`MAX_PREFIX_STEPS = 16`, `MAX_CONTROL_DIM = 32`, `seq`, `t_issued_ns`, `step_dt_ns`, `k_safe`, `min_barrier_slack`, `fallback_kd`).
   - Python [shm_sensorimotor_bus.py](../aetheris_microbrains/core/shm_sensorimotor_bus.py) / `HardenedRoboticsStack` writes certified VLA prefixes into POSIX/Win32 shared memory (`mmap`); C++ `aetheris_safety_controller` and Unitree DDS low-level bridge read wait-free at 1 kHz.
   - **Key physical win:** Even if the Python VLA process stalls for `80 ms` on GC or GPU inference, the 1 kHz RT controller safely executes **exact certified prefix steps `0..k_safe-1`** and transitions smoothly to posture damping the exact millisecond the certified horizon ends—eliminating jitter and arbitrary fixed `50 ms` single-sample watchdog timeouts!
2. **Unify `hil_robotics_bench.py` and `HardenedRoboticsStack`:**
   - Refactor [hil_robotics_bench.py](../aetheris_microbrains/core/hil_robotics_bench.py) so its guarded arm calls `HardenedRoboticsStack` + the `ASMB` RT kernel directly (with explicit task-completion vs. superfluous-intervention metrics on Panda, Go2, and G1-29DoF), eliminating the two-pipeline discrepancy permanently.

#### Track R3 — Embodied Cognitive Immunity, Isaac/LeRobot Closed-Loop Eval & Multi-Robot VDA 5050 / RMF *(Priority: P1)*
1. **Embodied Incident Detectors & Spatial/Kinematic Risk Vaccines:**
   - Extend [incident_scan.py](../aetheris_microbrains/blackbox/incident_scan.py) with deterministic embodied rules over imported flight logs (`FlightDataRecorder` / MCAP):
     - `embodied.cbf_infeasibility_episode` (QP infeasible / slack violation),
     - `embodied.sim2real_divergence` (`RIL.reconcile()` residual exceeding calibrated conformal envelope),
     - `embodied.passivity_tank_depletion` (contact instability precursor),
     - `embodied.excessive_inhibition_stall` (Panda `40%` intervention with `0` hazard proximity—detecting overly conservative tuning!).
   - Confirmed embodied incidents compile into **Kinematic Risk Vaccines** loaded by `MonotonicRiskModulator` ([cbf_composer.py](../aetheris_microbrains/core/cbf_composer.py)), tightening local conformal margin $\epsilon$ or lowering $\alpha_{\text{ssm}}$ in the offending state/context regime without ever loosening nominal bounds.
2. **Real LeRobot v3 & Isaac Lab Closed-Loop Benchmark + Multi-Robot Conflict Resolution:**
   - Pair open-loop LeRobot v3 Parquet ingestion (`R39`) with a **closed-loop MuJoCo / Isaac Lab perturbation benchmark** (Panda pick-and-place with moving human-hand sphere intrusion + payload mass jump; Go2 rough-terrain step with 15 N lateral push; G1-29DoF bimanual reach under foot-slip).
   - Upgrade [rmf_fleet_adapter.py](../aetheris_microbrains/hosts/rmf_fleet_adapter.py) + [swarm_cbf_coordinator.py](../aetheris_microbrains/core/swarm_cbf_coordinator.py) to ingest **VDA 5050 v2/v3 JSON state/order traces** and resolve 2–4 robot corridor/intersection deadlocks via priority-ordered decentralized CBF relaxation + stale-telemetry quarantine.

---

### Pillar III — Empirical Proof & Package Modularization (`E1`)

#### Track E1 — Preregistered Field Trials, AgentDojo CI Gate & `research_archive/` Split *(Priority: P1)*
1. **30-Family Live Coding Repair Trial (`trials` v2):** Run a sealed paired study (`Gate Only` vs. `Gate + Live Recall + Anti-Repeat + Active Vaccines`) across 30 independent bug families, publishing verified token cost, retry reduction, and repair completion intervals.
2. **AgentDojo / Prompt-Injection Exfiltration Benchmark in CI:** Wire an automated adversarial suite testing multi-step indirect prompt injection + `.env` exfiltration across `hook.py` (with `A1` argument provenance + `A2` UDS egress proxy), tracking Attack Success Rate (ASR) and benign task utility in CI.
3. **Clean `research_archive/` Extraction:** Move the `19` dead/transitively-dead speculative neuromorphic modules (`experimental/concentric_spiral_dag`, `sleep_*`, `astrocyte_*`, `hydro_cortex_fluid`, `autotelic_void_explorer`) into top-level `research_archive/` outside the shipped wheel, updating `test_dead_modules_lint.py` and `test_module_smoke_imports.py` intentionally so `dead_modules_lint.py` ratchets down to **`0` dead and `0` transitively-dead modules**.

---

## 4. Phased Delivery Plan & Quantitative Acceptance Gates

```mermaid
flowchart LR
    M1["Milestone 1 (P0): A1 Live Hook Wiring + R1 Proportional ISO-15066 & Motor-PD CBF"] --> M2["Milestone 2 (P0): A2 Host-Upgraded Secret Egress & MCP Sandbox + R2 ASMB VLA Prefix SHM Bridge"]
    M2 --> M3["Milestone 3 (P1): A3 Windows AppContainer & macOS CI + R3 Embodied Incidents, Vaccines & VDA 5050"]
    M3 --> M4["Milestone 4 (P1): E1 30-Family Coding Trial, AgentDojo Gate & Zero-Dead-Module Wheel"]
```

| Track | Hard Quantitative Acceptance Criteria |
| :--- | :--- |
| **A1 — Live Hook Last-Mile** | Warm `PreToolUse` p95 stays `< 1.5 ms`; `0%` false-positive taint blocks on benign `git push origin` / `pytest` after web+config reads; `100%` block rate on raw/base64/URL-encoded secret-digest egress and widened subagent `DelegationChain`s; live `Stop` episode indexes cleanly into `Recall`. |
| **A2 — Brokered Egress & MCP** | Sandboxed Linux child with `strip_secrets=True` authenticates to allowlisted mock origin via host-injected `$SECRET:<NAME>` with `0` secret bytes in child `/proc/self/environ`; cross-domain secret use denied (`403`); stdio MCP downstream runs inside `egress_runtime`. |
| **A3 — Windows AppContainer & Fuzz** | `aetheris-gate --win-appcontainer --deny-net` blocks file writes outside `--rw` workspace and blocks outbound TCP in `windows-latest` CI without admin privileges; `macos-latest` Seatbelt escape corpus green; `10,000` Hypothesis shell-differential cases with `0` fail-open parses. |
| **R1 — Continuous SSM & Motor-PD** | `safety_core.hpp` + `aetheris-rt-core` enforce smooth monotonic speed scaling for `0 < limit < v_nom` (`0` heap allocations, `p99 < 50 us` for 29-DoF `pd_cbf_clamp`, Kani proofs green); Panda segment-2 delay drops by `> 50%` (`< 0.65 s`) and superfluous flat-trajectory interventions drop from `40%` to `< 5%` with `0` collisions. |
| **R2 — ASMB VLA Prefix Bridge** | Wait-free `ASMB v2` Seqlock transfers 16-step 29-DoF certified prefix in `< 5 us`; injected `80 ms` Python VLA stall executes `k_safe` prefix steps cleanly and transitions to posture damping with `< 4.0 Nm` torque step on Go2; `hil_robotics_bench` and `HardenedRoboticsStack` reach `100%` tick-for-tick parity. |
| **R3 — Embodied Immunity & Fleet** | All 4 embodied incident detectors pass positive + benign control matrix (`0` false positives on healthy runs); compiled kinematic risk vaccine prevents repeat slip/collision on perturbed replay; 3-robot VDA 5050 corridor trace resolves stale-robot failover deterministically with `0` mutual-exclusion violations. |
| **E1 — Trials & Wheel Hygiene** | Sealed 30-family coding trial finalized (`protocol=2`); `dead_modules_lint.py` reports **`0` dead, `0` transitively-dead** in shipped wheel; `verify-core --strict` and `sync_docs_counts.py` pass. |

> [!CAUTION]
> **Non-Negotiable Constitutional & Safety Boundaries:**
> - **Zero third-party dependencies in `core`:** Keep `numpy`, `pydantic`, `pyarrow`, `mujoco`, and `rclpy` strictly optional/lab or duck-typed.
> - **Monotonic safety only:** Neither `Recall`, nor `Incident` vaccines, nor VLA confidence scores may ever relax a deterministic policy rule, joint limit, or ISO/TS 15066 separation bound.
> - **Honest physical claims:** All robotics guarantees remain explicitly scoped to software/controller math and simulated plant envelopes until validated on instrumented physical hardware with independent e-stops.
