# Aetheris Microbrains `v0.12` Architectural Proposal: Full-Duplex Streaming Gateways, Organic Session Learning, `#![no_std]` Motor-PD Actuation & Kernel Containment Parity

**Baseline Audited:** `drtikov/microbrainsforagents` @ `046a02e` (`main`, post-`v0.11`)  
**Verified Invariants at Baseline:** `core_isolated=True` (`147` zero-dep stdlib core / `136` lab / `0` unclassified / `0` NumPy leaks), `19/35` domain conformance routes verified (`15` declarative cartridges + `4` core engines), `0` new dead modules, C++17 `APFX` reader + WASM proportional SSM + `PersistentWorkspaceTx` landed.

> [!IMPORTANT]
> **Strategic Thesis for `v0.12`:** Between `v0.9.5` and `v0.11` (`e1b6988` → `046a02e`), Microbrains closed its hook-level feedback loops, daemon cache coherence, non-streaming proxy gating, domain-allowlisted egress, and shared-memory `APFX` prefix transport. Direct code inspection at `046a02e` reveals **four concrete production gaps** where the architecture stops one step short of real-world deployment traffic and physical actuator loops:
> 1. **Streaming LLM traffic (`stream: true`, >95% of live SDK calls) still bypasses outbound tool-call gating** in [meta_proxy.py](file:///i:/github%20microbrains/aetheris_microbrains/core/meta_proxy.py#L1363-L1388), and inbound `tool_result` history turns bypass DLP/spotlighting/IFC tainting.
> 2. **Daily coding sessions do not organically feed `Recall` or auto-checkpoint edits**: [workspace_tx.py](file:///i:/github%20microbrains/aetheris_microbrains/core/workspace_tx.py) is not yet auto-triggered by [hook.py](file:///i:/github%20microbrains/aetheris_microbrains/hook.py), and repaired session failures vanish on `Stop` unless manually wrapped in a `Black Box` script.
> 3. **ROS 2 & real actuators lack the `v0.10–v0.11` parameters and `#![no_std]` Motor-PD + 2-RC brownout C-ABI**: [aetheris_safety_controller.cpp](file:///i:/github%20microbrains/ros2_ws/src/aetheris_safety_controller/src/aetheris_safety_controller.cpp#L39-L77) still hardcodes the legacy 8-field `sequenced_stop_v2` struct, leaving `stop_damping`, proportional SSM, `APFX` shared memory, and impedance `(q_des, dq_des, kp, kd, tau_ff)` + battery brownout protection ([power_cbf.rs](file:///i:/github%20microbrains/rust/aetheris-rt-core/src/power_cbf.rs#L1-L88)) unwired on the 1 kHz C-ABI path.
> 4. **Cross-platform containment & pre-merge assurance remain asymmetric**: Windows lacks AppContainer LowBox token filesystem/network ACLs in [sandbox.rs](file:///i:/github%20microbrains/rust/aetheris-gate/src/sandbox.rs), [pr_gate.py](file:///i:/github%20microbrains/aetheris_microbrains/pr_gate.py) does not yet enforce confirmed workspace vaccines, and `16/35` domain routes lack conformance specs.

---

## 1. Evidence-Based Gap Audit at `046a02e`

| Subsystem | Exact Code Location at `046a02e` | Structural Gap Observed | Operational Consequence |
|---|---|---|---|
| **Streaming SSE Proxy** | [meta_proxy.py](file:///i:/github%20microbrains/aetheris_microbrains/core/meta_proxy.py#L1363-L1388) | `if not needs_translation: yield chunk_bytes` streams raw SSE directly; translated streams emit `input_json_delta` / `delta.tool_calls` before running `gate_response_tool_calls()`. | Any OpenAI/Anthropic SDK agent using `stream=True` bypasses the `v0.11` gateway tool-call firewall. |
| **Inbound `tool_result` & KV Cache** | [meta_proxy.py](file:///i:/github%20microbrains/aetheris_microbrains/core/meta_proxy.py#L1135-L1255) | `_prepare_routed_request()` inspects user prompts and response `tool_calls`, but does not scrub/frame/taint inbound `role: "tool"` / `tool_result` blocks, and mutating `tools[]` invalidates prompt-prefix KV caches. | Hostless agents routed solely via `aetheris-serve` lack `PostToolUse` prompt-injection defense and lose ~90% prompt-cache savings on dynamic tool narrowing. |
| **Auto-Transactions & Organic Learning** | [hook.py](file:///i:/github%20microbrains/aetheris_microbrains/hook.py) & [lifecycle_engine.py](file:///i:/github%20microbrains/aetheris_microbrains/core/lifecycle_engine.py#L90-L220) | `PersistentWorkspaceTx` is passive library code; `PostToolUseFailure` → edit → passing `pytest` does not write a hash-chained Black Box micro-episode. | Failed subagent batches leave partial edits on disk; real developer bugfixes never compound into `Recall` memory automatically. |
| **1 kHz Motor-PD, Brownout & ROS 2** | [aetheris_safety_controller.cpp](file:///i:/github%20microbrains/ros2_ws/src/aetheris_safety_controller/src/aetheris_safety_controller.cpp#L39-L77), [lib.rs](file:///i:/github%20microbrains/rust/aetheris-gate/src/lib.rs#L315-L360), [hil_robotics_bench.py](file:///i:/github%20microbrains/aetheris_microbrains/core/hil_robotics_bench.py#L1-L140) | ROS 2 `on_configure()` rejects contracts other than `sequenced_stop_v2` and omits `stop_damping`, proportional SSM, and `APFX`; `power_cbf.rs` + Motor-PD are not exported over C-ABI; HIL bench skips `APFX`/SSM perturbation scenarios. | ROS 2 nodes cannot configure `v0.10–v0.11` safety features; impedance VLA policies lack combined 1 kHz PD + CBF + bus-brownout clamping. |
| **Windows LowBox, PR Vaccines & 35/35 Domains** | [sandbox.rs](file:///i:/github%20microbrains/rust/aetheris-gate/src/sandbox.rs), [pr_gate.py](file:///i:/github%20microbrains/aetheris_microbrains/pr_gate.py#L1-L160), [domain_conformance.py](file:///i:/github%20microbrains/aetheris_microbrains/core/domain_conformance.py#L1-L155) | Windows Job Objects cap memory/processes/UI (`--win-ui-restrict`) but not filesystem/Winsock SIDs; `aetheris-pr-gate` ignores `active_vaccines.json`; `19/35` domains have conformance suites. | Windows child processes retain user read/network rights; runtime vaccines don't block regressions in CI PR diffs; `16/35` domain routes remain unverified. |

---

## 2. Target `v0.12` System Architecture

```mermaid
flowchart TD
    subgraph GW["Track V12-1: Full-Duplex Streaming Gateway (meta_proxy.py)"]
        IN["Inbound OpenAI / Anthropic Request (stream=true)"] --> TR["Inbound tool_result Scrubber + Spotlighting + IFC Taint"]
        TR --> KV["KV-Cache-Stable Tool Narrowing (Immutable tools[] + Dynamic Mask)"]
        KV --> UP["Upstream LLM SSE Stream"]
        UP --> SPLIT{"SSE Chunk Type?"}
        SPLIT -->|"text_delta / thinking"| FAST["Zero-TTFT Passthrough (0 ms buffering)"]
        SPLIT -->|"tool_use / tool_calls delta"| ACC["StreamingToolCallAccumulator"]
        ACC --> GATE["gate_response_tool_calls (L0-L3 + IFC + Vaccines)"]
        GATE -->|"allow"| EMIT["Release Verified Tool-Call SSE Block"]
        GATE -->|"deny / escalate"| VETO["Emit Safe Veto Tool/Text Block + Audit Header"]
    end

    subgraph LOOP["Track V12-2: Auto-Transactions & Organic Learning (hook.py + lifecycle_engine.py)"]
        SUB["SubagentStart / BatchStart"] --> TX["PersistentWorkspaceTx (.aetheris/tx/)"]
        EDIT["PreToolUse (Edit / Write / MultiEdit)"] -->|"record_preimage()"| TX
        FAIL["PostToolUseFailure"] --> TICKET["Open Session Failure Ticket"]
        VAL["PostToolUse (Passing Validation Cmd)"] --> COMP["Organic Episode Compiler"]
        TICKET --> COMP
        COMP -->|"evidence_tier = organic_local_validation"| BB["Hash-Chained Micro-Episode -> Recall & Incident Scan"]
        STOP["SubagentStop / Cascade Abort"] -->|"Clean -> commit() / Violation -> rollback()"| TX
    end

    subgraph EMB["Track V12-3: 1 kHz Motor-PD C-ABI, ROS 2 v3 & Perturbation HIL"]
        VLA["VLActionGate -> CertifiedPrefixSlot (APFX SHM)"] --> ROS["ROS 2 AetherisSafetyController (impedance_apfx_v3)"]
        ROS --> CABI["C-ABI aetheris_rt_motor_pd_step (#![no_std])"]
        CABI -->|"PD Clamp -> Dykstra CBF -> 2-RC Bus Brownout (R19)"| ACT["64-DoF Hardware Effort / HilPerturbationBench + VDA 5050"]
    end

    subgraph ASSURE["Track V12-4: Kernel Parity & Live Assurance"]
        WIN["Windows AppContainer LowBox FFI (--win-appcontainer)"]
        PRG["aetheris-pr-gate + Active Vaccines -> SARIF 2.1.0"]
        DOM["35/35 Domain Conformance + Live E1-E5 GSN Bundle"]
    end
```

---

## 3. Detailed Engineering Tracks

### Track V12-1 (P0): Full-Duplex Streaming SSE Tool-Call Firewall, Inbound `tool_result` Hygiene & KV-Cache-Stable Tool Narrowing

**Files:** [meta_proxy.py](file:///i:/github%20microbrains/aetheris_microbrains/core/meta_proxy.py), [ifc_journal.py](file:///i:/github%20microbrains/aetheris_microbrains/core/ifc_journal.py)

1. **Zero-TTFT Selective SSE Tool-Call Gate (`StreamingToolCallAccumulator`):**
   - Replace the raw `if not needs_translation: yield chunk_bytes` shortcut in `handle_streaming_inference_request()` (when `gate_tool_calls=True`) with a dialect-aware SSE frame inspector supporting both **OpenAI** (`choices[].delta.tool_calls[]`) and **Anthropic** (`content_block_start(tool_use)` → `content_block_delta(input_json_delta)` → `content_block_stop`).
   - **Zero latency penalty on prose:** `delta.content` / `text_delta` / `thinking_delta` frames yield immediately to the socket (`0 ms` added Time-To-First-Token).
   - **Atomic tool-call release:** As soon as a `tool_use` / `tool_calls[idx]` block starts, its header and JSON fragment deltas are held in a bounded buffer (`MAX_STREAM_TOOL_ARGS_BYTES = 256 KiB`; fail-closed on overflow). Upon block completion (`content_block_stop` or `finish_reason == "tool_calls"` / `[DONE]`), `gate_response_tool_calls()` evaluates the complete parsed arguments against `L0–L3`, `IFCTaintLattice.check_argument_provenance()`, and workspace `active_vaccines.json`:
     - **Allowed:** emits the buffered `content_block_start` + `input_json_delta` + `content_block_stop` (or OpenAI `delta.tool_calls`) sequence intact.
     - **Blocked:** suppresses the dangerous tool call and emits a protocol-valid synthetic veto message block (`finish_reason: "stop"` / `stop_reason: "end_turn"` with `[AETHERIS GATEWAY VETO] <tool_name> blocked: <reason>`) plus a trailing SSE comment/metadata event so the agent loop recovers cleanly without crashing its SDK parser.

2. **Inbound `tool_result` Hygiene & Automatic IFC Taint Tracking:**
   - Add `_sanitize_inbound_tool_results(messages, session_id=...)` inside `_prepare_routed_request()`:
     - Scans `role == "tool"` messages (OpenAI) and `type == "tool_result"` content blocks (Anthropic).
     - Applies deterministic secret redaction (`redact_secrets`) so accidentally printed tokens in local tool outputs never leave the machine toward upstream LLM providers.
     - Feeds untrusted external tool results (web fetch, MCP external servers, file reads outside trusted roots) into `IFCTaintLattice.observe_post_tool()` and wraps injection-positive payloads in spotlighting delimiters (`<untrusted_tool_output>`) before forwarding upstream.

3. **KV-Cache-Stable Dynamic Tool Narrowing (`cache_preserving_tool_mask`):**
   - Instead of deleting entries from the `tools` JSON array mid-session (which invalidates Anthropic prompt caching and OpenAI automatic prefix caching across the entire system+tools prefix), keep `tools[]` canonically sorted and byte-identical, inject the active phase/capability restriction as a tiny ephemeral tail system reminder, and enforce the narrowed allowlist deterministically inside `gate_response_tool_calls()` and `StreamingToolCallAccumulator`.

---

### Track V12-2 (P0): Automatic Hook-Driven Workspace Transactions & Organic `Session → BlackBox → Recall` Learning

**Files:** [workspace_tx.py](file:///i:/github%20microbrains/aetheris_microbrains/core/workspace_tx.py), [hook.py](file:///i:/github%20microbrains/aetheris_microbrains/hook.py), [lifecycle_engine.py](file:///i:/github%20microbrains/aetheris_microbrains/core/lifecycle_engine.py), new pure-stdlib [organic_episodes.py](file:///i:/github%20microbrains/aetheris_microbrains/core/organic_episodes.py)

1. **Hook-Driven Automatic File Pre-Image Journaling (`AETHERIS_AUTO_TX=1`):**
   - On `SubagentStart` (or explicit `aetheris tx begin`), open an active `PersistentWorkspaceTx` session pointer under `.aetheris/tx/active_<session_id>_<subagent_id>.json`.
   - In [hook.py](file:///i:/github%20microbrains/aetheris_microbrains/hook.py) (`PreToolUse`), whenever an allowed mutating file tool (`Edit`, `MultiEdit`, `Write`, `NotebookEdit`, `apply_patch`) targets a workspace file and an active transaction exists, automatically call `tx.record_preimage(target_path)` **before** returning `allow`.
   - On `SubagentStop` or `PostToolBatch`:
     - If `SubagentStop` passes secret/vaccine hygiene and `PostToolBatch` reports no cascade abort, call `tx.commit()`.
     - If `SubagentStop` blocks due to leaked secrets / vaccine violation or `PostToolBatch` triggers a cascade abort (`AETHERIS_AUTO_TX_ROLLBACK=1`), automatically call `tx.rollback()` (saving the rejected dirty files into `.aetheris/tx/quarantine/<tx_id>/` for forensic inspection before restoring clean pre-images).

2. **Organic Session-to-Recall Episode Compiler (`core/organic_episodes.py`):**
   - Bridge daily hook sessions into `Black Box` and `Recall` without inflating experimental authority:
     - `PostToolUseFailure` appends a lightweight, secret-redacted failure ticket (`signature`, `category`, `domain`, `tool_name`, `timestamp_ms`) to `.aetheris/session_ledger/<session_id>.jsonl`.
     - Subsequent mutating file tools record touched relative paths and structural diff summaries (`+lines/-lines`, modified symbols).
     - When a subsequent `PostToolUse` on a recognized validation command (`is_validation_command(cmd)` — `pytest`, `cargo test`, `ruff`, `mypy`, `go test`, `npm test`) exits cleanly (`exit_code == 0`), `compile_organic_episode()` writes a self-contained, SHA-256 hash-chained Black Box micro-episode into `.aetheris/episodes/<episode_id>/` and indexes the verified repair card into `.aetheris/recall.db` (when configured).
   - **Strict Epistemic Honesty Boundary:** Organic episodes carry a hash-chained `RUN_START` marker `evidence_tier = "organic_local_validation"` (`authority = False`). Just like `external_observation` in HV1, `organic_local_validation` is immediately queryable by `advisory_failure_recall()` and `aetheris blackbox incidents scan`, **but** is excluded from Sealed Trial holdout confirmation and model-promotion gates (`models review` / `trials close`).

---

### Track V12-3 (P1): `#![no_std]` Motor-PD + 2-RC Brownout C-ABI, ROS 2 `impedance_apfx_v3` & Perturbation / VDA 5050 HIL

**Files:** [lib.rs](file:///i:/github%20microbrains/rust/aetheris-rt-core/src/lib.rs) (`aetheris-rt-core`), [lib.rs](file:///i:/github%20microbrains/rust/aetheris-gate/src/lib.rs) (`aetheris-gate`), [safety_core.hpp](file:///i:/github%20microbrains/ros2_ws/src/aetheris_safety_controller/include/aetheris_safety_controller/safety_core.hpp), [aetheris_safety_controller.cpp](file:///i:/github%20microbrains/ros2_ws/src/aetheris_safety_controller/src/aetheris_safety_controller.cpp), [hil_robotics_bench.py](file:///i:/github%20microbrains/aetheris_microbrains/core/hil_robotics_bench.py), [rmf_fleet_adapter.py](file:///i:/github%20microbrains/aetheris_microbrains/core/rmf_fleet_adapter.py)

1. **Zero-Allocation `#![no_std]` Motor-PD + CBF + 2-RC Bus-Power C-ABI (`aetheris_rt_motor_pd_step`):**
   - Implement `motor_pd.rs` in `rust/aetheris-rt-core` (with Kani bounded proof harnesses for NaN fail-closedness, bounded output torque, and brownout current invariance) and export `#[no_mangle] pub unsafe extern "C" fn aetheris_rt_motor_pd_step(...)` in `rust/aetheris-gate` + `NativeRTGateLib` (`core/rust_shim.py`).
   - In a single zero-heap 1 kHz step (`N <= 64` DoF), compute:
     $$\tau_{\text{pd}, i} = k_{p,i}\,\text{clamp}(q_{\text{des},i} - q_i,\,-\Delta q_{\max,i},\,\Delta q_{\max,i}) + k_{d,i}\,(\dot{q}_{\text{des},i} - \dot{q}_i) + \tau_{\text{ff},i}$$
     followed by Dykstra CBF-QP projection onto $\{A\tau \ge b\} \cap [-\tau_{\max}, \tau_{\max}]$ and multi-branch CAN / 2-RC battery brownout torque scaling via `power_cbf::scale_torques_for_bus_limits` + `rc2_max_safe_current` ($V_{\text{term}} \ge V_{\text{cutoff}}$).

2. **ROS 2 `AetherisSafetyController` `v0.12` Upgrade (`sequenced_stop_v2` + `impedance_apfx_v3`):**
   - Expose all `v0.10–v0.11` `safety_core.hpp` parameters in [aetheris_safety_controller.cpp](file:///i:/github%20microbrains/ros2_ws/src/aetheris_safety_controller/src/aetheris_safety_controller.cpp): `stop_damping`, `nominal_speed_mps`, `max_link_radius_m`, `over_speed_gain`, and optional `apfx_shm_path`.
   - Keep `command_contract = "sequenced_stop_v2"` 100% backwards-compatible while adding `"impedance_apfx_v3"`, where the 1 kHz loop can consume certified VLA prefixes directly from mmap'd `APFX` shared memory via `sample_apfx_prefix()` and step through `k_safe` trajectory sub-targets smoothly when the Python/ROS VLA planner runs at `20–50 Hz`.

3. **Closed-Loop Perturbation HIL & Multi-Robot VDA 5050 Conflict Suite:**
   - Extend [hil_robotics_bench.py](file:///i:/github%20microbrains/aetheris_microbrains/core/hil_robotics_bench.py) (`run_perturbation_hil_suite`) across `unitree_g1`, `unitree_go2`, and `franka_emika_panda` with four deterministic physical stress regimes wired through `VLActionGate` → `CertifiedPrefixSlot` (`APFX`) → proportional SSM → `stop_damping` → `scan_embodied_frames`:
     1. **Human-hand dynamic intrusion (`1.6 m/s` approach):** verifies continuous proportional SSM speed reduction and smooth `stop_damping` transition ($0$ separation violations, $>4\times$ peak torque-jerk reduction vs. zero-torque drop).
     2. **`80 ms` VLA inference stall:** verifies `sample_apfx_prefix()` drains `k_safe` certified horizon steps before ramping smoothly into viscous damping without watchdog glitches.
     3. **`2.5 kg` mid-swing payload jump + 2-RC battery voltage sag:** verifies `aetheris_rt_motor_pd_step` keeps terminal voltage $V_{\text{term}} \ge V_{\text{cutoff}}$ and zero joint-limit violations.
     4. **Opposing 2-robot narrow-corridor VDA 5050 encounter ([rmf_fleet_adapter.py](file:///i:/github%20microbrains/aetheris_microbrains/core/rmf_fleet_adapter.py)):** verifies priority-ordered zone lease arbitration and deadlock-free hold/yield envelopes without mutual collision or livelock.

---

### Track V12-4 (P1): Cross-Platform Kernel Containment Parity, Vaccine-Aware PR Gate & 35/35 Live Assurance

**Files:** [sandbox.rs](file:///i:/github%20microbrains/rust/aetheris-gate/src/sandbox.rs), [pr_gate.py](file:///i:/github%20microbrains/aetheris_microbrains/pr_gate.py), [assurance_case.py](file:///i:/github%20microbrains/aetheris_microbrains/core/assurance_case.py), [domain_conformance.py](file:///i:/github%20microbrains/aetheris_microbrains/core/domain_conformance.py), [domain_gateway.py](file:///i:/github%20microbrains/aetheris_microbrains/core/domain_gateway.py)

1. **Windows AppContainer LowBox Token Isolation (`--win-appcontainer` in `rust/aetheris-gate`):**
   - Extend `rust/aetheris-gate/src/sandbox.rs` (`#[cfg(windows)]`) with dynamic `userenv.dll` / `advapi32.dll` FFI (`CreateAppContainerProfile`, `DeriveAppContainerSidFromAppContainerName`, `UpdateProcThreadAttribute` with `PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES`):
     - When `--win-appcontainer` and `--deny-net` are passed, omit `WinCapabilityInternetClientSid` (`S-1-15-3-1`) and `WinCapabilityPrivateNetworkClientServerSid` (`S-1-15-3-3`), providing true kernel-enforced Winsock network denial on Windows!
     - Grant explicit `EXPLICIT_ACCESS_W` ACL entries on `--allow-write` workspace directories (and read/execute on system runtime directories) while blocking reads of `%USERPROFILE%\.ssh`, `%USERPROFILE%\.aws`, and sibling user folders.
     - Update `os_sandbox.sandbox_capabilities()` to report `windows_appcontainer_supported` honestly based on live probe results.

2. **Pre-Merge Vaccine Enforcement in `aetheris-pr-gate` & Live GSN Evidence Binding:**
   - Wire `--vaccines <path>` (auto-discovering `.aetheris/incidents/active_vaccines.json` when present) into [pr_gate.py](file:///i:/github%20microbrains/aetheris_microbrains/pr_gate.py) so confirmed runtime incident vaccines match modified file paths (`match_path_glob`) and added shell/CI/MCP commands (`match_cmd_token`) in PR diffs and emit SARIF 2.1.0 `incident_vaccine_regression` errors.
   - Add `build_live_workspace_assurance_case(workspace_root)` in [assurance_case.py](file:///i:/github%20microbrains/aetheris_microbrains/core/assurance_case.py) + CLI subcommand `aetheris verify-assurance --json --markdown`, binding live cryptographic digests from `verify-core --strict`, `verify-domains --conformance`, bundled TLA+/Kani proofs, and active incident/epistemic state into an auditable `E1–E5` Goal Structuring Notation bundle.

3. **Full `35/35` Domain Conformance Coverage & Optional Dead-Experimental Cleanup:**
   - Author declarative conformance specs (`max_age_s`, `required_sensors`, `protected_basenames`, `bounds`, `tool_prefixes`) for the remaining `16` unvalidated routes in `DomainEnvelopeGateway`, bringing `aetheris verify-domains --conformance --strict` from `19/35` to **`35/35` (`100%`)**.
   - Optionally relocate the `19` baselined dead/transitively-dead neuromorphic sleep-dream prototypes out of the shipped wheel (`aetheris_microbrains/experimental/` → top-level `research_archive/` excluded from `[tool.setuptools.packages]`), driving `scripts/dead_modules_baseline.txt` from `4 roots + 15 transitive` down to **`0`**.

---

## 4. Prioritized Rollout & Verification Matrix

| Order | Track | Core Module Delta | Primary Acceptance Criteria |
|---:|---|---|---|
| **1** | **V12-1: Full-Duplex Streaming Gateway** | `0` new core modules (extends `meta_proxy.py`) | Streaming OpenAI & Anthropic SSE requests pass `text_delta` immediately while blocking L0–L3, IFC-tainted, and vaccine-matched `tool_calls`/`tool_use` before release; inbound `tool_result` secrets scrubbed & tainted; `tools[]` digest invariant across narrowed turns. |
| **2** | **V12-2: Auto-Transactions & Organic Learning** | `+1` stdlib module (`core/organic_episodes.py`) | Dirty edits inside an aborted subagent/batch automatically roll back cleanly; `PostToolUseFailure` → edit → passing `pytest` produces a hash-chained `organic_local_validation` micro-episode queryable by `Recall` while remaining `authority=False` for Sealed Trials. |
| **3** | **V12-3: `#![no_std]` Motor-PD C-ABI, ROS 2 `v3` & HIL** | `0` new Python core modules (`+1` `#![no_std]` Rust module `motor_pd.rs`) | `cargo test` passes on `aetheris-rt-core` & `aetheris-gate`; `g++ -std=c++17 -static` passes `impedance_apfx_v3` & ROS 2 config parity tests; 4-regime perturbation HIL + 2-robot VDA 5050 corridor benchmark record `0` safety-envelope or brownout violations. |
| **4** | **V12-4: Windows AppContainer, PR Vaccines & 35/35 Domains** | `0` new Python core modules | `--win-appcontainer --deny-net` blocks outbound TCP & `%USERPROFILE%` reads on Windows (graceful diagnostic fallback if privilege unavailable); `aetheris-pr-gate` emits SARIF error on vaccine hit; `aetheris verify-domains --conformance --strict` passes **`35/35`**. |

> [!TIP]
> **All existing hard gates remain mandatory across every PR:** `aetheris verify-core --strict` (`zero` third-party imports in `core/`), `python scripts/sync_docs_counts.py --check`, `python scripts/dead_modules_lint.py --include-experimental`, `pytest.importorskip(...)` guards for minimal-core CI (`test-minimal`), `ruff check`, standalone `g++ -std=c++17`, `node --check`, and `cargo test --workspace`.
