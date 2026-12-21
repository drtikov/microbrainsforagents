# Aetheris Microbrains — Next-Wave Architectural Proposal (`v0.11` Roadmap)

**Evaluated baseline:** `drtikov/microbrainsforagents` @ `b34a6e9` (`main`, December 21, 2026)  
**Already landed in recent commits (`e1b6988` → `b34a6e9`):** Epistemically invalidated Recall, structured & fail-closed active incident vaccines in [hook.py](../aetheris_microbrains/hook.py), Claude `PostToolUse` Recall injection, IFC argument provenance & Ed25519 child delegation, Linux/Bubblewrap UDS domain-allowlisted egress + domain-pinned `$SECRET:<NAME>` header injector, proportional ISO/TS 15066 SSM speed scaling + `stop_damping` in [safety_core.hpp](../ros2_ws/src/aetheris_safety_controller/include/aetheris_safety_controller/safety_core.hpp), `APFX` Seqlock `CertifiedPrefixSlot`, and embodied flight incident scanning (`147` core / `136` lab / `315` live modules).

> [!IMPORTANT]
> **Strategic Thesis (Beyond Single-Host CLI Hooks):** Inspecting the untouched execution surfaces at `b34a6e9`—specifically [hook_daemon.py](../aetheris_microbrains/hook_daemon.py), [meta_proxy.py](../aetheris_microbrains/core/meta_proxy.py), [lifecycle_engine.py](../aetheris_microbrains/core/lifecycle_engine.py), [workspace_tx.py](../aetheris_microbrains/core/workspace_tx.py), [rt_cbf.rs](../rust/aetheris-rt-core/src/rt_cbf.rs), and [teleop_shield.mjs](../wasm-sdk/teleop_shield.mjs)—reveals both **one live security cache-coherence vulnerability** and **three transformative product capabilities** that take Microbrains from a host-specific CLI hook plugin to a **Universal Wire-Level Agentic Firewall, Transactional Subagent Runtime, and End-to-End Motor-PD / Teleop Embodied Kernel**.

---

## 1. New Code-Level Findings at `b34a6e9`

### Finding 1 — Live Security Bug: `VerdictCache` Taint, Vaccine & Capability-Token Bypass in [hook_daemon.py](../aetheris_microbrains/hook_daemon.py#L296-L329)
In warm daemon mode (`--auto-daemon`, `--http-daemon`, and [main.rs](../rust/aetheris-gate/src/main.rs#L94-L106) IPC fast path), `evaluate_request()` memoizes `PreToolUse` verdicts for `5.0 s` (`_CACHE_TTL_SEC`) whenever `not flags.get("session_state_path")`:
- **Why this is broken:** `IFCTaintLattice` in `hook.py` keys off `payload["session_id"]` (`<state_dir>/ifc_taint/<sid>.json`), **even when `flags["session_state_path"]` is unset!** And `_cache_key()` hashes `policy_sig`, `mcp_sig`, and `pins_sig`, **omitting** `ifc_taint/<sid>.json`, `.aetheris/incidents/active_vaccines.json`, and `capability_token` / `AETHERIS_CAPABILITY_TOKEN`!
- **Exploit / Failure Scenario:**
  1. At $t = 0.0\text{ s}$, an untainted session runs a read/network command → `allow` cached in `VerdictCache`.
  2. At $t = 0.5\text{ s}$, the agent reads untrusted web content + `.env` (`PostToolUse` taints `ifc_taint/<sid>.json` with `UNTRUSTED_WEB` + `SECRET_READ`), or an operator writes a `deny` rule into `active_vaccines.json`.
  3. At $t = 1.0\text{ s}$, the agent repeats the command → **`VerdictCache` returns the stale `allow` hit without calling `evaluate_hook_payload()`, bypassing IFC taint, active vaccines, and capability tokens!**

### Finding 2 — Lifecycle Disconnection in [lifecycle_engine.py](../aetheris_microbrains/core/lifecycle_engine.py) & `hook_daemon.py:331`
- When a host sends `post-tool-use-failure`, `subagent-start`, or `stop` through `hook_daemon.py`, it dispatches to `evaluate_lifecycle_event()` in `lifecycle_engine.py` rather than `hook.py`:
  - `PostToolUseFailure` classifies the error via `OutcomeClassifier`, **but never attaches `advisory_failure_recall`**!
  - `SubagentStart` does **not** invoke `IFCTaintLattice.delegate_to_child(...)` to propagate parent taints and verify Ed25519 `DelegationChain`s.
  - `Stop` / `SubagentStop` validates handback envelopes, **but never exports a hash-chained Black Box micro-episode** (`FAILURE` → verified fix `TOOL_RESULT` / `EVAL_RESULT`)—meaning developers still have to manually construct Black Box runs instead of `Recall` learning organically from real coding sessions!

### Finding 3 — Huge Untapped Surface: [meta_proxy.py](../aetheris_microbrains/core/meta_proxy.py) Screens Prompts, Not Model-Generated Tool Calls
- `meta_proxy.py` (`aetheris meta-proxy`) already implements a pure-stdlib, zero-dependency OpenAI (`/v1/chat/completions`) ↔ Anthropic (`/v1/messages`) HTTP & SSE streaming proxy with `MetaComputeRouter` tier routing.
- **However, it only inspects the inbound request body before forwarding upstream.** When the upstream LLM responds with `tool_use` (Anthropic) or `tool_calls` (OpenAI)—either as JSON or streamed `input_json_delta` SSE chunks—`meta_proxy.py` forwards dangerous tool calls (`rm -rf`, syntax-broken edits, secret exfiltration, vaccine violations) straight back to the client unchecked, and does not scrub secrets or update IFC taint from inbound `role: "tool"` / `tool_result` messages!
- Upgrading `meta_proxy.py` turns Microbrains into a **Zero-Hook Universal Agentic Firewall** for *every* framework that lacks a hook API (LangGraph, CrewAI, AutoGen, PydanticAI, OpenAI Agents SDK, Vercel AI SDK, custom microservices) via a single `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` setting.

### Finding 4 — Unwired Transactional Rollback for Multi-File Subagent Failure ([workspace_tx.py](../aetheris_microbrains/core/workspace_tx.py))
- `WorkspaceTransactionManager` already provides pure-stdlib, workspace-confined copy-on-write file snapshotting, newly-created-file cleanup, secret-leak detection, and atomic rollback—**yet zero lifecycle hooks or subagent runners use it**. When a subagent edits 6 files, breaks `pytest`, or hits a `PostToolBatch` cascade abort, the broken edits remain on disk and pollute sibling agents.

### Finding 5 — Robotics Last-Mile: C-ABI Motor-PD + `APFX` Integration, Unified HIL Parity & Browser/VR WASM Teleop Shield
- In `rust/aetheris-rt-core/src/rt_cbf.rs`, `#![no_std]` `pd_cbf_clamp` (joint-space impedance `q_des, dq_des, kp, kd, tau_ff` CBF clamping) is already implemented, and `CertifiedPrefixSlot` (`APFX`) now exists in Python, **but C++ `aetheris_safety_controller` and `NativeRTGateLib` still lack the C-ABI binding to `pd_cbf_clamp` and `APFX`**, [hil_robotics_bench.py](../aetheris_microbrains/core/hil_robotics_bench.py) still uses its inline step function instead of `HardenedRoboticsStack`, and [teleop_shield.mjs](../wasm-sdk/teleop_shield.mjs) is not yet synchronized with proportional ISO/TS 15066 SSM + `Policy-IR` parity for browser/VR VLA teleoperation data collection.

---

## 2. Target Architecture (`v0.11`)

```mermaid
flowchart TB
    subgraph UniversalWire["Track N2: Zero-Hook Wire-Level LLM Firewall (meta_proxy.py)"]
        SDK["Any Agent SDK (LangGraph / OpenAI SDK / CrewAI / vLLM)"] -->|"POST /v1/messages or /v1/chat/completions"| MP["aetheris meta-proxy"]
        MP -->|"1. Scrub tool_result + Update IFC + Cache-Stable Tool Narrowing"| LLM["Upstream LLM Tier (Local / Haiku / Sonnet / Opus)"]
        LLM -->|"2. JSON or SSE Stream (tool_use / tool_calls)"| StreamGate["Inline Tool-Call Gate (4-Layer AST/Shell + Vaccines + Argument Provenance)"]
        StreamGate -->|"Safe Tool Call"| SDK
        StreamGate -->|"Blocked: Synthetic Tool Error + Repair Hint + Recall"| SDK
    end

    subgraph StatefulHost["Tracks N1 & N3: Coherent Daemon, Lifecycle Learning & Transactional Subagents"]
        Host["Hook Host (Claude / Codex / Ouroboros / Antigravity)"] -->|"IPC / HTTP"| Daemon["Cache-Coherent hook_daemon (Taint + Vaccine + Token Signatures)"]
        Daemon -->|"SubagentStart / PreToolBatch"| WTX["WorkspaceTransactionManager Checkpoint"]
        WTX -->|"Clean Verifier on SubagentStop"| Commit["Commit & Index Verified Fix Episode -> Recall"]
        WTX -->|"Cascade Failure / Secret Leak / Vaccine Hit"| Rollback["Atomic Workspace Rollback + Record Failed Approach"]
    end

    subgraph EmbodiedEdge["Track N4: Motor-PD C-ABI, Unified HIL & WASM Teleop Shield"]
        Teleop["Browser / VR Teleop UI (wasm-sdk/teleop_shield.mjs)"] -->|"60-120 Hz Pre-Filtered Pose/Chunk"| VLAStack["HardenedRoboticsStack (Unified HIL & Runtime)"]
        VLAStack -->|"APFX Seqlock SHM"| NativeRT["1 kHz C++17 / no_std Rust C-ABI (pd_cbf_clamp + Proportional SSM)"]
    end
```

---

## 3. Five Proposed Engineering Tracks (`N1`–`N5`)

| Track | Priority | Core Engineering Scope | Why It Matters Right Now |
| :--- | :---: | :--- | :--- |
| **N1 — Daemon Cache Coherence & Organic Session Learning** | **P0** | Fix `VerdictCache` bypass in `hook_daemon.py`; wire `lifecycle_engine.py` (`SubagentStart` delegation, `PostToolUseFailure` Recall, `Stop` auto-BlackBox episode writer) | Closes a real live security bypass & lets `Recall` learn automatically from everyday coding sessions |
| **N2 — Zero-Hook Streaming LLM Tool-Call Firewall (`meta-proxy`)** | **P0** | Gate outbound LLM `tool_use` / `tool_calls` (JSON + buffered SSE), scrub/frame inbound `tool_result`s, and narrow `tools[]` without breaking prompt caches | Unlocks instant Microbrains adoption for *any* OpenAI/Anthropic-compatible agent framework with 0 code changes |
| **N3 — Transactional Subagent Workspaces & Self-Healing Rollback** | **P1** | Wire `WorkspaceTransactionManager` into `SubagentStart` / `SubagentStop` / `ouroboros_gate`, rolling back dirty failed subagent batches & logging failed approaches | Solves multi-agent workspace corruption when parallel/sequential subagents fail mid-refactor |
| **N4 — Motor-PD `no_std` C-ABI, Unified HIL Parity & WASM Teleop** | **P1** | Export `aetheris_rt_pd_cbf_clamp` & `APFX` reader over C-ABI to C++/Python; unify `hil_robotics_bench` onto `HardenedRoboticsStack`; upgrade `wasm-sdk` teleop shield | Connects real impedance control (Unitree/Franka), eliminates sim-vs-stack drift, and guards WebRTC teleop |
| **N5 — Cross-Platform Sandbox Completion & Zero-Dead-Module Wheel** | **P1** | `mcp_proxy.py` stdio `egress_runtime` wrapping, Windows `--win-appcontainer` FFI, macOS Seatbelt CI, TLA+ cache/tx spec, and `research_archive/` split | Completes OS containment across Linux/Windows/macOS and ships a `0`-dead-module production wheel |

---

### Track N1 — Daemon Cache Coherence & Organic Lifecycle Learning *(Priority: P0)*

1. **Fix `VerdictCache` Coherence in [hook_daemon.py](../aetheris_microbrains/hook_daemon.py):**
   - Compute `ifc_sig = _file_sig(str(IFCTaintLattice().session_path(sid)))` whenever `payload` carries a `session_id` and `AETHERIS_IFC_TAINT != "0"`.
   - Compute `vaccines_sig = _file_sig(str(Path(proj_dir) / ".aetheris" / "incidents" / "active_vaccines.json"))` when `proj_dir` is present.
   - Include `(ifc_sig, vaccines_sig, cap_token_sha256, env_mode_flags)` in `_cache_key(...)` (or mark requests carrying per-call `capability_token` non-cacheable when replay-nonce enforcement is active!).
   - Verify with a formal TLA+ invariant (`spec/DaemonCacheCoherence.tla`) and deterministic regression test proving `0` stale `allow` hits across taint transitions and vaccine updates.
2. **Organic Episode Capture & Lifecycle Unification ([lifecycle_engine.py](../aetheris_microbrains/core/lifecycle_engine.py)):**
   - Wire `PostToolUseFailure` in `lifecycle_engine.py` to `attach_advisory_recall(...)` and emit `hookSpecificOutput.additionalContext` matching `hook.py`.
   - Wire `SubagentStart` to `IFCTaintLattice().delegate_to_child(parent_sid, subagent_sid, ...)` so spawned subagents inherit parent taint automatically.
   - Add a pure-stdlib **Organic Episode Writer** (`core/flight_episode_bridge.py` or inside `lifecycle_engine.py`): tracks `(failed_validation_or_tool -> edited_files -> passing_validation_command)` within a session and writes a self-contained, SHA-256 hash-chained Black Box run directory under `.aetheris/episodes/<session_id>/` on `Stop`, ready for one-command `aetheris recall index` (still requiring explicit operator `recall review ... approved` before live serving, preserving memory poisoning immunity!).

---

### Track N2 — Zero-Hook Universal Streaming Tool-Call Firewall in [meta_proxy.py](../aetheris_microbrains/core/meta_proxy.py) *(Priority: P0)*

```mermaid
sequenceDiagram
    participant App as "Any Agent Client (OPENAI_BASE_URL)"
    participant Proxy as "aetheris meta-proxy"
    participant Gate as "4-Layer Gate + IFC + Vaccines + Recall"
    participant Model as "Upstream LLM API"

    App->>Proxy: "POST /v1/chat/completions (messages with tool outputs + 60 tool schemas)"
    Proxy->>Gate: "Scrub secrets & frame tool outputs + observe_post_tool IFC + cache-stable tool narrowing"
    Proxy->>Model: "Forward scrubbed request + tier-routed model"
    Model-->>Proxy: "SSE Stream: text_delta (streamed live) -> tool_calls chunks (buffered until args complete)"
    Proxy->>Gate: "evaluate_hook_payload(tool_name, parsed_args, session_id)"
    alt "Verdict == allow"
        Proxy-->>App: "Release buffered tool_calls SSE chunks"
    else "Verdict == deny or escalate"
        Proxy-->>App: "Emit safe policy-refusal delta / structured error + deterministic repair_hint"
    end
```

1. **Outbound LLM Tool-Call Gate (JSON & Streaming SSE):**
   - **Non-streaming responses:** Inspect every `tool_use` block (Anthropic) and `message.tool_calls[]` entry (OpenAI) via `evaluate_hook_payload(...)` before returning the HTTP response.
   - **Streaming SSE responses:** Stream `text_delta` tokens immediately with zero added TTFT latency, while **buffering `tool_use` / `tool_calls` (`input_json_delta` / `function.arguments`)** per content block until `content_block_stop` / `finish_reason="tool_calls"`. Evaluate the complete parsed tool arguments through the 4-Layer Gate + `IFCTaintLattice` + `active_vaccines`:
     - If `allow`: flush the buffered tool-call SSE events cleanly.
     - If `deny` (or `escalate` in strict proxy mode): suppress the dangerous `tool_calls` emission and emit a structured refusal block containing `generate_repair_hint()` (and optional `advisory_failure_recall`) so the calling agent framework self-corrects on the next turn without ever executing the dangerous command!
2. **Inbound `tool_result` / `role: "tool"` Hygiene & Prefix-Cache-Preserving Tool Narrowing:**
   - Automatically run `scrub_tool_output` + `frame_tool_text` + `IFCTaintLattice.observe_post_tool` on newly appended tool-result messages in the conversation history (deduplicated by `tool_call_id` / message digest).
   - Optional `--narrow-tools-cache-safe`: keeps a stable canonical sorted prefix of core tools for KV-cache hits while dynamically selecting only the top-$k$ task-relevant specialist MCP tools in the tail.

---

### Track N3 — Speculative Workspace Transactions & Self-Healing Subagent Rollback *(Priority: P1)*

1. **Lifecycle-Bound Workspace Transactions ([workspace_tx.py](../aetheris_microbrains/core/workspace_tx.py) + [lifecycle_engine.py](../aetheris_microbrains/core/lifecycle_engine.py) + [ouroboros_gate.py](../aetheris_microbrains/ouroboros_gate.py)):**
   - Add persistent, multi-process-safe transaction manifests under `.aetheris/tx/<tx_id>/` (extending in-memory `WorkspaceTransactionManager` so independent CLI hook invocations across `SubagentStart` → `PreToolUse(Edit/Write)` → `SubagentStop` share the pre-image snapshots of touched files!).
   - Before any file mutation (`write_file`, `edit_file`, `apply_patch`), snapshot the pre-image of the target file lazily on first touch (`O(touched files)`, not `O(entire repo)`, `< 0.3 ms` overhead!).
   - On `SubagentStop` (or `aetheris tx rollback --session <id>`):
     - Verify no leaked secrets were written to tracked files (`scrub_tool_output`), no active vaccine was violated, and (when `--require-verifier-on-commit` is set) the last validation command (`pytest`/`cargo test`/`ruff`) exited `0`.
     - If aborted/rolled back, atomically restore pre-images, remove newly created files, and record a structured `fix_outcome="failed"` approach entry so `Recall` prevents sibling subagents from repeating the failed edit strategy!

---

### Track N4 — Embodied Robotics: Motor-PD `no_std` C-ABI, Unified HIL Parity & WASM Teleop Shield *(Priority: P1)*

1. **Export `aetheris_rt_pd_cbf_clamp` & `APFX` Seqlock Reader Over C-ABI ([rt_cbf.rs](../rust/aetheris-rt-core/src/rt_cbf.rs) → `aetheris_rt_core.h` → [safety_core.hpp](../ros2_ws/src/aetheris_safety_controller/include/aetheris_safety_controller/safety_core.hpp)):**
   - Expose `aetheris-rt-core`'s zero-allocation joint-space Motor-PD CBF filter (`pd_cbf_clamp`: clamping $q_{\text{des}}$ so the induced PD torque $\tau = K_p(q_{\text{des}} - q) + K_d(\dot{q}_{\text{des}} - \dot{q}) + \tau_{\text{ff}}$ satisfies joint position, velocity, and torque barriers simultaneously) via C-ABI and `NativeRTGateLib`.
   - Add native C++17 `ApfxReader` struct in `safety_core.hpp` binary-compatible with Python `CertifiedPrefixSlot` (`<Q` seq + `<4sIQQQddII` header + `double[]` waypoints), enabling zero-copy 50 Hz Python VLA → 1 kHz C++ `ros2_control` prefix execution with Kani bounded proofs on header validation and horizon-expiry damping!
2. **Unify [hil_robotics_bench.py](../aetheris_microbrains/core/hil_robotics_bench.py) with [robotics_runtime_factory.py](../aetheris_microbrains/core/robotics_runtime_factory.py) (`HardenedRoboticsStack`):**
   - Add `--stack-mode canonical` (becoming the default guarded path) in `hil_robotics_bench.py` driving MuJoCo and analytical Go2, G1-23/29DoF, and Panda directly through `HardenedRoboticsStack` + proportional SSM + `CertifiedPrefixSlot` + `scan_embodied_frames`, measuring **task completion rate, stall time, peak torque jerk, and collision count** under three realistic disturbances:
     1. Moving human-hand proximity intrusion (testing continuous ISO/TS 15066 deceleration vs. binary stop),
     2. Mid-trajectory `80 ms` VLA inference stall (testing `APFX` prefix continuation + smooth damping transition),
     3. Unexpected payload mass / floor friction shift (testing `RIL.reconcile()` → `scan_embodied_frames` → `MonotonicRiskModulator` closed-loop tightening).
3. **Synchronize Browser/VR Teleoperation Shield ([teleop_shield.mjs](../wasm-sdk/teleop_shield.mjs)):**
   - Upgrade `wasm-sdk/teleop_shield.mjs` with proportional ISO/TS 15066 speed scaling, slew/jerk clamping, and chunk-prefix freshness envelopes so browser-based teleoperation and LeRobot/GR00T data-collection interfaces reject unsafe operator jumps client-side in `< 0.1 ms` in WebAssembly/ESM.

---

### Track N5 — Cross-Platform Containment Completion & `0`-Dead-Module Packaging *(Priority: P1)*

1. **Sandboxed Downstream Stdio MCP Servers ([mcp_proxy.py](../aetheris_microbrains/mcp_proxy.py#L402-L420)):**
   - Wire `StdioMCPDownstreamClient.effective_command()` on Linux/Bubblewrap to `build_domain_egress_runner_command(...)` from [egress_runtime.py](../aetheris_microbrains/core/egress_runtime.py) when `allow_domains` is configured, so third-party stdio MCP servers run inside `--unshare-net` with UDS-brokered domain allowlists instead of raising `SandboxUnavailableError`.
2. **Windows AppContainer FFI (`--win-appcontainer` in [sandbox.rs](../rust/aetheris-gate/src/sandbox.rs)) + macOS Seatbelt CI:**
   - Implement low-privilege Windows AppContainer SID creation + explicit `--rw` workspace ACLs + omitted `internetClient` capability SID on `--deny-net`, and enable mandatory `macos-latest` Seatbelt escape-corpus runs in `.github/workflows/ci.yml`.
3. **Zero-Dead-Module Wheel (`research_archive/` Split):**
   - Extract the `19` dead/transitively-dead `experimental/` neuromorphic modules into top-level `research_archive/` (updating `test_dead_modules_lint.py` and `test_module_smoke_imports.py` cleanly) and clear `scripts/dead_modules_baseline.txt` to **0 entries**.

---

## 4. Recommended Phased Execution & Hard Acceptance Gates

```mermaid
flowchart LR
    W1["Wave 1 (Immediate P0): N1 Daemon Cache Fix & Lifecycle Episode Writer + N2 Streaming meta-proxy Tool-Call Firewall"] --> W2["Wave 2 (P1): N3 Persistent Workspace Transactions & Self-Healing Subagent Rollback"]
    W1 --> W3["Wave 3 (Parallel Robotics P1): N4 C-ABI Motor-PD + C++ ApfxReader + Unified HIL & WASM Teleop"]
    W2 --> W4["Wave 4 (Hardening P1): N5 MCP Stdio Egress + Win AppContainer + research_archive Split"]
    W3 --> W4
```

| Track | Quantitative Verification Gate |
| :--- | :--- |
| **N1 — Daemon & Lifecycle** | `0` stale `VerdictCache` hits after `observe_post_tool` taint, `active_vaccines.json` mutation, or `capability_token` change; `SubagentStart` propagates taints; `Stop` writes a valid hash-chained Black Box episode that `aetheris recall index` verifies (`verified=1, quarantined=0`). |
| **N2 — `meta-proxy` Firewall** | Streaming TTFT overhead `< 1.0 ms` on text tokens; `100%` of hazardous `tool_use` / `tool_calls` (both non-streaming JSON and multi-chunk SSE `input_json_delta` across OpenAI & Anthropic dialects) intercepted before reaching client; inbound `tool_result` secrets scrubbed and tainted automatically. |
| **N3 — Workspace Transactions** | Disk-persisted pre-image snapshot across separate hook processes `< 0.5 ms` per touched file; aborted subagent restores modified files byte-for-byte, deletes newly created files, refuses path traversal/symlinks, and logs failed approach. |
| **N4 — Robotics C-ABI & HIL** | Binary layout parity test between Python `CertifiedPrefixSlot` and C++17 `ApfxReader` (`0` allocations, `p99 < 2 us`); `aetheris_rt_pd_cbf_clamp` enforces joint/velocity/torque bounds on 29-DoF G1; unified `hil_robotics_bench` passes human-intrusion & `80 ms` VLA-stall disturbances with `0` collisions; `npm test` in `wasm-sdk` passes new teleop shield checks. |
| **N5 — Sandbox & Packaging** | Linux stdio MCP downstream enforces `allow_domains` via `egress_runtime`; Windows AppContainer escape corpus green; `dead_modules_lint.py` reports **`0` dead and `0` transitively-dead modules** in the shipped wheel; `verify-core --strict` and `sync_docs_counts.py` pass. |
