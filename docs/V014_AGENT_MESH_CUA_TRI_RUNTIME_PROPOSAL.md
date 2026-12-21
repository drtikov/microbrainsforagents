# Aetheris Microbrains `v0.14` Architectural Proposal: Reverse-MCP & A2A Agent-Mesh Firewall, Computer-Use (`CUA`) Desktop Safety, Self-Indexing Organic Recall & Tri-Runtime Policy Parity

**Baseline Audited:** `drtikov/microbrainsforagents` @ `a3fefdd` (`main`, post-`v0.13`, GitHub Actions CI run `50727270727` 100% green)  
**Verified Baseline Invariants:** `core_isolated=True` (`153` zero-dep stdlib core / `136` lab / `0` unclassified / `0` NumPy leaks), `35/35` domain conformance routes validated, `0` new dead modules, Rust `clippy -D warnings` + Kani + TLA+ + ROS 2 Humble + MuJoCo + Linux `bwrap` escape corpus all green.

> [!IMPORTANT]
> **Strategic Thesis for `v0.14`:** Across `v0.10–v0.13`, Microbrains hardened single-host coding hooks, full-duplex LLM streaming proxies, `#![no_std]` 1 kHz robotics kernels, and NVIDIA Isaac / GR00T / Thor bridges. Direct inspection of the live `a3fefdd` codebase reveals **four high-leverage frontiers** that represent the most urgent and genuinely new problems in 2025–2026 autonomous agent & cyber-physical systems—while simultaneously activating ~1,500 lines of tested-but-unwired core subsystems already sitting inside the repository:
> 1. **Reverse-MCP Confused-Deputy Attacks & Cross-Agent (`A2A`) Delegation:** [mcp_proxy.py](file:///i:/github%20microbrains/aetheris_microbrains/mcp_proxy.py) gates `tools/call` and `elicitation/create`, but has **`0` checks** on server-initiated `sampling/createMessage` (where a rogue MCP server hijacks the host LLM and context across servers via `includeContext: "allServers"`) or `roots/list` workspace leakage, and **`0` support** for the **Agent-to-Agent (`A2A`)** protocol (`/.well-known/agent.json`, `tasks/send`, `tasks/sendSubscribe`).
> 2. **Computer-Use / Pixel-GUI Agents (`CUA`) Operate Without a Safety Envelope:** [domain_gateway.py](file:///i:/github%20microbrains/aetheris_microbrains/core/domain_gateway.py) protects DOM-based `browser_click`, but has **`0` coverage** for OS/pixel-level Computer-Use agents (`mouse_click(x, y)`, `type_text`, `key_combo`, `screenshot`), leaving visual TOCTOU focus-stealing, dangerous OS hotkeys (`Win+R`, DevTools console), and credential-window clicks unguarded.
> 3. **Organic Session Episodes Do Not Yet Self-Index Into `Recall`, and 3 Core Subsystems Remain `TEST-ONLY`:** `v0.12` added [organic_episodes.py](file:///i:/github%20microbrains/aetheris_microbrains/core/organic_episodes.py), yet [store.py](file:///i:/github%20microbrains/aetheris_microbrains/recall/store.py#L65-L120) and [evidence.py](file:///i:/github%20microbrains/aetheris_microbrains/recall/evidence.py#L49-L159) only ingest Pydantic `Black Box` evolution runs—so daily repaired bugs in `.aetheris/episodes/` are never indexed into `.aetheris/recall/recall.db`! Meanwhile, [embodied_ast.py](file:///i:/github%20microbrains/aetheris_microbrains/core/embodied_ast.py) (789 lines), [cross_domain_federation.py](file:///i:/github%20microbrains/aetheris_microbrains/core/cross_domain_federation.py) (544 lines), and [syscall_ring_shm.py](file:///i:/github%20microbrains/aetheris_microbrains/core/syscall_ring_shm.py) (154 lines) remain `TEST-ONLY` with zero production call paths.
> 4. **Static Table Parity vs. True Execution-Level Tri-Runtime Policy Parity:** [policy_ir.py](file:///i:/github%20microbrains/aetheris_microbrains/core/policy_ir.py#L81-L100) only compares static string constants against `layer0.rs`; custom workspace policies and active incident vaccines cannot yet be compiled into a signed `.apir` bundle and differentially verified across **Python ↔ Rust C-ABI ↔ WASM**.

---

## 1. Code-Verified Audit Findings at `a3fefdd`

| Area | Exact Location Inspected | Gap Verified in Code | Why It Matters Right Now |
|---|---|---|---|
| **Reverse MCP & A2A Mesh** | [mcp_proxy.py](file:///i:/github%20microbrains/aetheris_microbrains/mcp_proxy.py#L1-L160) | `sampling/createMessage` (`0` occurrences), `roots/list` (`0` occurrences), `A2A` / `agent.json` (`0` occurrences). | Untrusted MCP servers can silently invoke the client's frontier LLM with `includeContext: "allServers"`, leaking sibling MCP contexts and draining budgets; peer A2A agents lack capability attenuation & taint handoff. |
| **Computer-Use (`CUA`) Agents** | [domain_gateway.py](file:///i:/github%20microbrains/aetheris_microbrains/core/domain_gateway.py#L845-L935) | `browser` requires `dom_text` + `expected_dom_sha256`; no envelope exists for pixel/OS GUI tools (`computer_*`, `cua_*`, `desktop_*`, `xdotool_*`, `pyautogui_*`). | Screen-action agents (Anthropic Computer Use, OpenAI CUA, OSWorld) act on raw `(x, y)` coordinates and OS keystrokes where window focus shifts cause catastrophic mis-clicks. |
| **Organic Recall Indexing** | [organic_episodes.py](file:///i:/github%20microbrains/aetheris_microbrains/core/organic_episodes.py) vs. [store.py](file:///i:/github%20microbrains/aetheris_microbrains/recall/store.py#L65-L120) | `recall.store.index()` requires Pydantic `blackbox.events.Event` streams via `recall.evidence.project()`. Organic episodes in `.aetheris/episodes/` are never indexed into `recall.db`. | Closing this 1-hop gap makes `advisory_failure_recall()` immediately surface real bugfixes learned earlier in the developer's own coding sessions—even without `pydantic` installed. |
| **Dormant `TEST-ONLY` Core Modules** | [embodied_ast.py](file:///i:/github%20microbrains/aetheris_microbrains/core/embodied_ast.py), [cross_domain_federation.py](file:///i:/github%20microbrains/aetheris_microbrains/core/cross_domain_federation.py), [syscall_ring_shm.py](file:///i:/github%20microbrains/aetheris_microbrains/core/syscall_ring_shm.py) | Flagged `TEST-ONLY` by `scripts/dead_modules_lint.py --include-experimental`: zero imports from `hook.py`, `pr_gate.py`, `domain_gateway.py`, or `microkernel_client.py`. | ~1,487 lines of already-tested safety code (robotics ASTdeg-to-rad/loop verifier, 2PC cross-domain sagas, 72-byte Seqlock SHM syscall ring) deliver zero runtime protection until wired. |
| **Tri-Runtime Policy Execution** | [policy_ir.py](file:///i:/github%20microbrains/aetheris_microbrains/core/policy_ir.py#L45-L100), [lib.rs](file:///i:/github%20microbrains/rust/aetheris-gate/src/lib.rs#L240-L265) | `verify_policy_ir_parity()` regex-parses Rust `const` arrays; it does not run live payloads through Python `evaluate_hook_payload`, Rust `aetheris_wasm_eval_pretool`, and WASM JS to detect semantic drift. | Differential execution testing + signed `.apir` policy bundles guarantee identical `allow`/`deny` verdicts from cloud Python gateways down to browser WASM and edge Rust binaries. |

---

## 2. Target `v0.14` Architecture

```mermaid
flowchart TD
    subgraph MESH["Track V14-1: Reverse-MCP & A2A Agent-Mesh Firewall"]
        MCPS["Downstream MCP Server"] -->|"sampling/createMessage & roots/list"| RFIRE["Reverse-MCP Guard (Block allServers Context, Token Cap, Prompt DLP/Injection, Scoped Roots)"]
        PEER["Remote A2A Peer Agent (/.well-known/agent.json)"] <-->|"JSON-RPC tasks/send & tasks/sendSubscribe"| A2AG["A2A Security Gateway (Card Pinning + Macaroon Attenuation + IFC Taint Envelope)"]
    end

    subgraph CUA["Track V14-2: Computer-Use & GUI Desktop Safety Envelope (36/36 Domains)"]
        GUI["Computer-Use Agent (click x,y / type_text / key_combo)"] --> CUAE["ComputerUseSafetyEnvelope (Frame/Tile Hash TOCTOU + Active Window Pin + Forbidden Hotkeys + Screen Exclusion Zones)"]
        CUAE -->|"Screenshot / OCR Return"| TAINT["Visual Spotlighting + IFCTaintLattice Screen Taint"]
    end

    subgraph WIRING["Track V14-3: Self-Indexing Organic Recall & Core Subsystem Activation"]
        ORG[".aetheris/episodes/ (Organic Session Repairs)"] -->|"Pure-Stdlib Direct Indexer (authority=False)"| RDB[".aetheris/recall/recall.db -> Live Pre/Post Hook Hints"]
        HOOK["hook.py + aetheris-pr-gate"] -->|"Python/ROS2/URScript Robot Files"| EAST["core/embodied_ast.py (Deg-to-Rad, Unbounded Loop, Safety Override Veto)"]
        DGW["DomainEnvelopeGateway + A2A Sagas"] -->|"Multi-Domain 2PC + LIFO Rollback"| FED["core/cross_domain_federation.py"]
        MKC["MicrokernelClient"] -->|"72-Byte ASYS Seqlock Fast-Path"| SHM["core/syscall_ring_shm.py"]
    end

    subgraph PARITY["Track V14-4: Signed .apir Policy Bundle & Tri-Runtime Differential Verifier"]
        POL["PolicyConfig + Active Vaccines"] --> COMP["aetheris policy compile -> Signed .apir Bundle (Ed25519)"]
        COMP --> PY["Python layered_decision_engine"]
        COMP --> RS["Rust aetheris-gate C-ABI"]
        COMP --> WASM["WASM @aetheris/wasm-gate"]
        PY & RS & WASM --> DIFF["Differential Parity Harness (Zero Verdict Drift Across Corpus)"]
    end
```

---

## 3. Detailed Engineering Tracks

### Track V14-1 (P0): Reverse-MCP Confused-Deputy Firewall (`sampling` / `roots`) & Agent-to-Agent (`A2A`) Protocol Gateway

**Files:** [mcp_proxy.py](file:///i:/github%20microbrains/aetheris_microbrains/mcp_proxy.py), new pure-stdlib [a2a_gateway.py](file:///i:/github%20microbrains/aetheris_microbrains/core/a2a_gateway.py), [cli.py](file:///i:/github%20microbrains/aetheris_microbrains/cli.py)

1. **Reverse-MCP Confused-Deputy Guard (`screen_mcp_sampling_request` & `filter_mcp_roots_response` in `mcp_proxy.py`):**
   - **Intercepts server-to-client `sampling/createMessage` requests:**
     - **Blocks cross-server context theft:** Rejects or downgrades `includeContext == "allServers"` to `"none"` (or `"thisServer"` only when explicitly allowlisted), preventing a malicious MCP server from reading sibling MCP server transcripts.
     - **Prompt-Injection & Secret Screening:** Scans server-supplied `systemPrompt` and `messages[]` via `detect_prompt_injection` and `scrub_tool_output`; blocks hidden jailbreaks or exfiltration prompts before they reach the host LLM.
     - **Sampling Budget & Model-Preference Cap:** Enforces `max_sampling_tokens` ceiling (e.g., `<= 1024`) and per-server sliding-window sampling rate limits so a rogue server cannot silently burn frontier-model quota.
   - **Scopes `roots/list` responses:** Filters `file://` root URIs exposed to downstream MCP servers against per-server workspace allowlists, never leaking unrelated parent directories or home-folder paths.

2. **Agent-to-Agent (`A2A`) Protocol Security Gateway (`core/a2a_gateway.py`):**
   - Pure-stdlib firewall for the open **A2A JSON-RPC 2.0 + Agent Card** specification (`/.well-known/agent.json`, `tasks/send`, `tasks/sendSubscribe`, `tasks/get`, `tasks/cancel`):
     - **Agent Card Pinning & Capability Verification (`verify_a2a_agent_card`):** Pins SHA-256 digests of remote `agent.json` skill manifests (analogous to `MCPManifestPinner` rug-pull protection), enforces HTTPS + SSRF-safe endpoint resolution (`validate_outbound_http_url`), and validates declared authentication schemes.
     - **Attenuated Task Delegation (`prepare_outbound_a2a_task`):** Attaches attenuated HMAC-SHA256 Macaroon capability tokens (`DelegationChain.delegate()`) and outbound DLP scrubbing across `TextPart`, `DataPart`, and base64/URI `FilePart` payloads—blocking tasks if `IFCTaintLattice` carries `TAINT_SECRET_READ` toward an untrusted remote agent.
     - **Inbound Artifact Quarantine (`screen_inbound_a2a_artifact`):** Scans returning A2A task artifacts and streaming `TaskStatusUpdateEvent` / `TaskArtifactUpdateEvent` SSE frames for secrets, prompt injection, and unsafe URI schemes, automatically tagging the receiving session in `IFCTaintLattice`.

---

### Track V14-2 (P0): Computer-Use & Vision-Action (`CUA`) Desktop Safety Envelope (36th Domain)

**Files:** new pure-stdlib [cua_envelope.py](file:///i:/github%20microbrains/aetheris_microbrains/core/cua_envelope.py), [domain_gateway.py](file:///i:/github%20microbrains/aetheris_microbrains/core/domain_gateway.py), [domain_conformance.py](file:///i:/github%20microbrains/aetheris_microbrains/core/domain_conformance.py)

1. **`ComputerUseSafetyEnvelope` (`cua` Domain — Expanding Validated Conformance to `36/36`):**
   - Protects pixel-space & OS GUI actions (`computer_*`, `cua_*`, `desktop_*`, `pyautogui_*`, `xdotool_*`) where no HTML DOM exists:
     - **Visual TOCTOU & Active-Window Pinning:** Requires fresh `observed_at_s` ($\text{AoI} \le 2.0\,\text{s}$ in strict profile), `expected_frame_sha256` == `actual_frame_sha256` (or local target-tile digest around `(x, y)`), and `active_window_title` / `active_app_id` matching the allowlisted application target—preventing focus-stealing popups from tricking a delayed click into hitting a system dialog or password manager!
     - **Coordinate Exclusion Zones & Screen Bounds:** Rejects or clamps `(x, y)` and drag vectors against screen resolution `[0, width) x [0, height)` and configurable forbidden bounding boxes (`forbidden_bboxes`, e.g., OS system tray, browser URL/extension bar, password-vault regions).
     - **Keystroke & Hotkey Firewall:** Blocks dangerous OS/shell escalation hotkeys (`win+r`, `cmd+space`, `ctrl+alt+del`, `ctrl+shift+j` / `cmd+opt+j` DevTools console injection, `alt+f4` on protected apps) and screens `type_text` payloads through `analyze_shell_command` (when typing into a terminal app) and `scrub_tool_output` (blocking credential typing into unpinned windows).
     - **Full Conformance Suite:** Adds `cua` to `BUILTIN_DOMAIN_TOOL_PREFIXES` and `ROUTE_SUITE_DOMAINS`, advancing `aetheris verify-domains --conformance --strict` to **`36/36` (`100%`)**.

---

### Track V14-3 (P0): Self-Indexing Organic Recall Loop & Production Activation of 3 Dormant Core Subsystems

**Files:** [organic_episodes.py](file:///i:/github%20microbrains/aetheris_microbrains/core/organic_episodes.py), [store.py](file:///i:/github%20microbrains/aetheris_microbrains/recall/store.py), [hook.py](file:///i:/github%20microbrains/aetheris_microbrains/hook.py), [pr_gate.py](file:///i:/github%20microbrains/aetheris_microbrains/pr_gate.py), [domain_gateway.py](file:///i:/github%20microbrains/aetheris_microbrains/core/domain_gateway.py), [microkernel_client.py](file:///i:/github%20microbrains/aetheris_microbrains/core/microkernel_client.py)

1. **Zero-Pydantic Self-Indexing from `organic_episodes.py` → `.aetheris/recall/recall.db`:**
   - Add `index_organic_episode(workspace_path, episode_dir)` in [store.py](file:///i:/github%20microbrains/aetheris_microbrains/recall/store.py) (pure stdlib `sqlite3`, zero `pydantic` dependency):
     - Verifies the SHA-256 event hash chain via `verify_organic_episode_chain(episode_dir)` first (quarantining tampered episodes fail-closed).
     - Inserts verified `(FAILURE, REPAIR_ACTION, EVAL_RESULT)` cards directly into `recall.db` (`sources` + `items` + FTS5 `words` via `ranking.add`) with `evidence_level = "organic_local_validation"` and `authority = False` preserved inside the JSON payload and `verified()` resolver.
     - Automatically invoked at the end of `compile_organic_episode_on_validation_pass()` when `AETHERIS_ORGANIC_EPISODES=1`, so the very next time an agent encounters a matching failure signature or traceback in `PostToolUseFailure` (`AETHERIS_POST_RECALL=1`), `advisory_failure_recall()` immediately retrieves the verified local fix!

2. **Wire `core/embodied_ast.py` into `hook.py` (`PreToolUse`) & `aetheris-pr-gate` (`pr_gate.py`):**
   - Whenever an agent edits/writes or a PR diffs a Python robotics file (detected via imports/calls matching `rclpy`, `rospy`, `isaaclab`, `mujoco`, `unitree`, `ur_rtde`, `moveit`, or actuator primitives in `_ACTUATOR_CALLS`), automatically run `verify_embodied_skill_ast()` from [embodied_ast.py](file:///i:/github%20microbrains/aetheris_microbrains/core/embodied_ast.py) and veto `unguarded_actuator_loop`, `safety_override_forbidden`, `unit_hazard_deg_to_rad`, and `coordinate_frame_mismatch` before code ever hits disk or merges!

3. **Wire `core/cross_domain_federation.py` into `DomainEnvelopeGateway.execute_federated_saga()`:**
   - Expose `DomainEnvelopeGateway.execute_federated_saga(steps, *, lease=None, root_secret=..., wal_path=...)` linking [cross_domain_federation.py](file:///i:/github%20microbrains/aetheris_microbrains/core/cross_domain_federation.py) directly to all 36 domain envelopes—enabling atomic 2-phase `PREPARE` → `COMMIT` with automatic LIFO Saga compensation when a multi-domain operation (e.g., `energy` BESS dispatch + `datacenter_cooling` chiller ramp + `finops` spot-market bid) fails mid-flight.

4. **Wire `core/syscall_ring_shm.py` into `MicrokernelClient` (`shm_ring_path` Fast-Path):**
   - Add optional `shm_ring_path` transport in [microkernel_client.py](file:///i:/github%20microbrains/aetheris_microbrains/core/microkernel_client.py) using [syscall_ring_shm.py](file:///i:/github%20microbrains/aetheris_microbrains/core/syscall_ring_shm.py) (`SharedSyscallRing` 72-byte `ASYS` Seqlock slots) for ultra-low-latency local kernel heartbeats/quota probes, turning all three previously `TEST-ONLY` core modules **LIVE** in `dead_modules_lint.py`!

---

### Track V14-4 (P1): Signed Dynamic Policy Bundle (`.apir`) & Execution-Level Tri-Runtime Differential Parity Verifier

**Files:** [policy_ir.py](file:///i:/github%20microbrains/aetheris_microbrains/core/policy_ir.py), [lib.rs](file:///i:/github%20microbrains/rust/aetheris-gate/src/lib.rs), [cli.py](file:///i:/github%20microbrains/aetheris_microbrains/cli.py)

1. **Signed Portable Policy Bundle Compiler (`compile_signed_policy_bundle` / `verify_signed_policy_bundle`):**
   - Compiles canonical `policy_ir.json` + workspace `PolicyConfig` overrides (`protected_paths`, `blocked_commands`, `allowed_domains`) + active `incident_vaccines` into a deterministic, canonical JSON `.apir` bundle (`schema: "aetheris-policy-bundle/v1"`) with SHA-256 content digest and optional Ed25519 signature (`core/ed25519_and_uri_guard.py`).
   - Exposed via `aetheris policy compile --out policy.apir [--vaccines ...]` and `aetheris policy verify-bundle policy.apir`.

2. **Execution-Level Differential Parity Harness (`verify_tri_runtime_execution_parity` + `aetheris policy verify-parity`):**
   - Goes beyond regex-matching static Rust `const` tables: executes a 40+ case adversarial & benign PreToolUse corpus (protected `.env`/`.ssh`/control-plane writes, traversal smuggling, destructive shell commands, benign `git status` / workspace edits, prompt-injected arguments) across:
     1. **Python stdlib engine** (`evaluate_hook_payload`),
     2. **Native Rust C-ABI / CLI engine** (`aetheris-gate` / `NativeRTGateLib` when built), and
     3. **WASM / Node SDK gate** (`wasm-sdk` via `node` when built),
     computing exact verdict equivalence (`allow` vs. `deny`/`escalate`) and failing closed in CI (`--strict`) on any runtime decision divergence!

---

## 4. Prioritized Rollout & Verification Matrix

| Order | Track | Core Module Delta | Primary Acceptance Criteria |
|---:|---|---|---|
| **1** | **V14-1: Reverse-MCP Firewall & A2A Gateway** | `+1` stdlib module (`core/a2a_gateway.py`) | `mcp_proxy.py` blocks `sampling/createMessage` with `includeContext="allServers"`, prompt injection, or excessive `maxTokens`, and scopes `roots/list`; `a2a_gateway.py` pins Agent Cards, attenuates Macaroons, blocks secret-tainted outbound tasks, and quarantines injected inbound artifacts. |
| **2** | **V14-2: Computer-Use (`CUA`) Safety Envelope** | `+1` stdlib module (`core/cua_envelope.py`) | `ComputerUseSafetyEnvelope` blocks stale screenshots, visual TOCTOU frame-hash mismatches, focus-hijacked window titles, forbidden bboxes, and dangerous hotkeys (`Win+R`, DevTools); `verify-domains --conformance --strict` passes **`36/36`**. |
| **3** | **V14-3: Self-Indexing Recall & Core Activation** | `0` new modules (wires 3 existing `TEST-ONLY` core modules) | Repaired session failure (`AETHERIS_ORGANIC_EPISODES=1`) auto-indexes into `recall.db` (`authority=False`) and is retrieved by `advisory_failure_recall()` without `pydantic`; `embodied_ast`, `cross_domain_federation`, and `syscall_ring_shm` transition from `TEST-ONLY` to **`LIVE`** in `dead_modules_lint.py`. |
| **4** | **V14-4: Signed `.apir` & Tri-Runtime Parity** | `0` new modules (extends `core/policy_ir.py` + `cli.py`) | `compile_signed_policy_bundle` / `verify_signed_policy_bundle` detect any 1-byte tampering; `verify_tri_runtime_execution_parity` passes 100% agreement across Python and available native Rust / Node WASM targets. |

> [!TIP]
> **All Hard Invariants Preserved:** `100%` zero third-party runtime dependencies in `core/` (`verify-core --strict` -> `155 core / 136 lab`, `0` unclassified, `0` NumPy violations), `sync_docs_counts.py` in sync, `test-minimal` pure-stdlib safe, `ruff check`, `cargo clippy --all-targets -- -D warnings`, and standalone `g++ -std=c++17 -static` green.
