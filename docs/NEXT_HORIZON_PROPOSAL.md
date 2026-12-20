# Aetheris Microbrains — Next-Horizon Architectural Proposal (`v0.10` → `v1.0`)

**Baseline evaluated:** `drtikov/microbrainsforagents` @ `7a88d4a` (`main`, December 20, 2026)  
**Current verified footprint:** `146` pure-stdlib `core` modules · `136` `lab` modules · `311` live / `39` non-live Python modules · `2` Rust crates (`aetheris-gate`, `aetheris-rt-core`) · `1` canonical ROS 2 C++17 safety controller · `22+` agent host adapters · `18/18` active CI jobs green.

> **Core Thesis — Closing the Split-Brain Gap:** Microbrains has built two unusually strong halves—a **sub-millisecond live pre-flight gate** ([hook.py](../aetheris_microbrains/hook.py), [mcp_proxy.py](../aetheris_microbrains/mcp_proxy.py), [aetheris-gate](../rust/aetheris-gate/src/layer0.rs)) and a **cryptographically rigorous offline evidence, memory, immune, and trial stack** ([blackbox](../aetheris_microbrains/blackbox/recorder.py), [recall](../aetheris_microbrains/recall/store.py), [incident_store.py](../aetheris_microbrains/blackbox/incident_store.py), [trials/registry.py](../aetheris_microbrains/trials/registry.py)). **Today, those two halves never meet during live agent execution.** Connecting them—while upgrading session-coarse taint to argument-level provenance, bridging OS-sandbox network egress, and unifying VLA action-chunk prefix shielding—turns Microbrains from a *static pre-flight linter + post-mortem lab* into an **active, self-immunizing runtime kernel for multi-agent coding swarms and embodied robots**.

---

## 1. Honest Architectural Diagnosis of the Repo Today

An end-to-end inspection of the codebase, recent pilot measurements ([MIXBRAINS_RESULTS.md](MIXBRAINS_RESULTS.md), [VERIFICATION_CYCLE.md](VERIFICATION_CYCLE.md), [OS_SANDBOX.md](OS_SANDBOX.md)), and reachability graph ([dead_modules_lint.py](../scripts/dead_modules_lint.py)) exposes **four structural seams** where the highest-leverage engineering value now sits:

### Seam 1 — The Online / Offline Split-Brain
During live runs in Claude Code, Codex, Ouroboros ([ouroboros_gate.py](../aetheris_microbrains/ouroboros_gate.py)), Prime ([prime_gate.py](../aetheris_microbrains/prime_gate.py)), or Antigravity:
- Hooks write flat JSONL entries to `decision_journal.jsonl`, **not** hash-chained Black Box episodes that [recall/store.py](../aetheris_microbrains/recall/store.py) or [incident_scan.py](../aetheris_microbrains/blackbox/incident_scan.py) can verify and index.
- When a tool or test command fails in flight, [repair_hints.py](../aetheris_microbrains/core/repair_hints.py) emits static regex/AST advice only. It **never** consults workspace-verified `Recall` fixes, prior judge-rejected approaches (`failed_history` in [study.py](../aetheris_microbrains/trials/study.py)), or confirmed incident warnings.
- Even [mcp_server.py](../aetheris_microbrains/mcp_server.py) exposes legacy `FailureDB` search (`microbrain_blackbox_failures_search`), **zero** `Recall` tools, **zero** `Incident` tools, and **zero** multi-agent budget `Coordinator` tools.
- Consequently, the sealed `trials` v2 infrastructure is ready, but real-world developer-productivity confirmation (`30+` independent task families) has not yet been closed on live coding workflows.

### Seam 2 — Session-Coarse Taint Paralysis & Unwired Multi-Agent Primitives
- **Taint over-approximation:** [ifc_journal.py](../aetheris_microbrains/core/ifc_journal.py) (`IFCTaintLattice`) tracks taint as a flat per-session label set. Once a coding session fetches one web page (`UNTRUSTED_WEB`) and touches one config/secret match (`SECRET_READ`), *every* subsequent `git push`, `curl`, or write-capable MCP call in that session triggers `ifc_lethal_trifecta_egress`, even when the outbound arguments are 100% constant or derived solely from trusted user input.
- **High-value security modules sitting `TEST-ONLY` (`0` runtime callers):**
  - [dual_channel_planner.py](../aetheris_microbrains/core/dual_channel_planner.py) already implements CaMeL-style `FrozenPlan`, `QuarantineExtractor`, and per-argument `ToolDataPolicy`!
  - [agent_identity.py](../aetheris_microbrains/core/agent_identity.py) already implements Ed25519 SPIFFE-style `WorkloadIdentity` and attenuation-only `DelegationHop` chains!
  - [epistemic_lifecycle.py](../aetheris_microbrains/core/epistemic_lifecycle.py) already implements dependency-tracked `KnowledgeObject` invalidation on `CONTRADICTION`!
- **Multi-agent laundering gap:** When an orchestrator spawns subagents, parent taint state, attenuated capability tokens ([capability_enforcer.py](../aetheris_microbrains/core/capability_enforcer.py)), and hierarchical budget holds ([coordination.py](../aetheris_microbrains/blackbox/coordination.py)) are not automatically propagated across the parent→child boundary.

### Seam 3 — All-or-Nothing Sandbox Networking & Windows Containment Gap
- **Linux egress paradox:** `bwrap --unshare-net` and `aetheris-gate --deny-net` completely sever network access (breaking `pip`, `cargo`, `git`, and allowlisted APIs), whereas running *without* `--unshare-net` allows any child process to ignore `HTTP_PROXY` and open direct raw sockets, bypassing [os_sandbox.py](../aetheris_microbrains/core/os_sandbox.py)'s DNS-pinned `DomainAllowlistProxy` and [secret_broker.py](../aetheris_microbrains/core/secret_broker.py).
- **Windows asymmetry:** [sandbox.rs](../rust/aetheris-gate/src/sandbox.rs) on Windows enforces a Win32 Job Object (`ACTIVE_PROCESS_LIMIT`, memory/CPU caps, kill-on-close) and env-var scrubbing, **with zero filesystem write containment or OS network denial**.

### Seam 4 — Robotics Open-Loop Forecast Ceiling vs. Action-Chunk & Fallback Reality
- Recent controlled experiments in [MIXBRAINS_RESULTS.md](MIXBRAINS_RESULTS.md) and [VERIFICATION_CYCLE.md](VERIFICATION_CYCLE.md) proved a decisive empirical lesson: **10-step open-loop neural/ridge state predictors did not beat simple velocity baselines on Panda stop-warning lead time** (`40 ms` vs `14–40 ms`, with higher false alarms on analytical Panda and `0.352` vs `0.232` RMSE degradation on MuJoCo Go2).
- Meanwhile, replay diagnostics pinpointed the *actual* physical control bottlenecks:
  1. **Discontinuous rejection fallback on Go2:** Zero-torque rejection causes a `15.50 Nm` peak torque step vs `3.20 Nm` under filtered posture damping, explaining the `29` remaining final-effort divergences.
  2. **Conservative segment-2 drag on Panda:** `+1.404 s` median trajectory delay driven by recovery dwell and uncalibrated margin transitions.
  3. **Action-chunk horizon mismatch:** Modern VLAs output `16–64` step action chunks at `10–50 Hz`, whereas [safety_core.hpp](../ros2_ws/src/aetheris_safety_controller/include/aetheris_safety_controller/safety_core.hpp) and [vla_gating.py](../aetheris_microbrains/core/vla_gating.py) lack a unified **safe-prefix execution contract** (`u[0..k*]`) with bounded conformal residual tubes.

### Seam 5 — The 39-Module Reachability Debt
`dead_modules_lint.py --include-experimental` currently reports `311` live modules alongside **`4` dead, `15` transitively-dead, and `20` test-only modules**. Shipping 19 disconnected speculative neuromorphic modules (`concentric_spiral_dag`, `sleep_dreaming_engine`, `astrocyte_homeostatic_field`, `hydro_cortex_fluid`, etc.) inside the main wheel dilutes security auditability and obscures the modules that genuinely belong in the runtime.

---

## 2. Target Architecture: The Unified Active Governance & Immune Loop

```mermaid
flowchart TD
    Agent["LLM Orchestrator / Subagent Swarm"] -->|"Tool Call + Delegation Token"| PEP["Live Enforcement Plane (hook_daemon / ouroboros_gate / aetheris-gate)"]

    subgraph CoreTCB["Deterministic Zero-Dep Security TCB (core + Rust)"]
        PEP --> ID["Attenuated Delegation & Provenance Check (agent_identity + ToolDataPolicy)"]
        ID --> Gate["4-Layer AST / Shell / Policy-IR Gate"]
        Gate -->|"Approved Command"| Sandbox["OS Containment Boundary (Linux bwrap/Landlock + UDS Egress Bridge | Windows AppContainer + Job)"]
        Sandbox -->|"Allowlisted HTTP/TLS"| Proxy["DNS-Pinned DomainAllowlistProxy + Out-of-Band SecretBroker"]
    end

    subgraph CognitiveLoop["Advisory Closed-Loop Cognitive Immunity (lab: blackbox + recall + incidents)"]
        PEP -->|"PostToolUse / Failure / Stop"| Bridge["Verified Episode Bridge (Hash-Chained Flight Micro-Runs)"]
        Bridge --> RecallDB["Provenance-Verified Recall (FTS5 + Epistemic Invalidation)"]
        Bridge --> Immune["Incident Scanner & Guardrail Vaccine Compiler"]
        RecallDB -->|"Untrusted DataEnvelope <= 180 tok"| Hints["JIT Failure Recall & Anti-Repeat Hints"]
        Immune -->|"Operator-Confirmed Vaccine"| Gate
        Hints -.->|"Strictly Advisory Feedback"| Agent
    end

    subgraph EmbodiedLoop["Embodied VLA -> 1 kHz RT Safety Loop"]
        VLA["VLA Policy (10-50 Hz Action Chunk u[0..H-1])"] --> Shield["Prefix Shield & Conformal Residual Tube (k_safe, slack, feasible)"]
        Shield --> RT["1 kHz C++17 / no_std Rust Controller (Smooth Posture-Damping Fallback)"]
    end
```

> **Constitutional Invariant Preserved:** Every arrow from `CognitiveLoop` back to `Agent` is wrapped in a `DataEnvelope(trusted=False)` ([context_provenance.py](../aetheris_microbrains/core/context_provenance.py)) and every arrow from `Immune` into `Gate` can **only tighten** constraints (`deny`/`escalate`) after explicit operator confirmation. Probabilistic memory can never grant execution authority or silence a deterministic block.

---

## 3. Five Proposed Development Tracks (`H1`–`H5`)

| Track | Theme | Priority | Core Deliverable | Primary Payoff |
| :--- | :--- | :---: | :--- | :--- |
| **H1** | **Closed-Loop Cognitive Immunity** | **P0** | Live Hook/SDK → BlackBox → Recall/Anti-Repeat → Guardrail Vaccines | Measurable agent token/retry reduction across sessions |
| **H2** | **Provenance-Typed IFC & Subagent Delegation Bus** | **P0** | Wire `agent_identity`, `ToolDataPolicy`, and `Coordinator` into live multi-agent hooks | Kills taint paralysis & blocks subagent authority laundering |
| **H3** | **Bridged Zero-Trust Egress & Windows OS Sandbox** | **P1** | `--unshare-net` UDS proxy bridge + Windows AppContainer/Restricted Token in Rust | Unbypassable network allowlisting + real Windows FS/net isolation |
| **H4** | **VLA Safe-Prefix Shielding & Damping Convergence** | **P1** | Certified chunk prefix `u[0..k*]` + energy-dissipating damping fallback in C++/Rust | Eliminates Go2 `15.5 Nm` torque spike & cuts Panda segment-2 drag |
| **H5** | **Product TCB vs. Research Archive Split** | **P1** | Wire 7 high-value `TEST-ONLY` modules; extract 19 dead experimental modules | `0` dead / `0` transitively-dead modules in shipped wheel |

---

### Track H1 — Closed-Loop Cognitive Immunity (Live Experience, JIT Recall & Guardrail Vaccines)

**Problem solved:** Right now Microbrains blocks bad syntax and destructive commands on turn $t$, yet if `pytest` or a build tool fails with a domain bug on turn $t$, the agent gets zero benefit from `blackbox`, `recall`, or `incidents` on turn $t+1$.

#### Architectural Improvements
1. **Opt-In Live Flight-to-BlackBox Bridge (`core/flight_episode_bridge.py` + `blackbox/live_ingest.py`):**
   - Keep `core` 100% zero-dependency: `hook.py`, `hook_daemon.py`, and `ouroboros_gate.py` emit compact, stdlib SHA-256 hash-chained episode segments (`RUN_START`, `TOOL_CALL`, `FAILURE`, `TOOL_RESULT`, `EVAL_RESULT`, `RUN_END`) when `--experience-capture` / `AETHERIS_EXPERIENCE_CAPTURE=1` is enabled.
   - On `Stop` / `SessionEnd` (or daemon idle flush), if the `blackbox` + `recall` layer is installed, incrementally index verified `(failure_signature -> failed_approaches[], verified_fix_summary)` projections into `.aetheris/recall/recall.db` without blocking hot-path `<1 ms` `PreToolUse` decisions.
2. **Just-In-Time Failure Recall & Anti-Repeat Reflex:**
   - Triggered **only** on tool failure (`PostToolUseFailure`, non-zero test/build exit code, or repeated denial on the same file/symbol).
   - Queries approved workspace `Recall` items + judge-recorded failed approaches + active confirmed `incidents` under a hard latency cap (`≤ 15 ms`) and hard token budget (`≤ 180 tokens`).
   - Returns an explicit provenance-sealed advisory block (`<aetheris-advisory-recall trust="untrusted_data">...`) containing:
     - **Verified prior fix summary** (citation to local Black Box run + event hash, never raw unreviewed code injection);
     - **Anti-repeat warning** if the current edit/command matches an approach category that already failed ≥1× on this failure signature;
     - **Epistemic staleness eviction:** Wire [epistemic_lifecycle.py](../aetheris_microbrains/core/epistemic_lifecycle.py) into `recall` so that when `incident_scan.py` detects a `contradiction` or `post_change` regression on a run/model, dependent Recall items automatically transition to `stale=True` and drop out of live recommendations!
3. **MCP Experience & Immune Surface ([mcp_server.py](../aetheris_microbrains/mcp_server.py)):**
   - Add local confined tools: `microbrain_recall_assist` (approved-only by default, token-budgeted) and `microbrain_incident_summary`.
4. **Executable Guardrail Vaccines (`incident_cases.py` → Live Pre-Flight Signatures):**
   - Extend [incident_cases.py](../aetheris_microbrains/blackbox/incident_cases.py) with `compile_guardrail_vaccine()` / `load_active_vaccines()`, producing a digest-verified, monotonic matcher rule (`action` restricted to `"deny"` or `"escalate"`, never `"allow"`) stored in `.aetheris/incidents/active_vaccines.json`.
   - `hook_daemon.py` and `pr_gate.py` load operator-signed vaccines as monotonic `deny`/`escalate` pre-flight checks (never `allow` overrides).
5. **Field Validation via Sealed Trials v2 ([trials/study.py](../aetheris_microbrains/trials/study.py)):**
   - Execute a preregistered 30-family live coding repair benchmark comparing:
     - Arm A: Microbrains deterministic pre-flight gate alone;
     - Arm B: Microbrains pre-flight gate + JIT Recall + Anti-Repeat + Incident annotations.
   - Measure net repair success rate, avoided retry turns, wall-clock completion, retrieval latency overhead, and host-measured token consumption.

---

### Track H2 — Argument-Level Provenance (CaMeL Lite) & Multi-Agent Delegation Bus

**Problem solved:** Eliminates session-wide taint false positives while closing the multi-agent delegation, taint-laundering, and shared-budget gaps across parent/subagent swarms.

```mermaid
sequenceDiagram
    participant P as "Parent Agent (spiffe://ws/agent/root)"
    participant G as "Microbrains Gate / Daemon"
    participant C as "Coordinator + IFCTaintLattice"
    participant W as "Subagent Worker (spiffe://ws/agent/sub-1)"

    P->>G: "Spawn Subagent (requested scope, token/call cap)"
    G->>C: "Verify parent token + reserve child slice + snapshot parent taints"
    G-->>W: "Ed25519 Attenuated DelegationHop Token + Inherited Taint Vector"
    W->>G: "Tool Call: http_post(url=U, body=B)"
    G->>G: "Check ToolDataPolicy: is url U derived from UNTRUSTED_*? Does body B carry SECRET_READ digest?"
    alt "Untrusted URL or Secret Digest in Egress Argument"
        G-->>W: "DENY (reason: provenance_argument_sink_violation)"
    else "Pinned Trusted URL & Clean Argument Provenance"
        G->>C: "Meter call against child & parent reservation"
        G-->>W: "ALLOW"
    end
```

#### Architectural Improvements
1. **Wire [dual_channel_planner.py](../aetheris_microbrains/core/dual_channel_planner.py) & [context_provenance.py](../aetheris_microbrains/core/context_provenance.py) into [ifc_journal.py](../aetheris_microbrains/core/ifc_journal.py):**
   - Track **value-level provenance digests** of sensitive outputs (`SECRET_READ`, `PII_READ`) alongside **untrusted control markers** (`UNTRUSTED_WEB`, `UNTRUSTED_MCP`, `EXTERNAL_REPO`).
   - Enforce per-parameter `ToolDataPolicy` checks on high-risk tool arguments (`url`, `recipient`, `remote`, `webhook`, `command` host targets, `file_path`):
     - **Hard Deny** when an egress target/URL/recipient wasn't already allowlisted in workspace policy prior to untrusted ingestion, *or* when sensitive output digests/tokens appear (raw or base64-encoded) in outbound arguments.
     - **Clean Allow (or low-friction audit)** for local test/build commands and pre-pinned safe git remotes (`origin`) whose arguments do not carry sensitive digests—eliminating session-wide taint paralysis.
2. **Live Multi-Agent Delegation Bus:**
   - Connect [agent_identity.py](../aetheris_microbrains/core/agent_identity.py) (`WorkloadIdentity` + Ed25519 `DelegationHop`), [capability_enforcer.py](../aetheris_microbrains/core/capability_enforcer.py), and [coordination.py](../aetheris_microbrains/blackbox/coordination.py) into `SubagentStart` / `SubagentStop` hooks, `ouroboros_gate.py`, and `mcp_proxy.py`:
     - Every spawned child receives an Ed25519-signed attenuated token whose `(read_globs, write_globs, allowed_domains, allow_shell, max_uses, expires_at_s)` is a strict subset of the parent's.
     - Child sessions automatically inherit the parent's active taint vector and sensitive digests at spawn time.

---

### Track H3 — Bridged Zero-Trust Sandbox Egress & Windows AppContainer Containment

**Problem solved:** Closes the gap between *"advisory `HTTP_PROXY` env var"* and *"complete `--unshare-net` blackout"* on Linux, and brings true OS-enforced containment to Windows in `rust/aetheris-gate`.

#### Architectural Improvements
1. **Network-Namespace Egress Tunnel (`bwrap --unshare-net` + UDS Bridge → `DomainAllowlistProxy` + `SecretBroker`):**
   - Host starts DNS-pinned `DomainAllowlistProxy` with an optional host-side `header_injector` callback for out-of-band credential substitution.
   - `build_bridged_egress_command()` on Linux constructs a `bwrap --unshare-net` command bind-mounting only the proxy UNIX domain socket into `/run/aetheris-egress.sock` (`AETHERIS_EGRESS_UDS`), failing closed (`None`) on unsupported platforms.
2. **Windows Job UI Restrictions & AppContainer Roadmap in [sandbox.rs](../rust/aetheris-gate/src/sandbox.rs):**
   - First milestone: `--win-ui-restrict` flag enforcing `JobObjectBasicUIRestrictions` (`JOB_OBJECT_UILIMIT_ALL`) in Win32 `JobGuard`.
   - Follow-on milestone: opt-in `--win-appcontainer` (`CreateAppContainerProfile` via FFI) with workspace-scoped ACLs and omitted `internetClient` SID when `--deny-net` is active, paired with updated capability reporting in [os_sandbox.py](../aetheris_microbrains/core/os_sandbox.py).

---

### Track H4 — Embodied VLA Action-Chunk Prefix Shielding & Smooth Damping Convergence

**Problem solved:** Focuses robotics engineering on the exact control seams proven by your MuJoCo and C++17 benchmarks rather than chasing open-loop neural dynamics promotion.

#### Architectural Improvements
1. **Action-Chunk Safe-Prefix Certifier (`certify_action_chunk_prefix` in [vla_gating.py](../aetheris_microbrains/core/vla_gating.py)):**
   - Given a VLA action chunk $U = (u_0, u_1, \dots, u_{H-1})$ and calibrated conformal residual tube radius $\epsilon_k$ around the fast physics/kinematic rollout:
     - Certify the maximal contiguous prefix $k^* \in \{0, \dots, H\}$ satisfying the discrete-time robust barrier condition:
       $$h(\hat{x}_{k+1}) - (1 - \alpha \Delta t)\, h(\hat{x}_k) - L_h \epsilon_{k+1} \ge -\delta_{\text{slack}}$$
     - Emit a typed RT envelope: `(k_safe, total_steps, feasible, safe_prefix, first_violation_index, max_slack, fallback_mode)`.
2. **Smooth Joint-Damping Stop Fallback in [safety_core.hpp](../ros2_ws/src/aetheris_safety_controller/include/aetheris_safety_controller/safety_core.hpp):**
   - Add backward-compatible `double stop_damping = 0.0;` to `Config`.
   - When `limit <= 1e-6` (`Status::stop`) and `stop_damping > 0`, apply energy-dissipating damping `-stop_damping * velocity[i]` (calling `inhibit()`, checking finiteness, falling back to `0.0` / `Status::invalid` on non-finite) instead of zeroing to `0.0` and coasting.

---

### Track H5 — Codebase Consolidation: Crisp TCB vs. Separate Research Archive

**Problem solved:** Resolves the `39` non-live modules flagged by `dead_modules_lint.py` so outside auditors see a surgical, zero-fat codebase.

| Module Group | Count | Proposed Action |
| :--- | :---: | :--- |
| `core.agent_identity`, `core.dual_channel_planner`, `core.epistemic_lifecycle` | 3 | **Wire into H1 & H2 production paths** (delegation bus, argument-sink IFC, Recall contradiction invalidation) |
| `core.embodied_ast`, `openhands_analyzer`, `world.training`, `world.benchmark` | 4 | **Wire into CLI / entrypoints** (`aetheris embodied-lint`, `aetheris install openhands`, `aetheris world` subcommands) |
| Legacy compatibility shims (`l0_policy`, `ast_inspector`, `shell_inspector`, `policy_paths`) | 4 | **Document as stable public SDK re-exports** (imported by `sdk.py` + contract-tested) or deprecate cleanly |
| Disconnected neuromorphic/dream prototypes (`experimental/concentric_spiral_dag`, `sleep_*`, `astrocyte_*`, `hydro_cortex_fluid`, `autotelic_void_explorer`, unwired `evolution/wsp_*`) | 23+ | **Move to top-level `research_archive/`** outside the shipped `aetheris_microbrains` wheel, with its own `README.md` and optional pytest target; ratchet `scripts/dead_modules_baseline.txt` down to **0** |

---

## 4. Recommended Phased Execution Roadmap

```mermaid
flowchart LR
    P1["Phase 1 (Weeks 1-2): H5 Hygiene + H1 Live Bridge & JIT Recall"] --> P2["Phase 2 (Weeks 3-4): H2 Argument Provenance & Subagent Delegation Bus"]
    P2 --> P3["Phase 3 (Weeks 5-6): H3 Netns Egress Tunnel + Windows AppContainer"]
    P1 --> P4["Phase 4 (Parallel, Weeks 3-5): H4 VLA Prefix Shield & C++/Rust Damping"]
    P3 --> P5["Phase 5 (Week 7): Sealed 30-Family Live Coding Trial & AgentDojo Gate"]
    P4 --> P5
```

### Hard Stop Conditions (Anti-Goals)
1. **Zero new runtime dependencies in `core`:** `aetheris verify-core --strict` must continue to pass with `numpy_violations=[]` and `0` third-party imports.
2. **Hot-path latency ceiling:** Warm `PreToolUse` evaluation (`hook_daemon` / `aetheris-gate`) must stay `< 1.5 ms` p95 when `Recall` is not triggered (Recall runs *only* asynchronously on `PostToolUseFailure` / explicit MCP query / `Stop`).
3. **No autonomous policy weakening:** Confirmed vaccines and Recall memories can *never* flip a `deny` or `escalate` verdict into `allow`.
4. **No unverified world-model promotion:** Keep learned dynamics predictors strictly out of closed-loop torque control unless they beat velocity + kinematic tubes on preregistered out-of-regime lead-time and false-alarm gates.
