# Aetheris Microbrains - Architecture Gap Analysis

> Recorded from the December 2026 external architecture review (editorially
> condensed; the executable parts of its section 9 live in
> `aetheris_microbrains/tests/test_architecture_conformance.py`).

**Central thesis:** the architecture has moved beyond a pre-flight tool for AI
agents toward a universal *Execution Governance Runtime* - the controlling
layer between an intelligent system and the environment it acts on. The main
architectural risk is that functional breadth grows faster than the formal
coherence of the governance core and its evidence base.

## 1. Gap map

| Area | Current state | Gap |
|---|---|---|
| Policy Engine | Multi-layer rules, deny/escalate/allow | No single obviously unified formal Policy IR across domains |
| Hypervisor | Pre/post-tool control | Trust boundaries and failure modes not fully formalized |
| Capability Security | Signed, attenuable capabilities | Full key lifecycle, revocation and replay model missing |
| Workspace Transactions | Checkpoint / rollback | External side effects are not atomic |
| Audit / Replay | Hash-chained history, replay | Provable event provenance and completeness |
| Runtime Isolation | Tool/process control | Policy control is not process isolation |
| Robotics | CBF, ESDF, VLA gating, RT components | Independent hardware/physical verification |
| Meta Compute Router | Adaptive compute allocation | Strict separation of optimization from safety authority |
| Benchmarking | Synthetic and experimental tests | Insufficient real end-to-end trials |

## 2. P0 - Trusted core

### 2.1 Unified Policy IR
Policy families exist for coding agents, capabilities, robotics, IFC,
workspace/filesystem, network egress, quotas and domain envelopes. The risk is
several parallel decision languages emerging with different semantics.

A unified IR should be typed (subjects/objects), carry preconditions, authority
and expiry, define conflict resolution, be versioned and canonically
serialized, and reproduce decisions deterministically.

Proposed flow: domain-specific sources -> **Unified Policy IR** -> deterministic
evaluator (deny/escalate/allow/abstain) -> enforcement adapters (Codex, Claude,
MCP, ROS 2, runtime).

### 2.2 TCB minimization
Three trust zones:

| Zone | Components | Trust |
|---|---|---|
| Trusted Core | policy evaluator, capability verification, enforcement | maximum |
| Controlled Runtime | hypervisor, transactions, audit, adapters | limited |
| Advisory / Research | meta router, analytics, experimental brains | low |

Principle: *a fault outside the Trusted Core must never expand authority or
weaken policy.* Questions to pin: can a research module influence a security
decision, can an adapter error bypass the core, can rules change at runtime,
does a denial survive an unavailable external component, and which components
may mutate core state?

### 2.3 Capability lifecycle
Issuance, attenuation, expiration, revocation, replay protection, key
rotation, identity binding and audit must be specified. Revocation semantics
(immediate vs. bounded delay vs. next check) are an architectural decision, not
an adapter detail.

## 3. P1 - Execution reliability

- **Workspace transactions:** rollback restores files, not processes or remote
  side effects. Model: Prepare -> Validate -> Execute -> Verify -> Commit ->
  Compensate. Do not claim full transactionality before TOCTOU, symlink,
  concurrent access and atomicity are proven.
- **Runtime isolation:** separate *policy enforcement* ("what is allowed") from
  *runtime isolation* ("what the process is physically able to do") behind an
  Execution Isolation Provider (OS sandbox, containers, namespaces, seccomp,
  Windows isolation, hardware-backed options).
- **Event sourcing:** hash chains give integrity, not authenticity or
  completeness. Add source signatures, canonical serialization, sequence
  numbers, session/actor binding, explicit policy version, periodic external
  checkpoints and boundary completeness checks. Record the full decision
  context (decision/session/actor IDs, capability chain, policy version, input
  hash, environment snapshot, reason codes, execution and post-validation).

## 4. P1 - Robotics

Four layers: cognitive/planning (VLA, LLM, world model), governance (policy,
capability, intent validation, authorization), robotics safety runtime (CBF,
ESDF, freshness, trajectory validation, fallback), independent hardware safety
(controller, E-stop, actuator limits). LLMs/VLAs must never be the final
authority over physical safety.

Required evidence ladder: simulation, hardware-in-the-loop, sensor fault
injection, latency stress, trajectory replay, independent safety validation,
physical robot trials. Until then RIL is architectural/experimental
infrastructure, not a certified physical safety system.

## 5. P1 - Meta Compute Router

Route on three axes: **Economic** (cost, tokens, latency), **Quality**
(accuracy, completeness), **Risk** (uncertainty, consequence, criticality).
Risk defines the admissible route set rather than being one more score. The
router never decides that a task is safe - that stays with the trusted layer.

## 6. P2 - Cross-domain scaling

The common invariant across coding agents, robotics, IFC, runtime governance
and distributed agents is:

`Actor -> Intent -> Policy -> Execution -> Evidence`

Universality must be demonstrated by identical behavior semantics across
domains, not by similarly named modules.

## 7. Main architectural risk: entropy

Symptoms: new modules invent their own rules, partial duplication, different
notions of identity and authority, documentation describing several variants,
tests proving modules but not the whole. Rule: **no new domain module may
introduce its own independent model of authority, policy, audit or decision
making when the core already provides one.**

## 8. Priority plan

1. **Core Integrity** - Unified Policy IR, TCB boundary, capability lifecycle,
   fail-closed semantics, decision invariants, threat model and independent
   audit.
2. **Execution Reliability** - transaction lifecycle, external side effects,
   isolation providers, signed provenance, deterministic replay verification,
   concurrency/fault-injection tests.
3. **Robotics Assurance** - unified robotics safety interface, HIL, independent
   safety controller, sensor fault injection, latency measurements,
   reproducible robot demonstration.
4. **Cross-Domain Runtime** - common actor/intent/policy/audit/capability
   model, adapter conformance suite, cross-domain benchmarks, stable SDK.

## 9. First conformance tests

`test_policy_consistency`, `test_advisory_cannot_override_deny`,
`test_capability_attenuation_monotonicity`, `test_revocation_propagation`,
`test_replay_determinism`, `test_audit_chain_integrity`,
`test_transaction_compensation`, `test_adapter_policy_equivalence`,
`test_robotics_stale_sensor_deny`, `test_fail_closed_on_dependency_failure`.

`test_adapter_policy_equivalence` is especially important: one logical scenario
must yield an equivalent decision through Codex, Claude, MCP and ROS 2
adapters.

## 10. Assessment and recommendation

Architectural originality: high. Deterministic policy core: high. Agent
execution governance: high. Capability architecture: medium-high. Audit/replay:
medium. Transactional execution: medium. Runtime isolation: to be confirmed.
Meta compute optimization: experimental. Robotics safety architecture:
experimental. Cross-domain conformance: needs development.

The strongest idea is not any single scanner, CBF or router: it is
**deterministic governance infrastructure that separates a system's ability to
decide from its right to execute**.

Recommended next step: one large architectural step - a **Unified Governance
Core** - converging existing modules onto common interfaces and formal
invariants without breaking them. The biggest opportunity right now is not more
functionality; it is turning the functionality that already exists into a
coherent, verifiable architecture.
