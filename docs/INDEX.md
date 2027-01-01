# Aetheris Microbrains Documentation Index

**Next implementation proposal** — [Unattended recovery after a client or host exits](UNATTENDED_EFFECT_RECOVERY.md)

**Architecture proposal** — [Autonomous effect finality across inspection missions and MCP tools](AUTONOMOUS_EFFECT_FINALITY.md)

**Development roadmap** — [Autonomous effect verification, robotics evidence and bounded policy adaptation](AUTONOMOUS_EFFECT_VERIFICATION.md)

**Autonomy v9** — [CPU inspection pilot and optional Isaac Sim, Jetson and model integrations](AUTONOMY_V9_ROBOTICS.md#running-the-pilot)

**Autonomy v8 proposal** — [Agent security, autonomous recovery and domain priorities](AUTONOMY_V8_AGENT_SECURITY.md)

**Autonomy v7 proposal** — [Learning when to measure again and evaluating skills on independent missions](AUTONOMY_V7.md)

**Autonomy v6 proposal** — [Mission planning, causal prediction, autonomous experiments and skill evolution](AUTONOMY_V6.md)

**Autonomy v5** — [Simulation guide and results](AUTONOMY_V5_GUIDE.md) · [Architecture and roadmap](AUTONOMY_V5.md)

**Robotics after v5** — [Autonomous manipulation, mobile inspection and recovery with NVIDIA research](ROBOTICS_AFTER_V5.md)

**Next robotics architecture** — [Contact-rich workcells and evidence for simulation transfer](ROBOTICS_CONTACT_WORKCELL.md)

**Robotics testing and learning** — [Autonomous failure discovery, verified repairs and repeatable workcell trials](ROBOTICS_ACTIVE_TESTING.md)

**Inspection benchmark** — [Interactive calls, replay and paired model comparisons](INSPECTION_RUNTIME.md)

**Autonomy v4** — [Predictive scheduling worker](AUTONOMY_V4_GUIDE.md) · [Predictive prevention and automatic specialist creation](AUTONOMY_V4.md)

**Autonomy v3** — [Local worker and limits](AUTONOMY_V3_GUIDE.md) · [Architecture proposal](AUTONOMY_V3.md) · [Delivery, qualification and index recovery experiments](AUTONOMY_V3_EXPERIMENTS.md)

**Contract-driven autonomy v2** — [Worker guide](AUTONOMY.md#contract-driven-worker-v2) · [Architecture](AUTONOMY_V2.md) · [Four baseline experiments](AUTONOMY_V2_EXPERIMENTS.md)

**Autonomous repair** — [Worker guide and demos](AUTONOMY.md) · [Architecture and rollout](AUTONOMOUS_REPAIR.md) · [Repository analysis and reproducible comparison](AUTONOMOUS_REPAIR_REPLAY.md)

**Formal assurance** — [Implementation and validation](ASSURANCE.md) · [Current harnesses](KANI_CURRENT.md) · [Architecture proposal](FORMAL_ASSURANCE_PROPOSAL.md) · [Kani harness scope and CI evidence at `cd4dc02`](KANI_SCOPE.md)

**Coding-agent recovery** — [Operator and SDK guide](RECOVERY.md) · [Architecture and evidence plan](VERIFIED_AGENT_RECOVERY_PLAN.md)

Canonical index separating **Normative Runtime TCB Specifications**, **Host & Industrial Integration Guides**, **Reproducible Lab & Physical AI Protocols (`R30–R41`)**, and **Historical Design Proposals**.

---

## 1. Normative Architecture & Security TCB (`Tier 0`)

- **[WHITEPAPER.md](../WHITEPAPER.md)** — Full architectural specification, formal invariants, epistemic execution kernel (`v0.31.0`), contact-rich robotics & VLA passivity, chemical stoichiometry/thermodynamics, Fisher parameter identifiability, compositional & right-censored survival firewalls, 56 cross-domain envelopes & `CrossDomainCouplingBus`, kinematic order-ratio & covariate-detrended structural gates, spectral window firewall, predictive information attribution simplex, hierarchical fault-tree & unidirectional diode topology, lossless record consolidation, Bellman maintenance verification & judge canaries, fracture/fouling physics, temporal $\text{MTL}_f$ obligations & PCER Byzantine quorum receipts, provenance-DAG IFC & RDP privacy accounting, CEGAR repair & policy subsumption, differential science calculus, blinded clean-rooms, GUM uncertainty, autonomous epistemic science kernel (`sci_discovery`), identifiability cones, mutation finality, channel calculus, and honest verification boundary matrix.
- **[HYPERVISOR.md](HYPERVISOR.md)** — `AgentHypervisor` Swarm Macaroon IAM, OS sandbox compilation, speculative edit rollback, and 3-axis `Goal × Conduct × Report` completion gate.
- **[OS_SANDBOX.md](OS_SANDBOX.md)** — Linux `bwrap`/seccomp/Landlock, macOS `sandbox-exec`, and Windows Job Object containment contracts.
- **[DECISION_EVIDENCE.md](DECISION_EVIDENCE.md)** — Transform-aware measurement contracts, 3-timestamp causal observations (`observed <= available <= recorded`), and hash-chained claim verification.
- **[TEMPORAL_DECISIONS.md](TEMPORAL_DECISIONS.md)** — Cutoff-consistent episode replay, action admissibility pricing, and recovery timelines.
- **[ARCHITECTURE_AFTER_018.md](ARCHITECTURE_AFTER_018.md)** — Post-`0.18` outcome verification, grouped calibration, and physical curve mapping architecture.

---

## 2. Host Harnesses, Industrial MCP & Deployment Evidence

- **[host-adapters.md](host-adapters.md)** — Integration matrix and hook contracts across `21+` coding and autonomous agent harnesses.
- **[ASSETOPSBENCH_INTEGRATION.md](ASSETOPSBENCH_INTEGRATION.md)** — IBM AssetOpsBench MCP compatibility, cross-session bounded recovery, optimistic target generation locks, and `CISA-Cond` conditional inspection plans.
- **[INDEPENDENT_INDUSTRIAL_EVALUATION.md](INDEPENDENT_INDUSTRIAL_EVALUATION.md)** — Harbor `1.4` task export, CouchDB 3.x wire verification, and cluster-bootstrapped A/B evaluation protocol.
- **[INSPECTION_LAB.md](INSPECTION_LAB.md)** — `11`-scenario (`A–K`) anti-shortcut inspection benchmark, `TaskView` bounded context projection, operating-condition residuals, and 3D revisit landmark checks.
- **[OUTCOME_REVIEW.md](OUTCOME_REVIEW.md)** — Host-pinned calibration panels and blind prospective review queues.

---

## 3. Reproducible Robotics & Specialist Evaluation Protocols (`Tier 1 & Tier 2`)

- **[R37_R41.md](R37_R41.md)** — Measured vs. simulation robotics contracts, Unified `TargetToTorqueAssurance` & `EpistemicCBFBridge`, LeRobot v3.0 Parquet trajectory auditing, Open-RMF corridor replay, and `38/38` stateful domain conformance.
- **[WORLDSPEC_EVIDENCE.md](WORLDSPEC_EVIDENCE.md)** — MuJoCo WorldSpec physics auditing, closed-loop XML repair, and spatiotemporal articulated drift guards.
- **[FLEET_EVALUATION.md](FLEET_EVALUATION.md)** — Advisory specialist microbrain evaluation (`authority=False`), bilingual challenge corpora, and promotion/retirement lifecycle.
- **[R30.md](R30.md)** · **[R31.md](R31.md)** · **[R32.md](R32.md)** · **[R33.md](R33.md)** — Prospective post-failure diagnostic shadow trials and tournament comparison protocols.
- **[STUDY_CANDIDATES.md](STUDY_CANDIDATES.md)** — Historical repair-queue leads and Panda/Go2 simulation baselines.

---

## 4. Historical Milestone Proposals (Reference Archive)

- **[V010_AGENTIC_ROBOTICS_PROPOSAL.md](V010_AGENTIC_ROBOTICS_PROPOSAL.md)** (`v0.10`)
- **[V011_GATEWAY_TRANSACTIONS_RT_PROPOSAL.md](V011_GATEWAY_TRANSACTIONS_RT_PROPOSAL.md)** (`v0.11`)
- **[V012_STREAMING_LEARNING_EMBODIED_PROPOSAL.md](V012_STREAMING_LEARNING_EMBODIED_PROPOSAL.md)** (`v0.12`)
- **[V013_NVIDIA_ISAAC_PHYSICAL_AI_PROPOSAL.md](V013_NVIDIA_ISAAC_PHYSICAL_AI_PROPOSAL.md)** (`v0.13`)
- **[V014_AGENT_MESH_CUA_TRI_RUNTIME_PROPOSAL.md](V014_AGENT_MESH_CUA_TRI_RUNTIME_PROPOSAL.md)** (`v0.14`)
- **[INSPECTION_AND_CONTEXT_PLAN.md](INSPECTION_AND_CONTEXT_PLAN.md)** (`v0.19–v0.23`)
