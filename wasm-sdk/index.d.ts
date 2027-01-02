export type PretoolDecision = "allow" | "deny" | "escalate";

export interface PretoolEvalResult {
  decision: PretoolDecision;
  reason_code: string;
  label: string;
  layer: number;
  host: string;
  profile: string;
}

export interface ScrubResult {
  secrets_found: boolean;
  redacted_text: string;
  injection_detected: boolean;
}

export type TeleopCbfStatus =
  | "safe"
  | "simplex_braking_engaged"
  | "unsafe_no_solution"
  | "infeasible_box"
  | "invalid_input"
  | "dim_mismatch"
  | "malformed_json";

export interface TeleopCbfRequest {
  u_nominal: ArrayLike<number>;
  A?: ArrayLike<ArrayLike<number>>;
  b?: ArrayLike<number>;
  u_min?: ArrayLike<number> | null;
  u_max?: ArrayLike<number> | null;
  q_dot?: ArrayLike<number> | null;
  kd?: number;
  max_iters?: number;
  tol?: number;
}

export interface TeleopCbfResult {
  status: TeleopCbfStatus;
  verified_safe: boolean;
  u_filtered: number[];
  min_barrier_slack: number;
  iterations: number;
}

export interface DomainEvalRequest extends TeleopCbfRequest {
  domain?: string;
  observed_at_ms?: number;
  now_ms?: number;
  max_age_ms?: number;
  expected_hash?: string;
  actual_hash?: string;
}

export interface DomainEvalResult {
  domain: string;
  allowed: boolean;
  action: "allow" | "project" | "deny" | "escalate";
  reason: string;
  u_filtered: number[];
  min_slack: number;
  projected: boolean;
}

export interface ApirV2EvalResult {
  allowed: boolean;
  branch: "commit" | "escalate" | "deny";
  reason: string;
  format: "aetheris-apir/v2";
}

export interface AetherisWasmGate {
  /**
   * Evaluate a PreToolUse payload in-process via the Rust WASM Layer 0/1 engine.
   */
  evalPretool(
    payload: string | Record<string, unknown>,
    host?: string,
    profile?: string,
  ): PretoolEvalResult;

  /**
   * Scan and redact secrets and detect prompt injection in `text`.
   */
  scrub(text: string): ScrubResult;

  /**
   * Clamp a nominal teleoperation command against affine CBF halfspaces `A u >= b`
   * and actuator bounds `[u_min, u_max]`, optionally engaging Simplex damping (`-kd * q_dot`).
   */
  filterTeleopCbf(request: string | TeleopCbfRequest): TeleopCbfResult;

  /**
   * Compute the deterministic dead-man watchdog authority scale in `[0.0, 1.0]`.
   */
  watchdogScale(ageMs: number, ttlMs: number, rampMs: number): number;

  /**
   * Evaluate cross-domain AoI freshness, OCC state hashes, and polytope projection natively in WASM.
   */
  evalDomainEnvelope(request: string | DomainEvalRequest): DomainEvalResult;

  /**
   * Evaluate a compiled `.apir v2` (`i128` nano-scaled) conditional specification against a live probe payload.
   */
  evalApirV2(
    spec: string | Record<string, unknown>,
    probe: string | Record<string, unknown>,
  ): ApirV2EvalResult;

  /**
   * Evaluate a `#![no_std]` Turing-bounded reflex sentinel check (`v0.32`).
   */
  evalReflexSentinel(payload: string | Record<string, unknown>): Record<string, unknown>;

  /**
   * Evaluate `#![no_std]` winding thermal derating, wave-variable passivity, and tether/impact gate (`v0.33`).
   */
  evalTetherThermalAndWave(payload: string | Record<string, unknown>): Record<string, unknown>;

  /**
   * Evaluate `#![no_std]` ClawMetry hook coexistence, telemetry continuity, and approval-bound escalation (`v0.59`).
   */
  evalClawmetryObservabilityAndApproval(payload: string | Record<string, unknown>): Record<string, unknown>;

  /**
   * Evaluate `#![no_std]` path-complete trajectory field-frame guard & coupled power parity (`v0.34`).
   */
  evalTrajectoryAndDeception(payload: string | Record<string, unknown>): Record<string, unknown>;

  /**
   * Evaluate `#![no_std]` autonomous swarm invariant floor & resampling lockout (`v0.35`).
   */
  evalAutonomousSwarmGuard(payload: string | Record<string, unknown>): Record<string, unknown>;

  /**
   * Evaluate RFC 8259 strict JSON desync + IPv4/IPv6/DNS egress firewall (`v0.51`).
   */
  evalStrictJsonAndEgress(payload: string | Record<string, unknown>): Record<string, unknown>;

  /**
   * Evaluate subagent lineage, env-var classifier & strict-profile downgrade lockdown (`v0.51`).
   */
  evalIntentLineageAndEnv(payload: string | Record<string, unknown>): Record<string, unknown>;

  /**
   * Evaluate CUA visual clickjacking hit-test & cumulative covert channel capacity (`v0.51`).
   */
  evalCuaAndKillchainCapacity(payload: string | Record<string, unknown>): Record<string, unknown>;

  /**
   * Evaluate Wave-3 Tier-1 `#![no_std]` industrial `2oo3` SIS / H2-LNG / Fab-Fusion-mK kernels (`v0.51`).
   */
  evalTier1IndustrialSis(payload: string | Record<string, unknown>): Record<string, unknown>;
  evalWave4InfrastructureAndTelecom(payload: string | Record<string, unknown>): Record<string, unknown>;
  /**
   * Evaluate Wave-5 complete `76/76` (`100.0%`) Tier-1 `#![no_std]` closure kernels (`v0.53.0`).
   */
  evalWave5CompleteTier1Closure(payload: string | Record<string, unknown>): Record<string, unknown>;
  /**
   * Evaluate `v0.55.0` `IN_DOUBT` write retry gate, lifecycle FSM, resource kitting,
   * cross-compartment identifiability, and event-driven silence / reconnect kernels.
   */
  evalIndoubtContentionAndIdentifiability(payload: string | Record<string, unknown>): Record<string, unknown>;
  /**
   * Evaluate `v0.58.0` receiver capability grades (`R0`–`R3`), MVCC Fence-Tombstone retry gating,
   * bounded 16-node `CausalEffectDAG` ambiguity freeze, canonical lock order, and physical dwell witness.
   */
  evalCrossBoundarySagaAndPhysicalFinality(payload: string | Record<string, unknown>): Record<string, unknown>;
  /**
   * Evaluate `v0.59.0` ClawMetry hook coexistence, telemetry continuity & approval-bound escalation.
   */
  evalClawmetryObservabilityAndApproval(payload: string | Record<string, unknown>): Record<string, unknown>;
  /**
   * Evaluate `v0.60.0` semantic video bottleneck firewall, degree-5 Bernstein continuous bounds,
   * and `128-DoF` (`u128`) electric humanoid bidirectional bus / regen-OVP / tendon TCB.
   */
  evalWorldActionTokenAnd128Dof(payload: string | Record<string, unknown>): Record<string, unknown>;
  /**
   * Evaluate `v0.61.0` whole-channel two-segment Bernstein bounds, vector-space compatibility firewall,
   * and `10,240-bit` (`320 x u32`) packed-HDC Hamming distance.
   */
  evalCanonicalCommandAndVectorTcb(payload: string | Record<string, unknown>): Record<string, unknown>;
}

/**
 * Resolve the default `aetheris_gate.wasm` path (or `AETHERIS_WASM_PATH` env override).
 */
export function resolveDefaultWasmPath(): string;

/**
 * Load and instantiate `aetheris_gate.wasm` using Node's `WebAssembly.instantiate`.
 */
export function loadAetherisWasm(
  wasmPath?: string | URL | Uint8Array | ArrayBuffer,
): Promise<AetherisWasmGate>;

declare const _default: {
  loadAetherisWasm: typeof loadAetherisWasm;
  resolveDefaultWasmPath: typeof resolveDefaultWasmPath;
};

export interface TeleopShieldOptions {
  maxSpeed?: number;
  ttlMs?: number;
  rampMs?: number;
  maxPacketLossPct?: number;
  maxJitterMs?: number;
  A?: ArrayLike<ArrayLike<number>>;
  b?: ArrayLike<number>;
  uMin?: ArrayLike<number>;
  uMax?: ArrayLike<number>;
}

export interface TeleopShieldStepOptions {
  ageMs?: number;
  qDot?: ArrayLike<number> | null;
  kd?: number;
  packetLossPct?: number;
  jitterMs?: number;
}

export interface TeleopShieldStepResult {
  status: string;
  verified_safe: boolean;
  authority_scale: number;
  link_scale: number;
  u_filtered: number[];
  haptic_force: number[];
  haptic_intensity: number;
  barrier_proximity: number;
  min_barrier_slack?: number;
  iterations?: number;
}

export function createWebXRTeleopShield(
  wasmGate: AetherisWasmGate,
  options?: TeleopShieldOptions,
): {
  step(uNominal: ArrayLike<number>, stepOptions?: TeleopShieldStepOptions): TeleopShieldStepResult;
  stats(): { packetsSeen: number; dampedCount: number };
};

export default _default;
