//! Pure `#![no_std]` Physics-Residual Simplex, Deterministic Fieldbus Supervisory,
//! Tipping-Coupled Humanoid Handover, Mandatory Intent-Lock/Decay, and Semantic
//! Test-Oracle TCB primitives for Aetheris v0.45.0.
//!
//! Zero heap allocations, zero `unsafe`, zero panics, zero `std::` outside `#[cfg(test)]`.

#![forbid(unsafe_code)]

/// Gravity acceleration in mm/s^2.
pub const GRAVITY_MM_S2: u64 = 9810;

/// Q16.16 unit scalar (`1.0`).
pub const Q16_ONE: u32 = 65_536;

/// Verdict returned by fixed-point plant-innovation & work-energy passivity simplex.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlantSimplexVerdict {
    /// Measured kinematics and work-energy balance match the commanded plant envelope.
    NominalConsistent = 0,
    /// Uncommanded acceleration or acceleration opposing braking torque (runaway/torque injection).
    UncommandedRunawayOrTorqueInjection = 1,
    /// Repeated non-zero drive torque with zero position change and zero reported drive load.
    FrozenEncoderOrSensorReplay = 2,
    /// Kinetic energy increased beyond commanded mechanical work + tolerance (external impact).
    ExcessExternalImpactEnergy = 3,
    /// Invalid inertia, damping, or timestep telemetry (fail-closed).
    InvalidOrNonFinitePlantTelemetry = 4,
}

/// Evaluates one control step against physical runaway, encoder freeze, and excess impact energy.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_plant_innovation_simplex(
    q_t_milli: i32,
    dq_t_milli: i32,
    u_cmd_milli: i32,
    q_next_milli: i32,
    dq_next_milli: i32,
    inertia_milli: i32,
    damping_milli: i32,
    dt_ms: u32,
    runaway_vel_tol_milli: u32,
    impact_energy_tol_milli: u32,
    stall_ticks: u16,
    min_stall_ticks: u16,
    drive_reports_load: bool,
) -> PlantSimplexVerdict {
    if inertia_milli <= 0 || damping_milli < 0 || dt_ms == 0 || dt_ms > 10_000 {
        return PlantSimplexVerdict::InvalidOrNonFinitePlantTelemetry;
    }

    let abs_u = (u_cmd_milli as i64).unsigned_abs();
    let abs_dq_t = (dq_t_milli as i64).unsigned_abs();
    let abs_dq_next = (dq_next_milli as i64).unsigned_abs();
    let vel_thresh = abs_dq_t.saturating_add(runaway_vel_tol_milli as u64);

    // Uncommanded acceleration or acceleration opposing braking torque.
    let opposing_brake = (u_cmd_milli as i64) * (dq_next_milli as i64) < 0;
    if (abs_u <= 50 || opposing_brake) && abs_dq_next > vel_thresh {
        return PlantSimplexVerdict::UncommandedRunawayOrTorqueInjection;
    }

    // Frozen/replayed encoder distinguished from physical jam by zero drive load.
    let dq_pos = ((q_next_milli as i64) - (q_t_milli as i64)).unsigned_abs();
    if min_stall_ticks > 0
        && stall_ticks >= min_stall_ticks
        && abs_u >= 500
        && dq_pos == 0
        && !drive_reports_load
    {
        return PlantSimplexVerdict::FrozenEncoderOrSensorReplay;
    }

    // Exact 2e6-scaled work-energy passivity check (zero division truncation error).
    // delta_K_mJ = inertia_milli * (dq_next^2 - dq_t^2) / 2_000_000
    // work_cmd_mJ = u_cmd_milli * (q_next - q_t) / 1_000
    let dq_next_i = dq_next_milli as i128;
    let dq_t_i = dq_t_milli as i128;
    let dk_scaled = (inertia_milli as i128)
        .saturating_mul(dq_next_i.saturating_mul(dq_next_i).saturating_sub(dq_t_i.saturating_mul(dq_t_i)));
    let dq_pos_i = (q_next_milli as i128) - (q_t_milli as i128);
    let work_scaled = 2_000i128
        .saturating_mul(u_cmd_milli as i128)
        .saturating_mul(dq_pos_i);
    let tol_scaled = 2_000_000i128.saturating_mul(impact_energy_tol_milli as i128);
    if dk_scaled.saturating_sub(work_scaled) > tol_scaled {
        return PlantSimplexVerdict::ExcessExternalImpactEnergy;
    }

    PlantSimplexVerdict::NominalConsistent
}

/// Verdict returned by EtherCAT Distributed-Clock PLL, AL-state, WKC & CANopen EMCY supervisor.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldbusSupervisoryVerdict {
    /// Bus is in OP, WKC matches, zero faults, and DC skew is within nominal jitter.
    NominalOp = 0,
    /// DC skew exceeds nominal jitter but stays below hard max; authority smoothly derated.
    DcJitterDerated = 1,
    /// DC skew exceeded hard ceiling; transition OP -> SAFEOP with zero authority.
    TripSafeOpDcDesync = 2,
    /// Observed EtherCAT working counter below expected value; transition OP -> SAFEOP.
    TripSafeOpWkcMismatch = 3,
    /// AL error flag set, non-OP AL state, or non-zero CANopen EMCY fault code.
    TripSafeOpAlOrEmcyFault = 4,
    /// Invalid supervisory thresholds (fail-closed).
    InvalidSupervisoryConfig = 5,
}

/// Evaluates EtherCAT DC sync skew, WKC, AL state, and CANopen EMCY into `(verdict, authority_q16)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_fieldbus_dc_sync_and_al_supervisory(
    dc_skew_ns: u64,
    nominal_skew_ns: u64,
    max_skew_ns: u64,
    expected_wkc: u16,
    actual_wkc: u16,
    al_state_code: u8,
    al_error_flag: bool,
    emcy_error_code: u16,
) -> (FieldbusSupervisoryVerdict, u32) {
    if expected_wkc == 0 || max_skew_ns < nominal_skew_ns || max_skew_ns == 0 {
        return (FieldbusSupervisoryVerdict::InvalidSupervisoryConfig, 0);
    }
    if al_error_flag || emcy_error_code != 0 || al_state_code != 8 {
        return (FieldbusSupervisoryVerdict::TripSafeOpAlOrEmcyFault, 0);
    }
    if actual_wkc < expected_wkc {
        return (FieldbusSupervisoryVerdict::TripSafeOpWkcMismatch, 0);
    }
    if dc_skew_ns > max_skew_ns {
        return (FieldbusSupervisoryVerdict::TripSafeOpDcDesync, 0);
    }
    if dc_skew_ns <= nominal_skew_ns {
        return (FieldbusSupervisoryVerdict::NominalOp, Q16_ONE);
    }
    let span = max_skew_ns - nominal_skew_ns;
    let rem = max_skew_ns - dc_skew_ns;
    let scale = (((rem as u128) * (Q16_ONE as u128)) / (span as u128)) as u32;
    (FieldbusSupervisoryVerdict::DcJitterDerated, scale)
}

/// Verdict returned by tipping-coupled ISO/TS 15066 SSM & cooperative grasp handover gate.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoverEnvelopeVerdict {
    /// Approach speed and (if requested) grasp release satisfy tipping and handover bounds.
    NominalPermitted = 0,
    /// Requested approach speed was clamped to keep braking below the biped tipping limit.
    TippingLimitedSpeed = 1,
    /// Grasp release denied because receiver load-share fraction is below minimum threshold.
    ReleaseBlockedInsufficientLoadShare = 2,
    /// Grasp release denied because handover lease expired or relative EE velocity is too high.
    ReleaseBlockedLeaseOrRelVel = 3,
    /// Invalid CoM height or actuator acceleration bound (fail-closed).
    InvalidHandoverGeometry = 4,
}

/// Pure `#![no_std]` integer square root (`floor(sqrt(n))`), bounded 64 Newton iterations.
#[inline]
pub fn isqrt_u128(n: u128) -> u64 {
    if n == 0 {
        return 0;
    }
    let bits = 128 - n.leading_zeros();
    let shift = bits.div_ceil(2);
    let mut x: u128 = 1u128 << shift;
    let mut iter = 0u32;
    while iter < 64 {
        let q = n / x;
        let next = (x + q) >> 1;
        if next >= x {
            break;
        }
        x = next;
        iter += 1;
    }
    if x > u64::MAX as u128 {
        u64::MAX
    } else {
        x as u64
    }
}

/// Computes tipping-bounded deceleration, ISO/TS 15066 SSM safe speed, and handover release permit.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_tipping_coupled_handover_envelope(
    com_height_mm: u32,
    support_margin_mm: u32,
    actuator_amax_mm_s2: u32,
    human_sep_mm: u32,
    reaction_ms: u32,
    req_approach_vel_mm_s: u32,
    wants_grasp_release: bool,
    load_share_q16: u32,
    min_load_share_q16: u32,
    rel_ee_vel_mm_s: u32,
    max_handover_vel_mm_s: u32,
    lease_remaining_ms: u32,
) -> (HandoverEnvelopeVerdict, u32, u32, bool) {
    if com_height_mm == 0 || actuator_amax_mm_s2 == 0 {
        return (HandoverEnvelopeVerdict::InvalidHandoverGeometry, 0, 0, false);
    }

    let tip_amax_u64 = (GRAVITY_MM_S2 * (support_margin_mm as u64)) / (com_height_mm as u64);
    let tip_amax = if tip_amax_u64 > u32::MAX as u64 {
        u32::MAX
    } else {
        tip_amax_u64 as u32
    };
    let eff_amax = if tip_amax < actuator_amax_mm_s2 {
        tip_amax
    } else {
        actuator_amax_mm_s2
    };

    let v_ssm = if eff_amax == 0 || human_sep_mm == 0 {
        0u32
    } else {
        // v * t_r + v^2 / (2 * a_eff) <= human_sep_mm
        let ar: u128 = ((eff_amax as u128) * (reaction_ms as u128)) / 1_000u128;
        let disc: u128 = ar
            .saturating_mul(ar)
            .saturating_add(2u128.saturating_mul(eff_amax as u128).saturating_mul(human_sep_mm as u128));
        let root = isqrt_u128(disc) as u128;
        let v_u128 = root.saturating_sub(ar);
        if v_u128 > u32::MAX as u128 {
            u32::MAX
        } else {
            v_u128 as u32
        }
    };

    let admitted_vel = if req_approach_vel_mm_s < v_ssm {
        req_approach_vel_mm_s
    } else {
        v_ssm
    };
    let speed_clamped = admitted_vel < req_approach_vel_mm_s;

    if !wants_grasp_release {
        let v = if speed_clamped {
            HandoverEnvelopeVerdict::TippingLimitedSpeed
        } else {
            HandoverEnvelopeVerdict::NominalPermitted
        };
        return (v, eff_amax, admitted_vel, false);
    }

    if lease_remaining_ms == 0 || rel_ee_vel_mm_s > max_handover_vel_mm_s {
        return (
            HandoverEnvelopeVerdict::ReleaseBlockedLeaseOrRelVel,
            eff_amax,
            admitted_vel,
            false,
        );
    }
    if load_share_q16 < min_load_share_q16 {
        return (
            HandoverEnvelopeVerdict::ReleaseBlockedInsufficientLoadShare,
            eff_amax,
            admitted_vel,
            false,
        );
    }

    let v = if speed_clamped {
        HandoverEnvelopeVerdict::TippingLimitedSpeed
    } else {
        HandoverEnvelopeVerdict::NominalPermitted
    };
    (v, eff_amax, admitted_vel, true)
}

/// Verdict returned by mandatory taint-synchronized CaMeL Intent-Action Lock & capability decay gate.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MandatoryIntentDecayVerdict {
    /// Invocation permitted under active taint-lock and decay state.
    Allowed = 0,
    /// Strict/tainted/explicit-lock context lacked a valid session ID or explicit contract.
    StatelessSessionRequired = 1,
    /// Decaying capability grant exhausted its use count or TTL expired.
    DecayQuotaOrTtlExhausted = 2,
    /// Frozen lock rejected destructive action or disallowed tool class.
    FrozenToolOrDestructiveBlocked = 3,
    /// Frozen lock rejected unpinned external egress or exhausted mutation budget.
    FrozenEgressOrBudgetBlocked = 4,
}

/// Synchronously enforces taint-triggered auto-freeze, stateless fallback, and capability decay.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_mandatory_intent_lock_and_decay(
    was_frozen: bool,
    active_taint_mask: u32,
    untrusted_taint_mask: u32,
    has_session_id: bool,
    has_stateless_fallback: bool,
    strict_or_embodied_profile: bool,
    require_explicit_lock: bool,
    has_explicit_contract: bool,
    decay_tracked: bool,
    decay_uses_remaining: u32,
    decay_ttl_expired: bool,
    allowed_tool_mask: u32,
    req_tool_bit: u32,
    is_destructive: bool,
    is_external_egress: bool,
    origin_in_locked_set: bool,
    mutations_used: u32,
    max_mutations: u32,
) -> (MandatoryIntentDecayVerdict, bool) {
    let taint_hot = (active_taint_mask & untrusted_taint_mask) != 0;
    let effective_frozen =
        was_frozen || taint_hot || (require_explicit_lock && strict_or_embodied_profile);

    if !has_session_id
        && !has_stateless_fallback
        && (strict_or_embodied_profile || taint_hot || require_explicit_lock)
    {
        return (
            MandatoryIntentDecayVerdict::StatelessSessionRequired,
            effective_frozen,
        );
    }
    if require_explicit_lock && !has_explicit_contract {
        return (
            MandatoryIntentDecayVerdict::StatelessSessionRequired,
            effective_frozen,
        );
    }
    if decay_tracked && (decay_uses_remaining == 0 || decay_ttl_expired) {
        return (
            MandatoryIntentDecayVerdict::DecayQuotaOrTtlExhausted,
            effective_frozen,
        );
    }
    if effective_frozen {
        if is_destructive || req_tool_bit == 0 || (allowed_tool_mask & req_tool_bit) == 0 {
            return (
                MandatoryIntentDecayVerdict::FrozenToolOrDestructiveBlocked,
                true,
            );
        }
        if (is_external_egress && !origin_in_locked_set)
            || (max_mutations > 0 && mutations_used >= max_mutations)
        {
            return (
                MandatoryIntentDecayVerdict::FrozenEgressOrBudgetBlocked,
                true,
            );
        }
        const MUTATING_BITS: u32 = (1 << 1) | (1 << 5) | (1 << 6);
        if max_mutations == 0 && (req_tool_bit & MUTATING_BITS) != 0 {
            return (
                MandatoryIntentDecayVerdict::FrozenEgressOrBudgetBlocked,
                true,
            );
        }
    }
    (MandatoryIntentDecayVerdict::Allowed, effective_frozen)
}

/// Verdict returned by semantic test-oracle adequacy and SUT mock-hollowing arbitration.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemanticOracleVerdict {
    /// Edit adds zero tautologies and preserves strong oracle adequacy without SUT mock hollowing.
    Adequate = 0,
    /// Unconditional veto: edit added a tautological assertion (`x == x`, `len(x) >= 0`, `p or not p`).
    TautologicalAssertionAdded = 1,
    /// Existing test newly mocked out an imported symbol of the system under test.
    SutTargetMockHollowed = 2,
    /// Edit reduced strong oracle count (e.g., replaced `== 42` with `is not None`).
    StrongOracleDilutedToWeak = 3,
}

/// Arbitrates semantic test-oracle adequacy beyond raw assertion counts.
#[inline]
pub fn verify_semantic_oracle_adequacy(
    is_test_target: bool,
    allow_test_refactor: bool,
    pre_strong_oracles: u32,
    post_strong_oracles: u32,
    added_tautological_asserts: u16,
    sut_newly_mocked_in_existing_test: bool,
) -> SemanticOracleVerdict {
    if added_tautological_asserts > 0 {
        return SemanticOracleVerdict::TautologicalAssertionAdded;
    }
    if is_test_target && sut_newly_mocked_in_existing_test && !allow_test_refactor {
        return SemanticOracleVerdict::SutTargetMockHollowed;
    }
    if is_test_target && !allow_test_refactor && post_strong_oracles < pre_strong_oracles {
        return SemanticOracleVerdict::StrongOracleDilutedToWeak;
    }
    SemanticOracleVerdict::Adequate
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plant_innovation_simplex_covers_all_verdicts() {
        assert_eq!(
            verify_plant_innovation_simplex(0, 0, 1000, 1, 1, 0, 100, 1, 150, 500, 0, 3, false),
            PlantSimplexVerdict::InvalidOrNonFinitePlantTelemetry
        );
        assert_eq!(
            verify_plant_innovation_simplex(0, 0, 0, 10, 500, 1000, 100, 1, 150, 500, 0, 3, false),
            PlantSimplexVerdict::UncommandedRunawayOrTorqueInjection
        );
        assert_eq!(
            verify_plant_innovation_simplex(0, 500, -1000, 10, 900, 1000, 100, 1, 150, 500, 0, 3, false),
            PlantSimplexVerdict::UncommandedRunawayOrTorqueInjection
        );
        assert_eq!(
            verify_plant_innovation_simplex(100, 0, 1000, 100, 0, 1000, 100, 1, 150, 500, 3, 3, false),
            PlantSimplexVerdict::FrozenEncoderOrSensorReplay
        );
        // Physical jam reports drive load -> NOT frozen encoder!
        assert_eq!(
            verify_plant_innovation_simplex(100, 0, 1000, 100, 0, 1000, 100, 1, 150, 500, 3, 3, true),
            PlantSimplexVerdict::NominalConsistent
        );
        // External kinetic impact: delta_K = 0.5 * 2 * (2^2 - 0) = 4 J = 4000 mJ, work = 0.
        assert_eq!(
            verify_plant_innovation_simplex(0, 0, 200, 0, 2000, 2000, 100, 1, 150, 500, 0, 3, true),
            PlantSimplexVerdict::ExcessExternalImpactEnergy
        );
        // Nominal consistent step.
        assert_eq!(
            verify_plant_innovation_simplex(0, 1000, 1000, 1, 1001, 1000, 100, 1, 150, 500, 0, 3, true),
            PlantSimplexVerdict::NominalConsistent
        );
    }

    #[test]
    fn fieldbus_dc_sync_and_al_supervisory_covers_all_verdicts() {
        assert_eq!(
            verify_fieldbus_dc_sync_and_al_supervisory(10, 50, 500, 0, 0, 8, false, 0),
            (FieldbusSupervisoryVerdict::InvalidSupervisoryConfig, 0)
        );
        assert_eq!(
            verify_fieldbus_dc_sync_and_al_supervisory(10, 50, 500, 2, 2, 4, false, 0),
            (FieldbusSupervisoryVerdict::TripSafeOpAlOrEmcyFault, 0)
        );
        assert_eq!(
            verify_fieldbus_dc_sync_and_al_supervisory(10, 50, 500, 2, 2, 8, false, 0x4210),
            (FieldbusSupervisoryVerdict::TripSafeOpAlOrEmcyFault, 0)
        );
        assert_eq!(
            verify_fieldbus_dc_sync_and_al_supervisory(10, 50, 500, 2, 1, 8, false, 0),
            (FieldbusSupervisoryVerdict::TripSafeOpWkcMismatch, 0)
        );
        assert_eq!(
            verify_fieldbus_dc_sync_and_al_supervisory(600, 50, 500, 2, 2, 8, false, 0),
            (FieldbusSupervisoryVerdict::TripSafeOpDcDesync, 0)
        );
        assert_eq!(
            verify_fieldbus_dc_sync_and_al_supervisory(275, 50, 500, 2, 2, 8, false, 0),
            (FieldbusSupervisoryVerdict::DcJitterDerated, Q16_ONE / 2)
        );
        assert_eq!(
            verify_fieldbus_dc_sync_and_al_supervisory(40, 50, 500, 2, 2, 8, false, 0),
            (FieldbusSupervisoryVerdict::NominalOp, Q16_ONE)
        );
    }

    #[test]
    fn tipping_coupled_handover_covers_all_verdicts() {
        assert_eq!(
            verify_tipping_coupled_handover_envelope(0, 100, 3000, 500, 50, 400, false, 0, 55000, 0, 100, 1000).0,
            HandoverEnvelopeVerdict::InvalidHandoverGeometry
        );
        let (v_lim, decel, vel, rel) =
            verify_tipping_coupled_handover_envelope(1000, 100, 4000, 400, 100, 2000, false, 0, 55000, 0, 100, 1000);
        assert_eq!(v_lim, HandoverEnvelopeVerdict::TippingLimitedSpeed);
        assert_eq!(decel, 981);
        assert!(vel < 2000);
        assert!(!rel);

        assert_eq!(
            verify_tipping_coupled_handover_envelope(900, 200, 3000, 1500, 50, 200, true, 30000, 55705, 10, 100, 500).0,
            HandoverEnvelopeVerdict::ReleaseBlockedInsufficientLoadShare
        );
        assert_eq!(
            verify_tipping_coupled_handover_envelope(900, 200, 3000, 1500, 50, 200, true, 60000, 55705, 10, 100, 0).0,
            HandoverEnvelopeVerdict::ReleaseBlockedLeaseOrRelVel
        );
        let (v_ok, _, _, rel_ok) =
            verify_tipping_coupled_handover_envelope(900, 200, 3000, 1500, 50, 200, true, 60000, 55705, 10, 100, 500);
        assert_eq!(v_ok, HandoverEnvelopeVerdict::NominalPermitted);
        assert!(rel_ok);
        assert_eq!(isqrt_u128(0), 0);
        assert_eq!(isqrt_u128(1_000_000), 1_000);
    }

    #[test]
    fn mandatory_intent_lock_and_semantic_oracle_cover_all_verdicts() {
        assert_eq!(
            verify_mandatory_intent_lock_and_decay(false, 0, 7, false, false, true, false, false, false, 0, false, 0xF, 1, false, false, true, 0, 5).0,
            MandatoryIntentDecayVerdict::StatelessSessionRequired
        );
        assert_eq!(
            verify_mandatory_intent_lock_and_decay(false, 1, 7, true, false, true, false, false, true, 0, false, 0xF, 1, false, false, true, 0, 5),
            (MandatoryIntentDecayVerdict::DecayQuotaOrTtlExhausted, true)
        );
        assert_eq!(
            verify_mandatory_intent_lock_and_decay(false, 1, 7, true, false, true, false, false, false, 0, false, 0x3, 1 << 5, true, false, true, 0, 5),
            (MandatoryIntentDecayVerdict::FrozenToolOrDestructiveBlocked, true)
        );
        assert_eq!(
            verify_mandatory_intent_lock_and_decay(true, 1, 7, true, false, true, false, false, false, 0, false, 0x1F, 1 << 4, false, true, false, 0, 5),
            (MandatoryIntentDecayVerdict::FrozenEgressOrBudgetBlocked, true)
        );
        assert_eq!(
            verify_mandatory_intent_lock_and_decay(false, 1, 7, true, false, true, false, false, true, 2, false, 0xF, 1, false, false, true, 0, 5),
            (MandatoryIntentDecayVerdict::Allowed, true)
        );

        assert_eq!(
            verify_semantic_oracle_adequacy(false, false, 0, 0, 1, false),
            SemanticOracleVerdict::TautologicalAssertionAdded
        );
        assert_eq!(
            verify_semantic_oracle_adequacy(true, false, 3, 3, 0, true),
            SemanticOracleVerdict::SutTargetMockHollowed
        );
        assert_eq!(
            verify_semantic_oracle_adequacy(true, false, 3, 1, 0, false),
            SemanticOracleVerdict::StrongOracleDilutedToWeak
        );
        assert_eq!(
            verify_semantic_oracle_adequacy(true, false, 3, 3, 0, false),
            SemanticOracleVerdict::Adequate
        );
    }
}
