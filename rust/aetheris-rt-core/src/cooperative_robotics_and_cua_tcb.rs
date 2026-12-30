//! Pure `#![no_std]` Closed-Chain Bimanual Wrench Simplex, Wave-Variable Delayed
//! Teleop Passivity Tank, Loco-Manipulation Arm-Momentum Foothold Coupling,
//! Computer-Use Visual Hit-Test, Bidirectional MCP Reverse-Request Firewall, and
//! Sealed Boot Posture Transition TCB primitives for Aetheris v0.46.0.
//!
//! Zero heap allocations, zero `unsafe`, zero panics, zero `std::` outside `#[cfg(test)]`.

#![forbid(unsafe_code)]

/// Gravity acceleration in mm/s^2.
pub const GRAVITY_MM_S2: u64 = 9810;

/// Q16.16 unit scalar (`1.0`).
pub const Q16_ONE: u32 = 65_536;

/// Minimum visible opacity (~0.20 in Q16.16) required for privileged GUI sinks.
pub const MIN_SINK_OPACITY_Q16: u32 = 13_107;

/// Ceiling-divides `(num / den)` for strictly positive `den`.
#[inline]
fn ceil_div_u128(num: u128, den: u128) -> u128 {
    if num == 0 {
        0
    } else {
        (num - 1) / den + 1
    }
}

/// Verdict returned by closed-chain bimanual internal-wrench & friction-preload simplex.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BimanualWrenchVerdict {
    /// Squeeze preload and loop-closure drift satisfy all crush and friction bounds.
    NominalGrasp = 0,
    /// Dynamic acceleration was derated so non-slip Coulomb preload stays <= crush limit.
    AccelerationDeratedForPreload = 1,
    /// Acceleration remained feasible; squeeze force was clamped into `[min_preload, f_crush]`.
    SqueezeClampedToEnvelope = 2,
    /// Holonomic dual-EE loop-closure drift exceeded tolerance; synchronized compliant freeze.
    FreezeLoopClosureDrift = 3,
    /// Static gravity load alone requires normal preload exceeding crush limit.
    FreezeInfeasibleStaticFragility = 4,
    /// Invalid friction, crush, or nominal baseline configuration (fail-closed).
    InvalidGraspConfig = 5,
}

/// Computes `(verdict, accel_scale_q16, projected_squeeze_milli_n)` for dual-arm shared grasp.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_bimanual_closed_chain_wrench_simplex(
    f_squeeze_milli_n: i32,
    static_tan_milli_n: u32,
    dyn_tan_milli_n: u32,
    mu_q16: u32,
    safety_preload_milli_n: u32,
    f_crush_milli_n: u32,
    f_pull_max_milli_n: u32,
    baseline_actual_um: u32,
    baseline_nom_um: u32,
    max_loop_drift_um: u32,
) -> (BimanualWrenchVerdict, u32, i32) {
    if mu_q16 == 0 || f_crush_milli_n == 0 || baseline_nom_um == 0 || max_loop_drift_um == 0 {
        return (BimanualWrenchVerdict::InvalidGraspConfig, 0, 0);
    }

    let drift_um = baseline_actual_um.abs_diff(baseline_nom_um);
    if drift_um > max_loop_drift_um {
        return (BimanualWrenchVerdict::FreezeLoopClosureDrift, 0, 0);
    }

    let denom = 2u128.saturating_mul(mu_q16 as u128);
    let min_preload_fn = |f_tan: u32| -> u128 {
        let coulomb = ceil_div_u128((f_tan as u128).saturating_mul(Q16_ONE as u128), denom);
        coulomb.saturating_add(safety_preload_milli_n as u128)
    };

    let f_crush_u128 = f_crush_milli_n as u128;
    let f_crush_i32 = if f_crush_milli_n > i32::MAX as u32 {
        i32::MAX
    } else {
        f_crush_milli_n as i32
    };

    let fn_static = min_preload_fn(static_tan_milli_n);
    if fn_static > f_crush_u128 {
        return (
            BimanualWrenchVerdict::FreezeInfeasibleStaticFragility,
            0,
            f_crush_i32,
        );
    }

    let total_tan = static_tan_milli_n.saturating_add(dyn_tan_milli_n);
    let fn_full = min_preload_fn(total_tan);

    let (accel_scale_q16, req_preload_u128) = if fn_full <= f_crush_u128 {
        (Q16_ONE, fn_full)
    } else if dyn_tan_milli_n == 0 {
        return (
            BimanualWrenchVerdict::FreezeInfeasibleStaticFragility,
            0,
            f_crush_i32,
        );
    } else {
        let usable_normal = f_crush_milli_n.saturating_sub(safety_preload_milli_n.min(f_crush_milli_n));
        let max_tan_allowed = ((usable_normal as u128).saturating_mul(denom)) / (Q16_ONE as u128);
        let avail_dyn_tan = max_tan_allowed.saturating_sub(static_tan_milli_n as u128);
        let scale = ((avail_dyn_tan.saturating_mul(Q16_ONE as u128)) / (dyn_tan_milli_n as u128))
            .min(Q16_ONE as u128) as u32;
        let scaled_dyn =
            (((dyn_tan_milli_n as u128).saturating_mul(scale as u128)) / (Q16_ONE as u128)) as u32;
        let preload = min_preload_fn(static_tan_milli_n.saturating_add(scaled_dyn)).min(f_crush_u128);
        (scale, preload)
    };

    let req_preload_i32 = if req_preload_u128 > i32::MAX as u128 {
        i32::MAX
    } else {
        req_preload_u128 as i32
    };
    let min_bound_i32 = if static_tan_milli_n == 0 && dyn_tan_milli_n == 0 && safety_preload_milli_n == 0 {
        let pull = if f_pull_max_milli_n > i32::MAX as u32 {
            i32::MAX
        } else {
            f_pull_max_milli_n as i32
        };
        -pull
    } else {
        req_preload_i32.min(f_crush_i32)
    };

    let projected = f_squeeze_milli_n.clamp(min_bound_i32, f_crush_i32);
    let verdict = if accel_scale_q16 < Q16_ONE {
        BimanualWrenchVerdict::AccelerationDeratedForPreload
    } else if projected != f_squeeze_milli_n {
        BimanualWrenchVerdict::SqueezeClampedToEnvelope
    } else {
        BimanualWrenchVerdict::NominalGrasp
    };
    (verdict, accel_scale_q16, projected)
}

/// Verdict returned by two-port wave-variable & virtual energy-tank delayed teleop passivity gate.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveTeleopVerdict {
    /// Active remote command admitted with full Q16.16 scale and bounded tank energy.
    NominalWaveActive = 0,
    /// RTT jitter or partial tank headroom smoothly derated active force injection.
    JitterDeratedActive = 1,
    /// Tank energy reached floor; active force clamped to zero (pure passive damping).
    PassiveDampingTankDepleted = 2,
    /// Non-monotonic sequence, blackout expiry, or excessive RTT forced pure passive damping.
    PassiveDampingBlackout = 3,
    /// Invalid energy-tank or RTT configuration (fail-closed).
    InvalidWaveConfig = 4,
}

/// Evaluates delayed teleop/cloud-VLA passivity into `(verdict, active_force_scale_q16, next_tank_energy_milli_j)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_wave_variable_teleop_passivity_tank(
    tank_energy_milli_j: u32,
    tank_floor_milli_j: u32,
    tank_max_milli_j: u32,
    dissipated_energy_milli_j: u32,
    extracted_active_energy_milli_j: u32,
    rtt_ms: u32,
    nominal_rtt_ms: u32,
    max_rtt_ms: u32,
    blackout_age_ms: u32,
    max_blackout_ms: u32,
    seq_monotonic: bool,
) -> (WaveTeleopVerdict, u32, u32) {
    if tank_max_milli_j == 0
        || tank_floor_milli_j >= tank_max_milli_j
        || max_rtt_ms < nominal_rtt_ms
        || max_rtt_ms == 0
        || max_blackout_ms == 0
    {
        return (WaveTeleopVerdict::InvalidWaveConfig, 0, 0);
    }

    let charged = (tank_energy_milli_j as u64)
        .saturating_add(dissipated_energy_milli_j as u64)
        .min(tank_max_milli_j as u64);

    if !seq_monotonic || blackout_age_ms > max_blackout_ms || rtt_ms > max_rtt_ms {
        return (WaveTeleopVerdict::PassiveDampingBlackout, 0, charged as u32);
    }

    let avail = charged.saturating_sub(tank_floor_milli_j as u64);
    if avail == 0 {
        return (
            WaveTeleopVerdict::PassiveDampingTankDepleted,
            0,
            charged as u32,
        );
    }

    let (tank_scale, actual_extract) = if (extracted_active_energy_milli_j as u64) <= avail {
        (Q16_ONE, extracted_active_energy_milli_j as u64)
    } else {
        let ts = (((avail as u128).saturating_mul(Q16_ONE as u128))
            / (extracted_active_energy_milli_j as u128))
            .min(Q16_ONE as u128) as u32;
        (ts, avail)
    };

    let rtt_scale = if rtt_ms <= nominal_rtt_ms {
        Q16_ONE
    } else {
        let span = max_rtt_ms - nominal_rtt_ms;
        let rem = max_rtt_ms - rtt_ms;
        (((rem as u128).saturating_mul(Q16_ONE as u128)) / (span as u128)).min(Q16_ONE as u128) as u32
    };

    let scale = tank_scale.min(rtt_scale);
    let applied_extract = if tank_scale > 0 {
        (((actual_extract as u128).saturating_mul(scale as u128)) / (tank_scale as u128))
            .min(avail as u128) as u64
    } else {
        0
    };
    let next_e = charged.saturating_sub(applied_extract).min(tank_max_milli_j as u64) as u32;

    if scale == 0
        || (next_e <= tank_floor_milli_j
            && extracted_active_energy_milli_j > 0
            && tank_scale < Q16_ONE)
    {
        return (WaveTeleopVerdict::PassiveDampingTankDepleted, scale, next_e);
    }
    if scale < Q16_ONE {
        return (WaveTeleopVerdict::JitterDeratedActive, scale, next_e);
    }
    (WaveTeleopVerdict::NominalWaveActive, Q16_ONE, next_e)
}

/// Verdict returned by loco-manipulation arm-momentum Capture-Point foothold coupler.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmFootholdVerdict {
    /// Requested arm acceleration stays within edge-margin and friction-shear limits.
    NominalFootholdSafe = 0,
    /// Arm horizontal acceleration was scaled down to preserve foothold edge or slip reserve.
    ArmAccelScaledForEdgeOrSlip = 1,
    /// Base Capture Point already violates foothold reserve; arm acceleration zeroed.
    StanceFootholdAlreadyUnsafe = 2,
    /// Invalid mass, height, or friction configuration (fail-closed).
    InvalidFootholdConfig = 3,
}

/// Computes `(verdict, arm_accel_scale_q16, resultant_edge_margin_mm)` coupling arm reaction to 2.5D foothold.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_loco_manip_arm_foothold_margin(
    total_mass_grams: u32,
    arm_plus_load_grams: u32,
    arm_height_mm: u32,
    arm_horiz_accel_mm_s2: u32,
    base_cp_offset_mm: u32,
    foothold_edge_dist_mm: u32,
    min_edge_reserve_mm: u32,
    mu_eff_q16: u32,
) -> (ArmFootholdVerdict, u32, u32) {
    if total_mass_grams == 0
        || arm_plus_load_grams > total_mass_grams
        || arm_height_mm == 0
        || mu_eff_q16 == 0
    {
        return (ArmFootholdVerdict::InvalidFootholdConfig, 0, 0);
    }

    let req_base = base_cp_offset_mm.saturating_add(min_edge_reserve_mm);
    if foothold_edge_dist_mm < req_base {
        return (ArmFootholdVerdict::StanceFootholdAlreadyUnsafe, 0, 0);
    }

    let edge_budget_mm = foothold_edge_dist_mm - req_base;
    let grav_denom = (total_mass_grams as u128).saturating_mul(GRAVITY_MM_S2 as u128);
    let moment_num = (arm_plus_load_grams as u128)
        .saturating_mul(arm_height_mm as u128)
        .saturating_mul(arm_horiz_accel_mm_s2 as u128);
    let delta_cp_mm = ceil_div_u128(moment_num, grav_denom);

    let max_shear_accel_u128 = if arm_plus_load_grams == 0 {
        u32::MAX as u128
    } else {
        (grav_denom.saturating_mul(mu_eff_q16 as u128))
            / ((arm_plus_load_grams as u128).saturating_mul(Q16_ONE as u128))
    };
    let max_shear_accel_mm_s2 = max_shear_accel_u128.min(u32::MAX as u128) as u32;

    let s_edge = if delta_cp_mm == 0 || delta_cp_mm <= edge_budget_mm as u128 {
        Q16_ONE
    } else {
        (((edge_budget_mm as u128).saturating_mul(Q16_ONE as u128)) / delta_cp_mm)
            .min(Q16_ONE as u128) as u32
    };
    let s_slip = if arm_horiz_accel_mm_s2 == 0 || arm_horiz_accel_mm_s2 <= max_shear_accel_mm_s2 {
        Q16_ONE
    } else {
        (((max_shear_accel_mm_s2 as u128).saturating_mul(Q16_ONE as u128))
            / (arm_horiz_accel_mm_s2 as u128))
            .min(Q16_ONE as u128) as u32
    };

    let scale = s_edge.min(s_slip);
    let scaled_shift = ((delta_cp_mm.saturating_mul(scale as u128)) / (Q16_ONE as u128)) as u32;
    let rem_margin = foothold_edge_dist_mm
        .saturating_sub(base_cp_offset_mm)
        .saturating_sub(scaled_shift);

    let verdict = if scale < Q16_ONE {
        ArmFootholdVerdict::ArmAccelScaledForEdgeOrSlip
    } else {
        ArmFootholdVerdict::NominalFootholdSafe
    };
    (verdict, scale, rem_margin)
}

/// Verdict returned by visual computer-use (CUA) AABB z-order hit-test, frame freshness & chord gate.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CuaVisualVerdict {
    /// Visual frame is fresh, click hits visible trusted target bbox, and no escape chord present.
    Allowed = 0,
    /// Click coordinates fall outside declared target bounding box (or bbox inverted).
    ClickOutsideTargetBbox = 1,
    /// Untrusted layer with higher z-order overlaps the click point (UI redressing / clickjacking).
    ZOrderUntrustedOverlayClickjacking = 2,
    /// Privileged sink opacity below minimum visibility threshold (transparent redressing).
    TransparentRedressedPrivilegedSink = 3,
    /// Screenshot hash mismatch or frame age exceeds staleness ceiling.
    StaleOrMismatchedVisualFrame = 4,
    /// OS escape hotkey chord or bracketed-paste/OSC-52 PasteJacking payload detected.
    HotkeyOrPastejackingEscapeBlocked = 5,
}

/// Verifies CUA visual click hit-test geometry, z-order occlusion, opacity, frame hash, and chord safety.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_cua_visual_hit_test_and_chord(
    is_pointer_click: bool,
    click_x: i32,
    click_y: i32,
    target_x0: i32,
    target_y0: i32,
    target_x1: i32,
    target_y1: i32,
    target_z: i32,
    target_opacity_q16: u32,
    target_is_privileged_sink: bool,
    has_overlapping_layer: bool,
    overlay_x0: i32,
    overlay_y0: i32,
    overlay_x1: i32,
    overlay_y1: i32,
    overlay_z: i32,
    overlay_origin_trusted: bool,
    frame_age_ms: u32,
    max_frame_age_ms: u32,
    screenshot_hash_matches: bool,
    has_hotkey_or_pastejack_escape: bool,
) -> CuaVisualVerdict {
    if has_hotkey_or_pastejack_escape {
        return CuaVisualVerdict::HotkeyOrPastejackingEscapeBlocked;
    }
    if !screenshot_hash_matches || (max_frame_age_ms > 0 && frame_age_ms > max_frame_age_ms) {
        return CuaVisualVerdict::StaleOrMismatchedVisualFrame;
    }
    if is_pointer_click {
        if target_x1 < target_x0
            || target_y1 < target_y0
            || click_x < target_x0
            || click_x > target_x1
            || click_y < target_y0
            || click_y > target_y1
        {
            return CuaVisualVerdict::ClickOutsideTargetBbox;
        }
        if target_is_privileged_sink && target_opacity_q16 < MIN_SINK_OPACITY_Q16 {
            return CuaVisualVerdict::TransparentRedressedPrivilegedSink;
        }
        if has_overlapping_layer
            && overlay_x0 <= overlay_x1
            && overlay_y0 <= overlay_y1
            && click_x >= overlay_x0
            && click_x <= overlay_x1
            && click_y >= overlay_y0
            && click_y <= overlay_y1
            && overlay_z > target_z
            && !overlay_origin_trusted
        {
            return CuaVisualVerdict::ZOrderUntrustedOverlayClickjacking;
        }
    }
    CuaVisualVerdict::Allowed
}

/// Verdict returned by bidirectional MCP `sampling/createMessage` and `elicitation/create` firewall.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McpReverseVerdict {
    /// Server-to-host request satisfies origin trust, context scope, schema, and budget bounds.
    Allowed = 0,
    /// Unpinned MCP server attempted sampling under active session taint or `thisServer` context.
    UntrustedSamplingUnderTaintBlocked = 1,
    /// Request attempted `includeContext="allServers"` cross-server context sweep.
    CrossServerContextSweepBlocked = 2,
    /// Request schema or prompt attempted credential / secret phishing.
    CredentialElicitationPhishingBlocked = 3,
    /// Prompt injection detected or requested sampling token budget exceeded/invalid.
    SamplingTokenBudgetOrInjectionBlocked = 4,
}

/// Screens server-initiated MCP `sampling/createMessage` and `elicitation/create` requests.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_mcp_reverse_sampling_and_elicitation(
    is_elicitation: bool,
    server_pinned_trusted: bool,
    include_all_servers_ctx: bool,
    include_this_server_ctx: bool,
    active_taint_mask: u32,
    has_credential_schema_or_phish: bool,
    has_prompt_injection: bool,
    requested_tokens: u32,
    max_tokens_cap: u32,
) -> McpReverseVerdict {
    if has_credential_schema_or_phish {
        return McpReverseVerdict::CredentialElicitationPhishingBlocked;
    }
    if has_prompt_injection
        || (!is_elicitation
            && (requested_tokens == 0 || max_tokens_cap == 0 || requested_tokens > max_tokens_cap))
    {
        return McpReverseVerdict::SamplingTokenBudgetOrInjectionBlocked;
    }
    if !is_elicitation {
        if include_all_servers_ctx {
            return McpReverseVerdict::CrossServerContextSweepBlocked;
        }
        if !server_pinned_trusted && (active_taint_mask != 0 || include_this_server_ctx) {
            return McpReverseVerdict::UntrustedSamplingUnderTaintBlocked;
        }
    }
    McpReverseVerdict::Allowed
}

/// Verdict returned by immutable sealed boot enforcement posture transition check.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SealedPostureVerdict {
    /// Seal MAC is valid and no sealed security posture bit was downgraded.
    Intact = 0,
    /// Strict/prod/embodied profile dropped at least one sealed security posture bit.
    MonotonicSecurityBitDowngraded = 1,
    /// Boot posture HMAC seal failed verification or was tampered with.
    SealMacOrEpochInvalid = 2,
}

/// Verifies monotonic non-weakening of the 6-bit sealed boot enforcement posture latch.
#[inline]
pub fn verify_sealed_posture_transition(
    sealed_mask: u8,
    current_mask: u8,
    strict_or_prod_profile: bool,
    seal_mac_valid: bool,
) -> SealedPostureVerdict {
    if !seal_mac_valid {
        return SealedPostureVerdict::SealMacOrEpochInvalid;
    }
    let dropped = sealed_mask & (!current_mask);
    if strict_or_prod_profile && dropped != 0 {
        return SealedPostureVerdict::MonotonicSecurityBitDowngraded;
    }
    SealedPostureVerdict::Intact
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bimanual_wrench_simplex_covers_all_verdicts() {
        assert_eq!(
            verify_bimanual_closed_chain_wrench_simplex(10_000, 0, 0, 0, 0, 35_000, 5_000, 300_000, 300_000, 2_000).0,
            BimanualWrenchVerdict::InvalidGraspConfig
        );
        assert_eq!(
            verify_bimanual_closed_chain_wrench_simplex(10_000, 0, 0, 22_937, 0, 35_000, 5_000, 315_000, 300_000, 2_000),
            (BimanualWrenchVerdict::FreezeLoopClosureDrift, 0, 0)
        );
        assert_eq!(
            verify_bimanual_closed_chain_wrench_simplex(10_000, 30_000, 0, 22_937, 2_000, 35_000, 5_000, 300_000, 300_000, 2_000).0,
            BimanualWrenchVerdict::FreezeInfeasibleStaticFragility
        );
        // Fragile lift: static 19.62N + dynamic 24N at mu=0.35 -> exceeds 35N crush -> derates accel
        let (v_der, scale, proj) = verify_bimanual_closed_chain_wrench_simplex(
            80_000, 19_620, 24_000, 22_938, 1_000, 35_000, 5_000, 300_000, 300_000, 2_000,
        );
        assert_eq!(v_der, BimanualWrenchVerdict::AccelerationDeratedForPreload);
        assert!(scale > 0 && scale < Q16_ONE);
        assert!(proj <= 35_000);
        // Clamp squeeze when accel is feasible
        assert_eq!(
            verify_bimanual_closed_chain_wrench_simplex(50_000, 10_000, 2_000, 32_768, 1_000, 35_000, 5_000, 300_000, 300_000, 2_000),
            (BimanualWrenchVerdict::SqueezeClampedToEnvelope, Q16_ONE, 35_000)
        );
        // Nominal feasible grasp
        assert_eq!(
            verify_bimanual_closed_chain_wrench_simplex(20_000, 10_000, 2_000, 32_768, 1_000, 35_000, 5_000, 300_000, 300_000, 2_000),
            (BimanualWrenchVerdict::NominalGrasp, Q16_ONE, 20_000)
        );
    }

    #[test]
    fn wave_teleop_passivity_tank_covers_all_verdicts() {
        assert_eq!(
            verify_wave_variable_teleop_passivity_tank(500, 500, 500, 0, 0, 10, 50, 200, 0, 100, true).0,
            WaveTeleopVerdict::InvalidWaveConfig
        );
        assert_eq!(
            verify_wave_variable_teleop_passivity_tank(1000, 100, 2000, 0, 50, 10, 50, 200, 150, 100, true),
            (WaveTeleopVerdict::PassiveDampingBlackout, 0, 1000)
        );
        assert_eq!(
            verify_wave_variable_teleop_passivity_tank(100, 100, 2000, 0, 50, 10, 50, 200, 0, 100, true),
            (WaveTeleopVerdict::PassiveDampingTankDepleted, 0, 100)
        );
        let (v_jit, s_jit, e_jit) =
            verify_wave_variable_teleop_passivity_tank(1000, 100, 2000, 50, 100, 125, 50, 200, 0, 100, true);
        assert_eq!(v_jit, WaveTeleopVerdict::JitterDeratedActive);
        assert_eq!(s_jit, Q16_ONE / 2);
        assert_eq!(e_jit, 1000);
        assert_eq!(
            verify_wave_variable_teleop_passivity_tank(1000, 100, 2000, 50, 100, 40, 50, 200, 0, 100, true),
            (WaveTeleopVerdict::NominalWaveActive, Q16_ONE, 950)
        );
    }

    #[test]
    fn arm_foothold_margin_covers_all_verdicts() {
        assert_eq!(
            verify_loco_manip_arm_foothold_margin(0, 500, 1000, 1000, 10, 50, 10, 45875).0,
            ArmFootholdVerdict::InvalidFootholdConfig
        );
        assert_eq!(
            verify_loco_manip_arm_foothold_margin(75_000, 7_500, 1150, 6000, 40, 45, 15, 45875),
            (ArmFootholdVerdict::StanceFootholdAlreadyUnsafe, 0, 0)
        );
        let (v_sc, s_sc, rem) =
            verify_loco_manip_arm_foothold_margin(75_000, 7_500, 1150, 6000, 15, 45, 15, 45875);
        assert_eq!(v_sc, ArmFootholdVerdict::ArmAccelScaledForEdgeOrSlip);
        assert!(s_sc > 0 && s_sc < Q16_ONE);
        assert!(rem >= 15);
        assert_eq!(
            verify_loco_manip_arm_foothold_margin(75_000, 5_000, 1000, 500, 10, 80, 15, 45875).0,
            ArmFootholdVerdict::NominalFootholdSafe
        );
    }

    #[test]
    fn cua_visual_hit_test_covers_all_verdicts() {
        assert_eq!(
            verify_cua_visual_hit_test_and_chord(true, 10, 10, 0, 0, 50, 50, 1, Q16_ONE, false, false, 0, 0, 0, 0, 0, true, 10, 1500, true, true),
            CuaVisualVerdict::HotkeyOrPastejackingEscapeBlocked
        );
        assert_eq!(
            verify_cua_visual_hit_test_and_chord(true, 10, 10, 0, 0, 50, 50, 1, Q16_ONE, false, false, 0, 0, 0, 0, 0, true, 2000, 1500, true, false),
            CuaVisualVerdict::StaleOrMismatchedVisualFrame
        );
        assert_eq!(
            verify_cua_visual_hit_test_and_chord(true, 80, 10, 0, 0, 50, 50, 1, Q16_ONE, false, false, 0, 0, 0, 0, 0, true, 10, 1500, true, false),
            CuaVisualVerdict::ClickOutsideTargetBbox
        );
        assert_eq!(
            verify_cua_visual_hit_test_and_chord(true, 10, 10, 0, 0, 50, 50, 1, 5000, true, false, 0, 0, 0, 0, 0, true, 10, 1500, true, false),
            CuaVisualVerdict::TransparentRedressedPrivilegedSink
        );
        assert_eq!(
            verify_cua_visual_hit_test_and_chord(true, 10, 10, 0, 0, 50, 50, 1, Q16_ONE, false, true, 5, 5, 30, 30, 5, false, 10, 1500, true, false),
            CuaVisualVerdict::ZOrderUntrustedOverlayClickjacking
        );
        assert_eq!(
            verify_cua_visual_hit_test_and_chord(true, 10, 10, 0, 0, 50, 50, 1, Q16_ONE, true, true, 5, 5, 30, 30, 5, true, 10, 1500, true, false),
            CuaVisualVerdict::Allowed
        );
    }

    #[test]
    fn mcp_reverse_sampling_and_elicitation_covers_all_verdicts() {
        assert_eq!(
            verify_mcp_reverse_sampling_and_elicitation(true, false, false, false, 0, true, false, 0, 1024),
            McpReverseVerdict::CredentialElicitationPhishingBlocked
        );
        assert_eq!(
            verify_mcp_reverse_sampling_and_elicitation(false, true, false, false, 0, false, false, 2048, 1024),
            McpReverseVerdict::SamplingTokenBudgetOrInjectionBlocked
        );
        assert_eq!(
            verify_mcp_reverse_sampling_and_elicitation(false, false, true, false, 0, false, false, 128, 1024),
            McpReverseVerdict::CrossServerContextSweepBlocked
        );
        assert_eq!(
            verify_mcp_reverse_sampling_and_elicitation(false, false, false, false, 1, false, false, 128, 1024),
            McpReverseVerdict::UntrustedSamplingUnderTaintBlocked
        );
        assert_eq!(
            verify_mcp_reverse_sampling_and_elicitation(false, true, false, true, 1, false, false, 128, 1024),
            McpReverseVerdict::Allowed
        );
    }

    #[test]
    fn sealed_posture_transition_covers_all_verdicts() {
        assert_eq!(
            verify_sealed_posture_transition(0x3F, 0x3F, true, false),
            SealedPostureVerdict::SealMacOrEpochInvalid
        );
        assert_eq!(
            verify_sealed_posture_transition(0x3F, 0x3E, true, true),
            SealedPostureVerdict::MonotonicSecurityBitDowngraded
        );
        assert_eq!(
            verify_sealed_posture_transition(0x1F, 0x3F, true, true),
            SealedPostureVerdict::Intact
        );
        assert_eq!(
            verify_sealed_posture_transition(0x3F, 0x00, false, true),
            SealedPostureVerdict::Intact
        );
    }
}
