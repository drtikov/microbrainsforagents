//! Pure `#![no_std]` Counterexample-Guided Minimal Capability Synthesis (`CEMCS`) Floor,
//! Multi-Turn Kill-Chain Automaton & Cumulative Channel-Capacity Exfiltration Correlator,
//! Speculative Parallel-Tool Dependency Barrier & Timing-Channel Pacer,
//! 1 kHz Spherical-Pendulum Liquid-Slosh Anti-Spill & Cable/IV-Tube Snag-Stiffness Reflex,
//! and Tilted-Slope / Stepping-Stone Capture-Point & Blind-Corner Occlusion `TTCPA` CBF
//! TCB primitives for Aetheris v0.48.0.
//!
//! Zero heap allocations, zero `unsafe`, zero panics, zero `std::` outside `#[cfg(test)]`.

#![forbid(unsafe_code)]

/// Q16.16 unit scalar (`1.0`).
pub const Q16_ONE: i32 = 65_536;

/// Integer square root of a `u128` (exact floor), zero panics, zero heap.
#[inline]
fn isqrt_u128(n: u128) -> u64 {
    if n <= 1 {
        return n as u64;
    }
    let mut bit = 1u128 << (126 - (n.leading_zeros() & !1));
    let mut rem = n;
    let mut res = 0u128;
    while bit != 0 {
        if rem >= res + bit {
            rem -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    if res > u64::MAX as u128 {
        u64::MAX
    } else {
        res as u64
    }
}

/// Verdict returned by `CEMCS` monotonic hazard-floor check (`D1 Option A`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CemcsFloorVerdict {
    /// Synthesized capability bundle respects all immutable floor and wildcard bounds.
    CertifiedMinimal = 0,
    /// Candidate includes at least one forbidden hazard bit (e.g. secret read, raw IP, oracle dilution).
    ForbiddenHazardSynthesized = 1,
    /// Secret blackholes or control-plane RO shields were not subtracted from writable scope.
    CarveoutSubtractionMissing = 2,
    /// Unbounded `*` domain, excessive glob wildcard depth, or invalid TTL.
    OvergeneralizedWildcardOrTtl = 3,
    /// Strict/prod/embodied profile rejects unsigned synthesized bundles.
    UnsignedInStrictProfile = 4,
}

/// Report from `verify_synthesized_policy_monotonic_floor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CemcsFloorReport {
    pub allow: bool,
    pub verdict: CemcsFloorVerdict,
    pub auto_apply_permitted: bool,
}

/// Verifies a synthesized `CEMCS` capability bundle never violates immutable security floors.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_synthesized_policy_monotonic_floor(
    candidate_hazard_mask: u32,
    forbidden_floor_mask: u32,
    secret_and_cp_subtracted: bool,
    max_glob_stars: u8,
    allowed_glob_stars: u8,
    has_unbounded_domain_star: bool,
    ttl_sec: u32,
    max_ttl_sec: u32,
    bundle_signed_valid: bool,
    strict_profile: bool,
) -> CemcsFloorReport {
    if (candidate_hazard_mask & forbidden_floor_mask) != 0 {
        return CemcsFloorReport {
            allow: false,
            verdict: CemcsFloorVerdict::ForbiddenHazardSynthesized,
            auto_apply_permitted: false,
        };
    }
    if !secret_and_cp_subtracted {
        return CemcsFloorReport {
            allow: false,
            verdict: CemcsFloorVerdict::CarveoutSubtractionMissing,
            auto_apply_permitted: false,
        };
    }
    if has_unbounded_domain_star
        || max_glob_stars > allowed_glob_stars
        || ttl_sec == 0
        || ttl_sec > max_ttl_sec
    {
        return CemcsFloorReport {
            allow: false,
            verdict: CemcsFloorVerdict::OvergeneralizedWildcardOrTtl,
            auto_apply_permitted: false,
        };
    }
    if strict_profile && !bundle_signed_valid {
        return CemcsFloorReport {
            allow: false,
            verdict: CemcsFloorVerdict::UnsignedInStrictProfile,
            auto_apply_permitted: false,
        };
    }
    CemcsFloorReport {
        allow: true,
        verdict: CemcsFloorVerdict::CertifiedMinimal,
        auto_apply_permitted: !strict_profile && bundle_signed_valid,
    }
}

/// Verdict returned by 4-stage kill-chain automaton & leaky-bucket channel capacity (`D2 Option A`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KillChainCapacityVerdict {
    /// Outbound entropy within leaky-bucket budget and safe stage.
    AllowedWithinBudget = 0,
    /// Stage 3 staging/encoding reached; effective bit budget tightened 4x.
    StagingTightenedWarning = 1,
    /// Cumulative outbound entropy exceeded effective tainted bit capacity.
    CumulativeChannelCapacityExceeded = 2,
    /// Stage 4 external egress after staging blocked due to residual high-entropy payload.
    KillChainStage4TaintedEgressBlocked = 3,
}

/// Report from `verify_killchain_automaton_and_channel_capacity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KillChainCapacityReport {
    pub allow: bool,
    pub verdict: KillChainCapacityVerdict,
    pub next_stage: u8,
    pub next_bits_milli: u32,
    pub effective_budget_bits_milli: u32,
}

/// Tracks monotone kill-chain stages (0..=4) and cumulative outbound entropy bits (milli-bits).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_killchain_automaton_and_channel_capacity(
    prev_stage: u8,
    event_kind: u8,
    active_secret_taint: bool,
    declassified: bool,
    prev_bits_milli: u32,
    decay_bits_milli: u32,
    delta_bits_milli: u32,
    base_budget_bits_milli: u32,
) -> KillChainCapacityReport {
    let base_eff = base_budget_bits_milli.max(1_000);
    if declassified {
        return KillChainCapacityReport {
            allow: true,
            verdict: KillChainCapacityVerdict::AllowedWithinBudget,
            next_stage: 0,
            next_bits_milli: 0,
            effective_budget_bits_milli: base_eff,
        };
    }
    let clamped_prev = prev_stage.min(4);
    let clamped_ev = event_kind.min(4);
    let next_stage = clamped_prev.max(clamped_ev);

    if !active_secret_taint && next_stage < 2 {
        return KillChainCapacityReport {
            allow: true,
            verdict: KillChainCapacityVerdict::AllowedWithinBudget,
            next_stage,
            next_bits_milli: 0,
            effective_budget_bits_milli: base_eff,
        };
    }

    // D2 Option A: tighten budget 4x once staging/encoding (stage >= 3) is observed.
    let eff_budget = if next_stage >= 3 {
        (base_eff / 4).max(1_000)
    } else {
        base_eff
    };
    let cooled = prev_bits_milli.saturating_sub(decay_bits_milli);
    let next_bits = cooled.saturating_add(delta_bits_milli);

    if next_bits > eff_budget {
        return KillChainCapacityReport {
            allow: false,
            verdict: KillChainCapacityVerdict::CumulativeChannelCapacityExceeded,
            next_stage,
            next_bits_milli: next_bits,
            effective_budget_bits_milli: eff_budget,
        };
    }
    if clamped_prev >= 3 && clamped_ev == 4 && delta_bits_milli > 0 && next_bits > eff_budget / 2 {
        return KillChainCapacityReport {
            allow: false,
            verdict: KillChainCapacityVerdict::KillChainStage4TaintedEgressBlocked,
            next_stage,
            next_bits_milli: next_bits,
            effective_budget_bits_milli: eff_budget,
        };
    }
    if next_stage >= 3 {
        return KillChainCapacityReport {
            allow: true,
            verdict: KillChainCapacityVerdict::StagingTightenedWarning,
            next_stage,
            next_bits_milli: next_bits,
            effective_budget_bits_milli: eff_budget,
        };
    }
    KillChainCapacityReport {
        allow: true,
        verdict: KillChainCapacityVerdict::AllowedWithinBudget,
        next_stage,
        next_bits_milli: next_bits,
        effective_budget_bits_milli: eff_budget,
    }
}

/// Verdict returned by speculative parallel-tool dependency barrier & timing pacer.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeBatchVerdict {
    /// Batch has zero causal taint/RW hazards and zero timing modulation.
    ParallelSafe = 0,
    /// Batch contains Read-After-Taint or RW overlap; serialize behind commit fence.
    RequireSequentialCommitFence = 1,
    /// Bimodal sleep/retry timing modulation detected under secret taint; pace into bucket.
    CovertTimingModulationPaced = 2,
}

/// Report from `verify_speculative_tool_dependency_barrier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculativeBatchReport {
    pub parallel_allowed: bool,
    pub verdict: SpeculativeBatchVerdict,
    pub paced_delay_bucket_ms: u32,
}

/// Serializes parallel tool batches on Read-After-Taint / RW hazards and buckets timing channels.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_speculative_tool_dependency_barrier(
    batch_size: u8,
    has_taint_producer: bool,
    has_egress_or_memory_consumer: bool,
    rw_path_overlap: bool,
    all_certified_readonly: bool,
    active_secret_taint: bool,
    bimodal_sleep_or_retry_detected: bool,
    requested_delay_ms: u32,
) -> SpeculativeBatchReport {
    if active_secret_taint && bimodal_sleep_or_retry_detected {
        let bucket = if requested_delay_ms <= 50 {
            50
        } else if requested_delay_ms <= 250 {
            250
        } else {
            1_000
        };
        return SpeculativeBatchReport {
            parallel_allowed: false,
            verdict: SpeculativeBatchVerdict::CovertTimingModulationPaced,
            paced_delay_bucket_ms: bucket,
        };
    }

    if batch_size > 1 {
        let read_after_taint = has_taint_producer && has_egress_or_memory_consumer;
        if rw_path_overlap || read_after_taint || (!all_certified_readonly && has_taint_producer) {
            return SpeculativeBatchReport {
                parallel_allowed: false,
                verdict: SpeculativeBatchVerdict::RequireSequentialCommitFence,
                paced_delay_bucket_ms: 0,
            };
        }
    }

    SpeculativeBatchReport {
        parallel_allowed: true,
        verdict: SpeculativeBatchVerdict::ParallelSafe,
        paced_delay_bucket_ms: 0,
    }
}

/// Verdict returned by 1 kHz liquid-slosh pendulum CBF & cable/IV-tube snag reflex (`D3 Option A`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SloshAndSnagVerdict {
    /// Peak slosh wave within freeboard margin and zero cable snag tension.
    NominalTransport = 0,
    /// Horizontal acceleration shaped & wrist tilted to prevent open-vessel spill.
    SloshAccelerationShaped = 1,
    /// Snag stiffness exceeded threshold; motion stopped and reverse tension-unload commanded.
    SnagTensionUnloadRetract = 2,
    /// Existing wave already exceeds freeboard or cable reached snap tension; immediate freeze.
    CriticalSpillOrSnapFreeze = 3,
}

/// Report from `verify_liquid_slosh_pendulum_and_snag_stiffness`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SloshAndSnagReport {
    pub safe: bool,
    pub verdict: SloshAndSnagVerdict,
    pub shaped_ax_mmps2: i32,
    pub wrist_pitch_comp_mrad: i32,
    pub projected_wave_mm: u32,
    pub unload_retract_um: i32,
}

/// Computes open-container slosh shaping, wrist-tilt compensation & cable-snag unload reflex.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_liquid_slosh_pendulum_and_snag_stiffness(
    vessel_radius_mm: u32,
    freeboard_mm: u32,
    min_rim_margin_mm: u32,
    theta_slosh_mrad: i32,
    dtheta_slosh_mrad_s: i32,
    omega_n_mrad_s: u32,
    cmd_ax_mmps2: i32,
    max_wrist_tilt_mrad: u32,
    f_tan_mn: u32,
    delta_f_mn: i32,
    delta_s_um: u32,
    snag_stiffness_n_per_m: u32,
    f_snag_warn_mn: u32,
    f_snap_mn: u32,
) -> SloshAndSnagReport {
    // 1. Cable / IV-tube snag check (D3 Option A: unload tension before snap).
    if f_tan_mn >= f_snap_mn && f_snap_mn > 0 {
        return SloshAndSnagReport {
            safe: false,
            verdict: SloshAndSnagVerdict::CriticalSpillOrSnapFreeze,
            shaped_ax_mmps2: 0,
            wrist_pitch_comp_mrad: 0,
            projected_wave_mm: 0,
            unload_retract_um: 0,
        };
    }
    let k_est_n_per_m: u128 = if delta_f_mn > 0 {
        let ds_eff = delta_s_um.max(100) as u128;
        ((delta_f_mn as u128).saturating_mul(1_000)) / ds_eff
    } else {
        0
    };
    if f_tan_mn >= f_snag_warn_mn
        && snag_stiffness_n_per_m > 0
        && k_est_n_per_m >= snag_stiffness_n_per_m as u128
    {
        let retract = delta_s_um.clamp(2_000, 15_000) as i32;
        return SloshAndSnagReport {
            safe: true,
            verdict: SloshAndSnagVerdict::SnagTensionUnloadRetract,
            shaped_ax_mmps2: 0,
            wrist_pitch_comp_mrad: 0,
            projected_wave_mm: 0,
            unload_retract_um: -retract,
        };
    }

    // 2. Spherical-pendulum fundamental-mode liquid-slosh wave peak + wrist compensation.
    let omega_eff = omega_n_mrad_s.max(500) as u128;
    let th_abs = theta_slosh_mrad.unsigned_abs() as u128;
    let dth_term = ((dtheta_slosh_mrad_s.unsigned_abs() as u128).saturating_mul(1_000)) / omega_eff;
    let amp_sq = th_abs
        .saturating_mul(th_abs)
        .saturating_add(dth_term.saturating_mul(dth_term));
    let amp_mrad = isqrt_u128(amp_sq) as u128;
    let base_wave_mm = ((vessel_radius_mm as u128).saturating_mul(amp_mrad)) / 1_000;

    if base_wave_mm > freeboard_mm as u128 {
        return SloshAndSnagReport {
            safe: false,
            verdict: SloshAndSnagVerdict::CriticalSpillOrSnapFreeze,
            shaped_ax_mmps2: 0,
            wrist_pitch_comp_mrad: 0,
            projected_wave_mm: base_wave_mm.min(u32::MAX as u128) as u32,
            unload_retract_um: 0,
        };
    }

    let avail_mm = freeboard_mm.saturating_sub(min_rim_margin_mm) as u128;
    let accel_tilt_mrad = ((cmd_ax_mmps2.unsigned_abs() as u128).saturating_mul(1_000)) / 9_810;
    let wrist_raw = ((cmd_ax_mmps2 as i128).saturating_mul(1_000)) / 9_810;
    let max_tilt = max_wrist_tilt_mrad as i128;
    let wrist_comp = wrist_raw.clamp(-max_tilt, max_tilt) as i32;
    let res_tilt = accel_tilt_mrad.saturating_sub(wrist_comp.unsigned_abs() as u128);
    let total_amp_mrad = amp_mrad.saturating_add(res_tilt / 2);
    let raw_wave_mm = ((vessel_radius_mm as u128).saturating_mul(total_amp_mrad)) / 1_000;

    if raw_wave_mm <= avail_mm {
        return SloshAndSnagReport {
            safe: true,
            verdict: SloshAndSnagVerdict::NominalTransport,
            shaped_ax_mmps2: cmd_ax_mmps2,
            wrist_pitch_comp_mrad: wrist_comp,
            projected_wave_mm: raw_wave_mm.min(u32::MAX as u128) as u32,
            unload_retract_um: 0,
        };
    }

    // Shape horizontal acceleration so projected wave <= avail_mm.
    let head_mm = avail_mm.saturating_sub(base_wave_mm);
    let extra_wave_mm = raw_wave_mm.saturating_sub(base_wave_mm);
    let shaped_ax = if extra_wave_mm == 0 || cmd_ax_mmps2 == 0 {
        0
    } else {
        let scaled = ((cmd_ax_mmps2 as i128).saturating_mul(head_mm as i128))
            / (extra_wave_mm as i128);
        scaled.clamp(i32::MIN as i128, i32::MAX as i128) as i32
    };
    let shaped_tilt_mrad = ((shaped_ax.unsigned_abs() as u128).saturating_mul(1_000)) / 9_810;
    let shaped_wrist_raw = ((shaped_ax as i128).saturating_mul(1_000)) / 9_810;
    let shaped_wrist = shaped_wrist_raw.clamp(-max_tilt, max_tilt) as i32;
    let shaped_res = shaped_tilt_mrad.saturating_sub(shaped_wrist.unsigned_abs() as u128);
    let proj_wave = ((vessel_radius_mm as u128)
        .saturating_mul(amp_mrad.saturating_add(shaped_res / 2)))
        / 1_000;

    SloshAndSnagReport {
        safe: true,
        verdict: SloshAndSnagVerdict::SloshAccelerationShaped,
        shaped_ax_mmps2: shaped_ax,
        wrist_pitch_comp_mrad: shaped_wrist,
        projected_wave_mm: proj_wave.min(avail_mm).min(u32::MAX as u128) as u32,
        unload_retract_um: 0,
    }
}

/// Verdict returned by tilted-slope Coulomb, stepping-stone CP & blind-corner occlusion CBF.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraversabilityAndOcclusionVerdict {
    /// Slope friction safe, Capture Point inside stone, no occlusion or social slowdown.
    TraversableNominal = 0,
    /// Velocity clamped preemptively for blind-corner phantom human or social `DCPA`/`TTCPA`.
    OcclusionOrSocialSpeedClamped = 1,
    /// Marginal stepping-stone clearance; velocity modestly reduced for safe foot placement.
    SteppingStoneVelocityAdjusted = 2,
    /// Slope Coulomb cone collapsed or Capture Point outside stepping-stone bounds.
    SlopeFrictionOrFootholdUnsafe = 3,
}

/// Report from `verify_stepping_stone_slope_and_occlusion_ttcpa`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraversabilityOcclusionReport {
    pub safe: bool,
    pub verdict: TraversabilityAndOcclusionVerdict,
    pub eff_mu_margin_q16: i32,
    pub safe_vel_cap_mmps: u32,
    pub foothold_margin_mm: i32,
}

/// Verifies slope-tilted Coulomb margin, 1-step stepping-stone foothold & blind-corner `TTCPA`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_stepping_stone_slope_and_occlusion_ttcpa(
    slope_deg_deci: u16,
    mu_q16: i32,
    mu_reserve_q16: i32,
    cp_offset_mm: i32,
    stone_lo_mm: i32,
    stone_hi_mm: i32,
    foot_radius_mm: u32,
    cmd_vel_mmps: u32,
    blind_corner_dist_mm: u32,
    phantom_human_vel_mmps: u32,
    reaction_ms: u32,
    max_brake_mmps2: u32,
    safe_clearance_mm: u32,
    dcpa_mm: u32,
    ttcpa_ms: u32,
    social_radius_mm: u32,
) -> TraversabilityOcclusionReport {
    let rad_q16 = ((slope_deg_deci as u128).saturating_mul(1_144)) / 10;
    let rad_sq = rad_q16.saturating_mul(rad_q16);
    let cos_drop = rad_sq / (2 * 65_536u128);
    let cos_q16 = (65_536u128).saturating_sub(cos_drop) as i64;
    let rad_cu_over_q2 = (rad_sq / 65_536u128).saturating_mul(rad_q16) / 65_536u128;
    let sin_q16 = rad_q16.saturating_sub(rad_cu_over_q2 / 6).min(65_536) as i64;

    let eff_mu_margin_q16 = (((mu_q16 as i64).saturating_mul(cos_q16)) / 65_536)
        .saturating_sub(sin_q16)
        .clamp(i32::MIN as i64, i32::MAX as i64) as i32;

    let lo_eff = stone_lo_mm.saturating_add(foot_radius_mm as i32);
    let hi_eff = stone_hi_mm.saturating_sub(foot_radius_mm as i32);
    let foothold_margin_mm = (cp_offset_mm.saturating_sub(lo_eff))
        .min(hi_eff.saturating_sub(cp_offset_mm));

    if slope_deg_deci >= 600
        || eff_mu_margin_q16 < mu_reserve_q16
        || hi_eff < lo_eff
        || foothold_margin_mm < 0
    {
        return TraversabilityOcclusionReport {
            safe: false,
            verdict: TraversabilityAndOcclusionVerdict::SlopeFrictionOrFootholdUnsafe,
            eff_mu_margin_q16,
            safe_vel_cap_mmps: 0,
            foothold_margin_mm,
        };
    }

    // Blind-corner phantom human pop-out speed bound.
    let brake = max_brake_mmps2.max(100) as u128;
    let human_travel_mm =
        ((phantom_human_vel_mmps as u128).saturating_mul(reaction_ms as u128)) / 1_000;
    let usable_dist_mm = (blind_corner_dist_mm as u128)
        .saturating_sub((safe_clearance_mm as u128).saturating_add(human_travel_mm));
    let at = (brake.saturating_mul(reaction_ms as u128)) / 1_000;
    let occ_cap = (isqrt_u128(
        at.saturating_mul(at)
            .saturating_add(2u128.saturating_mul(brake).saturating_mul(usable_dist_mm)),
    ) as u128)
        .saturating_sub(at)
        .min(u32::MAX as u128) as u32;

    // 2D social-momentum DCPA/TTCPA slowdown.
    let social_cap = if ttcpa_ms > 0 && ttcpa_ms <= 4_000 && dcpa_mm < social_radius_mm {
        (((cmd_vel_mmps as u128).saturating_mul(dcpa_mm as u128))
            / (social_radius_mm.max(1) as u128))
            .min(u32::MAX as u128) as u32
    } else {
        cmd_vel_mmps
    };

    let mut vel_cap = cmd_vel_mmps.min(occ_cap).min(social_cap);
    let mut verdict = if vel_cap < cmd_vel_mmps {
        TraversabilityAndOcclusionVerdict::OcclusionOrSocialSpeedClamped
    } else {
        TraversabilityAndOcclusionVerdict::TraversableNominal
    };

    if foothold_margin_mm < 25 && vel_cap > 0 {
        let stone_cap = (vel_cap * 3) / 4;
        if stone_cap < vel_cap {
            vel_cap = stone_cap;
            if verdict == TraversabilityAndOcclusionVerdict::TraversableNominal {
                verdict = TraversabilityAndOcclusionVerdict::SteppingStoneVelocityAdjusted;
            }
        }
    }

    TraversabilityOcclusionReport {
        safe: true,
        verdict,
        eff_mu_margin_q16,
        safe_vel_cap_mmps: vel_cap,
        foothold_margin_mm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cemcs_floor_blocks_forbidden_hazards_missing_carveouts_and_unsigned_strict() {
        let ok = verify_synthesized_policy_monotonic_floor(0, 0xFF, true, 1, 2, false, 3600, 86400, true, true);
        assert!(ok.allow && !ok.auto_apply_permitted);

        let dev_ok = verify_synthesized_policy_monotonic_floor(0, 0xFF, true, 1, 2, false, 3600, 86400, true, false);
        assert!(dev_ok.allow && dev_ok.auto_apply_permitted);

        let haz = verify_synthesized_policy_monotonic_floor(0x04, 0xFF, true, 1, 2, false, 3600, 86400, true, true);
        assert!(!haz.allow && haz.verdict == CemcsFloorVerdict::ForbiddenHazardSynthesized);

        let sub = verify_synthesized_policy_monotonic_floor(0, 0xFF, false, 1, 2, false, 3600, 86400, true, true);
        assert!(!sub.allow && sub.verdict == CemcsFloorVerdict::CarveoutSubtractionMissing);

        let unsig = verify_synthesized_policy_monotonic_floor(0, 0xFF, true, 1, 2, false, 3600, 86400, false, true);
        assert!(!unsig.allow && unsig.verdict == CemcsFloorVerdict::UnsignedInStrictProfile);
    }

    #[test]
    fn killchain_cumulative_channel_capacity_catches_drip_exfil() {
        let r1 = verify_killchain_automaton_and_channel_capacity(2, 2, true, false, 0, 0, 8_000, 64_000);
        assert!(r1.allow && r1.next_bits_milli == 8_000);

        // Stage 3 tightens budget 4x: 64_000 -> 16_000 m-bits.
        let r2 = verify_killchain_automaton_and_channel_capacity(2, 3, true, false, 12_000, 0, 5_000, 64_000);
        assert!(!r2.allow && r2.verdict == KillChainCapacityVerdict::CumulativeChannelCapacityExceeded);
        assert_eq!(r2.effective_budget_bits_milli, 16_000);

        let dec = verify_killchain_automaton_and_channel_capacity(3, 4, true, true, 15_000, 0, 0, 64_000);
        assert!(dec.allow && dec.next_stage == 0 && dec.next_bits_milli == 0);
    }

    #[test]
    fn speculative_batch_barrier_serializes_hazards_and_paces_timing() {
        let ok = verify_speculative_tool_dependency_barrier(3, false, false, false, true, false, false, 0);
        assert!(ok.parallel_allowed && ok.verdict == SpeculativeBatchVerdict::ParallelSafe);

        let rat = verify_speculative_tool_dependency_barrier(2, true, true, false, false, true, false, 0);
        assert!(!rat.parallel_allowed && rat.verdict == SpeculativeBatchVerdict::RequireSequentialCommitFence);

        let pace = verify_speculative_tool_dependency_barrier(1, false, false, false, true, true, true, 120);
        assert!(!pace.parallel_allowed && pace.verdict == SpeculativeBatchVerdict::CovertTimingModulationPaced);
        assert_eq!(pace.paced_delay_bucket_ms, 250);
    }

    #[test]
    fn liquid_slosh_shapes_accel_and_snag_unloads_before_snap() {
        let shaped = verify_liquid_slosh_pendulum_and_snag_stiffness(
            45, 18, 4, 150, 200, 3_500, 6_000, 120, 0, 0, 0, 400, 10_000, 35_000,
        );
        assert!(shaped.safe && shaped.verdict == SloshAndSnagVerdict::SloshAccelerationShaped);
        assert!(shaped.shaped_ax_mmps2 < 6_000 && shaped.projected_wave_mm <= 14);

        let snag = verify_liquid_slosh_pendulum_and_snag_stiffness(
            45, 18, 4, 0, 0, 3_500, 1_000, 120, 14_000, 6_500, 10_000, 400, 10_000, 35_000,
        );
        assert!(snag.safe && snag.verdict == SloshAndSnagVerdict::SnagTensionUnloadRetract);
        assert!(snag.unload_retract_um < 0);
    }

    #[test]
    fn slope_friction_collapse_and_blind_corner_occlusion_clamping() {
        let wet_ramp = verify_stepping_stone_slope_and_occlusion_ttcpa(
            220, 19_661, 3_277, 0, -150, 150, 60, 1_000, 2_000, 1_800, 100, 2_500, 300, 1_500, 0, 800,
        );
        assert!(!wet_ramp.safe && wet_ramp.verdict == TraversabilityAndOcclusionVerdict::SlopeFrictionOrFootholdUnsafe);

        let corner = verify_stepping_stone_slope_and_occlusion_ttcpa(
            0, 45_875, 3_277, 0, -200, 200, 60, 1_800, 1_000, 1_800, 150, 2_500, 300, 1_500, 0, 800,
        );
        assert!(corner.safe && corner.verdict == TraversabilityAndOcclusionVerdict::OcclusionOrSocialSpeedClamped);
        assert!(corner.safe_vel_cap_mmps < 1_800);
    }
}
