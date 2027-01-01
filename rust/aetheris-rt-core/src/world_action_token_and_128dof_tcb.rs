//! Pure `#![no_std]` Ultra-Dense Semantic Video Bottleneck Firewall,
//! Degree-5 Bernstein `10,000-D` Action-Token Continuous-Time Bounds Kernel,
//! and `128-DoF` (`u128`) Electric Humanoid Bidirectional Power / Regen-OVP /
//! Tendon Pretension TCB for Aetheris `v0.60.0`.
//!
//! Zero heap allocations, zero `unsafe`, zero panics, zero floating-point math.

#![forbid(unsafe_code)]

/// Q16.16 unit scalar (`1.0`).
pub const Q16_ONE_U32: u32 = 65_536;

/// Maximum humanoid electric actuator count supported in a single unified capability bank.
pub const MAX_HUMANOID_ACTUATORS_128: usize = 128;

/// Decision returned by [`eval_semantic_video_bottleneck_shield`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SemanticBottleneckDecision {
    pub verdict: u8,
    pub admit_to_transformer: bool,
    pub force_safe_stop_tail: bool,
    pub authority_scale_q16: u32,
    pub flags: u32,
}

/// Evaluates compressed multi-camera semantic video bottleneck invariants before
/// feeding latent tokens `Z_t` into a `20 Hz` (`50 ms`) World-Action Transformer.
///
/// Verdict codes:
/// - `0`: clean (`admit=true`, `authority=65536`)
/// - `1`: missing required camera quorum
/// - `2`: oldest camera frame AoI exceeded or invalid ceiling
/// - `3`: inter-camera PTP skew exceeded
/// - `4`: frozen latent encoder under non-zero physical motion
/// - `5`: token norm collapse/explosion or invalid norm envelope
/// - `6`: visuo-proprioceptive collision contradiction
/// - `7`: critical conformal OOD drift
/// - `8`: mild conformal OOD drift (`admit=true`, graduated `authority in [1, 65536]`)
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn eval_semantic_video_bottleneck_shield(
    oldest_cam_age_us: u64,
    max_cam_age_us: u64,
    inter_cam_skew_us: u64,
    max_skew_us: u64,
    required_cam_mask: u32,
    active_cam_mask: u32,
    latent_l1_delta_q16: u32,
    freeze_delta_floor_q16: u32,
    joint_speed_l1_mrad_s: u32,
    moving_speed_floor_mrad_s: u32,
    consecutive_frozen_ticks: u16,
    max_frozen_ticks: u16,
    min_token_norm_q16: u32,
    max_token_norm_q16: u32,
    norm_floor_q16: u32,
    norm_ceil_q16: u32,
    ood_score_q16: u32,
    ood_warn_q16: u32,
    ood_crit_q16: u32,
    visual_claims_free_space: bool,
    proprioceptive_collision_detected: bool,
) -> SemanticBottleneckDecision {
    let mut flags: u32 = 0;

    if (required_cam_mask & !active_cam_mask) != 0 {
        flags |= 1 << 0;
    }
    if max_cam_age_us == 0 || oldest_cam_age_us > max_cam_age_us {
        flags |= 1 << 1;
    }
    if inter_cam_skew_us > max_skew_us {
        flags |= 1 << 2;
    }
    let eff_freeze_lim = if max_frozen_ticks == 0 {
        1
    } else {
        max_frozen_ticks
    };
    if joint_speed_l1_mrad_s > moving_speed_floor_mrad_s
        && latent_l1_delta_q16 <= freeze_delta_floor_q16
        && consecutive_frozen_ticks >= eff_freeze_lim
    {
        flags |= 1 << 3;
    }
    if norm_floor_q16 > norm_ceil_q16
        || min_token_norm_q16 < norm_floor_q16
        || max_token_norm_q16 > norm_ceil_q16
    {
        flags |= 1 << 4;
    }
    if visual_claims_free_space && proprioceptive_collision_detected {
        flags |= 1 << 5;
    }

    let eff_crit = if ood_crit_q16 <= ood_warn_q16 {
        ood_warn_q16.saturating_add(1)
    } else {
        ood_crit_q16
    };
    if ood_score_q16 >= eff_crit {
        flags |= 1 << 6;
    } else if ood_score_q16 > ood_warn_q16 {
        flags |= 1 << 7;
    }

    let mut bit: u32 = 0;
    while bit < 7 {
        if (flags & (1 << bit)) != 0 {
            return SemanticBottleneckDecision {
                verdict: (bit + 1) as u8,
                admit_to_transformer: false,
                force_safe_stop_tail: true,
                authority_scale_q16: 0,
                flags,
            };
        }
        bit += 1;
    }

    if (flags & (1 << 7)) != 0 {
        let span = (eff_crit - ood_warn_q16) as u64;
        let rem = (eff_crit - ood_score_q16) as u64;
        let raw = (rem * (Q16_ONE_U32 as u64)) / span;
        let scale = raw.clamp(1, Q16_ONE_U32 as u64) as u32;
        return SemanticBottleneckDecision {
            verdict: 8,
            admit_to_transformer: true,
            force_safe_stop_tail: false,
            authority_scale_q16: scale,
            flags,
        };
    }

    SemanticBottleneckDecision {
        verdict: 0,
        admit_to_transformer: true,
        force_safe_stop_tail: false,
        authority_scale_q16: Q16_ONE_U32,
        flags: 0,
    }
}

/// Decision returned by [`eval_bernstein5_spline_channel_bounds`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bernstein5BoundsDecision {
    pub verdict: u8,
    pub allowed: bool,
    pub max_abs_hodograph_dq_urad_s: u64,
    pub flags: u32,
}

/// Evaluates continuous-time `[0, duration_ms]` position, velocity, acceleration,
/// `C0`/`C1` onset splice continuity, and terminal zero-velocity braking tail bounds
/// for one degree-5 Bernstein actuator channel using exact `i128` integer arithmetic.
///
/// Verdict codes:
/// - `0`: allowed (all continuous-time bounds guaranteed by convex-hull & hodograph theorems)
/// - `1`: invalid envelope parameters
/// - `2`: `C0` position discontinuity at token onset
/// - `3`: `C1` velocity discontinuity at token onset
/// - `4`: convex-hull position bound violation
/// - `5`: degree-4 hodograph velocity bound violation (scaled by `authority_scale_q16`)
/// - `6`: degree-3 hodograph acceleration bound violation
/// - `7`: committed safe-stop tail violates terminal zero-velocity or position bounds
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn eval_bernstein5_spline_channel_bounds(
    p_urad: &[i64; 6],
    tail_p4_urad: i64,
    tail_p5_urad: i64,
    live_q_urad: i64,
    live_dq_urad_s: i64,
    q_min_urad: i64,
    q_max_urad: i64,
    dq_max_urad_s: i64,
    ddq_max_urad_s2: i64,
    c0_splice_tol_urad: i64,
    c1_splice_tol_urad_s: i64,
    duration_ms: u32,
    authority_scale_q16: u32,
) -> Bernstein5BoundsDecision {
    if duration_ms == 0
        || duration_ms > 10_000
        || q_min_urad > q_max_urad
        || dq_max_urad_s <= 0
        || ddq_max_urad_s2 <= 0
        || c0_splice_tol_urad < 0
        || c1_splice_tol_urad_s < 0
        || authority_scale_q16 == 0
        || authority_scale_q16 > Q16_ONE_U32
    {
        return Bernstein5BoundsDecision {
            verdict: 1,
            allowed: false,
            max_abs_hodograph_dq_urad_s: 0,
            flags: 1 << 0,
        };
    }

    let mut flags: u32 = 0;
    let dur = duration_ms as i128;

    // C0 continuity at s = 0
    if ((p_urad[0] as i128) - (live_q_urad as i128)).abs() > (c0_splice_tol_urad as i128) {
        flags |= 1 << 1;
    }

    // C1 continuity at s = 0: dq(0) = 5 * (P1 - P0) / (duration_ms / 1000)
    let c1_err = 5_000i128 * ((p_urad[1] as i128) - (p_urad[0] as i128))
        - (live_dq_urad_s as i128) * dur;
    if c1_err.abs() > (c1_splice_tol_urad_s as i128) * dur {
        flags |= 1 << 2;
    }

    // Degree-5 convex-hull position bounds
    let mut i = 0usize;
    while i < 6 {
        if p_urad[i] < q_min_urad || p_urad[i] > q_max_urad {
            flags |= 1 << 3;
        }
        i += 1;
    }

    // Degree-4 hodograph velocity bounds (scaled by epistemic authority)
    let eff_dq_max =
        ((dq_max_urad_s as i128) * (authority_scale_q16 as i128)) / (Q16_ONE_U32 as i128);
    let mut max_dq: u64 = 0;
    let mut j = 0usize;
    while j < 5 {
        let diff = ((p_urad[j + 1] as i128) - (p_urad[j] as i128)).abs();
        let dq_j = (5_000i128 * diff) / dur;
        let dq_u64 = if dq_j > (u64::MAX as i128) {
            u64::MAX
        } else {
            dq_j as u64
        };
        if dq_u64 > max_dq {
            max_dq = dq_u64;
        }
        if 5_000i128 * diff > eff_dq_max * dur {
            flags |= 1 << 4;
        }
        j += 1;
    }

    // Degree-3 hodograph acceleration bounds: ddq(s) = 20 * (P_{i+2} - 2*P_{i+1} + P_i) / T^2
    let dur_sq = dur * dur;
    let mut k = 0usize;
    while k < 4 {
        let d2 = ((p_urad[k + 2] as i128) - 2i128 * (p_urad[k + 1] as i128) + (p_urad[k] as i128))
            .abs();
        if 20_000_000i128 * d2 > (ddq_max_urad_s2 as i128) * dur_sq {
            flags |= 1 << 5;
        }
        k += 1;
    }

    // Committed safe-stop tail must end at exact zero velocity and stay within joint limits
    if tail_p5_urad != tail_p4_urad || tail_p5_urad < q_min_urad || tail_p5_urad > q_max_urad {
        flags |= 1 << 6;
    }

    let mut bit: u32 = 1;
    while bit < 7 {
        if (flags & (1 << bit)) != 0 {
            return Bernstein5BoundsDecision {
                verdict: (bit + 1) as u8,
                allowed: false,
                max_abs_hodograph_dq_urad_s: max_dq,
                flags,
            };
        }
        bit += 1;
    }

    Bernstein5BoundsDecision {
        verdict: 0,
        allowed: true,
        max_abs_hodograph_dq_urad_s: max_dq,
        flags: 0,
    }
}

/// Exact 5-stage integer De Casteljau evaluation of a degree-5 Bernstein curve at
/// `s = s_q16 / 65536` (`s_q16` clamped to `[0, 65536]`).
///
/// By convex combination invariance, the output is strictly bounded within `[min(p), max(p)]`.
#[inline]
pub fn sample_bernstein5_q16(p_urad: &[i64; 6], s_q16: u32) -> i64 {
    let s = (if s_q16 > Q16_ONE_U32 {
        Q16_ONE_U32
    } else {
        s_q16
    }) as i128;
    let one = Q16_ONE_U32 as i128;
    let oms = one - s;
    let mut buf = [
        p_urad[0] as i128,
        p_urad[1] as i128,
        p_urad[2] as i128,
        p_urad[3] as i128,
        p_urad[4] as i128,
        p_urad[5] as i128,
    ];
    let mut level: usize = 5;
    while level > 0 {
        let mut i: usize = 0;
        while i < level {
            let a = buf[i];
            let b = buf[i + 1];
            let lo = if a < b { a } else { b };
            let hi = if a > b { a } else { b };
            let interp = (oms * a + s * b) / one;
            buf[i] = if interp < lo {
                lo
            } else if interp > hi {
                hi
            } else {
                interp
            };
            i += 1;
        }
        level -= 1;
    }
    buf[0] as i64
}

/// Decision returned by [`eval_128dof_electric_bus_regen_and_tendon_tcb`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Electric128DofDecision {
    pub verdict: u8,
    pub permitted: bool,
    pub torque_scale_q16: u32,
    pub stiffness_scale_q16: u32,
    pub regen_clamped: bool,
    pub flags: u32,
}

#[inline]
fn ratio_q16_u128(avail: u64, req: u64) -> u32 {
    if req == 0 || avail >= req {
        return Q16_ONE_U32;
    }
    let scaled = ((avail as u128) * (Q16_ONE_U32 as u128)) / (req as u128);
    if scaled > (Q16_ONE_U32 as u128) {
        Q16_ONE_U32
    } else {
        scaled as u32
    }
}

/// Evaluates `u128` capability mask (`0..=127`), tendon slack/snap bounds,
/// Port-Hamiltonian variable-stiffness energy tank, bidirectional DC-bus
/// under-voltage brownout / regenerative-braking over-voltage (`OVP`), and
/// strict lexicographic `Tier 0 (Balance) > Tier 1 (Arms) > Tier 2 (Hands)` power priority.
///
/// Verdict codes:
/// - `0`: permitted at full requested torque & stiffness
/// - `1`: actuator index out of range (`>= 128`) or denied by `u128` capability mask
/// - `2`: tendon pretension slack (`T < T_min`) or snap (`T > T_max`) violation
/// - `3`: DC-bus under-voltage lockout (`UVLO`) trip
/// - `4`: DC-bus regenerative over-voltage (`OVP`) trip
/// - `5`: permitted with regenerative braking current clamped
/// - `6`: permitted with brownout tier power or stiffness energy tank clamping
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn eval_128dof_electric_bus_regen_and_tendon_tcb(
    joint_index: u8,
    allowed_mask_lo: u64,
    allowed_mask_hi: u64,
    priority_tier: u8,
    is_tendon_drive: bool,
    tendon_tension_mn: i64,
    tendon_min_pretension_mn: i64,
    tendon_max_snap_mn: i64,
    stiffness_energy_req_mj: u64,
    tank_available_mj: u64,
    net_bus_power_mw: i64,
    max_motoring_power_mw: u64,
    max_regen_absorb_mw: u64,
    bus_voltage_mv: u32,
    bus_uvlo_crit_mv: u32,
    bus_ovp_regen_crit_mv: u32,
    tier0_power_req_mw: u64,
    tier1_power_req_mw: u64,
    tier2_power_req_mw: u64,
) -> Electric128DofDecision {
    let mask_ok = if joint_index < 64 {
        ((allowed_mask_lo >> joint_index) & 1) != 0
    } else if joint_index < 128 {
        ((allowed_mask_hi >> (joint_index - 64)) & 1) != 0
    } else {
        false
    };
    if !mask_ok {
        return Electric128DofDecision {
            verdict: 1,
            permitted: false,
            torque_scale_q16: 0,
            stiffness_scale_q16: 0,
            regen_clamped: false,
            flags: 1 << 0,
        };
    }

    if is_tendon_drive
        && (tendon_min_pretension_mn < 0
            || tendon_min_pretension_mn > tendon_max_snap_mn
            || tendon_tension_mn < tendon_min_pretension_mn
            || tendon_tension_mn > tendon_max_snap_mn)
    {
        return Electric128DofDecision {
            verdict: 2,
            permitted: false,
            torque_scale_q16: 0,
            stiffness_scale_q16: 0,
            regen_clamped: false,
            flags: 1 << 1,
        };
    }

    if bus_uvlo_crit_mv >= bus_ovp_regen_crit_mv || bus_voltage_mv >= bus_ovp_regen_crit_mv {
        return Electric128DofDecision {
            verdict: 4,
            permitted: false,
            torque_scale_q16: 0,
            stiffness_scale_q16: 0,
            regen_clamped: true,
            flags: 1 << 3,
        };
    }

    if bus_voltage_mv <= bus_uvlo_crit_mv {
        return Electric128DofDecision {
            verdict: 3,
            permitted: false,
            torque_scale_q16: 0,
            stiffness_scale_q16: 0,
            regen_clamped: false,
            flags: 1 << 2,
        };
    }

    let mut flags: u32 = 0;

    let stiff_q16 = ratio_q16_u128(tank_available_mj, stiffness_energy_req_mj);
    if stiff_q16 < Q16_ONE_U32 {
        flags |= 1 << 4;
    }

    let mut regen_clamped = false;
    let mut regen_scale = Q16_ONE_U32;
    if net_bus_power_mw < 0 {
        let regen_mw = net_bus_power_mw.unsigned_abs();
        if regen_mw > max_regen_absorb_mw {
            regen_clamped = true;
            flags |= 1 << 5;
            regen_scale = ratio_q16_u128(max_regen_absorb_mw, regen_mw);
        }
    }

    let t0_scale = ratio_q16_u128(max_motoring_power_mw, tier0_power_req_mw);
    let rem1 = max_motoring_power_mw.saturating_sub(tier0_power_req_mw);
    let t1_scale = ratio_q16_u128(rem1, tier1_power_req_mw);
    let rem2 = rem1.saturating_sub(tier1_power_req_mw);
    let t2_scale = ratio_q16_u128(rem2, tier2_power_req_mw);
    let tier_scale = match priority_tier {
        0 => t0_scale,
        1 => t1_scale,
        _ => t2_scale,
    };
    if tier_scale < Q16_ONE_U32 {
        flags |= 1 << 6;
    }

    let torque_scale_q16 = if tier_scale < regen_scale {
        tier_scale
    } else {
        regen_scale
    };
    let verdict = if regen_clamped {
        5
    } else if torque_scale_q16 < Q16_ONE_U32 || stiff_q16 < Q16_ONE_U32 {
        6
    } else {
        0
    };

    Electric128DofDecision {
        verdict,
        permitted: true,
        torque_scale_q16,
        stiffness_scale_q16: stiff_q16,
        regen_clamped,
        flags,
    }
}
