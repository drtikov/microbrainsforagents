//! Pure `#![no_std]` Canonical Two-Segment Bernstein Certification,
//! 1-Step De Casteljau Subdivided Interval-Arithmetic `128-DoF` Bus Kernel,
//! Mid-Segment Local `C1` Emergency Brake, Typed Vector-Space Compatibility
//! Firewall, and Packed `10,240-bit` (`320 x u32`) HDC Hamming Kernel (`v0.61.0`).
//!
//! Zero heap allocations, zero `unsafe`, zero panics, zero floating-point math.

#![forbid(unsafe_code)]

use crate::world_action_token_and_128dof_tcb::{
    MAX_HUMANOID_ACTUATORS_128, Q16_ONE_U32,
};

/// Packed `10,240-bit` hypervector word count (`320 x u32`).
pub const HDC_PACKED_WORDS_320: usize = 320;

/// Decision returned by [`eval_two_segment_bernstein5_channel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TwoSegmentBernsteinDecision {
    pub verdict: u8,
    pub allowed: bool,
    pub max_abs_hodograph_dq_urad_s: u64,
    pub flags: u32,
}

/// Evaluates continuous-time position, velocity, acceleration, onset `C0`/`C1`,
/// active-to-tail `C0`/`C1` (and optional `C2`) join, terminal rest, torque, and
/// impedance gain bounds across BOTH the active segment `A[0..5]` (`active_duration_ms`)
/// AND the braking tail `B[0..5]` (`tail_duration_ms`).
///
/// Verdict codes:
/// - `0`: certified (`allowed = true`)
/// - `1`: invalid envelope parameters
/// - `2`: onset `C0` position discontinuity
/// - `3`: onset `C1` velocity discontinuity
/// - `4`: active or tail convex-hull position bound violation
/// - `5`: active or tail degree-4 hodograph velocity bound violation
/// - `6`: active or tail degree-3 hodograph acceleration bound violation
/// - `7`: terminal tail rest failure (`tail_p[4] != tail_p[5]`, or `tail_p[3] != tail_p[4]` for `C2`)
/// - `8`: active-to-tail `C0`/`C1` (or optional `C2`) join discontinuity
/// - `9`: torque or impedance gain (`Kp`/`Kd`) envelope violation
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn eval_two_segment_bernstein5_channel(
    active_p_urad: &[i64; 6],
    tail_p_urad: &[i64; 6],
    tau_ff_m_nm: &[i64; 6],
    kp_m_nm_rad: &[u64; 4],
    kd_m_nms_rad: &[u64; 4],
    live_q_urad: i64,
    live_dq_urad_s: i64,
    q_min_urad: i64,
    q_max_urad: i64,
    dq_max_urad_s: i64,
    ddq_max_urad_s2: i64,
    tau_max_m_nm: i64,
    kp_max_m_nm_rad: u64,
    kd_max_m_nms_rad: u64,
    c0_splice_tol_urad: i64,
    c1_splice_tol_urad_s: i64,
    join_c1_tol_urad_s: i64,
    active_duration_ms: u32,
    tail_duration_ms: u32,
    authority_scale_q16: u32,
    require_c2_join: bool,
) -> TwoSegmentBernsteinDecision {
    if active_duration_ms == 0
        || active_duration_ms > 10_000
        || tail_duration_ms == 0
        || tail_duration_ms > 10_000
        || q_min_urad > q_max_urad
        || dq_max_urad_s <= 0
        || ddq_max_urad_s2 <= 0
        || tau_max_m_nm <= 0
        || c0_splice_tol_urad < 0
        || c1_splice_tol_urad_s < 0
        || join_c1_tol_urad_s < 0
        || authority_scale_q16 == 0
        || authority_scale_q16 > Q16_ONE_U32
    {
        return TwoSegmentBernsteinDecision {
            verdict: 1,
            allowed: false,
            max_abs_hodograph_dq_urad_s: 0,
            flags: 1 << 0,
        };
    }

    let mut flags: u32 = 0;
    let d_act = active_duration_ms as i128;
    let d_tail = tail_duration_ms as i128;

    // Onset C0 at s = 0
    if ((active_p_urad[0] as i128) - (live_q_urad as i128)).abs() > (c0_splice_tol_urad as i128) {
        flags |= 1 << 1;
    }

    // Onset C1 at s = 0: dq(0) = 5000 * (A1 - A0) / D_a
    let c1_err = 5_000i128 * ((active_p_urad[1] as i128) - (active_p_urad[0] as i128))
        - (live_dq_urad_s as i128) * d_act;
    if c1_err.abs() > (c1_splice_tol_urad_s as i128) * d_act {
        flags |= 1 << 2;
    }

    // Convex-hull position bounds across ALL 6 active AND ALL 6 tail control points
    let mut i = 0usize;
    while i < 6 {
        if active_p_urad[i] < q_min_urad
            || active_p_urad[i] > q_max_urad
            || tail_p_urad[i] < q_min_urad
            || tail_p_urad[i] > q_max_urad
        {
            flags |= 1 << 3;
        }
        i += 1;
    }

    // Degree-4 hodograph velocity bounds (division-free cross-multiplication)
    let eff_dq_max = ((dq_max_urad_s as i128) * (authority_scale_q16 as i128)) >> 16;
    let mut max_dq_scaled: i128 = 0;
    let mut max_dq_dur: i128 = d_act;
    let mut j = 0usize;
    while j < 5 {
        let diff_a = ((active_p_urad[j + 1] as i128) - (active_p_urad[j] as i128)).abs();
        let num_a = 5_000i128 * diff_a;
        if num_a > eff_dq_max * d_act {
            flags |= 1 << 4;
        }
        if num_a * max_dq_dur > max_dq_scaled * d_act {
            max_dq_scaled = num_a;
            max_dq_dur = d_act;
        }

        let diff_b = ((tail_p_urad[j + 1] as i128) - (tail_p_urad[j] as i128)).abs();
        let num_b = 5_000i128 * diff_b;
        if num_b > eff_dq_max * d_tail {
            flags |= 1 << 4;
        }
        if num_b * max_dq_dur > max_dq_scaled * d_tail {
            max_dq_scaled = num_b;
            max_dq_dur = d_tail;
        }
        j += 1;
    }

    // Degree-3 hodograph acceleration bounds across both segments
    let d_act_sq = d_act * d_act;
    let d_tail_sq = d_tail * d_tail;
    let mut k = 0usize;
    while k < 4 {
        let d2_a = ((active_p_urad[k + 2] as i128) - 2i128 * (active_p_urad[k + 1] as i128)
            + (active_p_urad[k] as i128))
            .abs();
        if 20_000_000i128 * d2_a > (ddq_max_urad_s2 as i128) * d_act_sq {
            flags |= 1 << 5;
        }
        let d2_b = ((tail_p_urad[k + 2] as i128) - 2i128 * (tail_p_urad[k + 1] as i128)
            + (tail_p_urad[k] as i128))
            .abs();
        if 20_000_000i128 * d2_b > (ddq_max_urad_s2 as i128) * d_tail_sq {
            flags |= 1 << 5;
        }
        k += 1;
    }

    // Terminal rest invariants on braking tail
    if tail_p_urad[4] != tail_p_urad[5]
        || (require_c2_join && tail_p_urad[3] != tail_p_urad[4])
    {
        flags |= 1 << 6;
    }

    // Active-to-tail C0 and duration-scaled C1 (plus optional C2) join continuity
    if active_p_urad[5] != tail_p_urad[0] {
        flags |= 1 << 7;
    }
    let join_c1_lhs = 5_000i128
        * ((active_p_urad[5] as i128) - (active_p_urad[4] as i128))
        * d_tail;
    let join_c1_rhs = 5_000i128
        * ((tail_p_urad[1] as i128) - (tail_p_urad[0] as i128))
        * d_act;
    if (join_c1_lhs - join_c1_rhs).abs() > (join_c1_tol_urad_s as i128) * d_act * d_tail {
        flags |= 1 << 7;
    }
    if require_c2_join {
        let a_d2 = (active_p_urad[5] as i128) - 2i128 * (active_p_urad[4] as i128)
            + (active_p_urad[3] as i128);
        let b_d2 = (tail_p_urad[2] as i128) - 2i128 * (tail_p_urad[1] as i128)
            + (tail_p_urad[0] as i128);
        let c2_lhs = 20_000_000i128 * a_d2 * d_tail_sq;
        let c2_rhs = 20_000_000i128 * b_d2 * d_act_sq;
        // Tolerance: 100_000 urad/s^2 (0.1 rad/s^2) quantization slack on C2 join
        let c2_tol = 100_000i128 * d_act_sq * d_tail_sq;
        if (c2_lhs - c2_rhs).abs() > c2_tol {
            flags |= 1 << 7;
        }
    }

    // Torque and impedance gain knots envelope
    let mut m = 0usize;
    while m < 6 {
        let t_abs = (tau_ff_m_nm[m] as i128).abs();
        if t_abs > (tau_max_m_nm as i128) {
            flags |= 1 << 8;
        }
        m += 1;
    }
    let mut g = 0usize;
    while g < 4 {
        if kp_m_nm_rad[g] > kp_max_m_nm_rad || kd_m_nms_rad[g] > kd_max_m_nms_rad {
            flags |= 1 << 8;
        }
        g += 1;
    }

    let max_dq = if max_dq_dur > 0 {
        let v = max_dq_scaled / max_dq_dur;
        if v <= 0 {
            0u64
        } else if v > (u64::MAX as i128) {
            u64::MAX
        } else {
            v as u64
        }
    } else {
        0u64
    };

    let mut bit: u32 = 1;
    while bit < 9 {
        if (flags & (1 << bit)) != 0 {
            return TwoSegmentBernsteinDecision {
                verdict: (bit + 1) as u8,
                allowed: false,
                max_abs_hodograph_dq_urad_s: max_dq,
                flags,
            };
        }
        bit += 1;
    }

    TwoSegmentBernsteinDecision {
        verdict: 0,
        allowed: true,
        max_abs_hodograph_dq_urad_s: max_dq,
        flags: 0,
    }
}

/// Subdivided degree-5 Bernstein interval hulls: `((left_lo, left_hi), (right_lo, right_hi))`.
pub type Bernstein5SubdivisionHulls = (([i128; 6], [i128; 6]), ([i128; 6], [i128; 6]));

/// Exact 1-step De Casteljau midpoint subdivision of a degree-5 Bernstein curve at `s = 0.5`
/// with outward integer rounding (`lo` floored, `hi` ceiled) so `[left, right]` interval hulls
/// rigorously enclose the continuous polynomial on `[0, 0.5]` and `[0.5, 1.0]`.
#[inline]
pub fn subdivide_bernstein5_midpoint_interval(p: &[i64; 6]) -> Bernstein5SubdivisionHulls {
    let mut lo = [
        p[0] as i128,
        p[1] as i128,
        p[2] as i128,
        p[3] as i128,
        p[4] as i128,
        p[5] as i128,
    ];
    let mut hi = lo;

    let mut left_lo = [0i128; 6];
    let mut left_hi = [0i128; 6];
    let mut right_lo = [0i128; 6];
    let mut right_hi = [0i128; 6];

    left_lo[0] = lo[0];
    left_hi[0] = hi[0];
    right_lo[5] = lo[5];
    right_hi[5] = hi[5];

    let mut level: usize = 1;
    while level < 6 {
        let count = 6 - level;
        let mut idx = 0usize;
        while idx < count {
            let sum_lo = lo[idx] + lo[idx + 1];
            let sum_hi = hi[idx] + hi[idx + 1];
            // Arithmetic shift right by 1 floors for both negative and positive two's complement ints.
            lo[idx] = sum_lo >> 1;
            hi[idx] = (sum_hi + 1) >> 1;
            idx += 1;
        }
        left_lo[level] = lo[0];
        left_hi[level] = hi[0];
        right_lo[5 - level] = lo[count - 1];
        right_hi[5 - level] = hi[count - 1];
        level += 1;
    }

    ((left_lo, left_hi), (right_lo, right_hi))
}

#[inline]
fn min_i128(a: i128, b: i128) -> i128 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline]
fn max_i128(a: i128, b: i128) -> i128 {
    if a > b {
        a
    } else {
        b
    }
}

/// Evaluates interval upper bounds on motoring power (`mW`) and regenerative power
/// (`mW`, positive magnitude) over BOTH half-intervals `[0, 0.5]` and `[0.5, 1.0]`
/// of one degree-5 Bernstein segment, including feedback tracking margins and `I^2 R`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn eval_segment_power_interval_mw(
    p_urad: &[i64; 6],
    tau_m_nm: &[i64; 6],
    kp_max_m_nm_rad: u64,
    kd_max_m_nms_rad: u64,
    tracking_err_bound_urad: u64,
    vel_err_bound_urad_s: u64,
    winding_r_mohm: u64,
    kt_m_nm_per_a: u64,
    duration_ms: u32,
) -> ((u64, u64), (u64, u64), u64) {
    let ((p_l_lo, p_l_hi), (p_r_lo, p_r_hi)) = subdivide_bernstein5_midpoint_interval(p_urad);
    let ((t_l_lo, t_l_hi), (t_r_lo, t_r_hi)) = subdivide_bernstein5_midpoint_interval(tau_m_nm);

    let dur = if duration_ms == 0 {
        1i128
    } else {
        duration_ms as i128
    };
    let kt = if kt_m_nm_per_a == 0 {
        1i128
    } else {
        kt_m_nm_per_a as i128
    };
    let kt_sq = kt * kt;
    let r_mohm = winding_r_mohm as i128;

    // Feedback torque margin: (Kp [mNm/rad] * e_q [urad] + Kd [mNms/rad] * e_dq [urad/s]) / 1e6 -> mNm
    let fb_margin_m_nm = ((kp_max_m_nm_rad as u128) * (tracking_err_bound_urad as u128)
        + (kd_max_m_nms_rad as u128) * (vel_err_bound_urad_s as u128))
        .div_ceil(1_000_000u128) as i128;

    let mut peak_abs_tau_m_nm: i128 = 0;

    let eval_half = |pl: &[i128; 6],
                     ph: &[i128; 6],
                     tl: &[i128; 6],
                     th: &[i128; 6],
                     peak_tau: &mut i128|
     -> (u64, u64) {
        // Sub-segment lasts half of duration_ms: dq = 5 * (P_{i+1} - P_i) / (dur_s / 2) = 10000 * diff / dur_ms
        let mut dq_lo: i128 = i128::MAX;
        let mut dq_hi: i128 = i128::MIN;
        let mut i = 0usize;
        while i < 5 {
            let v_lo_num = 10_000i128 * (pl[i + 1] - ph[i]);
            let v_hi_num = 10_000i128 * (ph[i + 1] - pl[i]);
            let v_lo = v_lo_num / dur;
            let v_hi = (v_hi_num + dur - 1) / dur;
            dq_lo = min_i128(dq_lo, v_lo);
            dq_hi = max_i128(dq_hi, v_hi);
            i += 1;
        }

        let mut tau_lo: i128 = i128::MAX;
        let mut tau_hi: i128 = i128::MIN;
        let mut k = 0usize;
        while k < 6 {
            tau_lo = min_i128(tau_lo, tl[k]);
            tau_hi = max_i128(tau_hi, th[k]);
            k += 1;
        }
        tau_lo = tau_lo.saturating_sub(fb_margin_m_nm);
        tau_hi = tau_hi.saturating_add(fb_margin_m_nm);

        let max_abs_t = max_i128(tau_lo.abs(), tau_hi.abs());
        let min_abs_t = if tau_lo <= 0 && tau_hi >= 0 {
            0i128
        } else {
            min_i128(tau_lo.abs(), tau_hi.abs())
        };
        if max_abs_t > *peak_tau {
            *peak_tau = max_abs_t;
        }

        // Mechanical power corners in mW: tau [mNm] * dq [urad/s] / 1_000_000
        let c1 = tau_lo.saturating_mul(dq_lo);
        let c2 = tau_lo.saturating_mul(dq_hi);
        let c3 = tau_hi.saturating_mul(dq_lo);
        let c4 = tau_hi.saturating_mul(dq_hi);
        let p_mech_min_uw = min_i128(min_i128(c1, c2), min_i128(c3, c4));
        let p_mech_max_uw = max_i128(max_i128(c1, c2), max_i128(c3, c4));
        let p_mech_min_mw = p_mech_min_uw / 1_000_000i128;
        let p_mech_max_mw = (p_mech_max_uw + 999_999i128) / 1_000_000i128;

        // Resistive copper loss I^2 * R in mW: (tau_mNm^2 * R_mOhm) / kt_mNm_per_A^2 / 1000
        // Wait: (mNm / mNm/A)^2 * (mOhm) = A^2 * mOhm = mW directly!
        let p_cu_max_mw = if r_mohm > 0 {
            let num = (max_abs_t.saturating_mul(max_abs_t)).saturating_mul(r_mohm);
            (num + kt_sq - 1) / kt_sq
        } else {
            0i128
        };
        let p_cu_min_mw = if r_mohm > 0 {
            let num = (min_abs_t.saturating_mul(min_abs_t)).saturating_mul(r_mohm);
            num / kt_sq
        } else {
            0i128
        };

        let upper_total = p_mech_max_mw.saturating_add(p_cu_max_mw);
        let lower_total = p_mech_min_mw.saturating_add(p_cu_min_mw);
        let motoring_mw = if upper_total > 0 {
            upper_total as u64
        } else {
            0u64
        };
        let regen_mw = if lower_total < 0 {
            lower_total.unsigned_abs() as u64
        } else {
            0u64
        };
        (motoring_mw, regen_mw)
    };

    let left_pr = eval_half(&p_l_lo, &p_l_hi, &t_l_lo, &t_l_hi, &mut peak_abs_tau_m_nm);
    let right_pr = eval_half(&p_r_lo, &p_r_hi, &t_r_lo, &t_r_hi, &mut peak_abs_tau_m_nm);
    let peak_tau_u64 = if peak_abs_tau_m_nm > (u64::MAX as i128) {
        u64::MAX
    } else {
        peak_abs_tau_m_nm.max(0) as u64
    };
    (left_pr, right_pr, peak_tau_u64)
}

/// C-ABI `repr(C)` canonical quantized per-joint command payload for `APFX v4` (`26` controls + limits).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalJointCmdV4 {
    pub joint_index: u8,
    pub priority_tier: u8,
    pub is_tendon_drive: u8,
    pub require_c2_join: u8,
    pub _pad: u32,
    pub active_p_urad: [i64; 6],
    pub tail_p_urad: [i64; 6],
    pub tau_ff_m_nm: [i64; 6],
    pub kp_m_nm_rad: [u64; 4],
    pub kd_m_nms_rad: [u64; 4],
    pub live_q_urad: i64,
    pub live_dq_urad_s: i64,
    pub q_min_urad: i64,
    pub q_max_urad: i64,
    pub dq_max_urad_s: i64,
    pub ddq_max_urad_s2: i64,
    pub tau_max_m_nm: i64,
    pub kp_max_m_nm_rad: u64,
    pub kd_max_m_nms_rad: u64,
    pub tendon_tension_mn: i64,
    pub winding_r_mohm: u64,
    pub kt_m_nm_per_a: u64,
}

/// Decision returned by [`eval_canonical_128dof_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchCanonicalDecision {
    pub verdict: u8,
    pub permitted: bool,
    pub needs_derate: bool,
    pub failed_joint_index: u8,
    pub tier_torque_scale_q16: [u32; 3],
    pub stiffness_scale_q16: u32,
    pub peak_motoring_mw: u64,
    pub peak_regen_mw: u64,
    pub regen_clamped: bool,
    pub flags: u32,
}

#[inline]
fn ratio_q16(avail: u64, req: u64) -> u32 {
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

/// Evaluates an entire `1..=128`-actuator `CanonicalJointCmdV4` batch in a single zero-heap pass:
/// two-segment Bernstein certification + 4-subinterval continuous bus power/regen-OVP/tendon envelope.
///
/// Verdict codes:
/// - `0`: certified (`permitted = true`, check `needs_derate` for bounded 1-pass scale & recheck)
/// - `1..=9`: two-segment channel violation (see [`eval_two_segment_bernstein5_channel`])
/// - `10`: invalid batch size (`0` or `> 128`) or invalid bus/tendon parameters
/// - `11`: joint capability mask denied (`u128`)
/// - `12`: tendon slack or snap ceiling violation
/// - `13`: DC bus UVLO / Regen-OVP critical cutoff
/// - `14`: zero power budget allocated to a demanding tier
#[allow(clippy::too_many_arguments)]
pub fn eval_canonical_128dof_batch(
    joints: &[CanonicalJointCmdV4],
    allowed_mask_lo: u64,
    allowed_mask_hi: u64,
    c0_splice_tol_urad: i64,
    c1_splice_tol_urad_s: i64,
    join_c1_tol_urad_s: i64,
    active_duration_ms: u32,
    tail_duration_ms: u32,
    authority_scale_q16: u32,
    tracking_err_bound_urad: u64,
    vel_err_bound_urad_s: u64,
    tendon_min_pretension_mn: i64,
    tendon_max_snap_mn: i64,
    stiffness_energy_req_mj: u64,
    tank_available_mj: u64,
    max_motoring_power_mw: u64,
    max_regen_absorb_mw: u64,
    bus_voltage_mv: u32,
    bus_uvlo_crit_mv: u32,
    bus_ovp_regen_crit_mv: u32,
) -> BatchCanonicalDecision {
    let n = joints.len();
    if n == 0
        || n > MAX_HUMANOID_ACTUATORS_128
        || tendon_min_pretension_mn < 0
        || tendon_max_snap_mn <= tendon_min_pretension_mn
        || bus_uvlo_crit_mv >= bus_ovp_regen_crit_mv
        || max_motoring_power_mw == 0
    {
        return BatchCanonicalDecision {
            verdict: 10,
            permitted: false,
            needs_derate: false,
            failed_joint_index: 255,
            tier_torque_scale_q16: [0; 3],
            stiffness_scale_q16: 0,
            peak_motoring_mw: 0,
            peak_regen_mw: 0,
            regen_clamped: false,
            flags: 1 << 10,
        };
    }

    if bus_voltage_mv <= bus_uvlo_crit_mv || bus_voltage_mv >= bus_ovp_regen_crit_mv {
        return BatchCanonicalDecision {
            verdict: 13,
            permitted: false,
            needs_derate: false,
            failed_joint_index: 255,
            tier_torque_scale_q16: [0; 3],
            stiffness_scale_q16: 0,
            peak_motoring_mw: 0,
            peak_regen_mw: 0,
            regen_clamped: bus_voltage_mv >= bus_ovp_regen_crit_mv,
            flags: 1 << 13,
        };
    }

    let allowed_mask: u128 = (allowed_mask_lo as u128) | ((allowed_mask_hi as u128) << 64);

    // 4 sub-intervals: [act_L, act_R, tail_L, tail_R] x 3 tiers
    let mut tier_mot_sub = [[0u64; 3]; 4];
    let mut regen_sub = [0u64; 4];
    let zero_tau = [0i64; 6];

    let mut idx = 0usize;
    while idx < n {
        let jc = &joints[idx];
        if (jc.joint_index as usize) >= MAX_HUMANOID_ACTUATORS_128
            || ((allowed_mask >> (jc.joint_index as u32)) & 1u128) == 0
        {
            return BatchCanonicalDecision {
                verdict: 11,
                permitted: false,
                needs_derate: false,
                failed_joint_index: jc.joint_index,
                tier_torque_scale_q16: [0; 3],
                stiffness_scale_q16: 0,
                peak_motoring_mw: 0,
                peak_regen_mw: 0,
                regen_clamped: false,
                flags: 1 << 11,
            };
        }

        if jc.is_tendon_drive != 0
            && (jc.tendon_tension_mn < tendon_min_pretension_mn
                || jc.tendon_tension_mn > tendon_max_snap_mn)
        {
            return BatchCanonicalDecision {
                verdict: 12,
                permitted: false,
                needs_derate: false,
                failed_joint_index: jc.joint_index,
                tier_torque_scale_q16: [0; 3],
                stiffness_scale_q16: 0,
                peak_motoring_mw: 0,
                peak_regen_mw: 0,
                regen_clamped: false,
                flags: 1 << 12,
            };
        }

        let ch_dec = eval_two_segment_bernstein5_channel(
            &jc.active_p_urad,
            &jc.tail_p_urad,
            &jc.tau_ff_m_nm,
            &jc.kp_m_nm_rad,
            &jc.kd_m_nms_rad,
            jc.live_q_urad,
            jc.live_dq_urad_s,
            jc.q_min_urad,
            jc.q_max_urad,
            jc.dq_max_urad_s,
            jc.ddq_max_urad_s2,
            jc.tau_max_m_nm,
            jc.kp_max_m_nm_rad,
            jc.kd_max_m_nms_rad,
            c0_splice_tol_urad,
            c1_splice_tol_urad_s,
            join_c1_tol_urad_s,
            active_duration_ms,
            tail_duration_ms,
            authority_scale_q16,
            jc.require_c2_join != 0,
        );
        if !ch_dec.allowed {
            return BatchCanonicalDecision {
                verdict: ch_dec.verdict,
                permitted: false,
                needs_derate: false,
                failed_joint_index: jc.joint_index,
                tier_torque_scale_q16: [0; 3],
                stiffness_scale_q16: 0,
                peak_motoring_mw: 0,
                peak_regen_mw: 0,
                regen_clamped: false,
                flags: ch_dec.flags,
            };
        }

        let kp_peak = max_u64_4(&jc.kp_m_nm_rad);
        let kd_peak = max_u64_4(&jc.kd_m_nms_rad);
        let (act_l, act_r, _) = eval_segment_power_interval_mw(
            &jc.active_p_urad,
            &jc.tau_ff_m_nm,
            kp_peak,
            kd_peak,
            tracking_err_bound_urad,
            vel_err_bound_urad_s,
            jc.winding_r_mohm,
            jc.kt_m_nm_per_a,
            active_duration_ms,
        );
        let (tail_l, tail_r, _) = eval_segment_power_interval_mw(
            &jc.tail_p_urad,
            &zero_tau,
            kp_peak,
            kd_peak,
            tracking_err_bound_urad,
            vel_err_bound_urad_s,
            jc.winding_r_mohm,
            jc.kt_m_nm_per_a,
            tail_duration_ms,
        );

        let tr = if jc.priority_tier > 2 {
            2usize
        } else {
            jc.priority_tier as usize
        };
        tier_mot_sub[0][tr] = tier_mot_sub[0][tr].saturating_add(act_l.0);
        tier_mot_sub[1][tr] = tier_mot_sub[1][tr].saturating_add(act_r.0);
        tier_mot_sub[2][tr] = tier_mot_sub[2][tr].saturating_add(tail_l.0);
        tier_mot_sub[3][tr] = tier_mot_sub[3][tr].saturating_add(tail_r.0);

        regen_sub[0] = regen_sub[0].saturating_add(act_l.1);
        regen_sub[1] = regen_sub[1].saturating_add(act_r.1);
        regen_sub[2] = regen_sub[2].saturating_add(tail_l.1);
        regen_sub[3] = regen_sub[3].saturating_add(tail_r.1);

        idx += 1;
    }

    let mut tier_scales = [Q16_ONE_U32; 3];
    let mut peak_motoring_mw: u64 = 0;
    let mut peak_regen_mw: u64 = 0;
    let mut regen_clamped = false;

    let mut s = 0usize;
    while s < 4 {
        let p0 = tier_mot_sub[s][0];
        let p1 = tier_mot_sub[s][1];
        let p2 = tier_mot_sub[s][2];
        let tot = p0.saturating_add(p1).saturating_add(p2);
        if tot > peak_motoring_mw {
            peak_motoring_mw = tot;
        }
        if regen_sub[s] > peak_regen_mw {
            peak_regen_mw = regen_sub[s];
        }

        let sc0 = ratio_q16(max_motoring_power_mw, p0);
        let rem1 = max_motoring_power_mw.saturating_sub(p0);
        let sc1 = if p1 == 0 {
            Q16_ONE_U32
        } else {
            ratio_q16(rem1, p1)
        };
        let rem2 = rem1.saturating_sub(p1);
        let sc2 = if p2 == 0 {
            Q16_ONE_U32
        } else {
            ratio_q16(rem2, p2)
        };
        if sc0 < tier_scales[0] {
            tier_scales[0] = sc0;
        }
        if sc1 < tier_scales[1] {
            tier_scales[1] = sc1;
        }
        if sc2 < tier_scales[2] {
            tier_scales[2] = sc2;
        }
        s += 1;
    }

    if peak_regen_mw > max_regen_absorb_mw {
        regen_clamped = true;
        let reg_sc = ratio_q16(max_regen_absorb_mw, peak_regen_mw);
        let mut t = 0usize;
        while t < 3 {
            if reg_sc < tier_scales[t] {
                tier_scales[t] = reg_sc;
            }
            t += 1;
        }
    }

    let stiffness_scale = if stiffness_energy_req_mj > tank_available_mj {
        ratio_q16(tank_available_mj, stiffness_energy_req_mj)
    } else {
        Q16_ONE_U32
    };

    let needs_derate = tier_scales[0] < Q16_ONE_U32
        || tier_scales[1] < Q16_ONE_U32
        || tier_scales[2] < Q16_ONE_U32
        || stiffness_scale < Q16_ONE_U32
        || regen_clamped;

    // Hard deny if any demanding tier got clamped all the way to 0 power authority
    if (tier_scales[0] == 0 && (tier_mot_sub[0][0] > 0 || tier_mot_sub[1][0] > 0))
        || (tier_scales[1] == 0 && (tier_mot_sub[0][1] > 0 || tier_mot_sub[1][1] > 0))
        || (tier_scales[2] == 0 && (tier_mot_sub[0][2] > 0 || tier_mot_sub[1][2] > 0))
    {
        return BatchCanonicalDecision {
            verdict: 14,
            permitted: false,
            needs_derate: true,
            failed_joint_index: 255,
            tier_torque_scale_q16: tier_scales,
            stiffness_scale_q16: stiffness_scale,
            peak_motoring_mw,
            peak_regen_mw,
            regen_clamped,
            flags: 1 << 14,
        };
    }

    BatchCanonicalDecision {
        verdict: 0,
        permitted: true,
        needs_derate,
        failed_joint_index: 255,
        tier_torque_scale_q16: tier_scales,
        stiffness_scale_q16: stiffness_scale,
        peak_motoring_mw,
        peak_regen_mw,
        regen_clamped,
        flags: if needs_derate { 1 << 15 } else { 0 },
    }
}

#[inline]
fn max_u64_4(a: &[u64; 4]) -> u64 {
    let m01 = if a[0] > a[1] { a[0] } else { a[1] };
    let m23 = if a[2] > a[3] { a[2] } else { a[3] };
    if m01 > m23 {
        m01
    } else {
        m23
    }
}

/// Synthesizes one local `C1`-continuous emergency brake step anchored directly at
/// measured `(q_meas_urad, dq_meas_urad_s)` on mid-segment revocation/fault (`0 < t < D_a`),
/// guaranteeing no teleportation toward a distant future tail anchor `active_p[5]`.
#[inline]
pub fn eval_local_c1_emergency_brake_step(
    q_meas_urad: i64,
    dq_meas_urad_s: i64,
    q_min_urad: i64,
    q_max_urad: i64,
    a_brake_max_urad_s2: i64,
    dt_us: u32,
) -> (i64, i64) {
    let q_clamped = if q_meas_urad < q_min_urad {
        q_min_urad
    } else if q_meas_urad > q_max_urad {
        q_max_urad
    } else {
        q_meas_urad
    };
    if a_brake_max_urad_s2 <= 0 || dt_us == 0 {
        return (q_clamped, 0);
    }
    let dt = dt_us as i128;
    let dv_max = ((a_brake_max_urad_s2 as i128) * dt) / 1_000_000i128;
    let dq = dq_meas_urad_s as i128;
    let dq_next = if dq > 0 {
        max_i128(0, dq - dv_max)
    } else if dq < 0 {
        min_i128(0, dq + dv_max)
    } else {
        0
    };
    let disp = ((dq + dq_next) * dt) / 2_000_000i128;
    let q_next_raw = (q_clamped as i128).saturating_add(disp);
    let q_next = min_i128(q_max_urad as i128, max_i128(q_min_urad as i128, q_next_raw)) as i64;
    let dq_final = if (q_next == q_min_urad && dq_next < 0)
        || (q_next == q_max_urad && dq_next > 0)
    {
        0
    } else {
        dq_next as i64
    };
    (q_next, dq_final)
}

/// `#![no_std]` Tier-0 Vector-Space Compatibility & Authority Firewall (`vector-space-contract/1`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn eval_vector_space_compatibility(
    lhs_tag: u32,
    rhs_tag: u32,
    lhs_dim: u32,
    rhs_dim: u32,
    lhs_rev: u32,
    rhs_rev: u32,
    algebra_kind_code: u8,
    op_code: u8,
    authority_class_code: u8,
    require_control_authority: bool,
) -> (u8, bool) {
    if lhs_dim == 0 || rhs_dim == 0 || lhs_rev == 0 || rhs_rev == 0 || algebra_kind_code > 5 {
        return (1, false);
    }
    if require_control_authority && (authority_class_code != 2 || algebra_kind_code != 0) {
        return (5, false);
    }
    if lhs_tag != rhs_tag || lhs_rev != rhs_rev {
        return (2, false);
    }
    if lhs_dim != rhs_dim {
        return (3, false);
    }
    let op_ok = match algebra_kind_code {
        0 => matches!(op_code, 0..=4),
        1 => matches!(op_code, 10..=13),
        2 => matches!(op_code, 20..=22),
        3 => matches!(op_code, 30..=32 | 50),
        4 => matches!(op_code, 40..=42 | 50),
        5 => matches!(op_code, 50 | 51),
        _ => false,
    };
    if !op_ok {
        return (4, false);
    }
    (0, true)
}

/// Exact `#![no_std]` `10,240-bit` (`320 x u32`) XOR + `POPCNT` Hamming distance (`0..=10_240`).
#[inline]
pub fn eval_packed_hdc_320u32_hamming(
    lhs: &[u32; HDC_PACKED_WORDS_320],
    rhs: &[u32; HDC_PACKED_WORDS_320],
) -> u32 {
    let mut dist: u32 = 0;
    let mut i = 0usize;
    while i < HDC_PACKED_WORDS_320 {
        dist += (lhs[i] ^ rhs[i]).count_ones();
        i += 1;
    }
    dist
}
