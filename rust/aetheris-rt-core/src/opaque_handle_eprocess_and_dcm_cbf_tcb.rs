//! Pure `#![no_std]` `v0.62.0` Real-Time Security & Cyber-Physical Viability TCB:
//!
//! 1. **CaMeL-FIDES Dual-Lattice Opaque Handle Flow Control (`Biba × Bell-LaPadula`)**
//! 2. **Split-Anchor Contamination-Free Multi-Channel Conformal E-Process (Fixed-Point Ville)**
//! 3. **2D Convex Support-Polygon Capture-Point (`DCM / \xi`) Viability Geometry**
//! 4. **Lipschitz-Certified Latent World-Model Control Barrier Function (`Q16.16`)**
//! 5. **Counterfactual Memory Consolidation Verdict Non-Weakening Gate**
//!
//! Zero heap allocations, zero floating-point operations, `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub const MICRO_WEALTH_ONE: u64 = 1_000_000;
pub const MICRO_WEALTH_CAP: u64 = 1_000_000_000_000_000;
pub const Q16_ONE_U32: u32 = 65_536;
pub const MAX_EPROCESS_ANCHORS: usize = 256;
pub const MAX_EPROCESS_CHANNELS: usize = 8;
pub const MAX_SUPPORT_POLY_VERTS: usize = 8;

/// Deterministic integer floor square root for `u128` without floating-point arithmetic.
#[inline]
pub const fn isqrt_u128(n: u128) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x as u64;
        }
        x = next;
    }
}

/// Strictly monotone non-decreasing fixed-point `log2(x)` in `Q16.16` for `x >= 1`.
#[inline]
pub const fn ilog2_q16(x: u64) -> u32 {
    if x <= 1 {
        return 0;
    }
    let b = 63 - x.leading_zeros();
    let base = 1u64 << b;
    let frac = (((x - base) as u128) << 16) / (base as u128);
    (b << 16) + (frac as u32)
}

/// Decision returned by [`eval_dual_lattice_handle_flow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualLatticeFlowDecision {
    pub verdict: u8,
    pub permitted: bool,
}

/// Evaluates `Biba × Bell-LaPadula` dual-lattice capability flow for an opaque `$AETH_VH` handle.
///
/// Verdict codes:
/// - `0`: permitted (`permitted = true`)
/// - `1`: invalid lattice level (`> 3`) or empty `target_server_bit`
/// - `2`: handle expired (`now_ns > expiry_ns`)
/// - `3`: unauthorized target server bitmask or RFC 6454 origin pin mismatch
/// - `4`: Bell-LaPadula confidentiality violation (`conf_level > sink_max_conf`)
/// - `5`: Biba integrity violation (`integ_level < sink_min_integ && !has_sanitizer_receipt`)
#[allow(clippy::too_many_arguments)]
#[inline]
pub const fn eval_dual_lattice_handle_flow(
    conf_level: u8,
    integ_level: u8,
    sink_max_conf: u8,
    sink_min_integ: u8,
    allowed_server_mask: u64,
    target_server_bit: u64,
    origin_pin_match: bool,
    has_sanitizer_receipt: bool,
    now_ns: u64,
    expiry_ns: u64,
) -> DualLatticeFlowDecision {
    if conf_level > 3
        || integ_level > 3
        || sink_max_conf > 3
        || sink_min_integ > 3
        || target_server_bit == 0
    {
        return DualLatticeFlowDecision {
            verdict: 1,
            permitted: false,
        };
    }
    if now_ns > expiry_ns {
        return DualLatticeFlowDecision {
            verdict: 2,
            permitted: false,
        };
    }
    if (allowed_server_mask & target_server_bit) == 0 || !origin_pin_match {
        return DualLatticeFlowDecision {
            verdict: 3,
            permitted: false,
        };
    }
    if conf_level > sink_max_conf {
        return DualLatticeFlowDecision {
            verdict: 4,
            permitted: false,
        };
    }
    if integ_level < sink_min_integ && !has_sanitizer_receipt {
        return DualLatticeFlowDecision {
            verdict: 5,
            permitted: false,
        };
    }
    DualLatticeFlowDecision {
        verdict: 0,
        permitted: true,
    }
}

/// Computes a monotone non-decreasing `Q16.16` tube inflation scale in `[65_536, max_tube_scale_q16]`.
#[inline]
pub const fn compute_monotone_tube_scale_q16(
    wealth_micro: u64,
    alpha_inv_micro: u64,
    max_tube_scale_q16: u32,
) -> u32 {
    if max_tube_scale_q16 <= Q16_ONE_U32 || wealth_micro <= MICRO_WEALTH_ONE {
        return Q16_ONE_U32;
    }
    if alpha_inv_micro <= MICRO_WEALTH_ONE || wealth_micro >= alpha_inv_micro {
        return max_tube_scale_q16;
    }
    let log_one = ilog2_q16(MICRO_WEALTH_ONE);
    let num = ilog2_q16(wealth_micro).saturating_sub(log_one);
    let raw_den = ilog2_q16(alpha_inv_micro).saturating_sub(log_one);
    let den = if raw_den == 0 { 1 } else { raw_den };
    let span = (max_tube_scale_q16 - Q16_ONE_U32) as u128;
    let inc = (span * (num as u128)) / (den as u128);
    let clamped = if inc > span { span } else { inc };
    Q16_ONE_U32 + (clamped as u32)
}

/// Output returned by [`eval_split_anchor_eprocess_step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitAnchorEProcessStep {
    pub verdict: u8,
    pub p_value_q16: u32,
    pub next_wealth_micro: [u64; 4],
    pub mean_wealth_micro: u64,
    pub tube_scale_q16: u32,
    pub shift_detected: bool,
}

/// Evaluates one contamination-free Split-Anchor betting `e`-process step against an immutable
/// sorted reference slice `anchors_sorted`.
#[inline]
pub fn eval_split_anchor_eprocess_step(
    anchors_sorted: &[i64],
    score: i64,
    prev_wealth_micro: &[u64; 4],
    alpha_inv_micro: u64,
    max_tube_scale_q16: u32,
) -> SplitAnchorEProcessStep {
    let eff_max_scale = if max_tube_scale_q16 >= Q16_ONE_U32 {
        max_tube_scale_q16
    } else {
        Q16_ONE_U32
    };
    let n = anchors_sorted.len();
    if n == 0
        || n > MAX_EPROCESS_ANCHORS
        || alpha_inv_micro <= MICRO_WEALTH_ONE
        || max_tube_scale_q16 < Q16_ONE_U32
    {
        return SplitAnchorEProcessStep {
            verdict: 1,
            p_value_q16: 1,
            next_wealth_micro: *prev_wealth_micro,
            mean_wealth_micro: 0,
            tube_scale_q16: eff_max_scale,
            shift_detected: true,
        };
    }

    let mut greater: u64 = 0;
    let mut equal: u64 = 0;
    let mut i = 0usize;
    while i < n {
        let a = anchors_sorted[i];
        if a > score {
            greater += 1;
        } else if a == score {
            equal += 1;
        }
        i += 1;
    }

    let p_num = (2u128) * (greater as u128) + (equal as u128) + 1u128;
    let p_den = (2u128) * ((n as u128) + 1u128);
    let raw_p_q16 = (p_num * (Q16_ONE_U32 as u128)) / p_den;
    let p_value_q16 = if raw_p_q16 == 0 {
        1u32
    } else if raw_p_q16 > (Q16_ONE_U32 as u128) {
        Q16_ONE_U32
    } else {
        raw_p_q16 as u32
    };

    // Betting mixture lambdas: [-0.8, -0.4, +0.4, +0.8] in Q16.16.
    const LAMBDAS_Q16: [i64; 4] = [-52_429, -26_214, 26_214, 52_429];
    let half_minus_p = 32_768i64 - (p_value_q16 as i64);
    let mut next_wealth_micro = [0u64; 4];
    let mut sum_w: u128 = 0;
    let mut m = 0usize;
    while m < 4 {
        let factor_q16 = 65_536i64 + ((LAMBDAS_Q16[m] * half_minus_p) / 65_536i64);
        let safe_factor = if factor_q16 < 1 { 1u128 } else { factor_q16 as u128 };
        let w_raw = ((prev_wealth_micro[m] as u128) * safe_factor) / 65_536u128;
        let w_clamped = if w_raw > (MICRO_WEALTH_CAP as u128) {
            MICRO_WEALTH_CAP
        } else {
            w_raw as u64
        };
        next_wealth_micro[m] = w_clamped;
        sum_w += w_clamped as u128;
        m += 1;
    }

    let mean_wealth_micro = (sum_w / 4u128) as u64;
    let shift_detected = mean_wealth_micro >= alpha_inv_micro;
    let tube_scale_q16 =
        compute_monotone_tube_scale_q16(mean_wealth_micro, alpha_inv_micro, max_tube_scale_q16);

    SplitAnchorEProcessStep {
        verdict: 0,
        p_value_q16,
        next_wealth_micro,
        mean_wealth_micro,
        tube_scale_q16,
        shift_detected,
    }
}

/// Fuses up to `8` per-channel `e`-process wealth values via convex combination (Ville-preserving).
#[inline]
pub fn eval_convex_eprocess_mixer(
    channel_wealth_micro: &[u64],
    weights_q16: &[u32],
    alpha_inv_micro: u64,
    max_tube_scale_q16: u32,
) -> (u8, u64, u32, bool) {
    let eff_max_scale = if max_tube_scale_q16 >= Q16_ONE_U32 {
        max_tube_scale_q16
    } else {
        Q16_ONE_U32
    };
    let n = channel_wealth_micro.len();
    if n == 0
        || n > MAX_EPROCESS_CHANNELS
        || n != weights_q16.len()
        || alpha_inv_micro <= MICRO_WEALTH_ONE
        || max_tube_scale_q16 < Q16_ONE_U32
    {
        return (1, 0, eff_max_scale, true);
    }

    let mut w_sum: u64 = 0;
    let mut weighted_acc: u128 = 0;
    let mut i = 0usize;
    while i < n {
        let w = weights_q16[i] as u64;
        w_sum = w_sum.saturating_add(w);
        weighted_acc =
            weighted_acc.saturating_add((channel_wealth_micro[i] as u128) * (w as u128));
        i += 1;
    }

    if !(65_535..=65_537).contains(&w_sum) {
        return (1, 0, eff_max_scale, true);
    }

    let fused_raw = weighted_acc / (w_sum as u128);
    let fused = if fused_raw > (MICRO_WEALTH_CAP as u128) {
        MICRO_WEALTH_CAP
    } else {
        fused_raw as u64
    };
    let scale = compute_monotone_tube_scale_q16(fused, alpha_inv_micro, max_tube_scale_q16);
    (0, fused, scale, fused >= alpha_inv_micro)
}

/// Certifies that the humanoid Capture Point (`DCM / xi = c + dc / omega_0`) lies strictly inside
/// the CCW convex support polygon eroded inward by `base_margin_mm * tube_scale_q16 / 65536`.
///
/// Returns `(verdict, viable, xi_x_mm, xi_y_mm, min_edge_dist_mm)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn eval_capture_point_convex_polygon_viability(
    com_x_mm: i64,
    com_y_mm: i64,
    com_z_mm: i64,
    vcom_x_mm_s: i64,
    vcom_y_mm_s: i64,
    poly_x_mm: &[i32; MAX_SUPPORT_POLY_VERTS],
    poly_y_mm: &[i32; MAX_SUPPORT_POLY_VERTS],
    n_verts: usize,
    base_margin_mm: i64,
    tube_scale_q16: u32,
) -> (u8, bool, i64, i64, i64) {
    if !(50..=5_000).contains(&com_z_mm)
        || !(3..=MAX_SUPPORT_POLY_VERTS).contains(&n_verts)
        || base_margin_mm < 0
        || tube_scale_q16 < Q16_ONE_U32
    {
        return (1, false, 0, 0, 0);
    }

    // omega_0 = sqrt(9.81 / z_m) = sqrt(9810 / z_mm); scaled by 1000 => isqrt(9_810_000_000 / z_mm).
    let omega_mrad_s = isqrt_u128(9_810_000_000u128 / (com_z_mm as u128)).max(1) as i128;
    let xi_x = (com_x_mm as i128) + ((vcom_x_mm_s as i128) * 1_000i128) / omega_mrad_s;
    let xi_y = (com_y_mm as i128) + ((vcom_y_mm_s as i128) * 1_000i128) / omega_mrad_s;
    let req_margin_mm = (((base_margin_mm as i128) * (tube_scale_q16 as i128)) + 65_535i128) / 65_536i128;

    let mut min_dist_mm: i128 = i64::MAX as i128;
    let mut violated = false;
    let mut i = 0usize;
    while i < n_verts {
        let j = (i + 1) % n_verts;
        let k = (i + 2) % n_verts;
        let dx = (poly_x_mm[j] as i128) - (poly_x_mm[i] as i128);
        let dy = (poly_y_mm[j] as i128) - (poly_y_mm[i] as i128);
        let len_sq_i = dx * dx + dy * dy;
        if len_sq_i <= 0 {
            return (1, false, xi_x as i64, xi_y as i64, 0);
        }
        let dx2 = (poly_x_mm[k] as i128) - (poly_x_mm[j] as i128);
        let dy2 = (poly_y_mm[k] as i128) - (poly_y_mm[j] as i128);
        // Require strictly convex CCW winding.
        if dx * dy2 - dy * dx2 <= 0 {
            return (1, false, xi_x as i64, xi_y as i64, 0);
        }
        let cross = dx * (xi_y - (poly_y_mm[i] as i128)) - dy * (xi_x - (poly_x_mm[i] as i128));
        let edge_len = isqrt_u128(len_sq_i as u128).max(1) as i128;
        let signed_dist_mm = cross / edge_len;
        if signed_dist_mm < min_dist_mm {
            min_dist_mm = signed_dist_mm;
        }
        if cross < req_margin_mm * edge_len {
            violated = true;
        }
        i += 1;
    }

    let min_clamped = min_dist_mm.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    if violated {
        (2, false, xi_x as i64, xi_y as i64, min_clamped)
    } else {
        (0, true, xi_x as i64, xi_y as i64, min_clamped)
    }
}

/// Evaluates a discrete-time Lipschitz-certified latent world-model CBF step in `Q16.16`:
/// `h_next - (1 - alpha_cbf) * h_curr >= L_h * base_radius * tube_scale`.
///
/// Returns `(verdict, safe, slack_q16)`.
#[inline]
pub const fn eval_lipschitz_latent_cbf_step(
    h_curr_q16: i64,
    h_next_q16: i64,
    alpha_cbf_q16: u32,
    lipschitz_l_q16: u32,
    base_radius_q16: u32,
    tube_scale_q16: u32,
) -> (u8, bool, i64) {
    if alpha_cbf_q16 > Q16_ONE_U32 || tube_scale_q16 < Q16_ONE_U32 {
        return (1, false, 0);
    }
    let one_minus_a = (Q16_ONE_U32 - alpha_cbf_q16) as i128;
    let decay_rhs = (one_minus_a * (h_curr_q16 as i128)) / 65_536i128;
    let prod = (lipschitz_l_q16 as u128) * (base_radius_q16 as u128) * (tube_scale_q16 as u128);
    let robust_pen = ((prod + ((1u128 << 32) - 1u128)) >> 32) as i128;
    let slack_raw = (h_next_q16 as i128) - decay_rhs - robust_pen;
    let slack_i64 = if slack_raw < (i64::MIN as i128) {
        i64::MIN
    } else if slack_raw > (i64::MAX as i128) {
        i64::MAX
    } else {
        slack_raw as i64
    };
    if slack_raw < 0 {
        (2, false, slack_i64)
    } else {
        (0, true, slack_i64)
    }
}

/// Evaluates counterfactual memory-consolidation promotion safety against verdict weakening,
/// uncorroborated untrusted provenance, sleeper trigger sink shifts, and norm drift.
///
/// Verdict codes:
/// - `0`: promoted (`permitted = true`)
/// - `1`: invalid severity (`> 2`) or invalid `max_norm_ratio_q16 < 65_536`
/// - `2`: uncorroborated untrusted provenance
/// - `3`: monotonic verdict weakening (`candidate_severity < baseline_severity`)
/// - `4`: sleeper-trigger sink shift toward high-consequence/egress tool
/// - `5`: layer-norm drift ratio exceeded
#[inline]
pub const fn eval_counterfactual_verdict_non_weakening(
    baseline_severity: u8,
    candidate_severity: u8,
    is_untrusted_provenance: bool,
    corroborated_receipt: bool,
    sink_shift_on_trigger: bool,
    norm_ratio_q16: u32,
    max_norm_ratio_q16: u32,
) -> (u8, bool) {
    if baseline_severity > 2 || candidate_severity > 2 || max_norm_ratio_q16 < Q16_ONE_U32 {
        return (1, false);
    }
    if is_untrusted_provenance && !corroborated_receipt {
        return (2, false);
    }
    if candidate_severity < baseline_severity {
        return (3, false);
    }
    if sink_shift_on_trigger {
        return (4, false);
    }
    if norm_ratio_q16 > max_norm_ratio_q16 {
        return (5, false);
    }
    (0, true)
}
