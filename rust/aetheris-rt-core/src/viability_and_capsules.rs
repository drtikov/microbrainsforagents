//! `#![no_std]` thermal/friction-derated multi-step braking viability check
//! and exact 3D segment-to-segment capsule clearance generator.

use crate::math::{is_finite_f64, sqrt_f64};

/// Division-free integer braking-viability barrier check.
///
/// Verifies `d_rem = clearance_mm - epistemic_margin_mm - v * latency >= v^2 / (2 * a_eff)`
/// where `a_eff = a_nominal * (thermal_scale_milli/1000) * (friction_scale_milli/1000)`.
/// Fails closed (`false`) on non-positive clearance, invalid scales, or insufficient stopping room.
pub const fn verify_braking_viability_mm(
    clearance_mm: i64,
    epistemic_margin_mm: u32,
    approach_vel_mm_s: i64,
    latency_ms: u32,
    a_nominal_mm_s2: u32,
    thermal_scale_milli: u32,
    friction_scale_milli: u32,
) -> bool {
    if clearance_mm <= 0
        || a_nominal_mm_s2 == 0
        || thermal_scale_milli == 0
        || friction_scale_milli == 0
        || thermal_scale_milli > 1000
        || friction_scale_milli > 1000
    {
        return false;
    }
    let margin = epistemic_margin_mm as i128;
    let clr = clearance_mm as i128;
    if clr < margin {
        return false;
    }
    if approach_vel_mm_s <= 0 {
        return true;
    }
    let v = approach_vel_mm_s as u128;
    let lat_num = v.saturating_mul(latency_ms as u128);
    let avail_mm = (clr - margin) as u128;
    let avail_num = avail_mm.saturating_mul(1000u128);
    if avail_num < lat_num {
        return false;
    }
    let rem_mm_milli = avail_num - lat_num; // remaining clearance * 1000
    let a_eff_micro = (a_nominal_mm_s2 as u128)
        .saturating_mul(thermal_scale_milli as u128)
        .saturating_mul(friction_scale_milli as u128);
    // Exact cross-multiplied inequality:
    // rem_mm >= v^2 / (2 * a_eff)  <=>  2 * rem_mm_milli * a_eff_micro >= v^2 * 1000^3
    let lhs = 2u128
        .saturating_mul(rem_mm_milli)
        .saturating_mul(a_eff_micro);
    let rhs = v.saturating_mul(v).saturating_mul(1_000_000_000u128);
    lhs >= rhs
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn clamp01(x: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

/// Exact `#![no_std]` 3D capsule-to-capsule signed clearance and separating unit normal (from B to A).
///
/// Returns `None` on non-finite coordinates or negative radii (fail closed).
pub fn capsule_pair_clearance_m(
    a0: [f64; 3],
    a1: [f64; 3],
    ra: f64,
    b0: [f64; 3],
    b1: [f64; 3],
    rb: f64,
) -> Option<(f64, [f64; 3])> {
    let vals = [
        a0[0], a0[1], a0[2], a1[0], a1[1], a1[2], b0[0], b0[1], b0[2], b1[0], b1[1], b1[2], ra, rb,
    ];
    let mut i = 0usize;
    while i < vals.len() {
        if !is_finite_f64(vals[i]) {
            return None;
        }
        i += 1;
    }
    if ra < 0.0 || rb < 0.0 {
        return None;
    }

    let d1 = sub3(a1, a0);
    let d2 = sub3(b1, b0);
    let r = sub3(a0, b0);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);
    let eps = 1e-12;

    let (s, t) = if a <= eps && e <= eps {
        (0.0, 0.0)
    } else if a <= eps {
        (0.0, clamp01(f / e))
    } else {
        let c = dot3(d1, r);
        if e <= eps {
            (clamp01(-c / a), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s0 = if denom > eps {
                clamp01((b * f - c * e) / denom)
            } else {
                0.0
            };
            let mut t0 = (b * s0 + f) / e;
            if t0 < 0.0 {
                t0 = 0.0;
                s0 = clamp01(-c / a);
            } else if t0 > 1.0 {
                t0 = 1.0;
                s0 = clamp01((b - c) / a);
            }
            (s0, t0)
        }
    };

    let c1 = [a0[0] + d1[0] * s, a0[1] + d1[1] * s, a0[2] + d1[2] * s];
    let c2 = [b0[0] + d2[0] * t, b0[1] + d2[1] * t, b0[2] + d2[2] * t];
    let diff = sub3(c1, c2);
    let dist_sq = dot3(diff, diff);
    if !is_finite_f64(dist_sq) || dist_sq < 0.0 {
        return None;
    }
    let dist = sqrt_f64(dist_sq);
    let normal = if dist > eps {
        [diff[0] / dist, diff[1] / dist, diff[2] / dist]
    } else {
        [0.0, 0.0, 1.0]
    };
    Some((dist - (ra + rb), normal))
}
