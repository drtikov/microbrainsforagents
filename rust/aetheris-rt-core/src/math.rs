//! Pure-`core` floating-point primitives for `#![no_std]` and `wasm32` targets.
//!
//! Provides IEEE-754 bit-exact checks, Newton-Raphson square root, and
//! `2*PI` + quadrant Cody-Waite range-reduced 9-term Taylor `sin`/`cos` (< 1e-12 error).

pub const PI: f64 = core::f64::consts::PI;
pub const TAU: f64 = core::f64::consts::TAU;
pub const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
pub const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;

const FRAC_2_PI: f64 = core::f64::consts::FRAC_2_PI;

// 3-part Cody-Waite splits with 24 trailing zero mantissa bits in HI/MID so
// `n * HI` and `n * MID` are exact for `|n| <= 2^24`.
const TAU_HI: f64 = 6.283185303211212_f64;
const TAU_MID: f64 = 3.968374309715195e-09_f64;
const TAU_LO: f64 = 9.00696709662487e-18_f64;

const PI_2_HI: f64 = 1.570796325802803_f64;
const PI_2_MID: f64 = 9.920935774287987e-10_f64;
const PI_2_LO: f64 = 2.2517417741562176e-18_f64;

/// Returns `true` iff `x` is neither `NaN` nor `+/-Infinity`.
#[inline]
pub const fn is_finite_f64(x: f64) -> bool {
    (x.to_bits() & 0x7FF0_0000_0000_0000) != 0x7FF0_0000_0000_0000
}

/// Pure-`core` absolute value of `x` (clears the IEEE-754 sign bit).
#[inline]
pub const fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

/// Pure-`core` minimum of two `f64` values (propagates `NaN` if either operand is `NaN`).
#[inline]
pub fn min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else {
        b
    }
}

/// Pure-`core` maximum of two `f64` values (propagates `NaN` if either operand is `NaN`).
#[inline]
pub fn max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else {
        b
    }
}

/// Clamps `x` into `[lo, hi]`. Propagates `NaN` if any argument is `NaN`.
#[inline]
pub fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() || lo.is_nan() || hi.is_nan() {
        return f64::NAN;
    }
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Pure-`core` floor of `x`.
#[inline]
pub fn floor_f64(x: f64) -> f64 {
    if !is_finite_f64(x) {
        return x;
    }
    // Any finite f64 with |x| >= 2^52 is already an exact integer.
    if abs_f64(x) >= 4503599627370496.0_f64 {
        return x;
    }
    let trunc = (x as i64) as f64;
    if x < trunc {
        trunc - 1.0
    } else {
        trunc
    }
}

/// Pure-`core` square root via IEEE-754 exponent-halving initial guess + 7 Newton-Raphson steps.
#[inline]
pub fn sqrt_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || x == f64::INFINITY {
        return x;
    }
    let (scaled, unscale) = if x < f64::MIN_POSITIVE {
        // Scale subnormals by 2^54 so the bit-level initial guess operates in normal range.
        (x * 18014398509481984.0_f64, 1.0_f64 / 134217728.0_f64)
    } else {
        (x, 1.0_f64)
    };
    let bits = scaled.to_bits();
    let guess_bits = (bits >> 1) + 0x1FF8_0000_0000_0000_u64;
    let mut y = f64::from_bits(guess_bits);
    let mut i = 0;
    while i < 7 {
        y = 0.5 * (y + scaled / y);
        i += 1;
    }
    y * unscale
}

/// 9-term Taylor polynomial for `sin(r)` on `[-PI/4, PI/4]` (powers `r^1 .. r^17`).
#[inline]
fn sin_poly_9(r: f64) -> f64 {
    let r2 = r * r;
    let mut acc = 1.0_f64 / 355687428096000.0_f64; // 1/17!
    acc = -1.0_f64 / 1307674368000.0_f64 + r2 * acc; // -1/15!
    acc = 1.0_f64 / 6227020800.0_f64 + r2 * acc; // +1/13!
    acc = -1.0_f64 / 39916800.0_f64 + r2 * acc; // -1/11!
    acc = 1.0_f64 / 362880.0_f64 + r2 * acc; // +1/9!
    acc = -1.0_f64 / 5040.0_f64 + r2 * acc; // -1/7!
    acc = 1.0_f64 / 120.0_f64 + r2 * acc; // +1/5!
    acc = -1.0_f64 / 6.0_f64 + r2 * acc; // -1/3!
    acc = 1.0_f64 + r2 * acc; // +1/1!
    r * acc
}

/// 9-term Taylor polynomial for `cos(r)` on `[-PI/4, PI/4]` (powers `r^0 .. r^16`).
#[inline]
fn cos_poly_9(r: f64) -> f64 {
    let r2 = r * r;
    let mut acc = 1.0_f64 / 20922789888000.0_f64; // 1/16!
    acc = -1.0_f64 / 87178291200.0_f64 + r2 * acc; // -1/14!
    acc = 1.0_f64 / 479001600.0_f64 + r2 * acc; // +1/12!
    acc = -1.0_f64 / 3628800.0_f64 + r2 * acc; // -1/10!
    acc = 1.0_f64 / 40320.0_f64 + r2 * acc; // +1/8!
    acc = -1.0_f64 / 720.0_f64 + r2 * acc; // -1/6!
    acc = 1.0_f64 / 24.0_f64 + r2 * acc; // +1/4!
    acc = -0.5_f64 + r2 * acc; // -1/2!
    1.0_f64 + r2 * acc
}

/// Reduces `x` modulo `2*PI` and then into quadrant `q in 0..4` with `r in [-PI/4, PI/4]`.
#[inline]
fn reduce_trig(x: f64) -> (i64, f64) {
    // 2*PI range reduction into [-PI, PI]
    let mut x_mod = x;
    if abs_f64(x_mod) > PI {
        // Iteratively reduce large inputs so `n_tau` stays within 24-bit exact multiplier range.
        while abs_f64(x_mod) > 1e7_f64 * TAU {
            let n_big = floor_f64(x_mod / TAU + 0.5);
            x_mod = ((x_mod - n_big * TAU_HI) - n_big * TAU_MID) - n_big * TAU_LO;
        }
        let n_tau = floor_f64(x_mod / TAU + 0.5);
        x_mod = ((x_mod - n_tau * TAU_HI) - n_tau * TAU_MID) - n_tau * TAU_LO;
    }
    // Quadrant reduction into [-PI/4, PI/4]
    let k_f = floor_f64(x_mod * FRAC_2_PI + 0.5);
    let r = ((x_mod - k_f * PI_2_HI) - k_f * PI_2_MID) - k_f * PI_2_LO;
    let q = (k_f as i64).rem_euclid(4);
    (q, r)
}

/// Pure-`core` sine accurate to `< 1e-12` over normal operating angles.
#[inline]
pub fn sin_f64(x: f64) -> f64 {
    if !is_finite_f64(x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let (q, r) = reduce_trig(x);
    match q {
        0 => sin_poly_9(r),
        1 => cos_poly_9(r),
        2 => -sin_poly_9(r),
        _ => -cos_poly_9(r),
    }
}

/// Pure-`core` cosine accurate to `< 1e-12` over normal operating angles.
#[inline]
pub fn cos_f64(x: f64) -> f64 {
    if !is_finite_f64(x) {
        return f64::NAN;
    }
    let (q, r) = reduce_trig(x);
    match q {
        0 => cos_poly_9(r),
        1 => -sin_poly_9(r),
        2 => -cos_poly_9(r),
        _ => sin_poly_9(r),
    }
}

/// Pure-`core` natural logarithm accurate to `< 1e-13` for positive finite inputs.
#[inline]
pub fn ln_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    let (scaled, exp_bias) = if x < f64::MIN_POSITIVE {
        (x * 18014398509481984.0_f64, -54_i64)
    } else {
        (x, 0_i64)
    };
    let bits = scaled.to_bits();
    let mut e = (((bits >> 52) & 0x7FF) as i64) - 1023 + exp_bias;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let mut acc = 1.0_f64 / 13.0_f64;
    acc = (1.0_f64 / 11.0_f64) + z2 * acc;
    acc = (1.0_f64 / 9.0_f64) + z2 * acc;
    acc = (1.0_f64 / 7.0_f64) + z2 * acc;
    acc = (1.0_f64 / 5.0_f64) + z2 * acc;
    acc = (1.0_f64 / 3.0_f64) + z2 * acc;
    acc = 1.0_f64 + z2 * acc;
    2.0 * z * acc + (e as f64) * core::f64::consts::LN_2
}

const LN2_HI: f64 = 0.6931471803691238_f64;
const LN2_LO: f64 = 1.9082149292705877e-10_f64;

/// Pure-`core` exponential `e^x` accurate to `< 1e-13`.
#[inline]
pub fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 709.782712893384_f64 {
        return f64::INFINITY;
    }
    if x < -745.1332191019412_f64 {
        return 0.0;
    }
    let k_f = floor_f64(x * core::f64::consts::LOG2_E + 0.5);
    let k = k_f as i64;
    let r = (x - k_f * LN2_HI) - k_f * LN2_LO;
    let mut p = 1.0_f64 / 39916800.0_f64;
    p = (1.0_f64 / 3628800.0_f64) + r * p;
    p = (1.0_f64 / 362880.0_f64) + r * p;
    p = (1.0_f64 / 40320.0_f64) + r * p;
    p = (1.0_f64 / 5040.0_f64) + r * p;
    p = (1.0_f64 / 720.0_f64) + r * p;
    p = (1.0_f64 / 120.0_f64) + r * p;
    p = (1.0_f64 / 24.0_f64) + r * p;
    p = (1.0_f64 / 6.0_f64) + r * p;
    p = 0.5_f64 + r * p;
    p = 1.0_f64 + r * p;
    p = 1.0_f64 + r * p;
    let k1 = k / 2;
    let k2 = k - k1;
    let s1 = f64::from_bits(((k1 + 1023) as u64) << 52);
    let s2 = f64::from_bits(((k2 + 1023) as u64) << 52);
    (p * s1) * s2
}

/// Pure-`core` non-negative power `base^exp` failing closed (`NaN`) on invalid/non-finite inputs.
#[inline]
pub fn pow_pos_f64(base: f64, exp: f64) -> f64 {
    if !is_finite_f64(base) || !is_finite_f64(exp) || base < 0.0 {
        return f64::NAN;
    }
    if base == 0.0 {
        return if exp > 0.0 {
            0.0
        } else if exp == 0.0 {
            1.0
        } else {
            f64::NAN
        };
    }
    if exp == 0.0 {
        return 1.0;
    }
    if exp == 1.0 {
        return base;
    }
    exp_f64(exp * ln_f64(base))
}
