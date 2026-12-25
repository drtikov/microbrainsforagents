//! `#![no_std]` fixed-point epistemic science core: 7-D SI dimension algebra & FWER/Ville martingale gate.
//!
//! Zero floats, zero heap allocations, zero `std::` references. Designed for
//! fast bounded model checking under `cargo kani`.

/// Exact 7-component SI base dimension vector `(M, L, T, I, Theta, N, J)` stored as
/// half-integer / scaled rational numerators over a shared positive denominator `denom >= 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim7 {
    pub exps: [i16; 7],
}

impl Dim7 {
    pub const fn dimensionless() -> Self {
        Self { exps: [0; 7] }
    }

    pub const fn is_dimensionless(&self) -> bool {
        let e = &self.exps;
        e[0] == 0 && e[1] == 0 && e[2] == 0 && e[3] == 0 && e[4] == 0 && e[5] == 0 && e[6] == 0
    }

    pub fn checked_multiply(&self, other: &Self) -> Option<Self> {
        let mut out = [0_i16; 7];
        let mut i = 0;
        while i < 7 {
            out[i] = self.exps[i].checked_add(other.exps[i])?;
            i += 1;
        }
        Some(Self { exps: out })
    }

    pub fn checked_divide(&self, other: &Self) -> Option<Self> {
        let mut out = [0_i16; 7];
        let mut i = 0;
        while i < 7 {
            out[i] = self.exps[i].checked_sub(other.exps[i])?;
            i += 1;
        }
        Some(Self { exps: out })
    }

    pub fn check_additive(&self, other: &Self) -> bool {
        self.exps == other.exps
    }

    /// Transcendental functions (`exp`, `log`, `sin`, `cos`, `tanh`) strictly require a zero dimension vector.
    pub const fn check_transcendental_arg(&self) -> bool {
        self.is_dimensionless()
    }
}

pub const NANO_ONE: u64 = 1_000_000_000;

/// Exact nano-scaled (`1e-9`) geometric sequential alpha-spending & Ville martingale ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NanoAlphaSpendingState {
    pub alpha_total_nano: u64,
    pub alpha_spent_nano: u64,
    pub tests_run: u32,
}

impl NanoAlphaSpendingState {
    pub const fn new(alpha_total_nano: u64) -> Option<Self> {
        if alpha_total_nano == 0 || alpha_total_nano >= NANO_ONE {
            None
        } else {
            Some(Self {
                alpha_total_nano,
                alpha_spent_nano: 0,
                tests_run: 0,
            })
        }
    }

    /// Allocate the next geometric half-remaining FWER slice `floor((alpha_total - alpha_spent) / 2)`
    /// and test `p_value_nano <= alloc`. Cumulative `alpha_spent_nano` is monotonically
    /// non-decreasing and guaranteed never to exceed `alpha_total_nano`.
    pub fn spend_and_test(&mut self, p_value_nano: u64) -> (bool, u64) {
        if p_value_nano > NANO_ONE || self.alpha_spent_nano >= self.alpha_total_nano {
            return (false, 0);
        }
        let remaining = self.alpha_total_nano - self.alpha_spent_nano;
        let alloc = remaining / 2;
        if alloc == 0 {
            return (false, 0);
        }
        self.alpha_spent_nano += alloc;
        self.tests_run = self.tests_run.saturating_add(1);
        (p_value_nano <= alloc, alloc)
    }
}

/// Ville's inequality anytime-valid martingale rejection test:
/// rejects `H_0` at level `alpha` iff `E_t >= 1 / alpha`, checked in exact `nano^2` fixed-point
/// (`e_wealth_nano * alpha_nano >= 10^18`) with zero division or floating-point rounding.
pub const fn ville_martingale_rejects(e_wealth_nano: u128, alpha_nano: u64) -> bool {
    if alpha_nano == 0 || alpha_nano >= NANO_ONE {
        return false;
    }
    let threshold_nano_sq: u128 = (NANO_ONE as u128) * (NANO_ONE as u128);
    match e_wealth_nano.checked_mul(alpha_nano as u128) {
        Some(prod) => prod >= threshold_nano_sq,
        None => true,
    }
}

/// Distinguishes linear difference/ratio quantities from affine point units (e.g., degC, barg).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineKind {
    Linear,
    AffineOffset,
}

/// 7-D SI dimension paired with affine-origin marker and tensor rank (`0..=2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypedDim7 {
    pub dim: Dim7,
    pub affine: AffineKind,
    pub rank: u8,
}

impl TypedDim7 {
    pub const fn linear(dim: Dim7, rank: u8) -> Self {
        Self {
            dim,
            affine: AffineKind::Linear,
            rank,
        }
    }

    pub const fn affine_point(dim: Dim7) -> Self {
        Self {
            dim,
            affine: AffineKind::AffineOffset,
            rank: 0,
        }
    }

    /// Subtracting two affine points of identical SI dimension yields a linear difference.
    pub fn checked_subtract_points(&self, other: &Self) -> Option<Self> {
        if self.dim != other.dim || self.rank != other.rank {
            return None;
        }
        if matches!(self.affine, AffineKind::Linear) && matches!(other.affine, AffineKind::AffineOffset) {
            return None;
        }
        let next_affine = match (self.affine, other.affine) {
            (AffineKind::AffineOffset, AffineKind::AffineOffset) => AffineKind::Linear,
            (AffineKind::AffineOffset, AffineKind::Linear) => AffineKind::AffineOffset,
            _ => AffineKind::Linear,
        };
        Some(Self {
            dim: self.dim,
            affine: next_affine,
            rank: self.rank,
        })
    }

    /// Multiplying forbids affine point units and rejects tensor ranks exceeding 2.
    pub fn checked_multiply_typed(&self, other: &Self) -> Option<Self> {
        if !matches!(self.affine, AffineKind::Linear) || !matches!(other.affine, AffineKind::Linear) {
            return None;
        }
        let new_rank = self.rank.checked_add(other.rank)?;
        if new_rank > 2 {
            return None;
        }
        Some(Self {
            dim: self.dim.checked_multiply(&other.dim)?,
            affine: AffineKind::Linear,
            rank: new_rank,
        })
    }

    /// Transcendentals forbid affine offsets, non-scalar tensors, and non-zero SI dimensions.
    pub const fn check_transcendental_typed(&self) -> bool {
        matches!(self.affine, AffineKind::Linear) && self.rank == 0 && self.dim.is_dimensionless()
    }

    /// Derivative `d^order u / d x^order` strips affine offset and requires `1 <= order <= 8` and scalar `x`.
    pub fn checked_derivative(&self, var: &Self, order: u8) -> Option<Self> {
        if order == 0 || order > 8 || var.rank != 0 {
            return None;
        }
        let mut out = self.dim;
        let mut i = 0u8;
        while i < order {
            out = out.checked_divide(&var.dim)?;
            i += 1;
        }
        Some(Self {
            dim: out,
            affine: AffineKind::Linear,
            rank: self.rank,
        })
    }
}
