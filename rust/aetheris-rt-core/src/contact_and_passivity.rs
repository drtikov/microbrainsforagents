//! `#![no_std]` discrete passivity energy tank, 3D contact friction-pyramid + CoP/ZMP verifier,
//! and VLA action-chunk boundary continuity guard (`v0.31`).
//!
//! Zero floats, zero heap allocations, zero `std::` references, zero integer division.
//! Designed for instantaneous bounded model checking under `cargo kani`.

/// Fixed-point Q16 discrete port-Hamiltonian passivity energy tank.
///
/// Maintains invariant `floor_q16 <= energy_q16 <= cap_q16` across all transitions.
/// Whenever a requested variable-stiffness extraction exceeds available energy above
/// `floor_q16`, `step_and_gate` latches `energy_q16 = floor_q16` and returns `false`
/// so the caller freezes stiffness increases (`kp_safe = kp_prev`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassivityTankQ16 {
    pub energy_q16: u32,
    pub floor_q16: u32,
    pub cap_q16: u32,
}

impl PassivityTankQ16 {
    pub const fn new(initial_q16: u32, floor_q16: u32, cap_q16: u32) -> Option<Self> {
        if floor_q16 > initial_q16 || initial_q16 > cap_q16 {
            return None;
        }
        Some(Self {
            energy_q16: initial_q16,
            floor_q16,
            cap_q16,
        })
    }

    pub fn step_and_gate(&mut self, dissipated_in_q16: u32, requested_extract_q16: u32) -> bool {
        let replenished = self.energy_q16.saturating_add(dissipated_in_q16);
        let capped_in = if replenished > self.cap_q16 {
            self.cap_q16
        } else {
            replenished
        };
        let avail = capped_in.saturating_sub(self.floor_q16);
        if requested_extract_q16 <= avail {
            self.energy_q16 = capped_in - requested_extract_q16;
            true
        } else {
            self.energy_q16 = self.floor_q16;
            false
        }
    }
}

/// Division-free `i64`/`u64` linearized Coulomb friction-pyramid & sole CoP/ZMP moment verifier.
///
/// Units: forces in milli-Newtons (`mN`), friction coefficient `mu_pyr_milli` in `10^-3`,
/// moments in `mN * mm`, sole half-dimensions in `mm`.
/// Fails closed (`false`) if `min_fz_mn <= 0` or `fz_mn < min_fz_mn`.
#[allow(clippy::too_many_arguments)]
pub const fn verify_contact_wrench_cone_milli(
    fx_mn: i32,
    fy_mn: i32,
    fz_mn: i32,
    min_fz_mn: i32,
    mu_pyr_milli: u32,
    tau_x_mn_mm: i64,
    tau_y_mn_mm: i64,
    half_width_mm: u32,
    half_length_mm: u32,
) -> bool {
    if min_fz_mn <= 0 || fz_mn < min_fz_mn {
        return false;
    }
    let fz_u: u64 = fz_mn as u64;
    let max_shear_scaled: u64 = (mu_pyr_milli as u64) * fz_u;
    let fx_scaled: u64 = (fx_mn.unsigned_abs() as u64) * 1000_u64;
    let fy_scaled: u64 = (fy_mn.unsigned_abs() as u64) * 1000_u64;
    if fx_scaled > max_shear_scaled || fy_scaled > max_shear_scaled {
        return false;
    }
    let max_tx: u128 = (half_width_mm as u128) * (fz_u as u128);
    let max_ty: u128 = (half_length_mm as u128) * (fz_u as u128);
    (tau_x_mn_mm.unsigned_abs() as u128) <= max_tx && (tau_y_mn_mm.unsigned_abs() as u128) <= max_ty
}

/// Overflow-safe VLA inter-chunk position & velocity jump continuity guard (milli-rad / milli-rad/s).
pub const fn verify_chunk_splice_continuity_milli(
    q_curr_mrad: i32,
    q_next_mrad: i32,
    max_dq_jump_mrad: u32,
    dq_curr_mrad_s: i32,
    dq_next_mrad_s: i32,
    max_ddq_jump_mrad_s: u32,
) -> bool {
    let q_diff: u64 = ((q_next_mrad as i64) - (q_curr_mrad as i64)).unsigned_abs();
    let dq_diff: u64 = ((dq_next_mrad_s as i64) - (dq_curr_mrad_s as i64)).unsigned_abs();
    q_diff <= (max_dq_jump_mrad as u64) && dq_diff <= (max_ddq_jump_mrad_s as u64)
}
