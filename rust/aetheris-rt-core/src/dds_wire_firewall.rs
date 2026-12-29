//! `#![no_std]` zero-trust DDS / Unitree LowCmd wire firewall:
//! 64-bit sliding replay window, impedance gain-slew + passivity-tank stiffness clamp,
//! and stance-verified locomotion mode-switch interlock.
//!
//! Zero heap, zero floats, division-free.

use crate::contact_and_passivity::PassivityTankQ16;

/// Zero-heap 64-bit sliding anti-replay sequence window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SlidingReplayWindow64 {
    pub highest_seq: u64,
    pub bitmap: u64,
    pub initialized: bool,
}

impl SlidingReplayWindow64 {
    pub const fn new() -> Self {
        Self {
            highest_seq: 0,
            bitmap: 0,
            initialized: false,
        }
    }

    /// Returns `true` iff `seq` is strictly fresh and has not been seen within the 64-packet window.
    pub fn accept(&mut self, seq: u64) -> bool {
        if seq == 0 {
            return false;
        }
        if !self.initialized {
            self.highest_seq = seq;
            self.bitmap = 1u64;
            self.initialized = true;
            return true;
        }
        if seq > self.highest_seq {
            let shift = seq - self.highest_seq;
            if shift >= 64 {
                self.bitmap = 1u64;
            } else {
                self.bitmap = (self.bitmap << shift) | 1u64;
            }
            self.highest_seq = seq;
            return true;
        }
        let delta = self.highest_seq - seq;
        if delta >= 64 {
            return false;
        }
        let mask = 1u64 << delta;
        if (self.bitmap & mask) != 0 {
            return false;
        }
        self.bitmap |= mask;
        true
    }
}

/// Enforce per-tick `kp`/`kd` slew limits and couple stiffness increases to `PassivityTankQ16`.
///
/// Returns `(kp_out_milli, kd_out_milli, admitted_full_request)`.
#[allow(clippy::too_many_arguments)]
pub fn verify_gain_slew_and_tank_milli(
    kp_prev_milli: u32,
    kp_req_milli: u32,
    max_dkp_milli: u32,
    kd_prev_milli: u32,
    kd_req_milli: u32,
    max_dkd_milli: u32,
    pos_err_mrad: u32,
    tank: &mut PassivityTankQ16,
    dissipated_in_q16: u32,
) -> (u32, u32, bool) {
    let mut full = true;
    let kp_clamped = if kp_req_milli > kp_prev_milli {
        let diff = kp_req_milli - kp_prev_milli;
        if diff > max_dkp_milli {
            full = false;
            kp_prev_milli.saturating_add(max_dkp_milli)
        } else {
            kp_req_milli
        }
    } else {
        let diff = kp_prev_milli - kp_req_milli;
        if diff > max_dkp_milli {
            full = false;
            kp_prev_milli.saturating_sub(max_dkp_milli)
        } else {
            kp_req_milli
        }
    };

    let kd_clamped = if kd_req_milli > kd_prev_milli {
        let diff = kd_req_milli - kd_prev_milli;
        if diff > max_dkd_milli {
            full = false;
            kd_prev_milli.saturating_add(max_dkd_milli)
        } else {
            kd_req_milli
        }
    } else {
        let diff = kd_prev_milli - kd_req_milli;
        if diff > max_dkd_milli {
            full = false;
            kd_prev_milli.saturating_sub(max_dkd_milli)
        } else {
            kd_req_milli
        }
    };

    let kp_out = if kp_clamped > kp_prev_milli {
        let dkp = (kp_clamped - kp_prev_milli) as u64;
        let err = pos_err_mrad as u64;
        // Conservative spring-energy debit scaled down to Q16 units without division.
        let energy_est = (dkp.saturating_mul(err).saturating_mul(err)) >> 16;
        let req_q16 = if energy_est > (u32::MAX as u64) {
            u32::MAX
        } else {
            energy_est as u32
        };
        if tank.step_and_gate(dissipated_in_q16, req_q16) {
            kp_clamped
        } else {
            full = false;
            kp_prev_milli
        }
    } else {
        let _ = tank.step_and_gate(dissipated_in_q16, 0);
        kp_clamped
    };

    (kp_out, kd_clamped, full)
}

/// Stance-verified locomotion/manipulation mode-switch interlock.
///
/// Staying in the current mode or dropping to safe damping (`req_mode == 0`) is always permitted.
/// Any active transition requires bilateral load-cell contact and bounded angular rate.
pub const fn verify_stance_mode_transition(
    cur_mode: u8,
    req_mode: u8,
    left_fz_mn: i32,
    right_fz_mn: i32,
    min_stance_fz_mn: i32,
    base_omega_mrad_s: u32,
    max_omega_mrad_s: u32,
) -> bool {
    if req_mode == 0 || req_mode == cur_mode {
        return true;
    }
    if min_stance_fz_mn <= 0 {
        return false;
    }
    left_fz_mn >= min_stance_fz_mn
        && right_fz_mn >= min_stance_fz_mn
        && base_omega_mrad_s <= max_omega_mrad_s
}
