//! Zero-heap `#![no_std]` policy mode termination, transition preconditions, and crossfade blending (`R20`).

use crate::math::{cos_f64, is_finite_f64, sqrt_f64, PI};

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeFault {
    None = 0,
    NonFiniteInput = 1,
    BadProjectedGravity = 2,
    JointPosLimit = 3,
    JointVelLimit = 4,
    MotorDisconnect = 5,
}

pub struct TerminationCheckInput<'a> {
    pub proj_grav_xyz: [f64; 3],
    pub max_tilt_rad: f64,
    pub q: &'a [f64],
    pub q_min: &'a [f64],
    pub q_max: &'a [f64],
    pub dq: &'a [f64],
    pub max_dq: f64,
    pub disconnect_mask: u64,
    pub allow_disconnects: bool,
}

pub struct TransitionCheck {
    pub cmd_vel_norm: f64,
    pub max_cmd_vel: f64,
    pub tilt_rad: f64,
    pub max_tilt_rad: f64,
    pub base_height: f64,
    pub height_min: f64,
    pub height_max: f64,
}

/// Evaluate proprioceptive termination conditions and return fail-closed `ModeFault`.
pub fn check_mode_terminations(input: &TerminationCheckInput<'_>) -> ModeFault {
    if !is_finite_f64(input.proj_grav_xyz[0])
        || !is_finite_f64(input.proj_grav_xyz[1])
        || !is_finite_f64(input.proj_grav_xyz[2])
        || !is_finite_f64(input.max_tilt_rad)
        || input.max_tilt_rad <= 0.0
        || !is_finite_f64(input.max_dq)
        || input.max_dq <= 0.0
    {
        return ModeFault::NonFiniteInput;
    }
    let n = input.q.len();
    if n == 0 || input.q_min.len() != n || input.q_max.len() != n || input.dq.len() != n {
        return ModeFault::NonFiniteInput;
    }
    if !input.allow_disconnects && input.disconnect_mask != 0 {
        return ModeFault::MotorDisconnect;
    }

    let gx = input.proj_grav_xyz[0];
    let gy = input.proj_grav_xyz[1];
    let gz = input.proj_grav_xyz[2];
    let g_norm = sqrt_f64(gx * gx + gy * gy + gz * gz);
    if !is_finite_f64(g_norm) || g_norm <= 1e-9 {
        return ModeFault::NonFiniteInput;
    }
    // Normalized gravity points toward [0, 0, -1] when upright.
    let cos_tilt = (-gz) / g_norm;
    let cos_thresh = cos_f64(input.max_tilt_rad);
    if !is_finite_f64(cos_thresh) || cos_tilt < cos_thresh {
        return ModeFault::BadProjectedGravity;
    }

    let mut i = 0usize;
    while i < n {
        let qi = input.q[i];
        let lo = input.q_min[i];
        let hi = input.q_max[i];
        let dqi = input.dq[i];
        if !is_finite_f64(qi)
            || !is_finite_f64(lo)
            || !is_finite_f64(hi)
            || !is_finite_f64(dqi)
            || lo > hi
        {
            return ModeFault::NonFiniteInput;
        }
        if qi < lo || qi > hi {
            return ModeFault::JointPosLimit;
        }
        if dqi.abs() > input.max_dq {
            return ModeFault::JointVelLimit;
        }
        i += 1;
    }

    ModeFault::None
}

/// Evaluate transition gating preconditions cleanly; fail closed on non-finite inputs.
#[inline]
pub fn check_transition_precondition(check: &TransitionCheck) -> bool {
    if !is_finite_f64(check.cmd_vel_norm)
        || !is_finite_f64(check.max_cmd_vel)
        || !is_finite_f64(check.tilt_rad)
        || !is_finite_f64(check.max_tilt_rad)
        || !is_finite_f64(check.base_height)
        || !is_finite_f64(check.height_min)
        || !is_finite_f64(check.height_max)
        || check.max_cmd_vel < 0.0
        || check.max_tilt_rad <= 0.0
        || check.height_min > check.height_max
    {
        return false;
    }
    check.cmd_vel_norm <= check.max_cmd_vel
        && check.tilt_rad.abs() <= check.max_tilt_rad
        && check.base_height >= check.height_min
        && check.base_height <= check.height_max
}

/// Raised-cosine smooth blend weight in `[0.0, 1.0]` for policy mode transitions.
#[inline]
pub fn crossfade_blend_alpha(step_idx: u32, total_steps: u32) -> f64 {
    if total_steps == 0 || step_idx >= total_steps {
        return 1.0;
    }
    let frac = (step_idx as f64) / (total_steps as f64);
    let alpha = 0.5 * (1.0 - cos_f64(PI * frac));
    if !is_finite_f64(alpha) {
        return 0.0;
    }
    alpha.clamp(0.0, 1.0)
}
