//! Zero-heap `#![no_std]` generalized momentum observer and bounded fall-tuck reflex (`R21`).

use crate::math::is_finite_f64;

/// Fixed-dimension De Luca generalized momentum residual observer for sensorless contact isolation.
#[derive(Debug, Clone, Copy)]
pub struct GeneralizedMomentumObserver<const N: usize> {
    integral: [f64; N],
    pub residual: [f64; N],
}

impl<const N: usize> Default for GeneralizedMomentumObserver<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> GeneralizedMomentumObserver<N> {
    pub const fn new() -> Self {
        Self {
            integral: [0.0; N],
            residual: [0.0; N],
        }
    }

    pub fn reset(&mut self) {
        self.integral = [0.0; N];
        self.residual = [0.0; N];
    }

    /// Update external torque residual `r = K_O * (p - int(tau_cmd + coriolis_plus_neg_grav + r) dt)`.
    /// Returns `false` and zeros residual on non-finite inputs or invalid `dt`/`k_gain`.
    pub fn step(
        &mut self,
        m_diag: &[f64; N],
        dq: &[f64; N],
        tau_cmd: &[f64; N],
        coriolis_plus_neg_grav: &[f64; N],
        k_gain: f64,
        dt: f64,
    ) -> bool {
        if !is_finite_f64(k_gain) || k_gain <= 0.0 || !is_finite_f64(dt) || dt <= 0.0 {
            self.residual = [0.0; N];
            return false;
        }
        let mut i = 0usize;
        while i < N {
            if !is_finite_f64(m_diag[i])
                || m_diag[i] <= 0.0
                || !is_finite_f64(dq[i])
                || !is_finite_f64(tau_cmd[i])
                || !is_finite_f64(coriolis_plus_neg_grav[i])
            {
                self.residual = [0.0; N];
                return false;
            }
            i += 1;
        }
        i = 0;
        while i < N {
            let p_i = m_diag[i] * dq[i];
            let integrand = tau_cmd[i] + coriolis_plus_neg_grav[i] + self.residual[i];
            self.integral[i] += integrand * dt;
            self.residual[i] = k_gain * (p_i - self.integral[i]);
            i += 1;
        }
        true
    }
}

pub struct FallTuckParams<'a> {
    pub elapsed_s: f64,
    pub duration_s: f64,
    pub q_start: &'a [f64],
    pub q_tuck: &'a [f64],
    pub kp_nom: &'a [f64],
    pub kd_tuck: &'a [f64],
}

/// Compute one bounded fall-mitigation tuck reflex step, decaying stiffness `kp -> 0.0` at completion
/// so the actuator plane latches into passive velocity damping.
pub fn fall_tuck_step(
    params: &FallTuckParams<'_>,
    out_q: &mut [f64],
    out_kp: &mut [f64],
    out_kd: &mut [f64],
) -> bool {
    let n = params.q_start.len();
    if n == 0
        || params.q_tuck.len() != n
        || params.kp_nom.len() != n
        || params.kd_tuck.len() != n
        || out_q.len() != n
        || out_kp.len() != n
        || out_kd.len() != n
        || !is_finite_f64(params.elapsed_s)
        || params.elapsed_s < 0.0
        || !is_finite_f64(params.duration_s)
        || params.duration_s <= 0.0
    {
        for v in out_kp.iter_mut() {
            *v = 0.0;
        }
        return false;
    }

    let raw_s = params.elapsed_s / params.duration_s;
    let s = if raw_s >= 1.0 { 1.0 } else { raw_s };
    let damp_latched = params.elapsed_s >= params.duration_s;

    let mut i = 0usize;
    while i < n {
        let qs = params.q_start[i];
        let qt = params.q_tuck[i];
        let kp = params.kp_nom[i];
        let kd = params.kd_tuck[i];
        if !is_finite_f64(qs)
            || !is_finite_f64(qt)
            || !is_finite_f64(kp)
            || kp < 0.0
            || !is_finite_f64(kd)
            || kd < 0.0
        {
            for v in out_kp.iter_mut() {
                *v = 0.0;
            }
            return false;
        }
        out_q[i] = qs + s * (qt - qs);
        out_kp[i] = if damp_latched { 0.0 } else { kp * (1.0 - s) };
        out_kd[i] = kd;
        i += 1;
    }
    true
}
