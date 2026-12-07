//! Zero-heap `#![no_std]` actuator bus-current and 2-RC battery brownout barrier (`R19`).

use crate::math::{abs_f64, is_finite_f64, max_f64, pow_pos_f64};

pub const MAX_JOINTS_POWER: usize = 64;
pub const MAX_BUS_BRANCHES: usize = 8;

/// Inputs for multi-branch and pack-level current-limited torque scaling (`R19`).
pub struct BusPowerParams<'a> {
    pub omega: &'a [f64],
    pub a: &'a [f64],
    pub n: &'a [f64],
    pub eta: &'a [f64],
    pub bus_id: &'a [u8],
    pub bus_limits_a: &'a [f64],
    pub v_bus: f64,
    pub idle_current_a: f64,
    pub max_total_current_a: f64,
}

/// Compute single-actuator power-law bus current:
/// `I = (a * |tau|^n + tau * omega * eta^(-sign(tau * omega))) / v_bus`.
///
/// Fails closed (`NaN`) on non-finite inputs or out-of-range physical parameters.
#[inline]
pub fn bus_current_f64(tau: f64, omega: f64, a: f64, n: f64, eta: f64, v_bus: f64) -> f64 {
    if !is_finite_f64(tau)
        || !is_finite_f64(omega)
        || !is_finite_f64(a)
        || !is_finite_f64(n)
        || !is_finite_f64(eta)
        || !is_finite_f64(v_bus)
        || a < 0.0
        || n < 1.0
        || eta <= 0.0
        || eta > 1.0
        || v_bus <= 0.0
    {
        return f64::NAN;
    }
    let mech = tau * omega;
    let eta_term = if mech > 0.0 {
        mech / eta
    } else if mech < 0.0 {
        mech * eta
    } else {
        0.0
    };
    let elec = a * pow_pos_f64(abs_f64(tau), n);
    (elec + eta_term) / v_bus
}

/// Compute maximum safe pack discharge current preserving `V_term >= v_cutoff`
/// for a 2-RC equivalent-circuit battery pack (`R19`).
#[inline]
pub fn rc2_max_safe_current(
    ocv_cell_v: f64,
    n_series: u32,
    v_c1: f64,
    v_c2: f64,
    r0_ohm: f64,
    v_cutoff: f64,
) -> f64 {
    if !is_finite_f64(ocv_cell_v)
        || !is_finite_f64(v_c1)
        || !is_finite_f64(v_c2)
        || !is_finite_f64(r0_ohm)
        || !is_finite_f64(v_cutoff)
        || n_series == 0
        || r0_ohm <= 0.0
    {
        return 0.0;
    }
    let v_open = (n_series as f64) * ocv_cell_v - v_c1 - v_c2;
    if !is_finite_f64(v_open) {
        return 0.0;
    }
    max_f64(0.0, (v_open - v_cutoff) / r0_ohm)
}

/// Scale nominal motor torques proportionally per CAN bus branch and then globally
/// so every branch's positive draw stays within `bus_limits_a[b]` and total pack
/// draw stays within `max_total_current_a`.
pub fn scale_torques_for_bus_limits(
    tau_nom: &[f64],
    params: &BusPowerParams<'_>,
    tau_out: &mut [f64],
) -> (f64, bool) {
    let n_joints = tau_nom.len();
    for v in tau_out.iter_mut() {
        *v = 0.0;
    }
    if n_joints == 0
        || n_joints > MAX_JOINTS_POWER
        || tau_out.len() != n_joints
        || params.omega.len() != n_joints
        || params.a.len() != n_joints
        || params.n.len() != n_joints
        || params.eta.len() != n_joints
        || params.bus_id.len() != n_joints
        || params.bus_limits_a.is_empty()
        || params.bus_limits_a.len() > MAX_BUS_BRANCHES
        || !is_finite_f64(params.v_bus)
        || params.v_bus <= 0.0
        || !is_finite_f64(params.idle_current_a)
        || params.idle_current_a < 0.0
        || !is_finite_f64(params.max_total_current_a)
        || params.max_total_current_a < 0.0
    {
        return (0.0, true);
    }

    let n_branches = params.bus_limits_a.len();
    for &lim in params.bus_limits_a {
        if !is_finite_f64(lim) || lim < 0.0 {
            return (0.0, true);
        }
    }
    for (i, &t_val) in tau_nom.iter().enumerate() {
        let cur = bus_current_f64(
            t_val,
            params.omega[i],
            params.a[i],
            params.n[i],
            params.eta[i],
            params.v_bus,
        );
        if !is_finite_f64(cur) || (params.bus_id[i] as usize) >= n_branches {
            return (0.0, true);
        }
    }

    let mut intervened = false;
    let mut min_scale = 1.0_f64;
    let mut work = [0.0_f64; MAX_JOINTS_POWER];

    for (b, &lim) in params.bus_limits_a.iter().enumerate() {
        let mut draw_pos = 0.0_f64;
        for (i, &t_val) in tau_nom.iter().enumerate() {
            if (params.bus_id[i] as usize) == b {
                let c = bus_current_f64(
                    t_val,
                    params.omega[i],
                    params.a[i],
                    params.n[i],
                    params.eta[i],
                    params.v_bus,
                );
                if c > 0.0 {
                    draw_pos += c;
                }
            }
        }
        let gamma_b = if draw_pos <= lim {
            1.0
        } else {
            intervened = true;
            let mut lo = 0.0_f64;
            let mut hi = 1.0_f64;
            let mut step = 0usize;
            while step < 12 {
                let mid = 0.5 * (lo + hi);
                let mut test_draw = 0.0_f64;
                for (i, &t_val) in tau_nom.iter().enumerate() {
                    if (params.bus_id[i] as usize) == b {
                        let c = bus_current_f64(
                            mid * t_val,
                            params.omega[i],
                            params.a[i],
                            params.n[i],
                            params.eta[i],
                            params.v_bus,
                        );
                        if c > 0.0 {
                            test_draw += c;
                        }
                    }
                }
                if test_draw <= lim {
                    lo = mid;
                } else {
                    hi = mid;
                }
                step += 1;
            }
            lo
        };
        if gamma_b < min_scale {
            min_scale = gamma_b;
        }
        for i in 0..n_joints {
            if (params.bus_id[i] as usize) == b {
                work[i] = gamma_b * tau_nom[i];
            }
        }
    }

    let mut total_pos = params.idle_current_a;
    for (i, &w_val) in work.iter().enumerate().take(n_joints) {
        let c = bus_current_f64(
            w_val,
            params.omega[i],
            params.a[i],
            params.n[i],
            params.eta[i],
            params.v_bus,
        );
        if !is_finite_f64(c) {
            return (0.0, true);
        }
        total_pos += c;
    }

    if total_pos <= params.max_total_current_a {
        tau_out[..n_joints].copy_from_slice(&work[..n_joints]);
        return (min_scale, intervened);
    }

    if params.max_total_current_a <= params.idle_current_a {
        return (0.0, true);
    }

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut step = 0usize;
    while step < 12 {
        let mid = 0.5 * (lo + hi);
        let mut test_total = params.idle_current_a;
        for (i, &w_val) in work.iter().enumerate().take(n_joints) {
            let c = bus_current_f64(
                mid * w_val,
                params.omega[i],
                params.a[i],
                params.n[i],
                params.eta[i],
                params.v_bus,
            );
            test_total += c;
        }
        if test_total <= params.max_total_current_a {
            lo = mid;
        } else {
            hi = mid;
        }
        step += 1;
    }

    for i in 0..n_joints {
        tau_out[i] = lo * work[i];
    }
    (min_scale * lo, true)
}
