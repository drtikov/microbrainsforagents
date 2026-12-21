//! Zero-heap `#![no_std]` combined Motor-PD impedance clamp + Dykstra CBF-QP
//! + 2-RC battery brownout / multi-branch CAN bus current limiter (`v0.12`).

use crate::math::{clamp_f64, is_finite_f64, max_f64, min_f64};
use crate::power_cbf::{rc2_max_safe_current, scale_torques_for_bus_limits, BusPowerParams};
use crate::rt_cbf::{
    dykstra_cbf_project_flat, SolverConfig, CBF_STATUS_DIM_MISMATCH, CBF_STATUS_INVALID_INPUT,
    CBF_STATUS_SAFE, MAX_BARRIERS, MAX_DIM,
};

/// Joint-space Motor-PD + feedforward impedance parameters for a single 1 kHz step.
#[derive(Debug, Clone, Copy)]
pub struct MotorPdStepInput<'a> {
    pub q: &'a [f64],
    pub dq: &'a [f64],
    pub q_des: &'a [f64],
    pub dq_des: &'a [f64],
    pub kp: &'a [f64],
    pub kd: &'a [f64],
    pub tau_ff: &'a [f64],
    pub dq_err_max: &'a [f64],
    pub tau_max: &'a [f64],
    pub a_flat: &'a [f64],
    pub b_vec: &'a [f64],
    pub m_barriers: usize,
    pub max_iters: usize,
    pub tol: f64,
}

/// Optional 2-RC battery pack cutoff parameters applied on top of `BusPowerParams`.
#[derive(Debug, Clone, Copy)]
pub struct Rc2BatteryCutoff {
    pub ocv_cell_v: f64,
    pub n_series: u32,
    pub v_c1: f64,
    pub v_c2: f64,
    pub r0_ohm: f64,
    pub v_cutoff: f64,
}

/// Result of one zero-allocation `motor_pd_cbf_brownout_step`.
#[derive(Debug, Clone, Copy)]
pub struct MotorPdStepOutput {
    pub status_code: i32,
    pub tau_out: [f64; MAX_DIM],
    pub min_barrier_slack: f64,
    pub brownout_scale: f64,
    pub brownout_intervened: bool,
    pub iterations: usize,
}

impl MotorPdStepOutput {
    fn zero(code: i32) -> Self {
        Self {
            status_code: code,
            tau_out: [0.0; MAX_DIM],
            min_barrier_slack: f64::NAN,
            brownout_scale: 0.0,
            brownout_intervened: false,
            iterations: 0,
        }
    }
}

/// Compute clamped PD + feedforward torque, project through Dykstra CBF-QP
/// onto `{ A * tau >= b } ∩ [-tau_max, tau_max]`, and optionally scale for
/// multi-branch CAN bus current limits and 2-RC battery brownout cutoff.
///
/// Fails closed (zero output torque) on any non-finite input or invalid bound.
pub fn motor_pd_cbf_brownout_step(
    inp: &MotorPdStepInput<'_>,
    bus: Option<&BusPowerParams<'_>>,
    rc2: Option<&Rc2BatteryCutoff>,
) -> MotorPdStepOutput {
    let dim = inp.q.len();
    if dim == 0 || dim > MAX_DIM || inp.m_barriers > MAX_BARRIERS {
        return MotorPdStepOutput::zero(CBF_STATUS_DIM_MISMATCH);
    }
    if inp.dq.len() != dim
        || inp.q_des.len() != dim
        || inp.dq_des.len() != dim
        || inp.kp.len() != dim
        || inp.kd.len() != dim
        || inp.tau_ff.len() != dim
        || inp.dq_err_max.len() != dim
        || inp.tau_max.len() != dim
    {
        return MotorPdStepOutput::zero(CBF_STATUS_DIM_MISMATCH);
    }
    if inp.m_barriers > 0
        && (inp.a_flat.len() < inp.m_barriers * dim || inp.b_vec.len() < inp.m_barriers)
    {
        return MotorPdStepOutput::zero(CBF_STATUS_DIM_MISMATCH);
    }
    if !is_finite_f64(inp.tol) || inp.tol < 0.0 {
        return MotorPdStepOutput::zero(CBF_STATUS_INVALID_INPUT);
    }

    let mut tau_nom = [0.0_f64; MAX_DIM];
    let mut u_min = [0.0_f64; MAX_DIM];
    let mut u_max = [0.0_f64; MAX_DIM];

    for i in 0..dim {
        let vals = [
            inp.q[i],
            inp.dq[i],
            inp.q_des[i],
            inp.dq_des[i],
            inp.kp[i],
            inp.kd[i],
            inp.tau_ff[i],
            inp.dq_err_max[i],
            inp.tau_max[i],
        ];
        for &v in &vals {
            if !is_finite_f64(v) {
                return MotorPdStepOutput::zero(CBF_STATUS_INVALID_INPUT);
            }
        }
        if inp.kp[i] < 0.0 || inp.kd[i] < 0.0 || inp.dq_err_max[i] < 0.0 || inp.tau_max[i] < 0.0 {
            return MotorPdStepOutput::zero(CBF_STATUS_INVALID_INPUT);
        }
        let pos_err = clamp_f64(inp.q_des[i] - inp.q[i], -inp.dq_err_max[i], inp.dq_err_max[i]);
        let vel_err = inp.dq_des[i] - inp.dq[i];
        let raw_tau = inp.kp[i] * pos_err + inp.kd[i] * vel_err + inp.tau_ff[i];
        if !is_finite_f64(raw_tau) {
            return MotorPdStepOutput::zero(CBF_STATUS_INVALID_INPUT);
        }
        tau_nom[i] = clamp_f64(raw_tau, -inp.tau_max[i], inp.tau_max[i]);
        u_min[i] = -inp.tau_max[i];
        u_max[i] = inp.tau_max[i];
    }

    let cbf_res = dykstra_cbf_project_flat(
        if inp.m_barriers == 0 {
            &[]
        } else {
            &inp.a_flat[..inp.m_barriers * dim]
        },
        if inp.m_barriers == 0 {
            &[]
        } else {
            &inp.b_vec[..inp.m_barriers]
        },
        inp.m_barriers,
        &tau_nom[..dim],
        &SolverConfig {
            u_min: Some(&u_min[..dim]),
            u_max: Some(&u_max[..dim]),
            max_iters: inp.max_iters,
            tol: inp.tol,
        },
    );

    let mut tau_out = [0.0_f64; MAX_DIM];
    let mut scale = 1.0_f64;
    let mut intervened = false;
    let mut status_code = cbf_res.status.to_c_code();

    if status_code != CBF_STATUS_SAFE {
        // Fail closed to pure viscous damping clamped to tau_max when CBF is infeasible.
        for i in 0..dim {
            tau_out[i] = clamp_f64(-inp.kd[i] * inp.dq[i], -inp.tau_max[i], inp.tau_max[i]);
        }
    } else {
        tau_out[..dim].copy_from_slice(&cbf_res.u_filtered[..dim]);
    }

    if let Some(bus_p) = bus {
        let mut eff_total = bus_p.max_total_current_a;
        if let Some(bat) = rc2 {
            let safe_i = rc2_max_safe_current(
                bat.ocv_cell_v,
                bat.n_series,
                bat.v_c1,
                bat.v_c2,
                bat.r0_ohm,
                bat.v_cutoff,
            );
            eff_total = max_f64(0.0, min_f64(eff_total, safe_i));
        }
        let eff_bus = BusPowerParams {
            omega: bus_p.omega,
            a: bus_p.a,
            n: bus_p.n,
            eta: bus_p.eta,
            bus_id: bus_p.bus_id,
            bus_limits_a: bus_p.bus_limits_a,
            v_bus: bus_p.v_bus,
            idle_current_a: bus_p.idle_current_a,
            max_total_current_a: eff_total,
        };
        let mut scaled = [0.0_f64; MAX_DIM];
        let (s, iv) = scale_torques_for_bus_limits(&tau_out[..dim], &eff_bus, &mut scaled[..dim]);
        scale = s;
        intervened = iv;
        for i in 0..dim {
            if !is_finite_f64(scaled[i]) {
                status_code = CBF_STATUS_INVALID_INPUT;
                return MotorPdStepOutput::zero(status_code);
            }
            tau_out[i] = clamp_f64(scaled[i], -inp.tau_max[i], inp.tau_max[i]);
        }
    }

    MotorPdStepOutput {
        status_code,
        tau_out,
        min_barrier_slack: cbf_res.min_barrier_slack,
        brownout_scale: scale,
        brownout_intervened: intervened,
        iterations: cbf_res.iterations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn sample_input<'a>(
        q: &'a [f64],
        dq: &'a [f64],
        q_des: &'a [f64],
        dq_des: &'a [f64],
        kp: &'a [f64],
        kd: &'a [f64],
        tau_ff: &'a [f64],
        dq_err_max: &'a [f64],
        tau_max: &'a [f64],
        a_flat: &'a [f64],
        b_vec: &'a [f64],
    ) -> MotorPdStepInput<'a> {
        MotorPdStepInput {
            q,
            dq,
            q_des,
            dq_des,
            kp,
            kd,
            tau_ff,
            dq_err_max,
            tau_max,
            a_flat,
            b_vec,
            m_barriers: b_vec.len(),
            max_iters: 64,
            tol: 1e-6,
        }
    }

    #[test]
    fn clamps_pd_and_enforces_cbf_halfspace() {
        let q = [0.0, 0.0];
        let dq = [0.0, 0.0];
        let q_des = [1.0, 0.0];
        let dq_des = [0.0, 0.0];
        let kp = [100.0, 100.0];
        let kd = [2.0, 2.0];
        let tau_ff = [0.0, 0.0];
        let dq_err_max = [0.2, 0.2];
        let tau_max = [30.0, 30.0];
        // Constraint: -tau[0] >= -10.0  =>  tau[0] <= 10.0
        let a_flat = [-1.0, 0.0];
        let b_vec = [-10.0];
        let inp = sample_input(
            &q,
            &dq,
            &q_des,
            &dq_des,
            &kp,
            &kd,
            &tau_ff,
            &dq_err_max,
            &tau_max,
            &a_flat,
            &b_vec,
        );
        let out = motor_pd_cbf_brownout_step(&inp, None, None);
        assert_eq!(out.status_code, CBF_STATUS_SAFE);
        assert!(out.tau_out[0] <= 10.0 + 1e-4, "got {}", out.tau_out[0]);
        assert!(out.tau_out[0] >= 9.9, "got {}", out.tau_out[0]);
    }

    #[test]
    fn nan_input_fails_closed_to_zero() {
        let q = [f64::NAN, 0.0];
        let dq = [0.0, 0.0];
        let q_des = [0.1, 0.1];
        let dq_des = [0.0, 0.0];
        let kp = [10.0, 10.0];
        let kd = [1.0, 1.0];
        let tau_ff = [0.0, 0.0];
        let dq_err_max = [0.5, 0.5];
        let tau_max = [20.0, 20.0];
        let inp = sample_input(
            &q,
            &dq,
            &q_des,
            &dq_des,
            &kp,
            &kd,
            &tau_ff,
            &dq_err_max,
            &tau_max,
            &[],
            &[],
        );
        let out = motor_pd_cbf_brownout_step(&inp, None, None);
        assert_eq!(out.status_code, CBF_STATUS_INVALID_INPUT);
        assert_eq!(out.tau_out[0], 0.0);
        assert_eq!(out.tau_out[1], 0.0);
    }

    #[test]
    fn rc2_brownout_scales_torque_down() {
        let q = [0.0, 0.0];
        let dq = [2.0, 2.0];
        let q_des = [0.5, 0.5];
        let dq_des = [2.0, 2.0];
        let kp = [80.0, 80.0];
        let kd = [2.0, 2.0];
        let tau_ff = [0.0, 0.0];
        let dq_err_max = [0.5, 0.5];
        let tau_max = [40.0, 40.0];
        let inp = sample_input(
            &q,
            &dq,
            &q_des,
            &dq_des,
            &kp,
            &kd,
            &tau_ff,
            &dq_err_max,
            &tau_max,
            &[],
            &[],
        );
        let a_c = [0.05, 0.05];
        let n_c = [2.0, 2.0];
        let eta = [0.85, 0.85];
        let bus_id = [0u8, 0u8];
        let bus_limits = [50.0];
        let bus = BusPowerParams {
            omega: &dq,
            a: &a_c,
            n: &n_c,
            eta: &eta,
            bus_id: &bus_id,
            bus_limits_a: &bus_limits,
            v_bus: 48.0,
            idle_current_a: 0.5,
            max_total_current_a: 100.0,
        };
        // Battery nearly at cutoff -> very low safe current
        let rc2 = Rc2BatteryCutoff {
            ocv_cell_v: 3.15,
            n_series: 12,
            v_c1: 0.4,
            v_c2: 0.3,
            r0_ohm: 0.2,
            v_cutoff: 36.8,
        };
        let out = motor_pd_cbf_brownout_step(&inp, Some(&bus), Some(&rc2));
        assert!(out.brownout_intervened);
        assert!(out.brownout_scale < 1.0);
        assert!(out.tau_out[0].abs() < 40.0);
    }
}
