#ifndef AETHERIS_RT_CORE_H
#define AETHERIS_RT_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Dead-man watchdog authority scaler in [0.0, 1.0]; returns 0.0 on timeout or non-finite inputs. */
double aetheris_rt_cbf_watchdog_scale(double age_ms, double ttl_ms, double ramp_ms);

/** Single-actuator power-law bus-current estimator (Amperes). */
double aetheris_rt_bus_current(double tau, double omega, double a, double n, double eta, double v_bus);

/** ISO/TS 15066 Speed & Separation Monitoring maximum safe robot closing speed (m/s). */
double aetheris_rt_iso15066_ssm_speed(
    double sep_dist_m,
    double v_human_mps,
    double t_reaction_s,
    double t_stop_s,
    double a_max_brake_mps2,
    double c_intrusion_m,
    double z_sensor_err_m
);

/** ISO/TS 15066 Power & Force Limiting maximum relative impact speed (m/s). */
double aetheris_rt_iso15066_pfl_speed(
    double robot_eff_mass_kg,
    double human_eff_mass_kg,
    double max_energy_j
);

/** Raised-cosine mode crossfade weight in [0.0, 1.0]. */
double aetheris_rt_raised_cosine_blend(uint32_t step, uint32_t total_steps);

/** Zero-alloc Motor-PD + Dykstra CBF-QP + optional 2-RC battery brownout step (v0.12). */
int32_t aetheris_rt_motor_pd_step(
    const double *q_ptr,
    const double *dq_ptr,
    const double *q_des_ptr,
    const double *dq_des_ptr,
    const double *kp_ptr,
    const double *kd_ptr,
    const double *tau_ff_ptr,
    const double *dq_err_max_ptr,
    const double *tau_max_ptr,
    const double *a_flat_ptr,
    const double *b_ptr,
    uintptr_t m_barriers,
    uintptr_t dim,
    uintptr_t max_iters,
    double tol,
    double *tau_out_ptr,
    double *out_min_slack,
    double *out_brownout_scale,
    int32_t *out_brownout_intervened
);

#ifdef __cplusplus
}
#endif

#endif /* AETHERIS_RT_CORE_H */
