/*
 * aetheris_rt_gate.h
 *
 * Zero-heap-allocation C99 / C++ ABI for the Aetheris Real-Time Safety Gate (`aetheris_gate`).
 *
 * Designed for deterministic sub-millisecond (1 kHz+) control loops such as
 * `ros2_control::ControllerInterface::update()`, real-time POSIX / PREEMPT_RT threads,
 * and embedded safety monitors where dynamic memory allocation is forbidden.
 *
 * Typical `ros2_control` C++ usage inside `update(const rclcpp::Time&, const rclcpp::Duration&)`:
 *
 *   #include "aetheris_rt_gate.h"
 *
 *   // Scale remote teleop command by dead-man watchdog authority before safety projection:
 *   const double auth = aetheris_rt_cbf_watchdog_scale(cmd_age_ms, 50.0, 100.0);
 *   double u_nom[2] = { auth * teleop_tau[0], auth * teleop_tau[1] };
 *   double u_safe[2] = { 0.0, 0.0 };
 *   double min_slack = 0.0;
 *   size_t iters = 0;
 *
 *   // Enforce affine CBF halfspaces A * u >= b and torque box [u_min, u_max],
 *   // automatically engaging Simplex active damping (-kd * q_dot) if infeasible:
 *   const int32_t rc = aetheris_rt_cbf_filter_or_brake(
 *       a_flat, b_vec, m_barriers, 2,
 *       u_nom, u_min, u_max, q_dot,
 *       2.5, 200, 1e-9,
 *       u_safe, &min_slack, &iters);
 */

#ifndef AETHERIS_RT_GATE_H
#define AETHERIS_RT_GATE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Maximum control dimension supported by fixed-stack CBF projection buffers. */
#define AETHERIS_RT_CBF_MAX_DIM 64

/** Maximum number of simultaneous affine barrier halfspaces (`A u >= b`). */
#define AETHERIS_RT_CBF_MAX_BARRIERS 128

/** Return status codes for `aetheris_rt_cbf_project` and `aetheris_rt_cbf_filter_or_brake`. */
typedef enum aetheris_rt_cbf_status_t {
    AETHERIS_CBF_SAFE = 0,
    AETHERIS_CBF_UNSAFE_NO_SOLUTION = 1,
    AETHERIS_CBF_SIMPLEX_FALLBACK = 2,
    AETHERIS_CBF_INVALID_INPUT = -1,
    AETHERIS_CBF_DIM_MISMATCH = -2
} aetheris_rt_cbf_status_t;

/**
 * Zero-heap-allocation Dykstra cyclic Euclidean projection onto:
 *   { u in R^dim : A * u >= b, u_min <= u <= u_max }
 *
 * @param a_flat_ptr    Row-major `(m_barriers * dim)` matrix `A` (nullable when `m_barriers == 0`).
 * @param b_ptr         Length-`m_barriers` RHS vector `b` (nullable when `m_barriers == 0`).
 * @param m_barriers    Number of barrier halfspaces (`0 ..= AETHERIS_RT_CBF_MAX_BARRIERS`).
 * @param dim           Control vector dimension (`1 ..= AETHERIS_RT_CBF_MAX_DIM`).
 * @param u_nom_ptr     Length-`dim` nominal control input `u_nom` (non-null).
 * @param u_min_ptr     Optional length-`dim` lower actuator bound (`NULL` if unbounded below).
 * @param u_max_ptr     Optional length-`dim` upper actuator bound (`NULL` if unbounded above).
 * @param max_iters     Maximum Dykstra cyclic projection iterations (e.g. `200`).
 * @param tol           Convergence tolerance in Euclidean/component norm (e.g. `1e-9`).
 * @param u_out_ptr     Output length-`dim` buffer receiving projected control `u*` (non-null).
 * @param out_min_slack Optional output scalar receiving `min_j (A_j . u* - b_j)` (`NULL` if unused).
 * @param out_iters     Optional output scalar receiving iterations executed (`NULL` if unused).
 * @return              Status code in `aetheris_rt_cbf_status_t` (`0` = safe, `1` = infeasible, `< 0` = error).
 */
int32_t aetheris_rt_cbf_project(
    const double *a_flat_ptr,
    const double *b_ptr,
    size_t m_barriers,
    size_t dim,
    const double *u_nom_ptr,
    const double *u_min_ptr,
    const double *u_max_ptr,
    size_t max_iters,
    double tol,
    double *u_out_ptr,
    double *out_min_slack,
    size_t *out_iters
);

/**
 * Zero-heap-allocation real-time CBF-QP filter with Simplex velocity-damping fallback.
 *
 * Runs `aetheris_rt_cbf_project`; if the barrier intersection is infeasible
 * (`AETHERIS_CBF_UNSAFE_NO_SOLUTION`), writes `clamp(-kd * q_dot, u_min, u_max)`
 * into `u_out_ptr` and returns `AETHERIS_CBF_SIMPLEX_FALLBACK` (`2`).
 *
 * @param a_flat_ptr    Row-major `(m_barriers * dim)` matrix `A` (nullable when `m_barriers == 0`).
 * @param b_ptr         Length-`m_barriers` RHS vector `b` (nullable when `m_barriers == 0`).
 * @param m_barriers    Number of barrier halfspaces (`0 ..= AETHERIS_RT_CBF_MAX_BARRIERS`).
 * @param dim           Control vector dimension (`1 ..= AETHERIS_RT_CBF_MAX_DIM`).
 * @param u_nom_ptr     Length-`dim` nominal control input `u_nom` (non-null).
 * @param u_min_ptr     Optional length-`dim` lower actuator bound (`NULL` if unbounded below).
 * @param u_max_ptr     Optional length-`dim` upper actuator bound (`NULL` if unbounded above).
 * @param q_dot_ptr     Length-`dim` measured joint/state velocity `q_dot` for Simplex damping (non-null).
 * @param kd            Non-negative Simplex damping gain `kd`.
 * @param max_iters     Maximum Dykstra cyclic projection iterations (e.g. `200`).
 * @param tol           Convergence tolerance (e.g. `1e-9`).
 * @param u_out_ptr     Output length-`dim` buffer receiving safe or braking control (non-null).
 * @param out_min_slack Optional output scalar receiving minimum barrier slack (`NULL` if unused).
 * @param out_iters     Optional output scalar receiving iterations executed (`NULL` if unused).
 * @return              Status code in `aetheris_rt_cbf_status_t`.
 */
int32_t aetheris_rt_cbf_filter_or_brake(
    const double *a_flat_ptr,
    const double *b_ptr,
    size_t m_barriers,
    size_t dim,
    const double *u_nom_ptr,
    const double *u_min_ptr,
    const double *u_max_ptr,
    const double *q_dot_ptr,
    double kd,
    size_t max_iters,
    double tol,
    double *u_out_ptr,
    double *out_min_slack,
    size_t *out_iters
);

/**
 * Deterministic dead-man watchdog authority scaler.
 *
 * Returns `1.0` when `0 <= age_ms <= ttl_ms`, decays linearly from `1.0` to `0.0`
 * across `(ttl_ms, ttl_ms + ramp_ms]`, and fails closed (`0.0`) on expired, negative,
 * or non-finite inputs.
 */
double aetheris_rt_cbf_watchdog_scale(
    double age_ms,
    double ttl_ms,
    double ramp_ms
);

/**
 * Zero-heap-allocation Motor-PD CBF clamp transforming torque halfspaces `A_tau * tau >= b_tau`
 * into safe desired joint position targets `q_des_out_ptr`.
 */
int32_t aetheris_rt_pd_cbf_clamp(
    const double *a_tau_flat_ptr,
    const double *b_tau_ptr,
    size_t m_barriers,
    size_t dim,
    const double *q_ptr,
    const double *q_dot_ptr,
    const double *q_des_nom_ptr,
    const double *q_dot_des_ptr,
    const double *tau_ff_ptr,
    const double *kp_ptr,
    const double *kd_ptr,
    const double *q_min_ptr,
    const double *q_max_ptr,
    const double *tau_max_ptr,
    const double *q_des_prev_ptr,
    const double *dq_max_ptr,
    double dt,
    size_t max_iters,
    double tol,
    double *q_des_out_ptr,
    double *out_min_slack,
    size_t *out_iters
);

/**
 * Zero-heap-allocation 2-bit packed ternary matrix-vector product (`int8` activations -> `int32` accumulators).
 *
 * Weight encoding: 4 trits per `uint8_t` in LSB-first order (`0 => -1`, `1 => 0`, `2 => +1`, `3 => 0`),
 * flattened row-major over `(out_features, in_features)`.
 *
 * @param packed_ptr   Pointer to `ceil(out_features * in_features / 4)` packed weight bytes.
 * @param packed_len   Length of `packed_ptr` in bytes.
 * @param x_ptr        Pointer to `in_features` quantized `int8_t` activations.
 * @param in_features  Input feature count.
 * @param out_features Output feature count.
 * @param out_ptr      Output buffer of `out_features` `int32_t` accumulators.
 * @return             `0` on success, `-1` on null pointers or undersized buffers.
 */
int32_t aetheris_rt_ternary_matvec_i8(
    const uint8_t *packed_ptr,
    size_t packed_len,
    const int8_t *x_ptr,
    size_t in_features,
    size_t out_features,
    int32_t *out_ptr
);

/**
 * Zero-heap C-ABI branched kinematic-tree self-collision clearance (R6).
 */
double aetheris_rt_fk_tree_self_collision(
    const double *offsets_ptr,
    const double *axes_ptr,
    const int32_t *parents_ptr,
    const double *q_ptr,
    const double *radii_ptr,
    size_t n_joints
);

/**
 * Zero-heap C-ABI branched kinematic-tree self-collision clearance with explicit rigid
 * joint origins (`origins_ptr`) and sibling-collision checking (R6).
 */
double aetheris_rt_fk_tree_self_collision_with_origins(
    const double *origins_ptr,
    const double *link_vecs_ptr,
    const double *axes_ptr,
    const int32_t *parents_ptr,
    const double *q_ptr,
    const double *radii_ptr,
    size_t n_joints
);

/**
 * Zero-heap C-ABI branched kinematic-tree obstacle clearance (R6).
 */
double aetheris_rt_fk_tree_obstacle_clearance(
    const double *offsets_ptr,
    const double *axes_ptr,
    const int32_t *parents_ptr,
    const double *q_ptr,
    const double *radii_ptr,
    size_t n_joints,
    const double *obs_p0_ptr,
    const double *obs_p1_ptr,
    double obs_r
);

/** Maximum convex polytope vertices supported per polytope in `aetheris_rt_gjk_distance`. */
#define AETHERIS_RT_MAX_CONVEX_VERTS 32

/** Maximum ASMB shared-memory state and control dimensions. */
#define AETHERIS_RT_ASMB_MAX_STATE_DIM 64
#define AETHERIS_RT_ASMB_MAX_CONTROL_DIM 64

/**
 * Zero-heap-allocation weighted active-set/dual CBF-QP solver with hard and soft barriers (R11).
 *
 * Minimizes `0.5 * u^T diag(H) u + c^T u + 0.5 * slack_weight * sum(delta_j^2)` subject to
 * hard barriers (`hard_flags[j] != 0`), soft slack barriers (`hard_flags[j] == 0`), and
 * actuator box bounds `[u_min, u_max]`.
 */
int32_t aetheris_rt_cbf_weighted_qp(
    const double *h_diag_ptr,
    const double *c_ptr,
    const double *a_flat_ptr,
    const double *b_ptr,
    const uint8_t *hard_flags_ptr,
    size_t m_barriers,
    size_t dim,
    double slack_weight,
    const double *u_min_ptr,
    const double *u_max_ptr,
    size_t max_iters,
    double tol,
    double *u_out_ptr,
    double *out_min_hard_slack,
    double *out_min_soft_slack,
    size_t *out_iters
);

/**
 * Zero-heap GJK distance and separating unit normal between two 3D convex polytopes (R13).
 *
 * Returns `0` on valid result, `-1` on invalid null/len/non-finite input, `-2` on vertex count error.
 */
int32_t aetheris_rt_gjk_distance(
    const double *verts_a_xyz_ptr,
    size_t n_a,
    const double *verts_b_xyz_ptr,
    size_t n_b,
    double *out_distance,
    int32_t *out_intersecting,
    double *out_normal_xyz3
);

/**
 * Zero-heap trilinear 3D ESDF distance and unit gradient query (R13).
 *
 * Returns `0` on valid result, `< 0` on invalid null/dimension/voxel_size/non-finite input.
 */
int32_t aetheris_rt_esdf_query(
    const double *grid_ptr,
    size_t nx,
    size_t ny,
    size_t nz,
    double voxel_size,
    const double *origin_xyz3_ptr,
    const double *point_xyz3_ptr,
    double *out_distance,
    double *out_grad_xyz3,
    int32_t *out_in_bounds
);

/**
 * Lock-free atomic Seqlock writer for 8-byte-aligned ASMB shared-memory ring buffers (R15).
 *
 * Returns `0` on success, `-1` on null/invalid input, `-2` on dimension or alignment mismatch.
 */
int32_t aetheris_rt_asmb_atomic_write(
    uint8_t *shm_ptr,
    size_t shm_len,
    uint64_t timestamp_ns,
    double min_barrier_slack,
    double tank_energy,
    double watchdog_scale,
    const double *state_ptr,
    size_t state_dim,
    const double *u_nom_ptr,
    const double *u_filt_ptr,
    size_t control_dim,
    uint64_t *out_seq
);

/**
 * Lock-free atomic Seqlock reader for 8-byte-aligned ASMB shared-memory ring buffers (R15).
 *
 * Returns `0` on success, `1` when no frame exists yet or read was torn, `< 0` on error.
 */
int32_t aetheris_rt_asmb_atomic_read(
    const uint8_t *shm_ptr,
    size_t shm_len,
    size_t state_dim,
    size_t control_dim,
    size_t max_retries,
    uint64_t *out_seq,
    uint64_t *out_frame_index,
    uint64_t *out_timestamp_ns,
    double *out_min_slack,
    double *out_tank_energy,
    double *out_watchdog_scale,
    double *out_state_ptr,
    double *out_u_nom_ptr,
    double *out_u_filt_ptr
);

/**
 * Zero-heap C-ABI decentralized multi-agent separation CBF velocity filter.
 *
 * `neighbors_flat_ptr` uses stride-8 tuples: `[px, py, pz, vx, vy, vz, radius, priority]`.
 */
int32_t aetheris_rt_swarm_cbf_filter(
    const double *ego_pos_ptr,
    const double *ego_vel_ptr,
    const double *u_nom_ptr,
    size_t dim,
    double ego_radius,
    double ego_priority,
    const double *neighbors_flat_ptr,
    size_t n_neighbors,
    double alpha,
    const double *u_min_ptr,
    const double *u_max_ptr,
    double kd,
    size_t max_iters,
    double tol,
    double *u_out_ptr,
    double *out_min_slack,
    size_t *out_iters
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AETHERIS_RT_GATE_H */
