//! Zero-heap-allocation `#![no_std]` Control Barrier Function (CBF) safety filter,
//! 2nd-order HOCBF builder, weighted active-set/dual QP solver, Simplex braking fallback,
//! and watchdog TTL authority scaler.

use crate::math::{abs_f64, clamp_f64, is_finite_f64, max_f64};

pub const MAX_DIM: usize = 64;
pub const MAX_BARRIERS: usize = 128;

pub const CBF_STATUS_SAFE: i32 = 0;
pub const CBF_STATUS_UNSAFE_NO_SOLUTION: i32 = 1;
pub const CBF_STATUS_SIMPLEX_FALLBACK: i32 = 2;
pub const CBF_STATUS_INVALID_INPUT: i32 = -1;
pub const CBF_STATUS_DIM_MISMATCH: i32 = -2;

/// Box bounds and solver parameters shared across CBF-QP / Dykstra safety filters.
#[derive(Debug, Clone, Copy)]
pub struct SolverConfig<'a> {
    pub u_min: Option<&'a [f64]>,
    pub u_max: Option<&'a [f64]>,
    pub max_iters: usize,
    pub tol: f64,
}

/// Joint-space state, PD gains, limits, and solver configuration for [`pd_cbf_clamp`].
#[derive(Debug, Clone, Copy)]
pub struct PdClampParams<'a> {
    pub q: &'a [f64],
    pub q_dot: &'a [f64],
    pub q_des_nom: &'a [f64],
    pub q_dot_des: &'a [f64],
    pub tau_ff: &'a [f64],
    pub kp: &'a [f64],
    pub kd: &'a [f64],
    pub q_min: &'a [f64],
    pub q_max: &'a [f64],
    pub tau_max: &'a [f64],
    pub q_des_prev: Option<&'a [f64]>,
    pub dq_max: Option<&'a [f64]>,
    pub dt: f64,
    pub max_iters: usize,
    pub tol: f64,
}

/// Affine control barrier halfspace `a . u >= b` over the first `dim` entries of `a`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CbfHalfspace {
    pub a: [f64; MAX_DIM],
    pub b: f64,
}

impl CbfHalfspace {
    pub fn new(a_slice: &[f64], b: f64) -> Self {
        let mut a = [0.0_f64; MAX_DIM];
        let n = if a_slice.len() < MAX_DIM {
            a_slice.len()
        } else {
            MAX_DIM
        };
        let mut i = 0;
        while i < n {
            a[i] = a_slice[i];
            i += 1;
        }
        Self { a, b }
    }
}

/// Result status of the real-time CBF-QP projection / weighted QP solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbfStatus {
    Safe,
    UnsafeNoSolution,
    SimplexFallback,
    InfeasibleBox,
    InvalidInput,
    DimMismatch,
}

impl CbfStatus {
    #[inline]
    pub const fn to_c_code(self) -> i32 {
        match self {
            CbfStatus::Safe => CBF_STATUS_SAFE,
            CbfStatus::UnsafeNoSolution => CBF_STATUS_UNSAFE_NO_SOLUTION,
            CbfStatus::SimplexFallback => CBF_STATUS_SIMPLEX_FALLBACK,
            CbfStatus::InfeasibleBox | CbfStatus::InvalidInput => CBF_STATUS_INVALID_INPUT,
            CbfStatus::DimMismatch => CBF_STATUS_DIM_MISMATCH,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            CbfStatus::Safe => "safe",
            CbfStatus::UnsafeNoSolution => "unsafe_no_solution",
            CbfStatus::SimplexFallback => "simplex_braking_engaged",
            CbfStatus::InfeasibleBox => "infeasible_box",
            CbfStatus::InvalidInput => "invalid_input",
            CbfStatus::DimMismatch => "dim_mismatch",
        }
    }
}

/// Fixed-capacity stack result returned by [`dykstra_cbf_project`] and [`rt_cbf_filter_or_brake`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CbfFilterResult {
    pub status: CbfStatus,
    pub verified_safe: bool,
    pub u_filtered: [f64; MAX_DIM],
    pub dim: usize,
    pub min_barrier_slack: f64,
    pub iterations: usize,
}

impl CbfFilterResult {
    fn error(status: CbfStatus, dim: usize, u_nom: &[f64]) -> Self {
        let mut u_filtered = [0.0_f64; MAX_DIM];
        let mut n = if dim < MAX_DIM { dim } else { MAX_DIM };
        if u_nom.len() < n {
            n = u_nom.len();
        }
        let mut i = 0;
        while i < n {
            u_filtered[i] = if is_finite_f64(u_nom[i]) {
                u_nom[i]
            } else {
                0.0
            };
            i += 1;
        }
        Self {
            status,
            verified_safe: false,
            u_filtered,
            dim: n,
            min_barrier_slack: -1.0,
            iterations: 0,
        }
    }
}

/// Fixed-capacity stack result returned by [`weighted_cbf_qp_solve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedQpResult {
    pub status: CbfStatus,
    pub verified_safe: bool,
    pub u_filtered: [f64; MAX_DIM],
    pub dim: usize,
    pub min_hard_slack: f64,
    pub min_soft_slack: f64,
    pub total_soft_slack_l2: f64,
    pub objective_value: f64,
    pub iterations: usize,
}

impl WeightedQpResult {
    fn error(status: CbfStatus, dim: usize) -> Self {
        let n = if dim < MAX_DIM { dim } else { MAX_DIM };
        Self {
            status,
            verified_safe: false,
            u_filtered: [0.0_f64; MAX_DIM],
            dim: n,
            min_hard_slack: -1.0,
            min_soft_slack: -1.0,
            total_soft_slack_l2: 0.0,
            objective_value: 0.0,
            iterations: 0,
        }
    }
}

/// Build a 2nd-order High-Order CBF (HOCBF) halfspace `a . u >= b`:
///
/// ```text
/// L_g L_f h . u >= -(L_f^2 h + (alpha1 + alpha2) * h_dot + alpha1 * alpha2 * (h - conformal_margin))
/// ```
pub fn compute_hocbf_halfspace(
    h: f64,
    h_dot: f64,
    lf2_h: f64,
    lg_lf_h: &[f64],
    alpha1: f64,
    alpha2: f64,
    conformal_margin: f64,
) -> CbfHalfspace {
    let h_eff = h - conformal_margin;
    let b = -(lf2_h + (alpha1 + alpha2) * h_dot + alpha1 * alpha2 * h_eff);
    CbfHalfspace::new(lg_lf_h, b)
}

#[inline]
fn dot_n(a: &[f64], b: &[f64], dim: usize) -> f64 {
    let mut acc = 0.0_f64;
    let mut i = 0;
    while i < dim {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

#[inline]
fn clamp_box_dim(val: f64, d: usize, u_min: Option<&[f64]>, u_max: Option<&[f64]>) -> f64 {
    let mut out = val;
    if let Some(lo) = u_min {
        if out < lo[d] {
            out = lo[d];
        }
    }
    if let Some(hi) = u_max {
        if out > hi[d] {
            out = hi[d];
        }
    }
    out
}

/// Zero-heap-allocation Dykstra cyclic projection onto:
/// `{ u : a_j . u >= b_j for all j, u_min <= u <= u_max }`.
pub fn dykstra_cbf_project(
    u_nominal: &[f64],
    halfspaces: &[CbfHalfspace],
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    max_iters: usize,
    tol: f64,
) -> CbfFilterResult {
    let dim = u_nominal.len();
    if dim == 0 || dim > MAX_DIM || halfspaces.len() > MAX_BARRIERS {
        return CbfFilterResult::error(CbfStatus::DimMismatch, dim, u_nominal);
    }
    if let Some(lo) = u_min {
        if lo.len() != dim {
            return CbfFilterResult::error(CbfStatus::DimMismatch, dim, u_nominal);
        }
    }
    if let Some(hi) = u_max {
        if hi.len() != dim {
            return CbfFilterResult::error(CbfStatus::DimMismatch, dim, u_nominal);
        }
    }
    if !is_finite_f64(tol) || tol < 0.0 {
        return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nominal);
    }

    let mut d = 0;
    while d < dim {
        if !is_finite_f64(u_nominal[d]) {
            return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nominal);
        }
        if let Some(lo) = u_min {
            if !is_finite_f64(lo[d]) {
                return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nominal);
            }
        }
        if let Some(hi) = u_max {
            if !is_finite_f64(hi[d]) {
                return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nominal);
            }
        }
        if let (Some(lo), Some(hi)) = (u_min, u_max) {
            if lo[d] > hi[d] {
                return CbfFilterResult::error(CbfStatus::InfeasibleBox, dim, u_nominal);
            }
        }
        d += 1;
    }

    let m = halfspaces.len();
    let mut j = 0;
    while j < m {
        if !is_finite_f64(halfspaces[j].b) {
            return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nominal);
        }
        let mut i = 0;
        while i < dim {
            if !is_finite_f64(halfspaces[j].a[i]) {
                return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nominal);
            }
            i += 1;
        }
        j += 1;
    }

    let has_box = u_min.is_some() || u_max.is_some();
    let mut s_half = [[0.0_f64; MAX_DIM]; MAX_BARRIERS];
    let mut s_box = [0.0_f64; MAX_DIM];
    let mut w = [0.0_f64; MAX_DIM];
    d = 0;
    while d < dim {
        w[d] = u_nominal[d];
        d += 1;
    }

    let mut iters_used = 0usize;
    if m > 0 || has_box {
        let mut iter = 0usize;
        while iter < max_iters {
            iters_used = iter + 1;
            let mut converged = true;

            let mut h_idx = 0usize;
            while h_idx < m {
                let hs = &halfspaces[h_idx];
                let mut y = [0.0_f64; MAX_DIM];
                d = 0;
                while d < dim {
                    y[d] = w[d] + s_half[h_idx][d];
                    d += 1;
                }

                let a_norm2 = dot_n(&hs.a, &hs.a, dim);
                let viol = hs.b - dot_n(&hs.a, &y, dim);
                if !is_finite_f64(a_norm2) || !is_finite_f64(viol) {
                    return CbfFilterResult::error(CbfStatus::UnsafeNoSolution, dim, u_nominal);
                }
                let mut proj = y;
                if viol > 0.0 && a_norm2 > 1e-18 {
                    let step = viol / a_norm2;
                    d = 0;
                    while d < dim {
                        proj[d] = y[d] + step * hs.a[d];
                        d += 1;
                    }
                    converged = false;
                }

                d = 0;
                while d < dim {
                    let s_new = y[d] - proj[d];
                    if !is_finite_f64(s_new) || !is_finite_f64(proj[d]) {
                        return CbfFilterResult::error(CbfStatus::UnsafeNoSolution, dim, u_nominal);
                    }
                    if abs_f64(s_new - s_half[h_idx][d]) > tol {
                        converged = false;
                    }
                    s_half[h_idx][d] = s_new;
                    w[d] = proj[d];
                    d += 1;
                }
                h_idx += 1;
            }

            if has_box {
                d = 0;
                while d < dim {
                    let y = w[d] + s_box[d];
                    let proj = clamp_box_dim(y, d, u_min, u_max);
                    if abs_f64(proj - y) > tol {
                        converged = false;
                    }
                    let s_new = y - proj;
                    if !is_finite_f64(s_new) || !is_finite_f64(proj) {
                        return CbfFilterResult::error(CbfStatus::UnsafeNoSolution, dim, u_nominal);
                    }
                    if abs_f64(s_new - s_box[d]) > tol {
                        converged = false;
                    }
                    s_box[d] = s_new;
                    w[d] = proj;
                    d += 1;
                }
            }

            if converged {
                break;
            }
            iter += 1;
        }
    }

    let check_tol = max_f64(tol, 1e-6);
    let mut min_slack = if m == 0 { 0.0_f64 } else { f64::INFINITY };
    let mut h_idx = 0usize;
    while h_idx < m {
        let slack = dot_n(&halfspaces[h_idx].a, &w, dim) - halfspaces[h_idx].b;
        if !is_finite_f64(slack) {
            return CbfFilterResult::error(CbfStatus::UnsafeNoSolution, dim, u_nominal);
        }
        if slack < min_slack {
            min_slack = slack;
        }
        h_idx += 1;
    }

    let mut finite_ok = true;
    let mut box_ok = true;
    d = 0;
    while d < dim {
        if !is_finite_f64(w[d]) {
            finite_ok = false;
        }
        if let Some(lo) = u_min {
            if w[d] < lo[d] - check_tol {
                box_ok = false;
            }
        }
        if let Some(hi) = u_max {
            if w[d] > hi[d] + check_tol {
                box_ok = false;
            }
        }
        d += 1;
    }

    let verified =
        finite_ok && box_ok && (m == 0 || (is_finite_f64(min_slack) && min_slack >= -check_tol));
    CbfFilterResult {
        status: if verified {
            CbfStatus::Safe
        } else {
            CbfStatus::UnsafeNoSolution
        },
        verified_safe: verified,
        u_filtered: w,
        dim,
        min_barrier_slack: if is_finite_f64(min_slack) {
            min_slack
        } else {
            -1.0
        },
        iterations: iters_used,
    }
}

/// Zero-heap-allocation weighted active-set / dual coordinate-ascent QP solver:
///
/// ```text
/// min_{u, delta >= 0}  0.5 * u^T diag(H) u + c^T u + 0.5 * slack_weight * sum_{soft j} delta_j^2
/// s.t.                 a_j . u >= b_j             (hard_flags[j] != 0)
///                      a_j . u + delta_j >= b_j   (hard_flags[j] == 0)
///                      u_min <= u <= u_max
/// ```
///
/// Runs in `O(m * dim * iters)` over fixed stack buffers. Reports
/// `CbfStatus::UnsafeNoSolution` if any hard constraint cannot be satisfied within tolerance.
pub fn weighted_cbf_qp_solve(
    h_diag: &[f64],
    c_vec: &[f64],
    halfspaces: &[CbfHalfspace],
    hard_flags: &[u8],
    slack_weight: f64,
    cfg: &SolverConfig<'_>,
) -> WeightedQpResult {
    let &SolverConfig {
        u_min,
        u_max,
        max_iters,
        tol,
    } = cfg;
    let dim = h_diag.len();
    let m = halfspaces.len();
    if dim == 0 || dim > MAX_DIM || m > MAX_BARRIERS || c_vec.len() != dim || hard_flags.len() != m
    {
        return WeightedQpResult::error(CbfStatus::DimMismatch, dim);
    }
    if let Some(lo) = u_min {
        if lo.len() != dim {
            return WeightedQpResult::error(CbfStatus::DimMismatch, dim);
        }
    }
    if let Some(hi) = u_max {
        if hi.len() != dim {
            return WeightedQpResult::error(CbfStatus::DimMismatch, dim);
        }
    }
    if !is_finite_f64(tol) || tol < 0.0 || !is_finite_f64(slack_weight) || slack_weight < 0.0 {
        return WeightedQpResult::error(CbfStatus::InvalidInput, dim);
    }

    let mut d = 0usize;
    while d < dim {
        if !is_finite_f64(h_diag[d]) || h_diag[d] <= 0.0 || !is_finite_f64(c_vec[d]) {
            return WeightedQpResult::error(CbfStatus::InvalidInput, dim);
        }
        if let Some(lo) = u_min {
            if !is_finite_f64(lo[d]) {
                return WeightedQpResult::error(CbfStatus::InvalidInput, dim);
            }
        }
        if let Some(hi) = u_max {
            if !is_finite_f64(hi[d]) {
                return WeightedQpResult::error(CbfStatus::InvalidInput, dim);
            }
        }
        if let (Some(lo), Some(hi)) = (u_min, u_max) {
            if lo[d] > hi[d] {
                return WeightedQpResult::error(CbfStatus::InfeasibleBox, dim);
            }
        }
        d += 1;
    }

    let mut has_soft = false;
    let mut has_hard = false;
    let mut j = 0usize;
    while j < m {
        if !is_finite_f64(halfspaces[j].b) {
            return WeightedQpResult::error(CbfStatus::InvalidInput, dim);
        }
        let mut i = 0usize;
        while i < dim {
            if !is_finite_f64(halfspaces[j].a[i]) {
                return WeightedQpResult::error(CbfStatus::InvalidInput, dim);
            }
            i += 1;
        }
        if hard_flags[j] == 0 {
            has_soft = true;
        } else {
            has_hard = true;
        }
        j += 1;
    }
    if has_soft && slack_weight <= 0.0 {
        return WeightedQpResult::error(CbfStatus::InvalidInput, dim);
    }

    let mut h_inv = [0.0_f64; MAX_DIM];
    let mut z = [0.0_f64; MAX_DIM];
    let mut u = [0.0_f64; MAX_DIM];
    d = 0;
    while d < dim {
        h_inv[d] = 1.0 / h_diag[d];
        z[d] = -c_vec[d];
        let candidate = z[d] * h_inv[d];
        if !is_finite_f64(candidate) {
            return WeightedQpResult::error(CbfStatus::UnsafeNoSolution, dim);
        }
        u[d] = clamp_box_dim(candidate, d, u_min, u_max);
        d += 1;
    }

    let inv_rho = if has_soft { 1.0 / slack_weight } else { 0.0 };
    let mut d_jj = [0.0_f64; MAX_BARRIERS];
    j = 0;
    while j < m {
        let mut acc = 0.0_f64;
        let mut i = 0usize;
        while i < dim {
            let a_ji = halfspaces[j].a[i];
            acc += a_ji * a_ji * h_inv[i];
            i += 1;
        }
        if hard_flags[j] == 0 {
            acc += inv_rho;
        }
        if !is_finite_f64(acc) {
            return WeightedQpResult::error(CbfStatus::UnsafeNoSolution, dim);
        }
        d_jj[j] = acc;
        j += 1;
    }

    let mut lambda = [0.0_f64; MAX_BARRIERS];
    let mut iters_used = 0usize;
    if m > 0 && max_iters > 0 {
        let mut iter = 0usize;
        while iter < max_iters {
            iters_used = iter + 1;
            let mut max_delta = 0.0_f64;
            let mut max_kkt_viol = 0.0_f64;

            j = 0;
            while j < m {
                let is_soft = hard_flags[j] == 0;
                let au = dot_n(&halfspaces[j].a, &u, dim);
                let r_j = halfspaces[j].b - au - if is_soft { lambda[j] * inv_rho } else { 0.0 };
                if !is_finite_f64(r_j) {
                    return WeightedQpResult::error(CbfStatus::UnsafeNoSolution, dim);
                }

                if d_jj[j] > 1e-18 {
                    let candidate = lambda[j] + r_j / d_jj[j];
                    if !is_finite_f64(candidate) {
                        return WeightedQpResult::error(CbfStatus::UnsafeNoSolution, dim);
                    }
                    let lam_new = candidate.clamp(0.0, 1e12);
                    let d_lam = lam_new - lambda[j];
                    let ad = abs_f64(d_lam);
                    if ad > max_delta {
                        max_delta = ad;
                    }
                    if ad > 0.0 {
                        lambda[j] = lam_new;
                        d = 0;
                        while d < dim {
                            z[d] += d_lam * halfspaces[j].a[d];
                            let candidate = z[d] * h_inv[d];
                            if !is_finite_f64(candidate) {
                                return WeightedQpResult::error(CbfStatus::UnsafeNoSolution, dim);
                            }
                            u[d] = clamp_box_dim(candidate, d, u_min, u_max);
                            d += 1;
                        }
                    }
                }

                let au_after = dot_n(&halfspaces[j].a, &u, dim);
                if !is_finite_f64(au_after) {
                    return WeightedQpResult::error(CbfStatus::UnsafeNoSolution, dim);
                }
                let kkt_r = if is_soft {
                    let g = halfspaces[j].b - au_after - lambda[j] * inv_rho;
                    if lambda[j] > 0.0 || g > 0.0 {
                        abs_f64(g)
                    } else {
                        0.0
                    }
                } else {
                    let g = halfspaces[j].b - au_after;
                    if g > 0.0 {
                        g
                    } else {
                        0.0
                    }
                };
                if kkt_r > max_kkt_viol {
                    max_kkt_viol = kkt_r;
                }

                j += 1;
            }

            if max_delta <= tol && max_kkt_viol <= tol {
                break;
            }
            iter += 1;
        }
    }

    let check_tol = max_f64(tol, 1e-6);
    let mut min_hard_slack = if has_hard { f64::INFINITY } else { 0.0 };
    let mut min_soft_slack = if has_soft { f64::INFINITY } else { 0.0 };
    let mut total_soft_slack_l2 = 0.0_f64;

    j = 0;
    while j < m {
        let slack = dot_n(&halfspaces[j].a, &u, dim) - halfspaces[j].b;
        if !is_finite_f64(slack) {
            return WeightedQpResult::error(CbfStatus::UnsafeNoSolution, dim);
        }
        if hard_flags[j] != 0 {
            if slack < min_hard_slack {
                min_hard_slack = slack;
            }
        } else {
            if slack < min_soft_slack {
                min_soft_slack = slack;
            }
            if slack < 0.0 {
                total_soft_slack_l2 += slack * slack;
            }
        }
        j += 1;
    }

    let mut obj = 0.5 * slack_weight * total_soft_slack_l2;
    let mut finite_ok = true;
    let mut box_ok = true;
    d = 0;
    while d < dim {
        if !is_finite_f64(u[d]) {
            finite_ok = false;
        }
        if let Some(lo) = u_min {
            if u[d] < lo[d] - check_tol {
                box_ok = false;
            }
        }
        if let Some(hi) = u_max {
            if u[d] > hi[d] + check_tol {
                box_ok = false;
            }
        }
        obj += 0.5 * h_diag[d] * u[d] * u[d] + c_vec[d] * u[d];
        d += 1;
    }

    let hard_ok = !has_hard || (is_finite_f64(min_hard_slack) && min_hard_slack >= -check_tol);
    let verified = finite_ok && box_ok && hard_ok && is_finite_f64(obj);

    WeightedQpResult {
        status: if verified {
            CbfStatus::Safe
        } else {
            CbfStatus::UnsafeNoSolution
        },
        verified_safe: verified,
        u_filtered: u,
        dim,
        min_hard_slack: if is_finite_f64(min_hard_slack) {
            min_hard_slack
        } else {
            -1.0
        },
        min_soft_slack: if is_finite_f64(min_soft_slack) {
            min_soft_slack
        } else {
            -1.0
        },
        total_soft_slack_l2,
        objective_value: if is_finite_f64(obj) { obj } else { 0.0 },
        iterations: iters_used,
    }
}

/// Simplex safety controller fallback: active velocity damping clipped to `[u_min, u_max]`.
pub fn simplex_damping_brake(
    velocity: &[f64],
    damping_gain: f64,
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    out: &mut [f64],
) -> usize {
    let mut n = if velocity.len() < out.len() {
        velocity.len()
    } else {
        out.len()
    };
    if n > MAX_DIM {
        n = MAX_DIM;
    }
    let gain = if is_finite_f64(damping_gain) && damping_gain >= 0.0 {
        damping_gain
    } else {
        1.0
    };
    let mut i = 0usize;
    while i < n {
        let v = if is_finite_f64(velocity[i]) {
            velocity[i]
        } else {
            0.0
        };
        let mut u = -gain * v;
        if let Some(lo) = u_min {
            if i < lo.len() && is_finite_f64(lo[i]) && u < lo[i] {
                u = lo[i];
            }
        }
        if let Some(hi) = u_max {
            if i < hi.len() && is_finite_f64(hi[i]) && u > hi[i] {
                u = hi[i];
            }
        }
        out[i] = u;
        i += 1;
    }
    n
}

/// Combined real-time filter: runs Dykstra CBF-QP projection and, if infeasible,
/// engages [`simplex_damping_brake`] with status `CbfStatus::SimplexFallback`.
pub fn rt_cbf_filter_or_brake(
    u_nominal: &[f64],
    velocity: &[f64],
    halfspaces: &[CbfHalfspace],
    damping_gain: f64,
    cfg: &SolverConfig<'_>,
) -> CbfFilterResult {
    let &SolverConfig {
        u_min,
        u_max,
        max_iters,
        tol,
    } = cfg;
    if velocity.len() != u_nominal.len() {
        return CbfFilterResult::error(CbfStatus::DimMismatch, u_nominal.len(), u_nominal);
    }
    let mut res = dykstra_cbf_project(u_nominal, halfspaces, u_min, u_max, max_iters, tol);
    if res.status == CbfStatus::UnsafeNoSolution && res.dim > 0 {
        let mut brake_buf = [0.0_f64; MAX_DIM];
        let written = simplex_damping_brake(velocity, damping_gain, u_min, u_max, &mut brake_buf);
        let mut i = 0usize;
        while i < res.dim && i < written {
            res.u_filtered[i] = brake_buf[i];
            i += 1;
        }
        let m = halfspaces.len();
        let mut min_slack = if m == 0 { 0.0_f64 } else { f64::INFINITY };
        let mut h_idx = 0usize;
        while h_idx < m {
            let slack = dot_n(&halfspaces[h_idx].a, &res.u_filtered, res.dim) - halfspaces[h_idx].b;
            if slack < min_slack {
                min_slack = slack;
            }
            h_idx += 1;
        }
        res.min_barrier_slack = if is_finite_f64(min_slack) {
            min_slack
        } else {
            -1.0
        };
        res.status = CbfStatus::SimplexFallback;
    }
    res
}

/// Zero-heap-allocation Motor-PD CBF clamp: transforms torque-space halfspaces
/// `A_tau * tau >= b_tau` into safe PD position targets `q_des`.
pub fn pd_cbf_clamp(
    a_tau_flat: &[f64],
    b_tau: &[f64],
    m_barriers: usize,
    params: &PdClampParams<'_>,
) -> CbfFilterResult {
    let &PdClampParams {
        q,
        q_dot,
        q_des_nom,
        q_dot_des,
        tau_ff,
        kp,
        kd,
        q_min,
        q_max,
        tau_max,
        q_des_prev,
        dq_max,
        dt,
        max_iters,
        tol,
    } = params;
    let dim = q.len();
    if dim == 0
        || dim > MAX_DIM
        || m_barriers > MAX_BARRIERS
        || q_dot.len() != dim
        || q_des_nom.len() != dim
        || q_dot_des.len() != dim
        || tau_ff.len() != dim
        || kp.len() != dim
        || kd.len() != dim
        || q_min.len() != dim
        || q_max.len() != dim
        || tau_max.len() != dim
    {
        return CbfFilterResult::error(CbfStatus::DimMismatch, dim, q_des_nom);
    }

    let mut lo = [0.0_f64; MAX_DIM];
    let mut hi = [0.0_f64; MAX_DIM];
    let mut tau_bias = [0.0_f64; MAX_DIM];
    let mut d = 0usize;
    while d < dim {
        let kp_d = if kp[d] > 0.0 { kp[d] } else { 0.0 };
        let mut l = q_min[d];
        let mut h = q_max[d];
        if kp_d > 1e-6 {
            let margin = abs_f64(tau_max[d]) / kp_d;
            if q[d] - margin > l {
                l = q[d] - margin;
            }
            if q[d] + margin < h {
                h = q[d] + margin;
            }
        }
        if let (Some(qp), Some(dqm)) = (q_des_prev, dq_max) {
            let dt_pos = if dt > 0.0 { dt } else { 0.0 };
            let step = abs_f64(dqm[d]) * dt_pos;
            if qp[d] - step > l {
                l = qp[d] - step;
            }
            if qp[d] + step < h {
                h = qp[d] + step;
            }
        }
        if l > h {
            l = h;
        }
        lo[d] = l;
        hi[d] = h;
        let kd_pos = if kd[d] > 0.0 { kd[d] } else { 0.0 };
        tau_bias[d] = tau_ff[d] - kp_d * q[d] + kd_pos * (q_dot_des[d] - q_dot[d]);
        d += 1;
    }

    let mut hs_buf = [CbfHalfspace {
        a: [0.0_f64; MAX_DIM],
        b: 0.0,
    }; MAX_BARRIERS];
    if m_barriers > 0 {
        if a_tau_flat.len() < m_barriers * dim || b_tau.len() < m_barriers {
            return CbfFilterResult::error(CbfStatus::DimMismatch, dim, q_des_nom);
        }
        let mut j = 0usize;
        while j < m_barriers {
            let base = j * dim;
            let mut bias_dot = 0.0_f64;
            let mut c = 0usize;
            while c < dim {
                let a_jc = a_tau_flat[base + c];
                let kp_c = if kp[c] > 0.0 { kp[c] } else { 0.0 };
                hs_buf[j].a[c] = a_jc * kp_c;
                bias_dot += a_jc * tau_bias[c];
                c += 1;
            }
            hs_buf[j].b = b_tau[j] - bias_dot;
            j += 1;
        }
    }

    dykstra_cbf_project(
        q_des_nom,
        &hs_buf[..m_barriers],
        Some(&lo[..dim]),
        Some(&hi[..dim]),
        max_iters,
        tol,
    )
}

pub(crate) fn checked_matrix_len(dim: usize, rows: usize) -> Option<usize> {
    if dim == 0 || dim > MAX_DIM || rows > MAX_BARRIERS {
        None
    } else {
        dim.checked_mul(rows)
    }
}

/// Zero-heap-allocation flat-matrix wrapper for [`dykstra_cbf_project`].
pub fn dykstra_cbf_project_flat(
    a_flat: &[f64],
    b_vec: &[f64],
    m_barriers: usize,
    u_nominal: &[f64],
    cfg: &SolverConfig<'_>,
) -> CbfFilterResult {
    let &SolverConfig {
        u_min,
        u_max,
        max_iters,
        tol,
    } = cfg;
    let dim = u_nominal.len();
    let Some(needed) = checked_matrix_len(dim,m_barriers) else {
        return CbfFilterResult::error(CbfStatus::DimMismatch, dim, u_nominal);
    };
    if !is_finite_f64(tol) || tol < 0.0 {
        return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nominal);
    }
    let mut hs_buf = [CbfHalfspace {
        a: [0.0_f64; MAX_DIM],
        b: 0.0,
    }; MAX_BARRIERS];
    if m_barriers > 0 {
        if a_flat.len() < needed || b_vec.len() < m_barriers {
            return CbfFilterResult::error(CbfStatus::DimMismatch, dim, u_nominal);
        }
        let mut j = 0usize;
        while j < m_barriers {
            let base = j * dim;
            let mut c = 0usize;
            while c < dim {
                hs_buf[j].a[c] = a_flat[base + c];
                c += 1;
            }
            hs_buf[j].b = b_vec[j];
            j += 1;
        }
    }
    dykstra_cbf_project(
        u_nominal,
        &hs_buf[..m_barriers],
        u_min,
        u_max,
        max_iters,
        tol,
    )
}

/// Zero-heap-allocation flat-matrix wrapper for [`rt_cbf_filter_or_brake`].
pub fn rt_cbf_filter_or_brake_flat(
    a_flat: &[f64],
    b_vec: &[f64],
    m_barriers: usize,
    u_nominal: &[f64],
    velocity: &[f64],
    damping_gain: f64,
    cfg: &SolverConfig<'_>,
) -> CbfFilterResult {
    let tol = cfg.tol;
    let dim = u_nominal.len();
    if dim == 0 || dim > MAX_DIM || m_barriers > MAX_BARRIERS || velocity.len() != dim {
        return CbfFilterResult::error(CbfStatus::DimMismatch, dim, u_nominal);
    }
    if !is_finite_f64(tol) || tol < 0.0 {
        return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nominal);
    }
    let mut hs_buf = [CbfHalfspace {
        a: [0.0_f64; MAX_DIM],
        b: 0.0,
    }; MAX_BARRIERS];
    if m_barriers > 0 {
        let needed = m_barriers * dim;
        if a_flat.len() < needed || b_vec.len() < m_barriers {
            return CbfFilterResult::error(CbfStatus::DimMismatch, dim, u_nominal);
        }
        let mut j = 0usize;
        while j < m_barriers {
            let base = j * dim;
            let mut c = 0usize;
            while c < dim {
                hs_buf[j].a[c] = a_flat[base + c];
                c += 1;
            }
            hs_buf[j].b = b_vec[j];
            j += 1;
        }
    }
    rt_cbf_filter_or_brake(
        u_nominal,
        velocity,
        &hs_buf[..m_barriers],
        damping_gain,
        cfg,
    )
}

/// Deterministic dead-man watchdog authority scaler.
///
/// Returns `1.0` when `0 <= age_ms <= ttl_ms`, linearly decays from `1.0` to `0.0`
/// over `(ttl_ms, ttl_ms + ramp_ms]`, and fails closed (`0.0`) on invalid/negative ages.
pub fn watchdog_authority_scale(age_ms: f64, ttl_ms: f64, ramp_ms: f64) -> f64 {
    if !is_finite_f64(age_ms) || !is_finite_f64(ttl_ms) || age_ms < 0.0 || ttl_ms < 0.0 {
        return 0.0;
    }
    if age_ms <= ttl_ms {
        return 1.0;
    }
    if !is_finite_f64(ramp_ms) || ramp_ms <= 0.0 {
        return 0.0;
    }
    let excess = age_ms - ttl_ms;
    let raw = 1.0 - excess / ramp_ms;
    clamp_f64(raw, 0.0, 1.0)
}

/// Zero-heap `#![no_std]` decentralized multi-agent separation CBF velocity filter.
///
/// Packs pairwise squared-distance CBF halfspaces for `n_neighbors` neighbors given as
/// stride-8 tuples `[px, py, pz, vx, vy, vz, radius, priority]` with priority-weighted
/// responsibility share `omega = neigh_priority / (ego_priority + neigh_priority)`.
#[allow(clippy::too_many_arguments)]
pub fn rt_swarm_cbf_filter(
    ego_pos: &[f64],
    ego_vel: &[f64],
    u_nom: &[f64],
    ego_radius: f64,
    ego_priority: f64,
    neighbors_flat: &[f64],
    n_neighbors: usize,
    alpha: f64,
    u_min: Option<&[f64]>,
    u_max: Option<&[f64]>,
    kd: f64,
    max_iters: usize,
    tol: f64,
) -> CbfFilterResult {
    let dim = ego_pos.len();
    if (dim != 2 && dim != 3)
        || ego_vel.len() != dim
        || u_nom.len() != dim
        || n_neighbors > MAX_BARRIERS
    {
        return CbfFilterResult::error(CbfStatus::DimMismatch, dim, u_nom);
    }
    if !is_finite_f64(ego_radius)
        || ego_radius < 0.0
        || !is_finite_f64(ego_priority)
        || ego_priority <= 0.0
        || !is_finite_f64(alpha)
        || alpha <= 0.0
        || !is_finite_f64(kd)
        || kd < 0.0
        || !is_finite_f64(tol)
        || tol < 0.0
    {
        return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nom);
    }
    let mut k = 0usize;
    while k < dim {
        if !is_finite_f64(ego_pos[k]) || !is_finite_f64(ego_vel[k]) || !is_finite_f64(u_nom[k]) {
            return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nom);
        }
        k += 1;
    }

    let mut hs_buf = [CbfHalfspace {
        a: [0.0_f64; MAX_DIM],
        b: 0.0,
    }; MAX_BARRIERS];

    if n_neighbors > 0 {
        let needed = n_neighbors * 8;
        if neighbors_flat.len() < needed {
            return CbfFilterResult::error(CbfStatus::DimMismatch, dim, u_nom);
        }
        let mut j = 0usize;
        while j < n_neighbors {
            let off = j * 8;
            let mut m = 0usize;
            while m < 8 {
                if !is_finite_f64(neighbors_flat[off + m]) {
                    return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nom);
                }
                m += 1;
            }
            let neigh_rad = neighbors_flat[off + 6];
            let neigh_prio = neighbors_flat[off + 7];
            if neigh_rad < 0.0 || neigh_prio <= 0.0 {
                return CbfFilterResult::error(CbfStatus::InvalidInput, dim, u_nom);
            }

            let mut dp = [0.0_f64; 3];
            let mut dist_sq = 0.0_f64;
            let mut dp_v = 0.0_f64;
            let mut c = 0usize;
            while c < dim {
                dp[c] = ego_pos[c] - neighbors_flat[off + c];
                dist_sq += dp[c] * dp[c];
                dp_v += dp[c] * neighbors_flat[off + 3 + c];
                c += 1;
            }

            let r_safe = ego_radius + neigh_rad;
            let omega = neigh_prio / (ego_priority + neigh_prio);
            if dist_sq <= 1e-18 {
                hs_buf[j].a[0] = 1.0;
                hs_buf[j].b = alpha * omega * r_safe * r_safe;
            } else {
                let mut c2 = 0usize;
                while c2 < dim {
                    hs_buf[j].a[c2] = 2.0 * dp[c2];
                    c2 += 1;
                }
                hs_buf[j].b = -alpha * omega * (dist_sq - r_safe * r_safe) + 2.0 * dp_v;
            }
            j += 1;
        }
    }

    rt_cbf_filter_or_brake(
        u_nom,
        ego_vel,
        &hs_buf[..n_neighbors],
        kd,
        &SolverConfig {
            u_min,
            u_max,
            max_iters,
            tol,
        },
    )
}

/// Physical-epistemic sensor uncertainty inputs for 1 kHz CBF margin inflation (`v0.24`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpistemicUncertaintyEnvelope {
    pub observation_age_s: f64,
    pub max_age_s: f64,
    pub registration_error_m: f64,
    pub max_registration_error_m: f64,
    pub regime_residual: f64,
    pub regime_tolerance: f64,
    pub lipschitz_h: f64,
    pub max_velocity_rad_s: f64,
    pub scale_preserved: bool,
    pub lineage_verified: bool,
}

/// Result of `#![no_std]` epistemic CBF margin evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpistemicMarginResult {
    pub admitted: bool,
    pub margin_inflation: f64,
    pub authority_scale: f64,
    pub crossfade_to_damping: bool,
}

impl EpistemicMarginResult {
    #[inline]
    const fn reject() -> Self {
        Self {
            admitted: false,
            margin_inflation: 0.0,
            authority_scale: 0.0,
            crossfade_to_damping: true,
        }
    }
}

/// Compute monotonic non-negative CBF margin inflation from epistemic provenance & uncertainty.
///
/// Fails closed (`admitted = false`, `crossfade_to_damping = true`) whenever any input is
/// non-finite, scale or lineage provenance is invalid, AoI exceeds `max_age_s`, or 3D
/// landmark registration residual exceeds `max_registration_error_m`.
pub fn compute_epistemic_cbf_margin(env: &EpistemicUncertaintyEnvelope) -> EpistemicMarginResult {
    if !is_finite_f64(env.observation_age_s)
        || !is_finite_f64(env.max_age_s)
        || !is_finite_f64(env.registration_error_m)
        || !is_finite_f64(env.max_registration_error_m)
        || !is_finite_f64(env.regime_residual)
        || !is_finite_f64(env.regime_tolerance)
        || !is_finite_f64(env.lipschitz_h)
        || !is_finite_f64(env.max_velocity_rad_s)
    {
        return EpistemicMarginResult::reject();
    }
    if env.observation_age_s < 0.0
        || env.max_age_s <= 0.0
        || env.registration_error_m < 0.0
        || env.max_registration_error_m <= 0.0
        || env.regime_tolerance < 0.0
        || env.lipschitz_h < 0.0
        || env.max_velocity_rad_s < 0.0
    {
        return EpistemicMarginResult::reject();
    }
    if !env.scale_preserved || !env.lineage_verified {
        return EpistemicMarginResult::reject();
    }
    if env.observation_age_s > env.max_age_s
        || env.registration_error_m > env.max_registration_error_m
    {
        return EpistemicMarginResult::reject();
    }

    let excess_regime = max_f64(0.0, abs_f64(env.regime_residual) - env.regime_tolerance);
    // Legacy geometry assumes a 0.5 m effective radius and a residual in metres.
    let age_drift = 0.5 * env.max_velocity_rad_s * env.observation_age_s;
    let raw_unc = env.registration_error_m + excess_regime + age_drift;
    let delta_h = env.lipschitz_h * raw_unc;
    if !is_finite_f64(delta_h) || delta_h < 0.0 {
        return EpistemicMarginResult::reject();
    }

    let age_ratio = env.observation_age_s / env.max_age_s;
    let reg_ratio = env.registration_error_m / env.max_registration_error_m;
    let worst = max_f64(age_ratio, reg_ratio);
    let ramp = max_f64(0.0, worst - 0.5) / 0.5;
    let auth = clamp_f64(1.0 - 0.5 * ramp, 0.25, 1.0);

    EpistemicMarginResult {
        admitted: true,
        margin_inflation: delta_h,
        authority_scale: auth,
        crossfade_to_damping: false,
    }
}

/// Geometry-aware margin. The caller supplies a calibrated upper bound on
/// observed point speed in m/s and the residual and tolerance in metres.
pub fn point_speed_margin(
    env: &EpistemicUncertaintyEnvelope,
    point_speed_m_s: f64,
    calibrated: bool,
) -> EpistemicMarginResult {
    if !calibrated || !is_finite_f64(point_speed_m_s) || point_speed_m_s < 0.0 {
        return EpistemicMarginResult::reject();
    }
    let mut mapped = *env;
    mapped.max_velocity_rad_s = point_speed_m_s / 0.5;
    compute_epistemic_cbf_margin(&mapped)
}

/// `#![no_std]` 2-step kinematic preview PD torque law avoiding interior over-damping.
#[allow(clippy::too_many_arguments)]
pub fn preview_pd_torque_step(
    q: &[f64],
    dq: &[f64],
    q_target: &[f64],
    q_min: &[f64],
    q_max: &[f64],
    tau_max: &[f64],
    kp: f64,
    kd_nominal: f64,
    kd_boundary: f64,
    dt: f64,
    preview_steps: u32,
    epistemic_margin: f64,
    boundary_band_rad: f64,
    out_tau: &mut [f64],
) -> bool {
    let n = q.len();
    if n == 0
        || n > MAX_DIM
        || dq.len() != n
        || q_target.len() != n
        || q_min.len() != n
        || q_max.len() != n
        || tau_max.len() != n
        || out_tau.len() < n
    {
        return false;
    }
    if !is_finite_f64(kp)
        || !is_finite_f64(kd_nominal)
        || !is_finite_f64(kd_boundary)
        || !is_finite_f64(dt)
        || !is_finite_f64(epistemic_margin)
        || !is_finite_f64(boundary_band_rad)
        || kp < 0.0
        || kd_nominal < 0.0
        || kd_boundary < kd_nominal
        || dt <= 0.0
        || epistemic_margin < 0.0
        || boundary_band_rad <= 0.0
    {
        return false;
    }

    let horizon_s = (preview_steps as f64) * dt;
    let mut j = 0usize;
    while j < n {
        if !is_finite_f64(q[j])
            || !is_finite_f64(dq[j])
            || !is_finite_f64(q_target[j])
            || !is_finite_f64(q_min[j])
            || !is_finite_f64(q_max[j])
            || !is_finite_f64(tau_max[j])
            || q_min[j] > q_max[j]
            || tau_max[j] < 0.0
        {
            return false;
        }
        let mut lo = q_min[j] + epistemic_margin;
        let mut hi = q_max[j] - epistemic_margin;
        if lo > hi {
            let mid = 0.5 * (q_min[j] + q_max[j]);
            lo = mid;
            hi = mid;
        }
        let q_pred = q[j] + dq[j] * horizon_s;
        let dist_lo = q_pred - lo;
        let dist_hi = hi - q_pred;
        let nearest = if dist_lo < dist_hi { dist_lo } else { dist_hi };
        let blend = if nearest >= boundary_band_rad {
            0.0
        } else if nearest <= 0.0 {
            1.0
        } else {
            1.0 - (nearest / boundary_band_rad)
        };
        let kd_eff = kd_nominal + blend * (kd_boundary - kd_nominal);
        let q_des = clamp_f64(q_target[j], lo, hi);
        let raw = kp * (q_des - q[j]) - kd_eff * dq[j];
        out_tau[j] = clamp_f64(raw, -tau_max[j], tau_max[j]);
        j += 1;
    }
    true
}
