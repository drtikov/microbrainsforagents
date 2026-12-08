//! Zero-heap `#![no_std]` 3D collision & perception primitives:
//! - GJK convex-polytope distance & closest separating normal (`gjk_distance_convex`)
//! - 3D ESDF trilinear interpolation & finite-difference unit gradient (`esdf_query_distance_grad`)
//! - ESDF-to-CBF halfspace conversion (`esdf_to_cbf_halfspace`)

use crate::math::{abs_f64, clamp_f64, floor_f64, is_finite_f64, sqrt_f64};
use crate::rt_cbf::{CbfHalfspace, MAX_DIM};

pub const MAX_CONVEX_VERTS: usize = 32;
const MAX_GJK_ITERS: usize = 64;

/// Output of [`gjk_distance_convex`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GjkResult {
    pub distance: f64,
    pub intersecting: bool,
    pub normal: [f64; 3],
    pub iterations: usize,
}

/// Output of [`esdf_query_distance_grad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EsdfSample {
    pub distance: f64,
    pub gradient: [f64; 3],
    pub in_bounds: bool,
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    sqrt_f64(dot3(a, a))
}

#[inline]
fn normalize3_or_z(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-12 && is_finite_f64(n) {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn validate_verts(verts: &[[f64; 3]]) -> bool {
    if verts.is_empty() || verts.len() > MAX_CONVEX_VERTS {
        return false;
    }
    let mut i = 0usize;
    while i < verts.len() {
        let v = verts[i];
        if !is_finite_f64(v[0]) || !is_finite_f64(v[1]) || !is_finite_f64(v[2]) {
            return false;
        }
        i += 1;
    }
    true
}

fn centroid3(verts: &[[f64; 3]]) -> [f64; 3] {
    let mut sum = [0.0_f64; 3];
    let mut i = 0usize;
    while i < verts.len() {
        sum[0] += verts[i][0];
        sum[1] += verts[i][1];
        sum[2] += verts[i][2];
        i += 1;
    }
    let inv = 1.0 / (verts.len() as f64);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

fn support_point(verts: &[[f64; 3]], dir: [f64; 3]) -> [f64; 3] {
    let mut best = verts[0];
    let mut best_dot = dot3(best, dir);
    let mut i = 1usize;
    while i < verts.len() {
        let d = dot3(verts[i], dir);
        if d > best_dot {
            best_dot = d;
            best = verts[i];
        }
        i += 1;
    }
    best
}

#[inline]
fn minkowski_support(verts_a: &[[f64; 3]], verts_b: &[[f64; 3]], dir: [f64; 3]) -> [f64; 3] {
    let pa = support_point(verts_a, dir);
    let pb = support_point(verts_b, [-dir[0], -dir[1], -dir[2]]);
    sub3(pa, pb)
}

fn closest_point_segment(a: [f64; 3], b: [f64; 3]) -> ([f64; 3], [[f64; 3]; 4], usize) {
    let ab = sub3(b, a);
    let denom = dot3(ab, ab);
    let mut out = [[0.0_f64; 3]; 4];
    if denom <= 1e-24 {
        out[0] = a;
        return (a, out, 1);
    }
    let t = dot3([-a[0], -a[1], -a[2]], ab) / denom;
    if t <= 0.0 {
        out[0] = a;
        (a, out, 1)
    } else if t >= 1.0 {
        out[0] = b;
        (b, out, 1)
    } else {
        out[0] = a;
        out[1] = b;
        (add3(a, scale3(ab, t)), out, 2)
    }
}

/// Closest point on triangle `(a, b, c)` to the origin (Ericson Voronoi regions).
fn closest_point_triangle(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [[f64; 3]; 4], usize) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = [-a[0], -a[1], -a[2]];

    let mut out = [[0.0_f64; 3]; 4];

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        out[0] = a;
        return (a, out, 1);
    }

    let bp = [-b[0], -b[1], -b[2]];
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        out[0] = b;
        return (b, out, 1);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        if denom > 1e-24 {
            let v = d1 / denom;
            out[0] = a;
            out[1] = b;
            return (add3(a, scale3(ab, v)), out, 2);
        }
        out[0] = a;
        return (a, out, 1);
    }

    let cp = [-c[0], -c[1], -c[2]];
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        out[0] = c;
        return (c, out, 1);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        if denom > 1e-24 {
            let w = d2 / denom;
            out[0] = a;
            out[1] = c;
            return (add3(a, scale3(ac, w)), out, 2);
        }
        out[0] = a;
        return (a, out, 1);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        if denom > 1e-24 {
            let w = (d4 - d3) / denom;
            out[0] = b;
            out[1] = c;
            return (add3(b, scale3(sub3(c, b), w)), out, 2);
        }
        out[0] = b;
        return (b, out, 1);
    }

    let sum = va + vb + vc;
    if sum <= 1e-24 {
        return closest_point_segment(a, b);
    }
    let denom = 1.0 / sum;
    let v = vb * denom;
    let w = vc * denom;
    let pt = add3(a, add3(scale3(ab, v), scale3(ac, w)));
    out[0] = a;
    out[1] = b;
    out[2] = c;
    (pt, out, 3)
}

/// Closest point on tetrahedron `s[0..4]` to the origin; returns `(closest, new_simplex, new_len, inside)`.
fn closest_point_tetrahedron(s: &[[f64; 3]; 4]) -> ([f64; 3], [[f64; 3]; 4], usize, bool) {
    let faces: [(usize, usize, usize, usize); 4] =
        [(0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2), (1, 3, 2, 0)];

    let mut best_dist2 = f64::INFINITY;
    let mut best_pt = [0.0_f64; 3];
    let mut best_simplex = *s;
    let mut best_len = 4usize;
    let mut any_outside = false;

    let mut f = 0usize;
    while f < 4 {
        let (i0, i1, i2, opp) = faces[f];
        let p = s[i0];
        let q = s[i1];
        let r = s[i2];
        let o = s[opp];
        let mut n = cross3(sub3(q, p), sub3(r, p));
        let opp_dot = dot3(n, sub3(o, p));
        if opp_dot > 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        let n_norm = norm3(n);
        let o_norm = norm3(sub3(o, p));
        let degenerate = n_norm <= 1e-18 || abs_f64(opp_dot) <= 1e-14 * n_norm * o_norm;
        let outside = degenerate || dot3(n, [-p[0], -p[1], -p[2]]) > 0.0;

        if outside {
            any_outside = true;
            let (cand_pt, cand_s, cand_len) = closest_point_triangle(p, q, r);
            let d2 = dot3(cand_pt, cand_pt);
            if d2 < best_dist2 {
                best_dist2 = d2;
                best_pt = cand_pt;
                best_simplex = cand_s;
                best_len = cand_len;
            }
        }
        f += 1;
    }

    if !any_outside {
        return ([0.0, 0.0, 0.0], *s, 4, true);
    }
    (best_pt, best_simplex, best_len, false)
}

/// Zero-heap GJK distance + closest separating unit normal between two convex polytopes.
///
/// The returned `normal` points from `verts_b` toward `verts_a`. On invalid, empty,
/// oversized (`> MAX_CONVEX_VERTS`), or non-finite inputs, fails closed with
/// `intersecting = true, distance = 0.0`.
pub fn gjk_distance_convex(verts_a: &[[f64; 3]], verts_b: &[[f64; 3]]) -> GjkResult {
    if !validate_verts(verts_a) || !validate_verts(verts_b) {
        return GjkResult {
            distance: 0.0,
            intersecting: true,
            normal: [0.0, 0.0, 1.0],
            iterations: 0,
        };
    }

    let ca = centroid3(verts_a);
    let cb = centroid3(verts_b);
    let diff_c = sub3(ca, cb);
    let fallback_normal = normalize3_or_z(diff_c);
    let initial_dir = if dot3(diff_c, diff_c) > 1e-24 {
        diff_c
    } else {
        [1.0, 0.0, 0.0]
    };

    let p0 = minkowski_support(verts_a, verts_b, initial_dir);
    let mut simplex = [[0.0_f64; 3]; 4];
    simplex[0] = p0;
    let mut s_len = 1usize;
    let mut v = p0;

    if dot3(v, v) <= 1e-24 {
        return GjkResult {
            distance: 0.0,
            intersecting: true,
            normal: fallback_normal,
            iterations: 1,
        };
    }

    let mut iters = 0usize;
    while iters < MAX_GJK_ITERS {
        iters += 1;
        let dir = [-v[0], -v[1], -v[2]];
        let v_norm2 = dot3(v, v);
        if v_norm2 <= 1e-24 {
            return GjkResult {
                distance: 0.0,
                intersecting: true,
                normal: fallback_normal,
                iterations: iters,
            };
        }

        let w = minkowski_support(verts_a, verts_b, dir);
        // If `w` does not move strictly closer to the origin along `dir = -v`,
        // `v` is the global closest point on `A - B` to the origin.
        let progress = v_norm2 - dot3(v, w);
        if progress <= 1e-12 * (1.0 + v_norm2) {
            let dist = sqrt_f64(v_norm2);
            return GjkResult {
                distance: dist,
                intersecting: false,
                normal: normalize3_or_z(v),
                iterations: iters,
            };
        }

        simplex[s_len] = w;
        s_len += 1;

        let (v_new, next_s, next_len, inside) = match s_len {
            2 => {
                let (pt, ns, nl) = closest_point_segment(simplex[0], simplex[1]);
                (pt, ns, nl, false)
            }
            3 => {
                let (pt, ns, nl) = closest_point_triangle(simplex[0], simplex[1], simplex[2]);
                (pt, ns, nl, false)
            }
            _ => closest_point_tetrahedron(&simplex),
        };

        v = v_new;
        simplex = next_s;
        s_len = next_len;

        if inside || dot3(v, v) <= 1e-24 {
            return GjkResult {
                distance: 0.0,
                intersecting: true,
                normal: fallback_normal,
                iterations: iters,
            };
        }
    }

    let dist = norm3(v);
    let intersecting = dist <= 1e-12;
    GjkResult {
        distance: if intersecting { 0.0 } else { dist },
        intersecting,
        normal: if intersecting {
            fallback_normal
        } else {
            normalize3_or_z(v)
        },
        iterations: iters,
    }
}

#[inline]
fn axis_interp_indices(u_clamped: f64, n: usize) -> (usize, usize, f64) {
    if n <= 1 {
        return (0, 0, 0.0);
    }
    let mut i0 = floor_f64(u_clamped) as isize;
    let max_i0 = (n - 2) as isize;
    if i0 < 0 {
        i0 = 0;
    } else if i0 > max_i0 {
        i0 = max_i0;
    }
    let i0_u = i0 as usize;
    let t = clamp_f64(u_clamped - (i0_u as f64), 0.0, 1.0);
    (i0_u, i0_u + 1, t)
}

#[inline]
fn grid_at(grid: &[f64], ny: usize, nz: usize, ix: usize, iy: usize, iz: usize) -> f64 {
    grid[(ix * ny + iy) * nz + iz]
}

fn trilinear_sample_clamped(
    grid: &[f64],
    nx: usize,
    ny: usize,
    nz: usize,
    voxel_size: f64,
    origin: [f64; 3],
    point: [f64; 3],
) -> Option<f64> {
    let ux = clamp_f64(
        (point[0] - origin[0]) / voxel_size - 0.5,
        0.0,
        (nx - 1) as f64,
    );
    let uy = clamp_f64(
        (point[1] - origin[1]) / voxel_size - 0.5,
        0.0,
        (ny - 1) as f64,
    );
    let uz = clamp_f64(
        (point[2] - origin[2]) / voxel_size - 0.5,
        0.0,
        (nz - 1) as f64,
    );

    let (i0, i1, tx) = axis_interp_indices(ux, nx);
    let (j0, j1, ty) = axis_interp_indices(uy, ny);
    let (k0, k1, tz) = axis_interp_indices(uz, nz);

    let c000 = grid_at(grid, ny, nz, i0, j0, k0);
    let c100 = grid_at(grid, ny, nz, i1, j0, k0);
    let c010 = grid_at(grid, ny, nz, i0, j1, k0);
    let c110 = grid_at(grid, ny, nz, i1, j1, k0);
    let c001 = grid_at(grid, ny, nz, i0, j0, k1);
    let c101 = grid_at(grid, ny, nz, i1, j0, k1);
    let c011 = grid_at(grid, ny, nz, i0, j1, k1);
    let c111 = grid_at(grid, ny, nz, i1, j1, k1);

    if !is_finite_f64(c000)
        || !is_finite_f64(c100)
        || !is_finite_f64(c010)
        || !is_finite_f64(c110)
        || !is_finite_f64(c001)
        || !is_finite_f64(c101)
        || !is_finite_f64(c011)
        || !is_finite_f64(c111)
    {
        return None;
    }

    let wx0 = 1.0 - tx;
    let wy0 = 1.0 - ty;
    let wz0 = 1.0 - tz;

    Some(
        c000 * wx0 * wy0 * wz0
            + c100 * tx * wy0 * wz0
            + c010 * wx0 * ty * wz0
            + c110 * tx * ty * wz0
            + c001 * wx0 * wy0 * tz
            + c101 * tx * wy0 * tz
            + c011 * wx0 * ty * tz
            + c111 * tx * ty * tz,
    )
}

/// Queries an `(nx, ny, nz)` row-major ESDF grid via trilinear interpolation and
/// computes a central/clamped finite-difference unit gradient in `#![no_std]`.
pub fn esdf_query_distance_grad(
    grid: &[f64],
    nx: usize,
    ny: usize,
    nz: usize,
    voxel_size: f64,
    origin: [f64; 3],
    point: [f64; 3],
) -> EsdfSample {
    let invalid = EsdfSample {
        distance: 0.0,
        gradient: [0.0, 0.0, 1.0],
        in_bounds: false,
    };
    if nx == 0
        || ny == 0
        || nz == 0
        || !is_finite_f64(voxel_size)
        || voxel_size <= 0.0
        || !is_finite_f64(origin[0])
        || !is_finite_f64(origin[1])
        || !is_finite_f64(origin[2])
        || !is_finite_f64(point[0])
        || !is_finite_f64(point[1])
        || !is_finite_f64(point[2])
    {
        return invalid;
    }
    let Some(nxy) = nx.checked_mul(ny) else {
        return invalid;
    };
    let Some(total) = nxy.checked_mul(nz) else {
        return invalid;
    };
    if grid.len() < total {
        return invalid;
    }

    let rel_x = (point[0] - origin[0]) / voxel_size;
    let rel_y = (point[1] - origin[1]) / voxel_size;
    let rel_z = (point[2] - origin[2]) / voxel_size;
    let in_bounds = rel_x >= 0.0
        && rel_x <= (nx as f64)
        && rel_y >= 0.0
        && rel_y <= (ny as f64)
        && rel_z >= 0.0
        && rel_z <= (nz as f64);

    let Some(dist) = trilinear_sample_clamped(grid, nx, ny, nz, voxel_size, origin, point) else {
        return invalid;
    };

    let eps = 0.25 * voxel_size;
    let min_c = [
        origin[0] + 0.5 * voxel_size,
        origin[1] + 0.5 * voxel_size,
        origin[2] + 0.5 * voxel_size,
    ];
    let max_c = [
        origin[0] + ((nx as f64) - 0.5) * voxel_size,
        origin[1] + ((ny as f64) - 0.5) * voxel_size,
        origin[2] + ((nz as f64) - 0.5) * voxel_size,
    ];

    let mut raw_grad = [0.0_f64; 3];
    let mut axis = 0usize;
    while axis < 3 {
        let mut p_plus = [
            clamp_f64(point[0], min_c[0], max_c[0]),
            clamp_f64(point[1], min_c[1], max_c[1]),
            clamp_f64(point[2], min_c[2], max_c[2]),
        ];
        let mut p_minus = p_plus;
        p_plus[axis] = clamp_f64(p_plus[axis] + eps, min_c[axis], max_c[axis]);
        p_minus[axis] = clamp_f64(p_minus[axis] - eps, min_c[axis], max_c[axis]);
        let span = p_plus[axis] - p_minus[axis];
        if span > 1e-12 {
            let f_plus = trilinear_sample_clamped(grid, nx, ny, nz, voxel_size, origin, p_plus);
            let f_minus = trilinear_sample_clamped(grid, nx, ny, nz, voxel_size, origin, p_minus);
            if let (Some(fp), Some(fm)) = (f_plus, f_minus) {
                raw_grad[axis] = (fp - fm) / span;
            }
        }
        axis += 1;
    }

    EsdfSample {
        distance: dist,
        gradient: normalize3_or_z(raw_grad),
        in_bounds,
    }
}

/// Converts an [`EsdfSample`] into a 1st-order CBF halfspace `a . u >= b`:
///
/// ```text
/// grad_d . u >= -gain * (distance - safe_margin)
/// ```
///
/// Fails closed (`0 . u >= 1.0`, infeasible -> triggers Simplex braking) if `!sample.in_bounds`,
/// `gain < 0`, or any input is non-finite.
pub fn esdf_to_cbf_halfspace(sample: &EsdfSample, safe_margin: f64, gain: f64) -> CbfHalfspace {
    let fail_closed = CbfHalfspace {
        a: [0.0_f64; MAX_DIM],
        b: 1.0,
    };
    if !sample.in_bounds
        || !is_finite_f64(sample.distance)
        || !is_finite_f64(sample.gradient[0])
        || !is_finite_f64(sample.gradient[1])
        || !is_finite_f64(sample.gradient[2])
        || !is_finite_f64(safe_margin)
        || !is_finite_f64(gain)
        || gain < 0.0
    {
        return fail_closed;
    }
    let g_norm = norm3(sample.gradient);
    if g_norm <= 1e-12 {
        return fail_closed;
    }
    let g_unit = [
        sample.gradient[0] / g_norm,
        sample.gradient[1] / g_norm,
        sample.gradient[2] / g_norm,
    ];
    let h = sample.distance - safe_margin;
    CbfHalfspace::new(&g_unit, -gain * h)
}
