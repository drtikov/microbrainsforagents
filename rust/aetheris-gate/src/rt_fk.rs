//! Zero-heap real-time SO(3)/SE(3) serial-chain forward kinematics and capsule clearance.
//!
//! Pure `core` math: safe on native targets, embedded `no_std`, and `wasm32`.

pub const MAX_JOINTS: usize = 64;

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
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
    dot3(a, a).sqrt()
}

/// Rotate 3-vector `v` around unit `axis` by `angle` (Rodrigues' formula).
#[inline]
pub fn rodrigues_rotate(v: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let n = norm3(axis);
    if n <= 1e-12 || angle.abs() <= 1e-15 {
        return v;
    }
    let k = [axis[0] / n, axis[1] / n, axis[2] / n];
    let c = angle.cos();
    let s = angle.sin();
    let k_cross_v = cross3(k, v);
    let k_dot_v = dot3(k, v);
    let term1 = scale3(v, c);
    let term2 = scale3(k_cross_v, s);
    let term3 = scale3(k, k_dot_v * (1.0 - c));
    add3(add3(term1, term2), term3)
}

#[inline]
fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[inline]
fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
}

#[inline]
fn rot_axis_angle(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let c0 = rodrigues_rotate([1.0, 0.0, 0.0], axis, angle);
    let c1 = rodrigues_rotate([0.0, 1.0, 0.0], axis, angle);
    let c2 = rodrigues_rotate([0.0, 0.0, 1.0], axis, angle);
    [
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ]
}

/// Exact closest distance between 3D line segments `[p0, p1]` and `[q0, q1]`
/// plus a unit separation direction from segment `q` to segment `p`.
pub fn segment_distance(p0: [f64; 3], p1: [f64; 3], q0: [f64; 3], q1: [f64; 3]) -> (f64, [f64; 3]) {
    let d1 = sub3(p1, p0);
    let d2 = sub3(q1, q0);
    let r = sub3(p0, q0);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);
    let eps = 1e-12;

    let (mut s, mut t): (f64, f64);
    if a <= eps && e <= eps {
        s = 0.0;
        t = 0.0;
    } else if a <= eps {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = dot3(d1, r);
        if e <= eps {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            s = if denom != 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }

    let c1 = add3(p0, scale3(d1, s));
    let c2 = add3(q0, scale3(d2, t));
    let diff = sub3(c1, c2);
    let dist = norm3(diff);
    let dir = if dist > 1e-12 {
        scale3(diff, 1.0 / dist)
    } else {
        [0.0, 0.0, 1.0]
    };
    (dist, dir)
}

#[inline]
pub fn capsule_pair_clearance(
    p0: [f64; 3],
    p1: [f64; 3],
    r1: f64,
    q0: [f64; 3],
    q1: [f64; 3],
    r2: f64,
) -> f64 {
    let (dist, _) = segment_distance(p0, p1, q0, q1);
    dist - (r1 + r2)
}

/// Propagate serial-chain forward kinematics.
/// Writes `n + 1` joint/tip positions into `out_pts` (`out_pts[0] = [0, 0, 0]`).
pub fn serial_chain_fk_points(
    offsets: &[[f64; 3]],
    axes: &[[f64; 3]],
    q: &[f64],
    out_pts: &mut [[f64; 3]],
) -> usize {
    let n = offsets.len().min(axes.len()).min(q.len()).min(MAX_JOINTS);
    if out_pts.len() < n + 1 {
        return 0;
    }
    let mut pos = [0.0_f64; 3];
    let mut rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    out_pts[0] = pos;
    for i in 0..n {
        if !q[i].is_finite() {
            return 0;
        }
        let r_joint = rot_axis_angle(axes[i], q[i]);
        rot = mat3_mul(rot, r_joint);
        pos = add3(pos, mat3_vec(rot, offsets[i]));
        out_pts[i + 1] = pos;
    }
    n
}

/// Minimum signed clearance across all link capsules `[pt[i], pt[i+1]]` against
/// an obstacle capsule `[obs_p0, obs_p1]` of radius `obs_r`.
pub fn chain_min_capsule_clearance(
    offsets: &[[f64; 3]],
    axes: &[[f64; 3]],
    q: &[f64],
    link_radii: &[f64],
    obs_p0: [f64; 3],
    obs_p1: [f64; 3],
    obs_r: f64,
) -> f64 {
    if offsets.is_empty()
        || offsets.len() != axes.len()
        || offsets.len() != q.len()
        || offsets.len() != link_radii.len()
        || offsets.len() > MAX_JOINTS
        || !obs_r.is_finite()
        || obs_r < 0.0
    {
        return f64::NAN;
    }
    let mut pts = [[0.0_f64; 3]; MAX_JOINTS + 1];
    let n = serial_chain_fk_points(offsets, axes, q, &mut pts);
    if n != offsets.len() {
        return f64::NAN;
    }
    let mut min_clr = f64::INFINITY;
    for i in 0..n {
        let r_link = link_radii[i];
        if !r_link.is_finite() || r_link < 0.0 {
            return f64::NAN;
        }
        let clr = capsule_pair_clearance(pts[i], pts[i + 1], r_link, obs_p0, obs_p1, obs_r);
        if clr < min_clr {
            min_clr = clr;
        }
    }
    min_clr
}

/// Minimum signed self-collision clearance across all non-adjacent link pairs
/// `(i, j)` with `j >= i + 2`. Returns `INFINITY` when fewer than 3 links exist.
pub fn chain_self_collision_clearance(
    offsets: &[[f64; 3]],
    axes: &[[f64; 3]],
    q: &[f64],
    link_radii: &[f64],
) -> f64 {
    if offsets.is_empty()
        || offsets.len() != axes.len()
        || offsets.len() != q.len()
        || offsets.len() != link_radii.len()
        || offsets.len() > MAX_JOINTS
    {
        return f64::NAN;
    }
    let mut pts = [[0.0_f64; 3]; MAX_JOINTS + 1];
    let n = serial_chain_fk_points(offsets, axes, q, &mut pts);
    if n != offsets.len() {
        return f64::NAN;
    }
    for &r_link in link_radii {
        if !r_link.is_finite() || r_link < 0.0 {
            return f64::NAN;
        }
    }
    if n < 3 {
        return f64::INFINITY;
    }
    let mut min_clr = f64::INFINITY;
    for i in 0..n {
        for j in (i + 2)..n {
            let clr = capsule_pair_clearance(
                pts[i],
                pts[i + 1],
                link_radii[i],
                pts[j],
                pts[j + 1],
                link_radii[j],
            );
            if clr < min_clr {
                min_clr = clr;
            }
        }
    }
    min_clr
}

/// Minimum clearance of every link endpoint above horizontal plane `z = floor_z`.
pub fn chain_min_floor_clearance(
    offsets: &[[f64; 3]],
    axes: &[[f64; 3]],
    q: &[f64],
    link_radii: &[f64],
    floor_z: f64,
) -> f64 {
    if offsets.is_empty()
        || offsets.len() != axes.len()
        || offsets.len() != q.len()
        || offsets.len() != link_radii.len()
        || offsets.len() > MAX_JOINTS
        || !floor_z.is_finite()
    {
        return f64::NAN;
    }
    let mut pts = [[0.0_f64; 3]; MAX_JOINTS + 1];
    let n = serial_chain_fk_points(offsets, axes, q, &mut pts);
    if n != offsets.len() {
        return f64::NAN;
    }
    let mut min_clr = f64::INFINITY;
    for i in 0..n {
        let r_link = link_radii[i];
        if !r_link.is_finite() || r_link < 0.0 {
            return f64::NAN;
        }
        let c0 = (pts[i][2] - r_link) - floor_z;
        let c1 = (pts[i + 1][2] - r_link) - floor_z;
        let c = if c0 < c1 { c0 } else { c1 };
        if c < min_clr {
            min_clr = c;
        }
    }
    min_clr
}

/// Propagate branched kinematic-tree forward kinematics with explicit rigid joint origins
/// in the parent frame (`joint_origins[i]`) and rotating link vectors (`link_vectors[i]`).
/// Each joint `i` attaches to `parents[i]` (`< 0` -> root origin/identity; `0 <= p < i` -> parent joint `p`).
pub fn tree_fk_points_with_origins(
    joint_origins: &[[f64; 3]],
    link_vectors: &[[f64; 3]],
    axes: &[[f64; 3]],
    parents: &[i32],
    q: &[f64],
    out_starts: &mut [[f64; 3]],
    out_ends: &mut [[f64; 3]],
) -> usize {
    let n = link_vectors
        .len()
        .min(joint_origins.len())
        .min(axes.len())
        .min(parents.len())
        .min(q.len())
        .min(MAX_JOINTS);
    if out_starts.len() < n || out_ends.len() < n {
        return 0;
    }
    let mut link_pos = [[0.0_f64; 3]; MAX_JOINTS];
    let mut link_rot = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; MAX_JOINTS];
    for i in 0..n {
        if !q[i].is_finite()
            || !joint_origins[i][0].is_finite()
            || !joint_origins[i][1].is_finite()
            || !joint_origins[i][2].is_finite()
            || !link_vectors[i][0].is_finite()
            || !link_vectors[i][1].is_finite()
            || !link_vectors[i][2].is_finite()
            || !axes[i][0].is_finite()
            || !axes[i][1].is_finite()
            || !axes[i][2].is_finite()
        {
            return 0;
        }
        let p = parents[i];
        let (p_pos, p_rot) = if p < 0 {
            (
                [0.0_f64; 3],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            )
        } else {
            let pidx = p as usize;
            if pidx >= i {
                return 0;
            }
            (link_pos[pidx], link_rot[pidx])
        };
        let joint_pos = add3(p_pos, mat3_vec(p_rot, joint_origins[i]));
        let r_joint = rot_axis_angle(axes[i], q[i]);
        let rot = mat3_mul(p_rot, r_joint);
        let end_pos = add3(joint_pos, mat3_vec(rot, link_vectors[i]));
        link_pos[i] = end_pos;
        link_rot[i] = rot;
        out_starts[i] = joint_pos;
        out_ends[i] = end_pos;
    }
    n
}

/// Propagate branched kinematic-tree forward kinematics in zero-heap stack buffers.
/// Each joint `i` attaches directly at `p_pos` (zero joint origin offset).
pub fn tree_fk_points(
    offsets: &[[f64; 3]],
    axes: &[[f64; 3]],
    parents: &[i32],
    q: &[f64],
    out_starts: &mut [[f64; 3]],
    out_ends: &mut [[f64; 3]],
) -> usize {
    let zero_origins = [[0.0_f64; 3]; MAX_JOINTS];
    let n = offsets.len().min(MAX_JOINTS);
    tree_fk_points_with_origins(
        &zero_origins[..n],
        offsets,
        axes,
        parents,
        q,
        out_starts,
        out_ends,
    )
}

/// Swept capsule obstacle geometry (`[p0, p1, radius]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CapsuleObstacle {
    pub p0: [f64; 3],
    pub p1: [f64; 3],
    pub radius: f64,
}

/// Minimum signed obstacle clearance over all capsules in a branched kinematic tree.
pub fn tree_min_obstacle_clearance(
    offsets: &[[f64; 3]],
    axes: &[[f64; 3]],
    parents: &[i32],
    q: &[f64],
    link_radii: &[f64],
    obstacle: &CapsuleObstacle,
) -> f64 {
    let &CapsuleObstacle {
        p0: obs_p0,
        p1: obs_p1,
        radius: obs_r,
    } = obstacle;
    if offsets.is_empty()
        || offsets.len() != axes.len()
        || offsets.len() != parents.len()
        || offsets.len() != q.len()
        || offsets.len() != link_radii.len()
        || offsets.len() > MAX_JOINTS
        || !obs_r.is_finite()
        || obs_r < 0.0
    {
        return f64::NAN;
    }
    let mut starts = [[0.0_f64; 3]; MAX_JOINTS];
    let mut ends = [[0.0_f64; 3]; MAX_JOINTS];
    let n = tree_fk_points(offsets, axes, parents, q, &mut starts, &mut ends);
    if n != offsets.len() {
        return f64::NAN;
    }
    let mut min_clr = f64::INFINITY;
    for i in 0..n {
        let r_link = link_radii[i];
        if !r_link.is_finite() || r_link < 0.0 {
            return f64::NAN;
        }
        let clr = capsule_pair_clearance(starts[i], ends[i], r_link, obs_p0, obs_p1, obs_r);
        if clr < min_clr {
            min_clr = clr;
        }
    }
    min_clr
}

/// Minimum signed self-collision clearance across non-adjacent links in a branched kinematic tree
/// with explicit rigid `joint_origins` and rotating `link_vectors`.
///
/// Adjacent parent-child pairs are excluded. Sibling pairs (`parents[i] == parents[j]`) are excluded
/// **only** when their capsule start points coincide (`||starts[i] - starts[j]||^2 <= 1e-18`), so
/// spatially separated siblings (fingers on a palm, gripper jaws, left/right clavicles) are checked.
pub fn tree_self_collision_clearance_with_origins(
    joint_origins: &[[f64; 3]],
    link_vectors: &[[f64; 3]],
    axes: &[[f64; 3]],
    parents: &[i32],
    q: &[f64],
    link_radii: &[f64],
) -> f64 {
    if link_vectors.is_empty()
        || joint_origins.len() != link_vectors.len()
        || link_vectors.len() != axes.len()
        || link_vectors.len() != parents.len()
        || link_vectors.len() != q.len()
        || link_vectors.len() != link_radii.len()
        || link_vectors.len() > MAX_JOINTS
    {
        return f64::NAN;
    }
    let mut starts = [[0.0_f64; 3]; MAX_JOINTS];
    let mut ends = [[0.0_f64; 3]; MAX_JOINTS];
    let n = tree_fk_points_with_origins(
        joint_origins,
        link_vectors,
        axes,
        parents,
        q,
        &mut starts,
        &mut ends,
    );
    if n != link_vectors.len() {
        return f64::NAN;
    }
    for &r_link in link_radii {
        if !r_link.is_finite() || r_link < 0.0 {
            return f64::NAN;
        }
    }
    let mut min_clr = f64::INFINITY;
    for i in 0..n {
        for j in (i + 1)..n {
            if parents[j] == i as i32 || parents[i] == j as i32 {
                continue;
            }
            if parents[i] == parents[j] {
                let d_start = sub3(starts[i], starts[j]);
                if dot3(d_start, d_start) <= 1e-18 {
                    continue;
                }
            }
            let clr = capsule_pair_clearance(
                starts[i],
                ends[i],
                link_radii[i],
                starts[j],
                ends[j],
                link_radii[j],
            );
            if clr < min_clr {
                min_clr = clr;
            }
        }
    }
    min_clr
}

/// Minimum signed self-collision clearance across non-adjacent / coincident-origin-non-sibling links
/// in a branched kinematic tree (legacy wrapper using zero `joint_origins`).
pub fn tree_self_collision_clearance(
    offsets: &[[f64; 3]],
    axes: &[[f64; 3]],
    parents: &[i32],
    q: &[f64],
    link_radii: &[f64],
) -> f64 {
    let n = offsets.len();
    if n == 0 || n > MAX_JOINTS {
        return f64::NAN;
    }
    let zero_origins = [[0.0_f64; 3]; MAX_JOINTS];
    tree_self_collision_clearance_with_origins(
        &zero_origins[..n],
        offsets,
        axes,
        parents,
        q,
        link_radii,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_link_planar_fk_and_capsule_clearance() {
        let offsets = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let axes = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        let radii = [0.05, 0.05];
        let mut pts = [[0.0; 3]; MAX_JOINTS + 1];

        let q = [core::f64::consts::FRAC_PI_2, 0.0];
        let n = serial_chain_fk_points(&offsets, &axes, &q, &mut pts);
        assert_eq!(n, 2);
        assert!(pts[2][0].abs() < 1e-12);
        assert!((pts[2][1] - 2.0).abs() < 1e-12);

        // Obstacle far away -> positive clearance
        let clr_safe = chain_min_capsule_clearance(
            &offsets,
            &axes,
            &q,
            &radii,
            [2.0, 2.0, 0.0],
            [2.0, 2.0, 1.0],
            0.1,
        );
        assert!(clr_safe > 1.8);

        // Obstacle touching tip -> negative clearance (penetration)
        let clr_hit = chain_min_capsule_clearance(
            &offsets,
            &axes,
            &q,
            &radii,
            [0.0, 2.0, -0.5],
            [0.0, 2.0, 0.5],
            0.1,
        );
        assert!((clr_hit - (-0.15)).abs() < 1e-12);

        // 3-link folded back on itself -> negative self-collision clearance
        let off3 = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let ax3 = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        let rad3 = [0.05, 0.05, 0.05];
        let q_fold = [0.0, core::f64::consts::PI * 0.99, 0.0];
        assert!(chain_self_collision_clearance(&off3, &ax3, &q_fold, &rad3) < 0.0);
        assert!(chain_min_floor_clearance(&off3, &ax3, &q_fold, &rad3, -0.5) > 0.4);
    }

    #[test]
    fn branched_tree_fk_bimanual_self_collision() {
        // Two 2-link arms sharing root (-1): left branch (0->1), right branch (2->3)
        let offsets = [
            [0.0, 0.5, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -0.5, 0.0],
            [1.0, 0.0, 0.0],
        ];
        let axes = [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let parents = [-1, 0, -1, 2];
        let radii = [0.05, 0.05, 0.05, 0.05];

        // Parallel forward -> shoulder link 0 [0,0,0]->[0,0.5,0] is 0.5m from opposite forearm [0,-0.5,0]->[1,-0.5,0], minus 2*0.05 = 0.4m
        let clr_open =
            tree_self_collision_clearance(&offsets, &axes, &parents, &[0.0, 0.0, 0.0, 0.0], &radii);
        assert!(clr_open > 0.35 && clr_open < 0.45);

        // Arms turned inward toward each other -> links 1 and 3 cross/collide
        let q_collide = [
            -core::f64::consts::FRAC_PI_2,
            0.0,
            core::f64::consts::FRAC_PI_2,
            0.0,
        ];
        let clr_hit = tree_self_collision_clearance(&offsets, &axes, &parents, &q_collide, &radii);
        assert!(clr_hit < 0.0);

        let clr_obs = tree_min_obstacle_clearance(
            &offsets,
            &axes,
            &parents,
            &[0.0, 0.0, 0.0, 0.0],
            &radii,
            &CapsuleObstacle {
                p0: [1.0, 0.5, -0.5],
                p1: [1.0, 0.5, 0.5],
                radius: 0.1,
            },
        );
        assert!((clr_obs - (-0.15)).abs() < 1e-12);
    }

    #[test]
    fn tree_fk_with_origins_checks_separated_siblings_and_clavicles() {
        // 1) Palm (joint 0) with two separated sibling fingers (1 and 2, both parent = 0):
        //    joint 1 mounts at [0, +0.04, 0], joint 2 mounts at [0, -0.04, 0] relative to palm end.
        let origins = [[0.0, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, -0.04, 0.0]];
        let link_vecs = [[0.10, 0.0, 0.0], [0.08, 0.0, 0.0], [0.08, 0.0, 0.0]];
        let axes = [[0.0, 0.0, 1.0]; 3];
        let parents = [-1, 0, 0];
        let radii = [0.015, 0.012, 0.012];

        // Parallel open fingers: 0.08m center separation minus 2*0.012 = 0.056m > 0
        let clr_open = tree_self_collision_clearance_with_origins(
            &origins,
            &link_vecs,
            &axes,
            &parents,
            &[0.0, 0.0, 0.0],
            &radii,
        );
        assert!((clr_open - 0.056).abs() < 1e-9);

        // Curled inward toward each other (-pi/2 and +pi/2): fingers cross -> negative clearance
        let clr_pinch = tree_self_collision_clearance_with_origins(
            &origins,
            &link_vecs,
            &axes,
            &parents,
            &[
                0.0,
                -core::f64::consts::FRAC_PI_2,
                core::f64::consts::FRAC_PI_2,
            ],
            &radii,
        );
        assert!(clr_pinch < 0.0);

        // 2) Separated clavicles (parents = [-1, -1]) do NOT start at [0,0,0]
        let clav_origins = [[0.0, 0.25, 0.0], [0.0, -0.25, 0.0]];
        let arm_vecs = [[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]];
        let mut starts = [[0.0; 3]; 2];
        let mut ends = [[0.0; 3]; 2];
        let n = tree_fk_points_with_origins(
            &clav_origins,
            &arm_vecs,
            &[[0.0, 0.0, 1.0]; 2],
            &[-1, -1],
            &[0.0, 0.0],
            &mut starts,
            &mut ends,
        );
        assert_eq!(n, 2);
        assert!((starts[0][1] - 0.25).abs() < 1e-12);
        assert!((starts[1][1] - (-0.25)).abs() < 1e-12);
        assert!((ends[0][0] - 0.5).abs() < 1e-12);
    }
}
