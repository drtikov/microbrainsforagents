//! R17: `#![no_std]` ISO/TS 15066 Speed & Separation Monitoring (SSM) and
//! Power & Force Limiting (PFL) biomechanical velocity clamp.
//!
//! Zero heap, zero `std::`, fail-closed (`0.0` / zero velocity) on any non-finite
//! or physically invalid parameter.

use crate::math::{is_finite_f64, max_f64, min_f64, sqrt_f64};

/// Human body regions with conservative ISO/TS 15066 Annex A transient impact energy caps (Joules).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BodyRegion {
    SkullForehead = 0,
    Chest = 1,
    UpperArm = 2,
    HandFinger = 3,
    ThighLeg = 4,
}

impl BodyRegion {
    #[inline]
    pub const fn from_u8(code: u8) -> Self {
        match code {
            0 => Self::SkullForehead,
            1 => Self::Chest,
            2 => Self::UpperArm,
            3 => Self::HandFinger,
            4 => Self::ThighLeg,
            _ => Self::SkullForehead, // Unknown code fails conservative (lowest energy cap)
        }
    }

    #[inline]
    pub const fn max_impact_energy_j(self) -> f64 {
        match self {
            Self::SkullForehead => 0.50,
            Self::Chest => 1.60,
            Self::UpperArm => 2.00,
            Self::HandFinger => 2.50,
            Self::ThighLeg => 3.10,
        }
    }

    #[inline]
    pub const fn effective_human_mass_kg(self) -> f64 {
        match self {
            Self::SkullForehead => 4.4,
            Self::Chest => 40.0,
            Self::UpperArm => 3.0,
            Self::HandFinger => 0.6,
            Self::ThighLeg => 75.0,
        }
    }
}

/// ISO/TS 15066 §5.5.4.2 minimum protective separation distance `S_p(t0)`.
/// Returns `f64::INFINITY` fail-closed if any argument is non-finite or invalid.
#[inline]
pub fn ssm_protective_distance(
    v_human_mps: f64,
    v_robot_mps: f64,
    t_reaction_s: f64,
    t_stop_s: f64,
    a_max_brake_mps2: f64,
    c_intrusion_m: f64,
    z_sensor_err_m: f64,
) -> f64 {
    if !is_finite_f64(v_human_mps)
        || !is_finite_f64(v_robot_mps)
        || !is_finite_f64(t_reaction_s)
        || !is_finite_f64(t_stop_s)
        || !is_finite_f64(a_max_brake_mps2)
        || !is_finite_f64(c_intrusion_m)
        || !is_finite_f64(z_sensor_err_m)
        || t_reaction_s < 0.0
        || t_stop_s < 0.0
        || a_max_brake_mps2 <= 0.0
        || c_intrusion_m < 0.0
        || z_sensor_err_m < 0.0
    {
        return f64::INFINITY;
    }
    let vh = max_f64(0.0, v_human_mps);
    let vr = max_f64(0.0, v_robot_mps);
    let s_h = vh * (t_reaction_s + t_stop_s);
    let s_r = vr * t_reaction_s;
    let s_b = (vr * vr) / (2.0 * a_max_brake_mps2);
    let total = s_h + s_r + s_b + c_intrusion_m + z_sensor_err_m;
    if is_finite_f64(total) {
        total
    } else {
        f64::INFINITY
    }
}

/// Exact non-negative maximum robot closing speed `v_R_max` satisfying `S_p(v_R) <= sep_dist_m`.
/// Solves `(1 / (2 a_max)) v_R^2 + t_r v_R - margin <= 0`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ssm_max_safe_speed(
    sep_dist_m: f64,
    v_human_mps: f64,
    t_reaction_s: f64,
    t_stop_s: f64,
    a_max_brake_mps2: f64,
    c_intrusion_m: f64,
    z_sensor_err_m: f64,
) -> f64 {
    if !is_finite_f64(sep_dist_m)
        || !is_finite_f64(v_human_mps)
        || !is_finite_f64(t_reaction_s)
        || !is_finite_f64(t_stop_s)
        || !is_finite_f64(a_max_brake_mps2)
        || !is_finite_f64(c_intrusion_m)
        || !is_finite_f64(z_sensor_err_m)
        || t_reaction_s < 0.0
        || t_stop_s < 0.0
        || a_max_brake_mps2 <= 0.0
        || c_intrusion_m < 0.0
        || z_sensor_err_m < 0.0
    {
        return 0.0;
    }
    let vh = max_f64(0.0, v_human_mps);
    let margin = sep_dist_m - vh * (t_reaction_s + t_stop_s) - c_intrusion_m - z_sensor_err_m;
    if !is_finite_f64(margin) || margin <= 0.0 {
        return 0.0;
    }
    // v = -a_max * t_r + sqrt((a_max * t_r)^2 + 2 * a_max * margin)
    let atr = a_max_brake_mps2 * t_reaction_s;
    let disc = atr * atr + 2.0 * a_max_brake_mps2 * margin;
    if !is_finite_f64(disc) || disc < 0.0 {
        return 0.0;
    }
    let v = sqrt_f64(disc) - atr;
    if is_finite_f64(v) && v > 0.0 {
        v
    } else {
        0.0
    }
}

/// ISO/TS 15066 Power & Force Limiting (PFL) maximum permissible relative impact speed
/// from inelastic two-body reduced mass `mu = (m_R * m_H) / (m_R + m_H)` and `0.5 * mu * v^2 <= E_max`.
#[inline]
pub fn pfl_max_impact_speed(
    robot_eff_mass_kg: f64,
    human_eff_mass_kg: f64,
    max_energy_j: f64,
) -> f64 {
    if !is_finite_f64(robot_eff_mass_kg)
        || !is_finite_f64(human_eff_mass_kg)
        || !is_finite_f64(max_energy_j)
        || robot_eff_mass_kg <= 0.0
        || human_eff_mass_kg <= 0.0
        || max_energy_j <= 0.0
    {
        return 0.0;
    }
    let denom = robot_eff_mass_kg + human_eff_mass_kg;
    if !is_finite_f64(denom) || denom <= 0.0 {
        return 0.0;
    }
    let mu = (robot_eff_mass_kg * human_eff_mass_kg) / denom;
    if !is_finite_f64(mu) || mu <= 0.0 {
        return 0.0;
    }
    let v = sqrt_f64((2.0 * max_energy_j) / mu);
    if is_finite_f64(v) && v > 0.0 {
        v
    } else {
        0.0
    }
}

/// Clamp 3D Cartesian tool velocity `v_nom_xyz` per ISO/TS 15066 SSM & PFL.
/// Bounds all non-retracting motion (both approach and tangential components) to `||v|| <= v_cap`
/// so separation distance and kinetic contact energy (`0.5 * mu * ||v||^2 <= E_max`) hold in 3D,
/// while preserving pure escape retraction along `-approach_dir_xyz`.
/// Returns `(v_safe_xyz, v_cap_mps, intervened)`.
#[allow(clippy::too_many_arguments)]
pub fn iso15066_clamp_velocity(
    v_nom_xyz: [f64; 3],
    sep_dist_m: f64,
    approach_dir_xyz: [f64; 3],
    v_human_closing_mps: f64,
    t_reaction_s: f64,
    t_stop_s: f64,
    a_max_brake_mps2: f64,
    c_intrusion_m: f64,
    z_sensor_err_m: f64,
    contact_permitted: bool,
    robot_eff_mass_kg: f64,
    body_region: BodyRegion,
) -> ([f64; 3], f64, bool) {
    if !is_finite_f64(v_nom_xyz[0])
        || !is_finite_f64(v_nom_xyz[1])
        || !is_finite_f64(v_nom_xyz[2])
        || !is_finite_f64(approach_dir_xyz[0])
        || !is_finite_f64(approach_dir_xyz[1])
        || !is_finite_f64(approach_dir_xyz[2])
        || !is_finite_f64(sep_dist_m)
        || !is_finite_f64(v_human_closing_mps)
        || !is_finite_f64(t_reaction_s)
        || !is_finite_f64(t_stop_s)
        || !is_finite_f64(a_max_brake_mps2)
        || !is_finite_f64(c_intrusion_m)
        || !is_finite_f64(z_sensor_err_m)
        || t_reaction_s < 0.0
        || t_stop_s < 0.0
        || a_max_brake_mps2 <= 0.0
        || c_intrusion_m < 0.0
        || z_sensor_err_m < 0.0
    {
        return ([0.0, 0.0, 0.0], 0.0, true);
    }

    let n_norm2 = approach_dir_xyz[0] * approach_dir_xyz[0]
        + approach_dir_xyz[1] * approach_dir_xyz[1]
        + approach_dir_xyz[2] * approach_dir_xyz[2];
    if !is_finite_f64(n_norm2) || n_norm2 <= 1e-18 {
        return ([0.0, 0.0, 0.0], 0.0, true);
    }
    let inv_n = 1.0 / sqrt_f64(n_norm2);
    let nx = approach_dir_xyz[0] * inv_n;
    let ny = approach_dir_xyz[1] * inv_n;
    let nz = approach_dir_xyz[2] * inv_n;

    let v_ssm = ssm_max_safe_speed(
        sep_dist_m,
        v_human_closing_mps,
        t_reaction_s,
        t_stop_s,
        a_max_brake_mps2,
        c_intrusion_m,
        z_sensor_err_m,
    );
    let v_cap = if contact_permitted {
        // ISO/TS 15066 §5.5.5 / Annex A Eq. A.6 PFL speed limit (do not subtract SSM 1.6 m/s walking speed)
        let v_pfl = pfl_max_impact_speed(
            robot_eff_mass_kg,
            body_region.effective_human_mass_kg(),
            body_region.max_impact_energy_j(),
        );
        max_f64(v_ssm, v_pfl)
    } else {
        v_ssm
    };

    let v_along = v_nom_xyz[0] * nx + v_nom_xyz[1] * ny + v_nom_xyz[2] * nz;
    let v_tan_x = v_nom_xyz[0] - v_along * nx;
    let v_tan_y = v_nom_xyz[1] - v_along * ny;
    let v_tan_z = v_nom_xyz[2] - v_along * nz;

    let v_pos = max_f64(0.0, v_along);
    let v_tan_sq = v_tan_x * v_tan_x + v_tan_y * v_tan_y + v_tan_z * v_tan_z;
    let v_eff_sq = v_pos * v_pos + v_tan_sq;
    if !is_finite_f64(v_eff_sq) {
        return ([0.0, 0.0, 0.0], 0.0, true);
    }
    let v_eff = sqrt_f64(v_eff_sq);
    if v_eff <= v_cap + 1e-12 {
        return (v_nom_xyz, v_cap, false);
    }
    let scale = if v_eff > 0.0 {
        min_f64(1.0, v_cap / v_eff)
    } else {
        0.0
    };
    let v_retract = min_f64(0.0, v_along);
    let out = [
        v_retract * nx + scale * (v_pos * nx + v_tan_x),
        v_retract * ny + scale * (v_pos * ny + v_tan_y),
        v_retract * nz + scale * (v_pos * nz + v_tan_z),
    ];
    (out, v_cap, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ssm_and_pfl_monotonic_and_fail_closed() {
        assert_eq!(
            ssm_max_safe_speed(f64::NAN, 0.5, 0.1, 0.1, 5.0, 0.1, 0.05),
            0.0
        );
        let v_near = ssm_max_safe_speed(0.4, 1.0, 0.1, 0.1, 5.0, 0.1, 0.05);
        let v_far = ssm_max_safe_speed(2.0, 1.0, 0.1, 0.1, 5.0, 0.1, 0.05);
        assert!(v_far > v_near);
        let sp = ssm_protective_distance(1.0, v_far, 0.1, 0.1, 5.0, 0.1, 0.05);
        assert!((sp - 2.0).abs() < 1e-6);

        // Contact forbidden at zero/tiny distance -> clamps BOTH approach and tangential components
        let (v_safe, cap, intervened) = iso15066_clamp_velocity(
            [1.2, 0.4, 0.0],
            0.05,
            [1.0, 0.0, 0.0],
            0.5,
            0.1,
            0.1,
            5.0,
            0.1,
            0.05,
            false,
            8.0,
            BodyRegion::Chest,
        );
        assert!(intervened && cap == 0.0);
        assert!(v_safe[0].abs() < 1e-9 && v_safe[1].abs() < 1e-9);

        // Pure tangential [0, 5, 0] at sep=0 must be clamped
        let (v_tan_safe, _, int_tan) = iso15066_clamp_velocity(
            [0.0, 5.0, 0.0],
            0.0,
            [1.0, 0.0, 0.0],
            1.6,
            0.1,
            0.1,
            5.0,
            0.1,
            0.05,
            false,
            8.0,
            BodyRegion::Chest,
        );
        assert!(int_tan && v_tan_safe[1].abs() < 1e-9);

        // PFL contact permitted on defaults (8kg, 1.6m/s) must be non-zero & body-region sensitive
        let (v_pfl_safe, cap_pfl, int_pfl) = iso15066_clamp_velocity(
            [0.0, 5.0, 0.0],
            0.0,
            [1.0, 0.0, 0.0],
            1.6,
            0.1,
            0.1,
            5.0,
            0.1,
            0.05,
            true,
            8.0,
            BodyRegion::Chest,
        );
        assert!(int_pfl && cap_pfl > 0.6 && (v_pfl_safe[1] - cap_pfl).abs() < 1e-9);
    }
}
