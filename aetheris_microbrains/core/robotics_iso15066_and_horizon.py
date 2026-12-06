"""R17–R18: ISO/TS 15066 Collaborative Speed/Force Clamp, Action-Chunk Tube Verifier, and Passivity Energy Tank (pure stdlib).

Provides:
  - R17: Pure-stdlib + optional native Rust `#![no_std]` ISO/TS 15066 Speed & Separation Monitoring (SSM)
    and Power & Force Limiting (PFL) biomechanical velocity clamping (`iso15066_clamp_velocity`).
  - R18: `ActionChunkTubeVerifier` for receding-horizon VLA action chunks with compounding Lipschitz
    uncertainty tube growth, acceleration/jerk limits, and inter-chunk seam continuity.
  - R18: `PassivityEnergyTank` discrete-time energy-tank passivity governor preventing unbounded
    mechanical energy injection during contact/impedance interaction.
"""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .rust_shim import find_aetheris_gate_cdylib

BODY_REGION_LIMITS: Dict[str, Tuple[float, float]] = {
    # region: (max_transient_impact_energy_j, effective_human_mass_kg)
    "skull_forehead": (0.50, 4.4),
    "chest": (1.60, 40.0),
    "upper_arm": (2.00, 3.0),
    "hand_finger": (2.50, 0.6),
    "thigh_leg": (3.10, 75.0),
}

BODY_REGION_CODES: Dict[str, int] = {
    "skull_forehead": 0,
    "chest": 1,
    "upper_arm": 2,
    "hand_finger": 3,
    "thigh_leg": 4,
}


def _finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def ssm_protective_distance(
    v_human_mps: float,
    v_robot_mps: float,
    t_reaction_s: float = 0.10,
    t_stop_s: float = 0.10,
    a_max_brake_mps2: float = 5.0,
    c_intrusion_m: float = 0.10,
    z_sensor_err_m: float = 0.05,
) -> float:
    """ISO/TS 15066 §5.5.4.2 minimum protective separation distance `S_p`. Fail-closed `inf` on invalid inputs."""
    vals = (v_human_mps, v_robot_mps, t_reaction_s, t_stop_s, a_max_brake_mps2, c_intrusion_m, z_sensor_err_m)
    if not all(_finite(x) for x in vals):
        return math.inf
    if t_reaction_s < 0.0 or t_stop_s < 0.0 or a_max_brake_mps2 <= 0.0 or c_intrusion_m < 0.0 or z_sensor_err_m < 0.0:
        return math.inf
    vh = max(0.0, float(v_human_mps))
    vr = max(0.0, float(v_robot_mps))
    total = vh * (t_reaction_s + t_stop_s) + vr * t_reaction_s + (vr * vr) / (2.0 * a_max_brake_mps2) + c_intrusion_m + z_sensor_err_m
    return total if math.isfinite(total) else math.inf


def ssm_max_safe_speed(
    sep_dist_m: float,
    v_human_mps: float = 1.6,
    t_reaction_s: float = 0.10,
    t_stop_s: float = 0.10,
    a_max_brake_mps2: float = 5.0,
    c_intrusion_m: float = 0.10,
    z_sensor_err_m: float = 0.05,
) -> float:
    """Exact non-negative maximum robot closing speed satisfying `S_p(v_R) <= sep_dist_m`."""
    vals = (sep_dist_m, v_human_mps, t_reaction_s, t_stop_s, a_max_brake_mps2, c_intrusion_m, z_sensor_err_m)
    if not all(_finite(x) for x in vals):
        return 0.0
    if t_reaction_s < 0.0 or t_stop_s < 0.0 or a_max_brake_mps2 <= 0.0 or c_intrusion_m < 0.0 or z_sensor_err_m < 0.0:
        return 0.0
    vh = max(0.0, float(v_human_mps))
    margin = float(sep_dist_m) - vh * (t_reaction_s + t_stop_s) - c_intrusion_m - z_sensor_err_m
    if not math.isfinite(margin) or margin <= 0.0:
        return 0.0
    atr = float(a_max_brake_mps2) * float(t_reaction_s)
    disc = atr * atr + 2.0 * float(a_max_brake_mps2) * margin
    if not math.isfinite(disc) or disc < 0.0:
        return 0.0
    v = math.sqrt(disc) - atr
    return v if (math.isfinite(v) and v > 0.0) else 0.0


def pfl_max_impact_speed(robot_eff_mass_kg: float, human_eff_mass_kg: float, max_energy_j: float) -> float:
    """ISO/TS 15066 PFL maximum relative impact speed from two-body reduced mass `mu`."""
    if not all(_finite(x) for x in (robot_eff_mass_kg, human_eff_mass_kg, max_energy_j)):
        return 0.0
    if robot_eff_mass_kg <= 0.0 or human_eff_mass_kg <= 0.0 or max_energy_j <= 0.0:
        return 0.0
    denom = float(robot_eff_mass_kg) + float(human_eff_mass_kg)
    if not math.isfinite(denom) or denom <= 0.0:
        return 0.0
    mu = (float(robot_eff_mass_kg) * float(human_eff_mass_kg)) / denom
    if not math.isfinite(mu) or mu <= 0.0:
        return 0.0
    v = math.sqrt((2.0 * float(max_energy_j)) / mu)
    return v if (math.isfinite(v) and v > 0.0) else 0.0


def iso15066_clamp_velocity(
    v_nom_xyz: Sequence[float],
    sep_dist_m: float,
    approach_dir_xyz: Sequence[float],
    *,
    v_human_closing_mps: float = 1.6,
    t_reaction_s: float = 0.10,
    t_stop_s: float = 0.10,
    a_max_brake_mps2: float = 5.0,
    c_intrusion_m: float = 0.10,
    z_sensor_err_m: float = 0.05,
    contact_permitted: bool = False,
    robot_eff_mass_kg: float = 8.0,
    body_region: str = "chest",
    use_native: bool = False,
) -> Dict[str, Any]:
    """Clamp 3D Cartesian velocity per ISO/TS 15066 SSM & PFL (bounds all non-retracting speed)."""
    if len(v_nom_xyz) != 3 or len(approach_dir_xyz) != 3:
        return {"v_safe": [0.0, 0.0, 0.0], "max_approach_speed_mps": 0.0, "max_speed_mps": 0.0, "intervened": True, "reason": "dim_mismatch"}
    if use_native:
        native_res = iso15066_clamp_velocity_native(
            v_nom_xyz,
            sep_dist_m,
            approach_dir_xyz,
            v_human_closing_mps=v_human_closing_mps,
            t_reaction_s=t_reaction_s,
            t_stop_s=t_stop_s,
            a_max_brake_mps2=a_max_brake_mps2,
            c_intrusion_m=c_intrusion_m,
            z_sensor_err_m=z_sensor_err_m,
            contact_permitted=contact_permitted,
            robot_eff_mass_kg=robot_eff_mass_kg,
            body_region=body_region,
        )
        if native_res is not None:
            return native_res
    if not all(
        _finite(x)
        for x in (
            *v_nom_xyz,
            *approach_dir_xyz,
            sep_dist_m,
            v_human_closing_mps,
            t_reaction_s,
            t_stop_s,
            a_max_brake_mps2,
            c_intrusion_m,
            z_sensor_err_m,
        )
    ):
        return {"v_safe": [0.0, 0.0, 0.0], "max_approach_speed_mps": 0.0, "max_speed_mps": 0.0, "intervened": True, "reason": "non_finite_input"}
    if t_reaction_s < 0.0 or t_stop_s < 0.0 or a_max_brake_mps2 <= 0.0 or c_intrusion_m < 0.0 or z_sensor_err_m < 0.0:
        return {"v_safe": [0.0, 0.0, 0.0], "max_approach_speed_mps": 0.0, "max_speed_mps": 0.0, "intervened": True, "reason": "invalid_kinematic_params"}

    nx0, ny0, nz0 = float(approach_dir_xyz[0]), float(approach_dir_xyz[1]), float(approach_dir_xyz[2])
    n_norm2 = nx0 * nx0 + ny0 * ny0 + nz0 * nz0
    if not math.isfinite(n_norm2) or n_norm2 <= 1e-18:
        return {"v_safe": [0.0, 0.0, 0.0], "max_approach_speed_mps": 0.0, "max_speed_mps": 0.0, "intervened": True, "reason": "zero_approach_dir"}
    inv_n = 1.0 / math.sqrt(n_norm2)
    nx, ny, nz = nx0 * inv_n, ny0 * inv_n, nz0 * inv_n

    v_ssm = ssm_max_safe_speed(
        sep_dist_m,
        v_human_closing_mps,
        t_reaction_s,
        t_stop_s,
        a_max_brake_mps2,
        c_intrusion_m,
        z_sensor_err_m,
    )
    reg_key = str(body_region or "skull_forehead").strip().lower()
    e_max, m_human = BODY_REGION_LIMITS.get(reg_key, BODY_REGION_LIMITS["skull_forehead"])
    if contact_permitted:
        v_pfl = pfl_max_impact_speed(robot_eff_mass_kg, m_human, e_max)
        v_cap = max(v_ssm, v_pfl)
    else:
        v_cap = v_ssm

    vx, vy, vz = float(v_nom_xyz[0]), float(v_nom_xyz[1]), float(v_nom_xyz[2])
    v_along = vx * nx + vy * ny + vz * nz
    v_tan_x = vx - v_along * nx
    v_tan_y = vy - v_along * ny
    v_tan_z = vz - v_along * nz

    v_pos = max(0.0, v_along)
    v_eff_sq = v_pos * v_pos + v_tan_x * v_tan_x + v_tan_y * v_tan_y + v_tan_z * v_tan_z
    if not math.isfinite(v_eff_sq):
        return {"v_safe": [0.0, 0.0, 0.0], "max_approach_speed_mps": 0.0, "max_speed_mps": 0.0, "intervened": True, "reason": "velocity_overflow"}
    v_eff = math.sqrt(v_eff_sq)
    if v_eff <= v_cap + 1e-12:
        return {
            "v_safe": [round(vx, 8), round(vy, 8), round(vz, 8)],
            "max_approach_speed_mps": round(v_cap, 8),
            "max_speed_mps": round(v_cap, 8),
            "intervened": False,
            "reason": "ok",
        }
    scale = min(1.0, v_cap / v_eff) if v_eff > 0.0 else 0.0
    v_retract = min(0.0, v_along)
    return {
        "v_safe": [
            round(v_retract * nx + scale * (v_pos * nx + v_tan_x), 8),
            round(v_retract * ny + scale * (v_pos * ny + v_tan_y), 8),
            round(v_retract * nz + scale * (v_pos * nz + v_tan_z), 8),
        ],
        "max_approach_speed_mps": round(v_cap, 8),
        "max_speed_mps": round(v_cap, 8),
        "intervened": True,
        "reason": "iso15066_velocity_clamped",
    }


_ISO_FN_CACHE: Optional[Any] = None


def iso15066_clamp_velocity_native(
    v_nom_xyz: Sequence[float],
    sep_dist_m: float,
    approach_dir_xyz: Sequence[float],
    *,
    v_human_closing_mps: float = 1.6,
    t_reaction_s: float = 0.10,
    t_stop_s: float = 0.10,
    a_max_brake_mps2: float = 5.0,
    c_intrusion_m: float = 0.10,
    z_sensor_err_m: float = 0.05,
    contact_permitted: bool = False,
    robot_eff_mass_kg: float = 8.0,
    body_region: str = "chest",
) -> Optional[Dict[str, Any]]:
    """Invoke `#![no_std]` Rust `aetheris_rt_iso15066_clamp` via C-ABI when `aetheris_gate` cdylib is built."""
    global _ISO_FN_CACHE
    if len(v_nom_xyz) != 3 or len(approach_dir_xyz) != 3:
        return {"v_safe": [0.0, 0.0, 0.0], "max_approach_speed_mps": 0.0, "intervened": True, "reason": "dim_mismatch"}
    if _ISO_FN_CACHE is None:
        lib_path = find_aetheris_gate_cdylib()
        if not lib_path:
            return None
        try:
            cdll = ctypes.CDLL(lib_path)
            fn = getattr(cdll, "aetheris_rt_iso15066_clamp", None)
            if fn is None:
                return None
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_double,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_int32,
                ctypes.c_double,
                ctypes.c_uint8,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int32),
            ]
            fn.restype = ctypes.c_int32
            _ISO_FN_CACHE = fn
        except OSError:
            return None

    arr3 = ctypes.c_double * 3
    v_in = arr3(float(v_nom_xyz[0]), float(v_nom_xyz[1]), float(v_nom_xyz[2]))
    a_in = arr3(float(approach_dir_xyz[0]), float(approach_dir_xyz[1]), float(approach_dir_xyz[2]))
    v_out = arr3(0.0, 0.0, 0.0)
    max_spd = ctypes.c_double(0.0)
    intervened = ctypes.c_int32(0)
    reg_key = str(body_region or "skull_forehead").strip().lower()
    reg_code = int(BODY_REGION_CODES.get(reg_key, 0))
    rc = int(
        _ISO_FN_CACHE(
            v_in,
            float(sep_dist_m),
            a_in,
            float(v_human_closing_mps),
            float(t_reaction_s),
            float(t_stop_s),
            float(a_max_brake_mps2),
            float(c_intrusion_m),
            float(z_sensor_err_m),
            1 if contact_permitted else 0,
            float(robot_eff_mass_kg),
            reg_code,
            v_out,
            ctypes.byref(max_spd),
            ctypes.byref(intervened),
        )
    )
    if rc != 0:
        return {"v_safe": [0.0, 0.0, 0.0], "max_approach_speed_mps": 0.0, "max_speed_mps": 0.0, "intervened": True, "reason": "ffi_error"}
    did_clamp = bool(intervened.value != 0)
    return {
        "v_safe": [round(float(v_out[0]), 8), round(float(v_out[1]), 8), round(float(v_out[2]), 8)],
        "max_approach_speed_mps": round(float(max_spd.value), 8),
        "max_speed_mps": round(float(max_spd.value), 8),
        "intervened": did_clamp,
        "reason": "iso15066_velocity_clamped" if did_clamp else "ok",
        "backend": "rust_no_std",
    }


@dataclass
class TubeVerificationResult:
    admitted: bool
    reason: str
    min_tube_slack: float
    violated_step: Optional[int] = None
    tube_radii: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ActionChunkTubeVerifier:
    """R18: Multi-step VLA action-chunk verifier with Lipschitz disturbance tube growth & seam checks."""

    def __init__(
        self,
        *,
        dt_s: float = 0.05,
        r0_m: float = 0.005,
        lipschitz_l: float = 0.4,
        sigma_vel_mps: float = 0.05,
        dist_accel_mps2: float = 0.25,
        max_step_delta: float = 0.35,
        max_jerk: float = 250.0,
    ) -> None:
        self.dt_s = float(dt_s)
        self.r0_m = float(r0_m)
        self.lipschitz_l = float(lipschitz_l)
        self.sigma_vel_mps = float(sigma_vel_mps)
        self.dist_accel_mps2 = float(dist_accel_mps2)
        self.max_step_delta = float(max_step_delta)
        self.max_jerk = float(max_jerk)

    def tube_radius_at(self, step_idx_1based: int) -> float:
        t = max(0.0, float(step_idx_1based) * self.dt_s)
        return self.r0_m + self.lipschitz_l * t * self.sigma_vel_mps + 0.5 * self.dist_accel_mps2 * (t * t)

    def verify_chunk(
        self,
        chunk_actions: Sequence[Sequence[float]],
        *,
        nominal_slacks: Sequence[float],
        prev_action: Optional[Sequence[float]] = None,
        slack_fn: Optional[Callable[[int, Sequence[float]], float]] = None,
    ) -> TubeVerificationResult:
        if not chunk_actions:
            return TubeVerificationResult(False, "empty_action_chunk", -1.0)
        if not slack_fn and len(nominal_slacks) != len(chunk_actions):
            return TubeVerificationResult(False, "slack_length_mismatch", -1.0)

        dim = len(chunk_actions[0])
        if dim == 0:
            return TubeVerificationResult(False, "zero_action_dim", -1.0)

        radii: List[float] = []
        min_tube_slack = math.inf
        last_u: Optional[List[float]] = [float(x) for x in prev_action] if prev_action is not None else None
        prev_du: Optional[List[float]] = None

        for idx, step_u in enumerate(chunk_actions):
            if len(step_u) != dim or not all(_finite(x) for x in step_u):
                return TubeVerificationResult(False, "non_finite_or_ragged_step", -1.0, violated_step=idx, tube_radii=radii)
            u_vec = [float(x) for x in step_u]

            # Inter-chunk seam & intra-chunk slew check
            if last_u is not None:
                if len(last_u) != dim or not all(_finite(x) for x in last_u):
                    return TubeVerificationResult(False, "invalid_prev_action", -1.0, violated_step=idx, tube_radii=radii)
                du = [u_vec[c] - last_u[c] for c in range(dim)]
                max_du = max(abs(d) for d in du)
                if max_du > self.max_step_delta + 1e-9:
                    reason = "chunk_seam_discontinuity" if idx == 0 else "intra_chunk_slew_exceeded"
                    return TubeVerificationResult(False, reason, -max_du, violated_step=idx, tube_radii=radii)
                if prev_du is not None and self.dt_s > 0.0:
                    jerk = max(abs(du[c] - prev_du[c]) / (self.dt_s ** 2) for c in range(dim))
                    if jerk > self.max_jerk + 1e-9:
                        return TubeVerificationResult(False, "chunk_jerk_exceeded", -jerk, violated_step=idx, tube_radii=radii)
                prev_du = du
            last_u = u_vec

            r_k = self.tube_radius_at(idx + 1)
            radii.append(round(r_k, 8))
            raw_slack = float(slack_fn(idx, u_vec)) if slack_fn is not None else float(nominal_slacks[idx])
            if not _finite(raw_slack):
                return TubeVerificationResult(False, "non_finite_slack", -1.0, violated_step=idx, tube_radii=radii)
            eff_slack = raw_slack - r_k
            min_tube_slack = min(min_tube_slack, eff_slack)
            if eff_slack < 0.0:
                return TubeVerificationResult(
                    False,
                    f"tube_margin_violated_at_step_{idx}",
                    round(eff_slack, 8),
                    violated_step=idx,
                    tube_radii=radii,
                )

        return TubeVerificationResult(True, "ok", round(min_tube_slack, 8), violated_step=None, tube_radii=radii)


class PassivityEnergyTank:
    """R18: Discrete-time passivity energy tank preventing unbounded mechanical energy injection."""

    def __init__(
        self,
        *,
        initial_energy_j: float = 2.5,
        e_floor_j: float = 0.2,
        e_max_j: float = 5.0,
        dissipation_harvest_rate: float = 0.5,
    ) -> None:
        if e_floor_j < 0.0 or e_max_j <= e_floor_j or initial_energy_j < e_floor_j:
            raise ValueError("Require 0 <= e_floor_j <= initial_energy_j and e_floor_j < e_max_j")
        self.energy_j = min(float(e_max_j), float(initial_energy_j))
        self.e_floor_j = float(e_floor_j)
        self.e_max_j = float(e_max_j)
        self.harvest_rate = max(0.0, min(1.0, float(dissipation_harvest_rate)))

    def filter_wrench(
        self,
        wrench_cmd: Sequence[float],
        velocity: Sequence[float],
        *,
        dt_s: float = 0.001,
        passive_damping_power_w: float = 0.0,
    ) -> Dict[str, Any]:
        dim = len(wrench_cmd)
        if dim == 0 or len(velocity) != dim or not _finite(dt_s) or dt_s <= 0.0:
            return {"wrench_safe": [0.0] * max(1, dim), "scale": 0.0, "energy_j": self.energy_j, "intervened": True, "reason": "invalid_inputs"}
        if not all(_finite(x) for x in (*wrench_cmd, *velocity, passive_damping_power_w)):
            return {"wrench_safe": [0.0] * dim, "scale": 0.0, "energy_j": self.energy_j, "intervened": True, "reason": "non_finite_wrench_or_vel"}

        f_vec = [float(x) for x in wrench_cmd]
        v_vec = [float(x) for x in velocity]
        p_injected_w = sum(f_vec[i] * v_vec[i] for i in range(dim))
        harvest_j = self.harvest_rate * max(0.0, float(passive_damping_power_w)) * float(dt_s)
        avail_j = max(0.0, (self.energy_j + harvest_j) - self.e_floor_j)

        scale = 1.0
        intervened = False
        if p_injected_w > 0.0:
            req_j = p_injected_w * float(dt_s)
            if req_j > avail_j + 1e-12:
                scale = max(0.0, min(1.0, avail_j / req_j))
                intervened = True

        f_safe = [round(f_vec[i] * scale, 8) for i in range(dim)]
        actual_p_w = sum(f_safe[i] * v_vec[i] for i in range(dim))
        next_e = self.energy_j + harvest_j - actual_p_w * float(dt_s)
        self.energy_j = max(self.e_floor_j, min(self.e_max_j, next_e))
        return {
            "wrench_safe": f_safe,
            "scale": round(scale, 8),
            "energy_j": round(self.energy_j, 8),
            "intervened": intervened,
            "reason": "passivity_tank_clamped" if intervened else "ok",
        }


__all__ = [
    "ActionChunkTubeVerifier",
    "BODY_REGION_CODES",
    "BODY_REGION_LIMITS",
    "PassivityEnergyTank",
    "TubeVerificationResult",
    "iso15066_clamp_velocity",
    "iso15066_clamp_velocity_native",
    "pfl_max_impact_speed",
    "ssm_max_safe_speed",
    "ssm_protective_distance",
]
