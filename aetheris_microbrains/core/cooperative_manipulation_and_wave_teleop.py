"""Pure-stdlib Tier-0 Closed-Chain Bimanual Wrench Simplex, Wave-Variable Delayed
Teleop / Cloud-VLA Energy-Tank Passivity & Arm-Momentum 2.5D Foothold Coupling (`v0.46.0`).

Delegates hot-path fixed-point Q16.16 verification to `#![no_std]` Rust
`aetheris-rt-core` (`C-ABI 0x002E0001`) when loaded, with bit-exact pure-stdlib
Python mirror fallback when the native library is absent or disabled.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

from .native_rt_bridge import get_native_rt_bridge

Q16_ONE = 65_536
GRAVITY_MM_S2 = 9810

BIMANUAL_VERDICT_NAMES: Dict[int, str] = {
    0: "nominal_grasp",
    1: "acceleration_derated_for_preload",
    2: "squeeze_clamped_to_envelope",
    3: "freeze_loop_closure_drift",
    4: "freeze_infeasible_static_fragility",
    5: "invalid_grasp_config",
}

WAVE_VERDICT_NAMES: Dict[int, str] = {
    0: "nominal_wave_active",
    1: "jitter_derated_active",
    2: "passive_damping_tank_depleted",
    3: "passive_damping_blackout",
    4: "invalid_wave_config",
}

ARM_FOOTHOLD_VERDICT_NAMES: Dict[int, str] = {
    0: "nominal_foothold_safe",
    1: "arm_accel_scaled_for_edge_or_slip",
    2: "stance_foothold_already_unsafe",
    3: "invalid_foothold_config",
}


def _is_finite(val: float) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _ceil_div(num: int, den: int) -> int:
    return 0 if num <= 0 else (num - 1) // den + 1


def _py_verify_bimanual_wrench(
    f_squeeze_milli_n: int,
    static_tan_milli_n: int,
    dyn_tan_milli_n: int,
    mu_q16: int,
    safety_preload_milli_n: int,
    f_crush_milli_n: int,
    f_pull_max_milli_n: int,
    baseline_actual_um: int,
    baseline_nom_um: int,
    max_loop_drift_um: int,
) -> Tuple[int, int, int]:
    if mu_q16 <= 0 or f_crush_milli_n <= 0 or baseline_nom_um <= 0 or max_loop_drift_um <= 0:
        return (5, 0, 0)
    if abs(baseline_actual_um - baseline_nom_um) > max_loop_drift_um:
        return (3, 0, 0)
    denom = 2 * mu_q16

    def _min_preload(f_tan: int) -> int:
        return _ceil_div(max(0, f_tan) * Q16_ONE, denom) + max(0, safety_preload_milli_n)

    i32_max = 0x7FFF_FFFF
    crush_i32 = min(f_crush_milli_n, i32_max)
    if _min_preload(static_tan_milli_n) > f_crush_milli_n:
        return (4, 0, crush_i32)

    total_tan = min(0xFFFF_FFFF, static_tan_milli_n + dyn_tan_milli_n)
    fn_full = _min_preload(total_tan)
    if fn_full <= f_crush_milli_n:
        scale = Q16_ONE
        req_preload = fn_full
    elif dyn_tan_milli_n == 0:
        return (4, 0, crush_i32)
    else:
        usable_normal = f_crush_milli_n - min(safety_preload_milli_n, f_crush_milli_n)
        max_tan_allowed = (usable_normal * denom) // Q16_ONE
        avail_dyn = max(0, max_tan_allowed - static_tan_milli_n)
        scale = min(Q16_ONE, (avail_dyn * Q16_ONE) // dyn_tan_milli_n)
        scaled_dyn = (dyn_tan_milli_n * scale) // Q16_ONE
        req_preload = min(f_crush_milli_n, _min_preload(min(0xFFFF_FFFF, static_tan_milli_n + scaled_dyn)))

    if static_tan_milli_n == 0 and dyn_tan_milli_n == 0 and safety_preload_milli_n == 0:
        min_bound = -min(f_pull_max_milli_n, i32_max)
    else:
        min_bound = min(req_preload, crush_i32)
    proj = max(min_bound, min(crush_i32, int(f_squeeze_milli_n)))
    if scale < Q16_ONE:
        return (1, scale, proj)
    if proj != int(f_squeeze_milli_n):
        return (2, scale, proj)
    return (0, scale, proj)


def _py_verify_wave_passivity(
    tank_energy_milli_j: int,
    tank_floor_milli_j: int,
    tank_max_milli_j: int,
    dissipated_energy_milli_j: int,
    extracted_active_energy_milli_j: int,
    rtt_ms: int,
    nominal_rtt_ms: int,
    max_rtt_ms: int,
    blackout_age_ms: int,
    max_blackout_ms: int,
    seq_monotonic: bool,
) -> Tuple[int, int, int]:
    if (
        tank_max_milli_j <= 0
        or tank_floor_milli_j >= tank_max_milli_j
        or max_rtt_ms < nominal_rtt_ms
        or max_rtt_ms <= 0
        or max_blackout_ms <= 0
    ):
        return (4, 0, 0)
    charged = min(tank_max_milli_j, max(0, tank_energy_milli_j) + max(0, dissipated_energy_milli_j))
    if (not seq_monotonic) or blackout_age_ms > max_blackout_ms or rtt_ms > max_rtt_ms:
        return (3, 0, charged)
    avail = max(0, charged - tank_floor_milli_j)
    if avail == 0:
        return (2, 0, charged)
    if extracted_active_energy_milli_j <= avail:
        tank_scale = Q16_ONE
        actual_extract = max(0, extracted_active_energy_milli_j)
    else:
        tank_scale = min(Q16_ONE, (avail * Q16_ONE) // extracted_active_energy_milli_j)
        actual_extract = avail
    if rtt_ms <= nominal_rtt_ms:
        rtt_scale = Q16_ONE
    else:
        rtt_scale = min(Q16_ONE, ((max_rtt_ms - rtt_ms) * Q16_ONE) // (max_rtt_ms - nominal_rtt_ms))
    scale = min(tank_scale, rtt_scale)
    applied = min(avail, (actual_extract * scale) // tank_scale) if tank_scale > 0 else 0
    next_e = min(tank_max_milli_j, max(0, charged - applied))
    if scale == 0 or (next_e <= tank_floor_milli_j and extracted_active_energy_milli_j > 0 and tank_scale < Q16_ONE):
        return (2, scale, next_e)
    if scale < Q16_ONE:
        return (1, scale, next_e)
    return (0, Q16_ONE, next_e)


def _py_verify_arm_foothold(
    total_mass_grams: int,
    arm_plus_load_grams: int,
    arm_height_mm: int,
    arm_horiz_accel_mm_s2: int,
    base_cp_offset_mm: int,
    foothold_edge_dist_mm: int,
    min_edge_reserve_mm: int,
    mu_eff_q16: int,
) -> Tuple[int, int, int]:
    if total_mass_grams <= 0 or arm_plus_load_grams > total_mass_grams or arm_height_mm <= 0 or mu_eff_q16 <= 0:
        return (3, 0, 0)
    req_base = base_cp_offset_mm + min_edge_reserve_mm
    if foothold_edge_dist_mm < req_base:
        return (2, 0, 0)
    edge_budget = foothold_edge_dist_mm - req_base
    grav_denom = total_mass_grams * GRAVITY_MM_S2
    delta_cp = _ceil_div(arm_plus_load_grams * arm_height_mm * arm_horiz_accel_mm_s2, grav_denom)
    if arm_plus_load_grams == 0:
        max_shear = 0xFFFF_FFFF
    else:
        max_shear = min(0xFFFF_FFFF, (grav_denom * mu_eff_q16) // (arm_plus_load_grams * Q16_ONE))
    s_edge = Q16_ONE if (delta_cp == 0 or delta_cp <= edge_budget) else min(Q16_ONE, (edge_budget * Q16_ONE) // delta_cp)
    s_slip = Q16_ONE if (arm_horiz_accel_mm_s2 == 0 or arm_horiz_accel_mm_s2 <= max_shear) else min(Q16_ONE, (max_shear * Q16_ONE) // arm_horiz_accel_mm_s2)
    scale = min(s_edge, s_slip)
    scaled_shift = (delta_cp * scale) // Q16_ONE
    rem_margin = max(0, foothold_edge_dist_mm - base_cp_offset_mm - scaled_shift)
    return (1 if scale < Q16_ONE else 0, scale, rem_margin)


class BimanualClosedChainSimplexSupervisor:
    """Decomposes dual-arm grasp forces into external wrench vs nullspace internal squeeze."""

    def __init__(
        self,
        *,
        object_mass_kg: float = 2.0,
        f_crush_n: float = 35.0,
        f_pull_max_n: float = 5.0,
        mu_eff: float = 0.35,
        safety_preload_n: float = 1.0,
        nominal_baseline_m: float = 0.30,
        max_loop_drift_m: float = 0.002,
    ) -> None:
        self.object_mass_kg = float(object_mass_kg)
        self.f_crush_n = float(f_crush_n)
        self.f_pull_max_n = float(f_pull_max_n)
        self.mu_eff = float(mu_eff)
        self.safety_preload_n = float(safety_preload_n)
        self.nominal_baseline_m = float(nominal_baseline_m)
        self.max_loop_drift_m = float(max_loop_drift_m)

    def evaluate_step(
        self,
        *,
        p_left_m: Sequence[float],
        p_right_m: Sequence[float],
        f_left_n: Sequence[float],
        f_right_n: Sequence[float],
        cmd_accel_mps2: Sequence[float],
        gravity_mps2: Sequence[float] = (0.0, 0.0, -9.81),
        mu_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        vals = [
            *p_left_m, *p_right_m, *f_left_n, *f_right_n, *cmd_accel_mps2, *gravity_mps2,
            self.object_mass_kg, self.f_crush_n, self.nominal_baseline_m, self.max_loop_drift_m,
        ]
        if (
            len(p_left_m) != 3 or len(p_right_m) != 3 or len(f_left_n) != 3
            or len(f_right_n) != 3 or len(cmd_accel_mps2) != 3 or len(gravity_mps2) != 3
            or not all(_is_finite(v) for v in vals)
        ):
            return {
                "safe": False, "verdict_code": 5, "verdict": "invalid_grasp_config",
                "accel_scale": 0.0, "projected_squeeze_n": 0.0, "scaled_accel_mps2": [0.0, 0.0, 0.0],
                "loop_drift_m": float("inf"), "protective_action": "synchronized_compliant_freeze",
                "native_rt_invoked": False,
            }

        dx = [float(p_right_m[i]) - float(p_left_m[i]) for i in range(3)]
        dist = math.sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2])
        if dist <= 1e-6:
            return {
                "safe": False, "verdict_code": 5, "verdict": "invalid_grasp_config",
                "accel_scale": 0.0, "projected_squeeze_n": 0.0, "scaled_accel_mps2": [0.0, 0.0, 0.0],
                "loop_drift_m": abs(dist - self.nominal_baseline_m),
                "protective_action": "synchronized_compliant_freeze", "native_rt_invoked": False,
            }
        e_lr = [d / dist for d in dx]
        f_ext = [float(f_left_n[i]) + float(f_right_n[i]) for i in range(3)]
        # Positive squeeze = inward compression along L->R grasp axis
        f_sq = 0.5 * sum((float(f_left_n[i]) - float(f_right_n[i])) * e_lr[i] for i in range(3))

        # Decompose gravity and dynamic acceleration into tangential shear perpendicular to grasp axis
        g_dot = sum(float(gravity_mps2[i]) * e_lr[i] for i in range(3))
        g_perp = [float(gravity_mps2[i]) - g_dot * e_lr[i] for i in range(3)]
        static_tan_n = self.object_mass_kg * math.sqrt(sum(c * c for c in g_perp))

        a_dot = sum(float(cmd_accel_mps2[i]) * e_lr[i] for i in range(3))
        a_perp = [float(cmd_accel_mps2[i]) - a_dot * e_lr[i] for i in range(3)]
        dyn_tan_n = self.object_mass_kg * math.sqrt(sum(c * c for c in a_perp))

        mu = self.mu_eff if mu_override is None else float(mu_override)
        mu_q16 = max(0, int(round(mu * Q16_ONE))) if _is_finite(mu) and mu > 0.0 else 0

        f_sq_mn = max(-0x7FFF_0000, min(0x7FFF_0000, int(round(f_sq * 1000.0))))
        st_mn = max(0, min(0x7FFF_0000, int(round(static_tan_n * 1000.0))))
        dy_mn = max(0, min(0x7FFF_0000, int(round(dyn_tan_n * 1000.0))))
        sf_mn = max(0, min(0x7FFF_0000, int(round(self.safety_preload_n * 1000.0))))
        cr_mn = max(0, min(0x7FFF_0000, int(round(self.f_crush_n * 1000.0))))
        pl_mn = max(0, min(0x7FFF_0000, int(round(self.f_pull_max_n * 1000.0))))
        d_act_um = max(0, min(0x7FFF_0000, int(round(dist * 1_000_000.0))))
        d_nom_um = max(0, min(0x7FFF_0000, int(round(self.nominal_baseline_m * 1_000_000.0))))
        d_max_um = max(0, min(0x7FFF_0000, int(round(self.max_loop_drift_m * 1_000_000.0))))

        bridge = get_native_rt_bridge()
        native_invoked = False
        if bridge is not None:
            vc, scale_q16, proj_mn = bridge.verify_bimanual_wrench(
                f_squeeze_milli_n=f_sq_mn,
                static_tan_milli_n=st_mn,
                dyn_tan_milli_n=dy_mn,
                mu_q16=mu_q16,
                safety_preload_milli_n=sf_mn,
                f_crush_milli_n=cr_mn,
                f_pull_max_milli_n=pl_mn,
                baseline_actual_um=d_act_um,
                baseline_nom_um=d_nom_um,
                max_loop_drift_um=d_max_um,
            )
            native_invoked = True
        else:
            vc, scale_q16, proj_mn = _py_verify_bimanual_wrench(
                f_sq_mn, st_mn, dy_mn, mu_q16, sf_mn, cr_mn, pl_mn, d_act_um, d_nom_um, d_max_um,
            )

        accel_scale = float(scale_q16) / float(Q16_ONE)
        safe = vc in (0, 1, 2)
        action = "none"
        if vc in (3, 4, 5):
            action = "synchronized_compliant_freeze"
        elif vc == 1:
            action = "derate_acceleration_and_clamp_squeeze"
        elif vc == 2:
            action = "clamp_squeeze"

        return {
            "safe": safe,
            "verdict_code": int(vc),
            "verdict": BIMANUAL_VERDICT_NAMES.get(int(vc), "unknown"),
            "accel_scale": round(accel_scale, 6),
            "raw_squeeze_n": round(f_sq, 5),
            "projected_squeeze_n": round(float(proj_mn) / 1000.0, 5),
            "f_ext_n": [round(v, 5) for v in f_ext],
            "scaled_accel_mps2": [round(float(v) * accel_scale, 5) for v in cmd_accel_mps2],
            "loop_drift_m": round(abs(dist - self.nominal_baseline_m), 6),
            "protective_action": action,
            "native_rt_invoked": native_invoked,
        }


class WaveVariableTeleopPassivityFilter:
    """Two-port wave-variable scattering & virtual energy-tank passivity filter for delayed VLA/teleop."""

    def __init__(
        self,
        *,
        initial_energy_j: float = 1.0,
        energy_floor_j: float = 0.05,
        energy_max_j: float = 2.0,
        wave_impedance_b: float = 25.0,
        nominal_rtt_ms: float = 50.0,
        max_rtt_ms: float = 350.0,
        max_blackout_ms: float = 120.0,
    ) -> None:
        self.energy_j = float(initial_energy_j)
        self.energy_floor_j = float(energy_floor_j)
        self.energy_max_j = float(energy_max_j)
        self.wave_impedance_b = max(1e-3, float(wave_impedance_b))
        self.nominal_rtt_ms = float(nominal_rtt_ms)
        self.max_rtt_ms = float(max_rtt_ms)
        self.max_blackout_ms = float(max_blackout_ms)
        self._last_seq: Optional[int] = None

    def encode_wave_variables(
        self,
        *,
        master_vel_mps: float,
        master_force_n: float,
        slave_vel_mps: float,
        slave_force_n: float,
    ) -> Tuple[float, float]:
        inv_s2b = 1.0 / math.sqrt(2.0 * self.wave_impedance_b)
        u_m = (self.wave_impedance_b * float(master_vel_mps) + float(master_force_n)) * inv_s2b
        v_s = (self.wave_impedance_b * float(slave_vel_mps) - float(slave_force_n)) * inv_s2b
        return (u_m, v_s)

    def step(
        self,
        *,
        seq: int,
        remote_force_cmd_n: float,
        local_vel_mps: float,
        dt_s: float,
        rtt_ms: float,
        blackout_age_ms: float,
        local_damping_b: float = 12.0,
        master_vel_mps: float = 0.0,
    ) -> Dict[str, Any]:
        if not all(_is_finite(v) for v in (remote_force_cmd_n, local_vel_mps, dt_s, rtt_ms, blackout_age_ms, local_damping_b)):
            return {
                "active_allowed": False, "verdict_code": 4, "verdict": "invalid_wave_config",
                "active_force_scale": 0.0, "applied_force_n": 0.0, "passive_damping_only": True,
                "tank_energy_j": self.energy_j, "wave_u_m": 0.0, "wave_v_s": 0.0,
                "native_rt_invoked": False,
            }
        seq_mono = self._last_seq is None or int(seq) > self._last_seq
        if seq_mono:
            self._last_seq = int(seq)

        dt_eff = max(0.0, float(dt_s))
        diss_j = max(0.0, float(local_damping_b) * float(local_vel_mps) * float(local_vel_mps) * dt_eff)
        # Positive power extracted when active force pushes in direction of motion
        extract_j = max(0.0, float(remote_force_cmd_n) * float(local_vel_mps) * dt_eff)

        e_mj = max(0, min(0x7FFF_0000, int(round(self.energy_j * 1000.0))))
        fl_mj = max(0, min(0x7FFF_0000, int(round(self.energy_floor_j * 1000.0))))
        mx_mj = max(0, min(0x7FFF_0000, int(round(self.energy_max_j * 1000.0))))
        di_mj = max(0, min(0x7FFF_0000, int(round(diss_j * 1000.0))))
        ex_mj = max(0, min(0x7FFF_0000, int(round(extract_j * 1000.0))))
        rtt_i = max(0, min(0x7FFF_0000, int(round(rtt_ms))))
        rnom_i = max(0, min(0x7FFF_0000, int(round(self.nominal_rtt_ms))))
        rmax_i = max(0, min(0x7FFF_0000, int(round(self.max_rtt_ms))))
        bo_i = max(0, min(0x7FFF_0000, int(round(blackout_age_ms))))
        bom_i = max(0, min(0x7FFF_0000, int(round(self.max_blackout_ms))))

        bridge = get_native_rt_bridge()
        native_invoked = False
        if bridge is not None:
            vc, scale_q16, next_e_mj = bridge.verify_wave_passivity(
                tank_energy_milli_j=e_mj,
                tank_floor_milli_j=fl_mj,
                tank_max_milli_j=mx_mj,
                dissipated_energy_milli_j=di_mj,
                extracted_active_energy_milli_j=ex_mj,
                rtt_ms=rtt_i,
                nominal_rtt_ms=rnom_i,
                max_rtt_ms=rmax_i,
                blackout_age_ms=bo_i,
                max_blackout_ms=bom_i,
                seq_monotonic=seq_mono,
            )
            native_invoked = True
        else:
            vc, scale_q16, next_e_mj = _py_verify_wave_passivity(
                e_mj, fl_mj, mx_mj, di_mj, ex_mj, rtt_i, rnom_i, rmax_i, bo_i, bom_i, seq_mono,
            )

        self.energy_j = float(next_e_mj) / 1000.0
        scale = float(scale_q16) / float(Q16_ONE)
        passive_force = -float(local_damping_b) * float(local_vel_mps)
        applied_force = float(remote_force_cmd_n) * scale + passive_force
        u_m, v_s = self.encode_wave_variables(
            master_vel_mps=master_vel_mps,
            master_force_n=remote_force_cmd_n,
            slave_vel_mps=local_vel_mps,
            slave_force_n=applied_force,
        )
        return {
            "active_allowed": vc in (0, 1),
            "verdict_code": int(vc),
            "verdict": WAVE_VERDICT_NAMES.get(int(vc), "unknown"),
            "active_force_scale": round(scale, 6),
            "applied_force_n": round(applied_force, 5),
            "passive_damping_only": scale == 0.0,
            "tank_energy_j": round(self.energy_j, 6),
            "wave_u_m": round(u_m, 5),
            "wave_v_s": round(v_s, 5),
            "native_rt_invoked": native_invoked,
        }


class ArmMomentumFootholdCoupler:
    """Couples upper-body humanoid arm reaction momentum into 2.5D terrain foothold edge & slip reserves."""

    def __init__(
        self,
        *,
        total_mass_kg: float = 75.0,
        arm_mass_kg: float = 4.0,
        min_edge_reserve_m: float = 0.015,
    ) -> None:
        self.total_mass_kg = float(total_mass_kg)
        self.arm_mass_kg = float(arm_mass_kg)
        self.min_edge_reserve_m = float(min_edge_reserve_m)

    def evaluate(
        self,
        *,
        payload_mass_kg: float,
        arm_height_m: float,
        arm_horiz_accel_mps2: float,
        base_cp_offset_m: float,
        foothold_edge_dist_m: float,
        mu_eff: float = 0.70,
    ) -> Dict[str, Any]:
        vals = (
            self.total_mass_kg, self.arm_mass_kg, payload_mass_kg, arm_height_m,
            arm_horiz_accel_mps2, base_cp_offset_m, foothold_edge_dist_m, self.min_edge_reserve_m, mu_eff,
        )
        if not all(_is_finite(v) for v in vals) or mu_eff <= 0.0 or self.total_mass_kg <= 0.0:
            return {
                "safe": False, "verdict_code": 3, "verdict": "invalid_foothold_config",
                "arm_accel_scale": 0.0, "safe_arm_accel_mps2": 0.0,
                "resultant_edge_margin_m": 0.0, "native_rt_invoked": False,
            }

        m_tot_g = max(0, min(0x7FFF_0000, int(round(self.total_mass_kg * 1000.0))))
        m_arm_g = max(0, min(0x7FFF_0000, int(round((self.arm_mass_kg + max(0.0, payload_mass_kg)) * 1000.0))))
        z_mm = max(0, min(0x7FFF_0000, int(round(arm_height_m * 1000.0))))
        a_mm = max(0, min(0x7FFF_0000, int(round(abs(arm_horiz_accel_mps2) * 1000.0))))
        cp_mm = max(0, min(0x7FFF_0000, int(round(abs(base_cp_offset_m) * 1000.0))))
        ed_mm = max(0, min(0x7FFF_0000, int(round(foothold_edge_dist_m * 1000.0))))
        rv_mm = max(0, min(0x7FFF_0000, int(round(self.min_edge_reserve_m * 1000.0))))
        mu_q16 = max(0, min(0x7FFF_0000, int(round(mu_eff * Q16_ONE))))

        bridge = get_native_rt_bridge()
        native_invoked = False
        if bridge is not None:
            vc, scale_q16, margin_mm = bridge.verify_arm_foothold(
                total_mass_grams=m_tot_g,
                arm_plus_load_grams=m_arm_g,
                arm_height_mm=z_mm,
                arm_horiz_accel_mm_s2=a_mm,
                base_cp_offset_mm=cp_mm,
                foothold_edge_dist_mm=ed_mm,
                min_edge_reserve_mm=rv_mm,
                mu_eff_q16=mu_q16,
            )
            native_invoked = True
        else:
            vc, scale_q16, margin_mm = _py_verify_arm_foothold(
                m_tot_g, m_arm_g, z_mm, a_mm, cp_mm, ed_mm, rv_mm, mu_q16,
            )
        scale = float(scale_q16) / float(Q16_ONE)
        return {
            "safe": vc in (0, 1),
            "verdict_code": int(vc),
            "verdict": ARM_FOOTHOLD_VERDICT_NAMES.get(int(vc), "unknown"),
            "arm_accel_scale": round(scale, 6),
            "safe_arm_accel_mps2": round(float(arm_horiz_accel_mps2) * scale, 5),
            "resultant_edge_margin_m": round(float(margin_mm) / 1000.0, 5),
            "native_rt_invoked": native_invoked,
        }


def evaluate_cooperative_and_wave_robotics_calibration() -> Dict[str, Any]:
    """Deterministic calibration suite for bimanual simplex, wave passivity, and arm-foothold coupling."""
    bm = BimanualClosedChainSimplexSupervisor(
        object_mass_kg=2.0, f_crush_n=35.0, mu_eff=0.35, safety_preload_n=1.0,
        nominal_baseline_m=0.30, max_loop_drift_m=0.002,
    )
    bm_nom = bm.evaluate_step(
        p_left_m=(0.0, 0.0, 0.0), p_right_m=(0.30, 0.0, 0.0),
        f_left_n=(33.0, 0.0, 9.81), f_right_n=(-33.0, 0.0, 9.81),
        cmd_accel_mps2=(0.0, 0.0, 1.0),
    )
    bm_der = bm.evaluate_step(
        p_left_m=(0.0, 0.0, 0.0), p_right_m=(0.30, 0.0, 0.0),
        f_left_n=(80.0, 0.0, 9.81), f_right_n=(-80.0, 0.0, 9.81),
        cmd_accel_mps2=(0.0, 0.0, 12.0),
    )
    bm_drift = bm.evaluate_step(
        p_left_m=(0.0, 0.0, 0.0), p_right_m=(0.315, 0.0, 0.0),
        f_left_n=(25.0, 0.0, 9.81), f_right_n=(-25.0, 0.0, 9.81),
        cmd_accel_mps2=(0.0, 0.0, 1.0),
    )

    wv = WaveVariableTeleopPassivityFilter(
        initial_energy_j=0.5, energy_floor_j=0.05, energy_max_j=1.5,
        nominal_rtt_ms=50.0, max_rtt_ms=350.0, max_blackout_ms=120.0,
    )
    wv_ok = wv.step(seq=1, remote_force_cmd_n=10.0, local_vel_mps=0.2, dt_s=0.005, rtt_ms=30.0, blackout_age_ms=0.0)
    wv_bo = wv.step(seq=2, remote_force_cmd_n=50.0, local_vel_mps=0.4, dt_s=0.005, rtt_ms=280.0, blackout_age_ms=150.0)

    af = ArmMomentumFootholdCoupler(total_mass_kg=75.0, arm_mass_kg=4.0, min_edge_reserve_m=0.015)
    af_ok = af.evaluate(
        payload_mass_kg=1.0, arm_height_m=1.0, arm_horiz_accel_mps2=0.5,
        base_cp_offset_m=0.01, foothold_edge_dist_m=0.08, mu_eff=0.70,
    )
    af_sc = af.evaluate(
        payload_mass_kg=3.5, arm_height_m=1.15, arm_horiz_accel_mps2=6.0,
        base_cp_offset_m=0.015, foothold_edge_dist_m=0.045, mu_eff=0.70,
    )

    positives = [
        bm_der["verdict_code"] == 1 and bm_der["projected_squeeze_n"] <= 35.0 and 0.0 < bm_der["accel_scale"] < 1.0,
        bm_drift["verdict_code"] == 3 and bm_drift["accel_scale"] == 0.0,
        wv_bo["passive_damping_only"] and wv_bo["active_force_scale"] == 0.0,
        af_sc["verdict_code"] == 1 and 0.0 < af_sc["arm_accel_scale"] < 1.0 and af_sc["resultant_edge_margin_m"] >= 0.015,
    ]
    negatives = [
        bm_nom["safe"] and bm_nom["verdict_code"] == 0,
        wv_ok["active_allowed"] and wv_ok["verdict_code"] == 0,
        af_ok["safe"] and af_ok["verdict_code"] == 0,
    ]
    tp = sum(1 for p in positives if p)
    fp = sum(1 for n in negatives if not n)
    tpr = tp / len(positives)
    fpr = fp / len(negatives)
    return {
        "ok": tpr == 1.0 and fpr == 0.0,
        "tp": tp,
        "positives_total": len(positives),
        "fp": fp,
        "negatives_total": len(negatives),
        "tpr": tpr,
        "fpr": fpr,
    }
