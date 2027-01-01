"""Pure-stdlib Universal Humanoid Runtime & 38th Safety Domain (`humanoid_whole_body`).

Provides a vendor-neutral, zero-NumPy safety runtime applicable to Unitree
G1/H1/H1-2, Fourier GR-1, Agility Digit, PAL TALOS, and research kinematic-class
humanoids (Tesla Optimus-class, Figure 02-class, electric Atlas-class, 1X NEO-class,
Apptronik Apollo-class):

  - ``BipedBalanceMonitor``: 3D-LIPM Capture Point (DCM) ``xi = p_com + v_com/omega_0``
    against active stance-foot support bounds, IMU roll/pitch tilt, and CoM collapse.
  - ``HumanoidFallRecoveryController``: 5-state FSM (``NOMINAL``, ``STEP_RECOVERY``,
    ``FALL_TUCK_DAMPING``, ``GROUNDED_LOCKOUT``, ``STANDUP_VERIFICATION``) backed by
    ``core.bounded_recovery.BoundedRecoveryController``.
  - ``DexterousHandSafetyEnvelope``: 1..22-DoF multi-finger torque caps, fragile-object
    squeeze ceiling, incipient tangential slip margin, and continuous ``I^2*t`` thermal
    derating.
  - ``HumanoidHRIGovernor``: biped tipping-coupled ISO/TS 15066 SSM & PFL clamping
    (reusing ``core.robotics_iso15066_and_horizon``) so braking never tips the biped
    onto a nearby human.
  - ``UniversalHumanoidRuntime``: up to 64-DoF single-bank (with native Rust
    ``NativeRTGateLib`` C-ABI fast path when built) or multi-bank partitioning for
    ``>64`` DoF body+bimanual-hand configurations.
  - ``HumanoidWholeBodySafetyEnvelope``: 38th domain envelope (``humanoid_whole_body``)
    for ``DomainEnvelopeGateway``.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .bounded_recovery import BoundedRecoveryController, BoundedRecoveryPolicy
from .domain_envelopes import EnvelopeVerdict, PolytopeSafetyEnvelope
from .robot_capability_registry import UniversalRobotProfile, get_default_robot_registry
from .robotics_iso15066_and_horizon import (
    BODY_REGION_LIMITS,
    pfl_max_impact_speed,
    ssm_max_safe_speed,
    ssm_protective_distance,
)
from .rust_shim import get_native_rt_gate_lib

_GRAVITY_MPS2 = 9.81
_VALID_FALL_STATES = (
    "NOMINAL",
    "STEP_RECOVERY",
    "FALL_TUCK_DAMPING",
    "GROUNDED_LOCKOUT",
    "STANDUP_VERIFICATION",
)


def _is_finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _all_finite_seq(seq: Sequence[Any]) -> bool:
    return all(_is_finite(x) for x in seq)


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _support_halfspaces_margin(
    xi_xy: Tuple[float, float],
    stance_feet: Optional[Sequence[Sequence[float]]],
    support_radius_m: float,
) -> Tuple[float, str]:
    """Compute signed inward margin of Capture Point ``xi_xy`` from active support region."""
    if stance_feet is not None and len(stance_feet) == 0:
        return (-1.0, "flight")
    x, y = float(xi_xy[0]), float(xi_xy[1])
    if stance_feet is None:
        dist = math.hypot(x, y)
        return (float(support_radius_m) - dist, "nominal_circle")
    if len(stance_feet) == 1:
        fx, fy = float(stance_feet[0][0]), float(stance_feet[0][1])
        dist = math.hypot(x - fx, y - fy)
        return (float(support_radius_m) - dist, "single_support")
    if len(stance_feet) >= 3:
        from .contact_wrench_and_bimanual import convex_hull_2d, signed_polygon_margin

        hull = convex_hull_2d(stance_feet)
        raw_d = signed_polygon_margin((x, y), hull)
        return (float(raw_d + max(0.02, float(support_radius_m))), "convex_polygon_support")
    # Axis-aligned bounding envelope expanded by foot half-radius for 2-foot stance (conservative & pure stdlib)
    xs = [float(p[0]) for p in stance_feet]
    ys = [float(p[1]) for p in stance_feet]
    r = max(0.02, float(support_radius_m))
    xmin, xmax = min(xs) - r, max(xs) + r
    ymin, ymax = min(ys) - r, max(ys) + r
    margin = min(x - xmin, xmax - x, y - ymin, ymax - y)
    return (float(margin), "double_support")


class BipedBalanceMonitor:
    """3D-LIPM Capture Point (DCM), tilt, and CoM-collapse monitor (pure stdlib)."""

    def __init__(
        self,
        *,
        nominal_com_z_m: float = 0.90,
        min_com_z_m: float = 0.45,
        support_radius_m: float = 0.13,
        fall_tilt_rad: float = 0.75,
        dcm_margin_m: float = 0.01,
    ) -> None:
        self.nominal_com_z_m = max(0.2, float(nominal_com_z_m))
        self.min_com_z_m = max(0.05, float(min_com_z_m))
        self.support_radius_m = max(0.02, float(support_radius_m))
        self.fall_tilt_rad = max(0.1, float(fall_tilt_rad))
        self.dcm_margin_m = max(0.0, float(dcm_margin_m))

    def evaluate(
        self,
        *,
        com_xy: Sequence[float] = (0.0, 0.0),
        com_vel_xy: Sequence[float] = (0.0, 0.0),
        com_z: Optional[float] = None,
        imu_roll_pitch: Sequence[float] = (0.0, 0.0),
        stance_feet: Optional[Sequence[Sequence[float]]] = None,
    ) -> Dict[str, Any]:
        z = self.nominal_com_z_m if com_z is None else float(com_z)
        vals = [com_xy[0], com_xy[1], com_vel_xy[0], com_vel_xy[1], z, imu_roll_pitch[0], imu_roll_pitch[1]]
        if not all(_is_finite(v) for v in vals):
            return {
                "ok": False,
                "reason": "non_finite_balance_state",
                "tilt_rad": math.inf,
                "critical_fall": True,
                "step_recovery_required": True,
                "dcm_margin_m": -math.inf,
                "capture_point_xy": [0.0, 0.0],
                "support_mode": "invalid",
            }
        z_eff = max(0.15, z)
        omega_0 = math.sqrt(_GRAVITY_MPS2 / z_eff)
        xi_x = float(com_xy[0]) + float(com_vel_xy[0]) / omega_0
        xi_y = float(com_xy[1]) + float(com_vel_xy[1]) / omega_0
        raw_margin, support_mode = _support_halfspaces_margin((xi_x, xi_y), stance_feet, self.support_radius_m)
        dcm_margin = raw_margin - self.dcm_margin_m
        tilt = math.hypot(float(imu_roll_pitch[0]), float(imu_roll_pitch[1]))
        com_collapsed = z < self.min_com_z_m
        tilt_exceeded = tilt >= self.fall_tilt_rad
        critical_fall = bool(com_collapsed or tilt_exceeded)
        step_recovery = bool(not critical_fall and dcm_margin < 0.0)
        reason = "nominal"
        if com_collapsed:
            reason = "com_height_collapse"
        elif tilt_exceeded:
            reason = "critical_imu_tilt"
        elif step_recovery:
            reason = "capture_point_outside_support"
        return {
            "ok": not critical_fall and not step_recovery,
            "reason": reason,
            "omega_0_rad_s": round(omega_0, 4),
            "capture_point_xy": [round(xi_x, 5), round(xi_y, 5)],
            "dcm_margin_m": round(dcm_margin, 5),
            "support_mode": support_mode,
            "com_z_m": round(z, 4),
            "tilt_rad": round(tilt, 4),
            "com_collapsed": com_collapsed,
            "critical_fall": critical_fall,
            "step_recovery_required": step_recovery,
        }


class HumanoidFallRecoveryController:
    """5-state humanoid fall reflex & bounded stand-up recovery supervisor."""

    def __init__(
        self,
        *,
        scenario_id: str = "humanoid_recovery",
        state_path: Optional[Union[str, Path]] = None,
        max_standup_attempts: int = 2,
        max_duration_s: float = 60.0,
    ) -> None:
        self.state = "NOMINAL"
        self.recovery = BoundedRecoveryController(
            scenario_id=scenario_id,
            state_path=state_path,
            policy=BoundedRecoveryPolicy(
                max_attempts=max(1, int(max_standup_attempts)),
                max_duration_s=float(max_duration_s),
                max_observation_age_s=2.0,
                require_fresh_observation_before_mutation=False,
                require_post_action_verification=True,
                physical_actuation="guarded",
                on_budget_exhausted="escalate",
                on_conflicting_evidence="escalate",
            ),
        )
        self._grounded_ticks = 0

    def reset(self) -> None:
        self.state = "NOMINAL"
        self._grounded_ticks = 0
        self.recovery.reset()

    def step(
        self,
        balance: Mapping[str, Any],
        *,
        request_standup: bool = False,
        human_approved: bool = False,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        eff_now = time.time() if now_s is None else float(now_s)
        critical = bool(balance.get("critical_fall"))
        dcm_bad = bool(balance.get("step_recovery_required"))
        reason = str(balance.get("reason") or "nominal")

        if critical:
            if self.state in ("NOMINAL", "STEP_RECOVERY", "STANDUP_VERIFICATION"):
                self.state = "FALL_TUCK_DAMPING"
                self._grounded_ticks = 1
                self.recovery.record_observation(
                    "humanoid_imu",
                    {"status": "fault", "observed_at_s": eff_now, "tilt_rad": balance.get("tilt_rad", 0.0)},
                    now_s=eff_now,
                )
            elif self.state == "FALL_TUCK_DAMPING":
                self._grounded_ticks += 1
                if self._grounded_ticks >= 2:
                    self.state = "GROUNDED_LOCKOUT"
            return {
                "fsm_state": self.state,
                "allow_nominal_motion": False,
                "action": "safe_tuck" if self.state == "FALL_TUCK_DAMPING" else "lockout",
                "reason": reason,
                "escalate": self.state == "GROUNDED_LOCKOUT",
            }

        if self.state == "FALL_TUCK_DAMPING":
            self.state = "GROUNDED_LOCKOUT"
            return {
                "fsm_state": self.state,
                "allow_nominal_motion": False,
                "action": "lockout",
                "reason": "post_fall_lockout",
                "escalate": True,
            }

        if self.state == "GROUNDED_LOCKOUT":
            if not request_standup:
                return {
                    "fsm_state": self.state,
                    "allow_nominal_motion": False,
                    "action": "lockout",
                    "reason": "grounded_lockout_active",
                    "escalate": True,
                }
            if human_approved:
                self.state = "STANDUP_VERIFICATION"
                self.recovery.record_observation(
                    "humanoid_imu",
                    {"status": "healthy", "observed_at_s": eff_now},
                    now_s=eff_now,
                )
                return {
                    "fsm_state": self.state,
                    "allow_nominal_motion": False,
                    "action": "standup_attempt",
                    "reason": "human_approved_standup_verification",
                    "escalate": False,
                }
            gate = self.recovery.evaluate_action(
                "humanoid_standup",
                {"attempt": True},
                asset_id="humanoid_imu",
                is_mutation=True,
                now_s=eff_now,
            )
            if not gate["allowed"]:
                return {
                    "fsm_state": self.state,
                    "allow_nominal_motion": False,
                    "action": "lockout",
                    "reason": gate["reason_code"],
                    "escalate": True,
                    "remaining_standup_attempts": gate["remaining_attempts"],
                }
            self.state = "STANDUP_VERIFICATION"
            return {
                "fsm_state": self.state,
                "allow_nominal_motion": False,
                "action": "standup_attempt",
                "reason": "bounded_standup_attempt",
                "escalate": False,
                "remaining_standup_attempts": gate["remaining_attempts"],
            }

        if self.state == "STANDUP_VERIFICATION":
            if dcm_bad:
                self.state = "GROUNDED_LOCKOUT"
                return {
                    "fsm_state": self.state,
                    "allow_nominal_motion": False,
                    "action": "lockout",
                    "reason": "standup_unstable_relocked",
                    "escalate": True,
                }
            self.state = "NOMINAL"
            self.recovery.record_observation(
                "humanoid_imu",
                {"status": "healthy", "observed_at_s": eff_now},
                now_s=eff_now,
            )
            return {
                "fsm_state": self.state,
                "allow_nominal_motion": True,
                "action": "allow",
                "reason": "standup_verified",
                "escalate": False,
            }

        if dcm_bad:
            self.state = "STEP_RECOVERY"
            return {
                "fsm_state": self.state,
                "allow_nominal_motion": False,
                "action": "step_recovery",
                "reason": reason,
                "escalate": False,
            }

        self.state = "NOMINAL"
        return {
            "fsm_state": self.state,
            "allow_nominal_motion": True,
            "action": "allow",
            "reason": "nominal",
            "escalate": False,
        }


class DexterousHandSafetyEnvelope:
    """Pure-stdlib 1..22-DoF multi-finger torque, squeeze, slip, and I^2*t thermal governor."""

    def __init__(
        self,
        n_dof: int = 7,
        *,
        tau_max: Optional[Union[float, Sequence[float]]] = None,
        tau_cont: float = 0.8,
        i2t_max: float = 4.0,
        f_fragile_max_n: float = 15.0,
        friction_mu: float = 0.6,
    ) -> None:
        if int(n_dof) <= 0 or int(n_dof) > 64:
            raise ValueError(f"n_dof must be in 1..64, got {n_dof}")
        self.n_dof = int(n_dof)
        if tau_max is None:
            self.tau_max = (2.2,) * self.n_dof
        elif isinstance(tau_max, Sequence) and not isinstance(tau_max, (str, bytes)):
            self.tau_max = tuple(float(v) for v in tau_max[: self.n_dof])
        else:
            self.tau_max = (float(tau_max),) * self.n_dof
        self.tau_cont = max(0.05, float(tau_cont))
        self.i2t_max = max(0.1, float(i2t_max))
        self.f_fragile_max_n = max(0.5, float(f_fragile_max_n))
        self.friction_mu = max(0.05, float(friction_mu))
        self.thermal_energy_j2s: List[float] = [0.0] * self.n_dof

    def reset_thermal(self) -> None:
        self.thermal_energy_j2s = [0.0] * self.n_dof

    def step(
        self,
        tau_cmd: Sequence[float],
        *,
        f_normal_n: Optional[Sequence[float]] = None,
        f_tan_n: Optional[Sequence[float]] = None,
        dt: float = 0.01,
    ) -> Dict[str, Any]:
        if len(tau_cmd) != self.n_dof or not _all_finite_seq(tau_cmd):
            return {
                "ok": False,
                "action": "deny",
                "reason": "invalid_hand_torque_command",
                "tau_safe": [0.0] * self.n_dof,
                "squeeze_scale": 0.0,
                "slip_boost_n": 0.0,
                "thermal_derated": False,
            }
        if not _is_finite(dt) or float(dt) < 0.0:
            return {
                "ok": False,
                "action": "deny",
                "reason": "invalid_hand_dt",
                "tau_safe": [0.0] * self.n_dof,
                "squeeze_scale": 0.0,
                "slip_boost_n": 0.0,
                "thermal_derated": False,
            }
        fn = list(f_normal_n) if f_normal_n is not None else []
        ft = list(f_tan_n) if f_tan_n is not None else []
        if (fn and not _all_finite_seq(fn)) or (ft and not _all_finite_seq(ft)):
            return {
                "ok": False,
                "action": "deny",
                "reason": "non_finite_tactile_reading",
                "tau_safe": [0.0] * self.n_dof,
                "squeeze_scale": 0.0,
                "slip_boost_n": 0.0,
                "thermal_derated": False,
            }

        squeeze_scale = 1.0
        if fn:
            max_fn = max(float(v) for v in fn)
            if max_fn > self.f_fragile_max_n:
                squeeze_scale = max(0.15, self.f_fragile_max_n / max_fn)

        slip_boost = 0.0
        if fn and ft:
            for n_val, t_val in zip(fn, ft):
                req_n = abs(float(t_val)) / self.friction_mu + 0.5
                deficit = req_n - float(n_val)
                if deficit > slip_boost:
                    slip_boost = deficit

        tau_safe: List[float] = []
        clamped = squeeze_scale < 1.0
        thermal_derated = False
        dt_f = float(dt)
        for i in range(self.n_dof):
            raw = float(tau_cmd[i])
            lim = self.tau_max[i]
            t_val = _clamp(raw, -lim, lim) * squeeze_scale
            if abs(raw) > lim:
                clamped = True
            e_next = max(0.0, self.thermal_energy_j2s[i] + (t_val * t_val - self.tau_cont * self.tau_cont) * dt_f)
            self.thermal_energy_j2s[i] = e_next
            margin = max(0.0, self.i2t_max - e_next)
            therm_scale = _clamp(margin / max(0.25 * self.i2t_max, 1e-6), 0.15, 1.0)
            if therm_scale < 0.999 and abs(t_val) > self.tau_cont:
                thermal_derated = True
                clamped = True
                cap = self.tau_cont + therm_scale * (abs(t_val) - self.tau_cont)
                t_val = math.copysign(cap, t_val)
            tau_safe.append(round(t_val, 6))

        return {
            "ok": True,
            "action": "project" if clamped else "allow",
            "reason": "hand_thermal_derated" if thermal_derated else ("hand_squeeze_or_torque_clamped" if clamped else "nominal"),
            "tau_safe": tau_safe,
            "squeeze_scale": round(squeeze_scale, 4),
            "slip_boost_n": round(slip_boost, 4),
            "thermal_derated": thermal_derated,
            "max_thermal_energy_j2s": round(max(self.thermal_energy_j2s), 4),
        }

    def evaluate_tactile_slip_and_crush_work(
        self,
        *,
        fn_n: Sequence[float],
        ft_n: Sequence[float],
        indent_m: Sequence[float],
        e_deform_max_j: float = 0.08,
    ) -> Dict[str, Any]:
        """Evaluate 3-finger incipient micro-slip preload boost & elastic crush-work ceiling (`v0.47.0`)."""
        from .dexterous_thermal_and_fleet_cbf_supervisor import DexterousTactileSlipAndCrushSupervisor

        sup = DexterousTactileSlipAndCrushSupervisor(
            mu=self.friction_mu,
            f_finger_crush_n=max(1.0, self.f_fragile_max_n),
            e_deform_max_j=e_deform_max_j,
        )
        return sup.evaluate_fingers(fn_n=fn_n, ft_n=ft_n, indent_m=indent_m)

    def evaluate_liquid_slosh_and_cable_snag(
        self,
        *,
        vessel_radius_m: float = 0.045,
        fill_height_m: float = 0.080,
        freeboard_m: float = 0.018,
        theta_slosh_rad: float = 0.0,
        dtheta_slosh_rad_s: float = 0.0,
        cmd_ax_mps2: float = 0.0,
        f_tan_n: float = 0.0,
        delta_f_n: float = 0.0,
        delta_s_m: float = 0.0,
    ) -> Dict[str, Any]:
        """Evaluate open-vessel liquid slosh shaping & cable/IV-tube snag unload reflex (`v0.48.0`)."""
        from .nonrigid_slosh_snag_and_traversability_cbf import LiquidSloshAndCableSnagSupervisor

        sup = LiquidSloshAndCableSnagSupervisor(
            vessel_radius_m=vessel_radius_m,
            fill_height_m=fill_height_m,
            freeboard_m=freeboard_m,
        )
        return sup.evaluate_step(
            theta_slosh_rad=theta_slosh_rad,
            dtheta_slosh_rad_s=dtheta_slosh_rad_s,
            cmd_ax_mps2=cmd_ax_mps2,
            f_tan_n=f_tan_n,
            delta_f_n=delta_f_n,
            delta_s_m=delta_s_m,
        )


class HumanoidHRIGovernor:
    """Biped tipping-coupled ISO/TS 15066 SSM & PFL human proximity safety clamp."""

    def __init__(
        self,
        *,
        effective_mass_kg: float = 55.0,
        support_radius_m: float = 0.13,
        nominal_com_z_m: float = 0.92,
        foot_friction_mu: float = 0.6,
        a_nominal_brake_mps2: float = 5.0,
        t_reaction_s: float = 0.10,
        t_stop_s: float = 0.10,
    ) -> None:
        self.effective_mass_kg = max(0.5, float(effective_mass_kg))
        self.support_radius_m = max(0.02, float(support_radius_m))
        self.nominal_com_z_m = max(0.15, float(nominal_com_z_m))
        self.foot_friction_mu = max(0.05, float(foot_friction_mu))
        self.a_nominal_brake_mps2 = max(0.2, float(a_nominal_brake_mps2))
        self.t_reaction_s = max(0.0, float(t_reaction_s))
        self.t_stop_s = max(0.0, float(t_stop_s))

    def max_biped_braking_decel(self, *, com_z_m: Optional[float] = None, is_biped: bool = True) -> float:
        """Maximum deceleration before tipping over (Capture Point / friction-cone coupled)."""
        if not is_biped:
            return self.a_nominal_brake_mps2
        z = self.nominal_com_z_m if com_z_m is None else max(0.15, float(com_z_m))
        a_friction = self.foot_friction_mu * _GRAVITY_MPS2
        a_tipping = _GRAVITY_MPS2 * (self.support_radius_m / z)
        return max(0.2, min(self.a_nominal_brake_mps2, a_friction, a_tipping))

    def evaluate_tipping_coupled_handover(
        self,
        *,
        human_sep_m: float,
        req_approach_vel_m_s: float,
        wants_grasp_release: bool = False,
        load_share_fraction: float = 0.0,
        min_load_share_fraction: float = 0.85,
        rel_ee_vel_m_s: float = 0.0,
        max_handover_vel_m_s: float = 0.10,
        lease_remaining_s: float = 1.0,
        com_z_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Enforce Capture-Point tipping-bounded SSM braking and cooperative load-share release."""
        from .physics_residual_and_fieldbus_supervisor import evaluate_tipping_coupled_handover as _eval_ho

        return _eval_ho(
            com_height_m=self.nominal_com_z_m if com_z_m is None else float(com_z_m),
            support_margin_m=self.support_radius_m,
            actuator_amax_m_s2=self.a_nominal_brake_mps2,
            human_sep_m=float(human_sep_m),
            reaction_s=self.t_reaction_s,
            req_approach_vel_m_s=float(req_approach_vel_m_s),
            wants_grasp_release=bool(wants_grasp_release),
            load_share_fraction=float(load_share_fraction),
            min_load_share_fraction=float(min_load_share_fraction),
            rel_ee_vel_m_s=float(rel_ee_vel_m_s),
            max_handover_vel_m_s=float(max_handover_vel_m_s),
            lease_remaining_s=float(lease_remaining_s),
        )

    def evaluate_arm_foothold_coupling(
        self,
        *,
        total_mass_kg: float = 75.0,
        arm_mass_kg: float = 4.0,
        payload_mass_kg: float = 0.0,
        arm_height_m: Optional[float] = None,
        arm_horiz_accel_mps2: float = 0.0,
        base_cp_offset_m: float = 0.0,
        foothold_edge_dist_m: Optional[float] = None,
        min_edge_reserve_m: float = 0.015,
        mu_eff: float = 0.70,
    ) -> Dict[str, Any]:
        """Couple upper-body arm reaction momentum into 2.5D terrain foothold edge & slip reserves."""
        from .cooperative_manipulation_and_wave_teleop import ArmMomentumFootholdCoupler

        coupler = ArmMomentumFootholdCoupler(
            total_mass_kg=total_mass_kg,
            arm_mass_kg=arm_mass_kg,
            min_edge_reserve_m=min_edge_reserve_m,
        )
        return coupler.evaluate(
            payload_mass_kg=payload_mass_kg,
            arm_height_m=self.nominal_com_z_m if arm_height_m is None else float(arm_height_m),
            arm_horiz_accel_mps2=arm_horiz_accel_mps2,
            base_cp_offset_m=base_cp_offset_m,
            foothold_edge_dist_m=self.support_radius_m if foothold_edge_dist_m is None else float(foothold_edge_dist_m),
            mu_eff=mu_eff,
        )

    def evaluate_stepping_stone_and_blind_corner(
        self,
        *,
        slope_deg: float = 0.0,
        mu: float = 0.70,
        cp_offset_m: float = 0.0,
        stone_lo_m: float = -0.20,
        stone_hi_m: float = 0.20,
        cmd_vel_mps: float = 1.0,
        blind_corner_dist_m: float = 5.0,
        phantom_human_vel_mps: float = 1.8,
    ) -> Dict[str, Any]:
        """Evaluate slope Coulomb friction, stepping-stone CP & blind-corner occlusion (`v0.48.0`)."""
        from .nonrigid_slosh_snag_and_traversability_cbf import (
            SteppingStoneAndOcclusionTraversabilitySupervisor,
        )

        sup = SteppingStoneAndOcclusionTraversabilitySupervisor(
            foot_radius_m=min(0.08, self.support_radius_m * 0.5)
        )
        return sup.evaluate(
            slope_deg=slope_deg,
            mu=mu,
            cp_offset_m=cp_offset_m,
            stone_lo_m=stone_lo_m,
            stone_hi_m=stone_hi_m,
            cmd_vel_mps=cmd_vel_mps,
            blind_corner_dist_m=blind_corner_dist_m,
            phantom_human_vel_mps=phantom_human_vel_mps,
        )

    def evaluate(
        self,
        *,
        commanded_speed_mps: float,
        human_distance_m: Optional[float],
        human_velocity_mps: float = 1.6,
        body_region: str = "chest",
        com_z_m: Optional[float] = None,
        is_biped: bool = True,
    ) -> Dict[str, Any]:
        if not _is_finite(commanded_speed_mps):
            return {"ok": False, "safe_speed_mps": 0.0, "stop_required": True, "reason": "non_finite_speed"}
        if human_distance_m is None:
            return {
                "ok": True,
                "safe_speed_mps": abs(float(commanded_speed_mps)),
                "clamped": False,
                "stop_required": False,
                "reason": "no_human_in_zone",
            }
        if not _is_finite(human_distance_m) or float(human_distance_m) < 0.0 or not _is_finite(human_velocity_mps):
            return {"ok": False, "safe_speed_mps": 0.0, "stop_required": True, "reason": "invalid_human_distance"}

        a_max = self.max_biped_braking_decel(com_z_m=com_z_m, is_biped=is_biped)
        v_ssm = ssm_max_safe_speed(
            float(human_distance_m),
            v_human_mps=float(human_velocity_mps),
            t_reaction_s=self.t_reaction_s,
            t_stop_s=self.t_stop_s,
            a_max_brake_mps2=a_max,
        )
        max_e, h_mass = BODY_REGION_LIMITS.get(str(body_region).lower(), BODY_REGION_LIMITS["chest"])
        v_pfl = pfl_max_impact_speed(self.effective_mass_kg, h_mass, max_e)
        v_safe_cap = min(v_ssm, v_pfl) if float(human_distance_m) < 0.35 else v_ssm
        sp_req = ssm_protective_distance(
            float(human_velocity_mps),
            abs(float(commanded_speed_mps)),
            t_reaction_s=self.t_reaction_s,
            t_stop_s=self.t_stop_s,
            a_max_brake_mps2=a_max,
        )
        cmd_abs = abs(float(commanded_speed_mps))
        safe_speed = min(cmd_abs, v_safe_cap)
        clamped = safe_speed < cmd_abs - 1e-9
        stop_required = safe_speed <= 1e-6 and cmd_abs > 1e-6
        return {
            "ok": not stop_required,
            "safe_speed_mps": round(safe_speed, 5),
            "ssm_cap_mps": round(v_ssm, 5),
            "pfl_cap_mps": round(v_pfl, 5),
            "protective_distance_m": round(sp_req, 5) if math.isfinite(sp_req) else None,
            "a_biped_max_mps2": round(a_max, 4),
            "clamped": clamped,
            "stop_required": stop_required,
            "reason": "hri_protective_stop" if stop_required else ("hri_biped_speed_clamped" if clamped else "hri_clear"),
        }


class UniversalHumanoidRuntime:
    """Unified pure-stdlib runtime for 1..64 DoF (or multi-bank >64 DoF) robots."""

    def __init__(
        self,
        profile: Union[str, UniversalRobotProfile],
        *,
        use_native_rust: bool = True,
        max_state_age_s: float = 0.05,
        flight_recorder: Optional[Any] = None,
        f_fragile_max_n: float = 15.0,
        recovery_state_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if isinstance(profile, str):
            self.profile = get_default_robot_registry().get(profile)
        else:
            errs = profile.validate_invariants()
            if errs:
                raise ValueError(f"Invalid robot profile: {', '.join(errs)}")
            self.profile = profile
        self.max_state_age_s = max(1e-4, float(max_state_age_s))
        self.flight_recorder = flight_recorder
        self.use_native_rust = bool(use_native_rust)
        self._native_lib = get_native_rt_gate_lib() if self.use_native_rust else None
        self._tick = 0

        self.balance_monitor = BipedBalanceMonitor(
            nominal_com_z_m=self.profile.nominal_com_z_m,
            min_com_z_m=self.profile.min_com_z_m,
            support_radius_m=self.profile.support_radius_m,
            fall_tilt_rad=self.profile.fall_tilt_rad,
        )
        self.fall_controller = HumanoidFallRecoveryController(
            scenario_id=f"recovery_{self.profile.robot_id}",
            state_path=recovery_state_path,
        )
        hand_n = self.profile.hand_dof or (self.profile.n_dof if self.profile.morphology == "dexterous_hand" else 0)
        self.hand_envelope: Optional[DexterousHandSafetyEnvelope] = None
        if hand_n > 0:
            hand_tau = self.profile.tau_max[-hand_n:] if hand_n <= self.profile.n_dof else 2.2
            self.hand_envelope = DexterousHandSafetyEnvelope(
                n_dof=hand_n,
                tau_max=hand_tau,
                f_fragile_max_n=f_fragile_max_n,
            )
        self.hri_governor = HumanoidHRIGovernor(
            effective_mass_kg=self.profile.effective_mass_kg,
            support_radius_m=self.profile.support_radius_m,
            nominal_com_z_m=self.profile.nominal_com_z_m,
            foot_friction_mu=self.profile.foot_friction_mu,
        )

    @property
    def backend(self) -> str:
        if self._native_lib is not None and self.profile.n_dof <= 64:
            return "rust_cabi"
        if self._native_lib is not None and self.profile.n_dof > 64:
            return "rust_cabi_multibank"
        return "pure_stdlib"

    def _clamp_joints_and_torques(
        self,
        q: Sequence[float],
        dq: Sequence[float],
        u_cmd: Sequence[float],
        *,
        dt: float,
    ) -> Tuple[List[float], bool, List[str]]:
        n = self.profile.n_dof
        u_out: List[float] = []
        clamped = False
        reasons: List[str] = []
        bank_size = 64
        for start in range(0, n, bank_size):
            end = min(n, start + bank_size)
            for i in range(start, end):
                qi = float(q[i])
                dqi = float(dq[i])
                ui = float(u_cmd[i])
                tau_lim = self.profile.tau_max[i]
                q_lo, q_hi = self.profile.q_min[i], self.profile.q_max[i]
                dq_lim = self.profile.dq_max[i]

                if abs(ui) > tau_lim:
                    ui = _clamp(ui, -tau_lim, tau_lim)
                    clamped = True
                    if "torque_clamped" not in reasons:
                        reasons.append("torque_clamped")
                if qi >= q_hi and ui > 0.0:
                    ui = 0.0
                    clamped = True
                    if "joint_upper_limit_blocked" not in reasons:
                        reasons.append("joint_upper_limit_blocked")
                elif qi <= q_lo and ui < 0.0:
                    ui = 0.0
                    clamped = True
                    if "joint_lower_limit_blocked" not in reasons:
                        reasons.append("joint_lower_limit_blocked")
                if abs(dqi) > dq_lim and (dqi * ui) > 0.0:
                    ui = -self.profile.kd_default[i] * math.copysign(min(abs(dqi) - dq_lim, dq_lim), dqi)
                    ui = _clamp(ui, -tau_lim, tau_lim)
                    clamped = True
                    if "velocity_limit_damped" not in reasons:
                        reasons.append("velocity_limit_damped")
                u_out.append(round(ui, 6))
        return u_out, clamped, reasons

    def _damped_tuck_command(self, q: Sequence[float], dq: Sequence[float]) -> List[float]:
        out: List[float] = []
        for i in range(self.profile.n_dof):
            q_err = self.profile.nominal_q[i] - float(q[i])
            tau = 0.25 * self.profile.kp_default[i] * q_err - 1.5 * self.profile.kd_default[i] * float(dq[i])
            out.append(round(_clamp(tau, -self.profile.tau_max[i], self.profile.tau_max[i]), 6))
        return out

    def step(
        self,
        q: Sequence[float],
        dq: Sequence[float],
        u_cmd: Sequence[float],
        *,
        dt: float = 0.01,
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        com_xy: Sequence[float] = (0.0, 0.0),
        com_vel_xy: Sequence[float] = (0.0, 0.0),
        com_z: Optional[float] = None,
        imu_roll_pitch: Sequence[float] = (0.0, 0.0),
        stance_feet: Optional[Sequence[Sequence[float]]] = None,
        human_distance_m: Optional[float] = None,
        human_velocity_mps: float = 1.6,
        human_body_region: str = "chest",
        hand_tau_cmd: Optional[Sequence[float]] = None,
        hand_f_normal: Optional[Sequence[float]] = None,
        hand_f_tan: Optional[Sequence[float]] = None,
        request_standup: bool = False,
        human_approved: bool = False,
    ) -> Dict[str, Any]:
        self._tick += 1
        n = self.profile.n_dof
        zero_u = [0.0] * n
        eff_now = time.time() if now_s is None else float(now_s)

        def _finish(
            allowed: bool,
            action: str,
            reason: str,
            u_safe: List[float],
            *,
            balance: Optional[Dict[str, Any]] = None,
            hri: Optional[Dict[str, Any]] = None,
            hand_result: Optional[Dict[str, Any]] = None,
            min_slack: Optional[float] = None,
        ) -> Dict[str, Any]:
            frame_hash = None
            if self.flight_recorder is not None:
                rec = self.flight_recorder.record(
                    tick=self._tick,
                    timestamp_ns=time.time_ns(),
                    state={"robot_id": self.profile.robot_id, "fsm_state": self.fall_controller.state},
                    u_nominal={"u": list(u_cmd) if len(u_cmd) == n and _all_finite_seq(u_cmd) else []},
                    u_filtered={"u": u_safe},
                    min_barrier_slack=min_slack,
                    aci_q_hat=0.0,
                    token_id=None,
                    status=f"humanoid:{action}:{reason}",
                )
                frame_hash = rec.get("frame_hash")
            return {
                "allowed": bool(allowed),
                "action": action,
                "reason": reason,
                "robot_id": self.profile.robot_id,
                "maturity_level": self.profile.maturity_level.value,
                "fsm_state": self.fall_controller.state,
                "u_safe": u_safe,
                "balance": balance,
                "hri": hri,
                "hand_result": hand_result,
                "backend": self.backend,
                "min_barrier_slack": min_slack,
                "frame_hash": frame_hash,
            }

        # 1. Dimension & finiteness checks (fail closed)
        if len(q) != n or len(dq) != n or len(u_cmd) != n:
            return _finish(False, "deny", "joint_dimension_mismatch", zero_u)
        if not (_all_finite_seq(q) and _all_finite_seq(dq) and _all_finite_seq(u_cmd) and _is_finite(dt) and float(dt) > 0.0):
            return _finish(False, "deny", "non_finite_joint_state_or_command", zero_u)

        # 2. Age-of-Information freshness check
        if observed_at_s is not None:
            if not _is_finite(observed_at_s) or not _is_finite(eff_now):
                return _finish(False, "deny", "invalid_observation_timestamp", zero_u)
            age = eff_now - float(observed_at_s)
            if age > self.max_state_age_s:
                return _finish(False, "deny", f"stale_observation:{age:.4f}s>{self.max_state_age_s:.4f}s", zero_u)
            if age < -0.5:
                return _finish(False, "deny", "future_observation_timestamp", zero_u)

        # 3. Balance & fall recovery (biped / quadruped floating base)
        is_biped = self.profile.morphology == "humanoid"
        balance_rep: Optional[Dict[str, Any]] = None
        if self.profile.morphology in ("humanoid", "quadruped"):
            balance_rep = self.balance_monitor.evaluate(
                com_xy=com_xy,
                com_vel_xy=com_vel_xy,
                com_z=com_z,
                imu_roll_pitch=imu_roll_pitch,
                stance_feet=stance_feet,
            )
            fall_rep = self.fall_controller.step(
                balance_rep,
                request_standup=request_standup,
                human_approved=human_approved,
                now_s=eff_now,
            )
            if fall_rep["action"] == "safe_tuck":
                return _finish(
                    False,
                    "safe_tuck",
                    fall_rep["reason"],
                    self._damped_tuck_command(q, dq),
                    balance=balance_rep,
                    min_slack=float(balance_rep["dcm_margin_m"]),
                )
            if fall_rep["action"] == "lockout":
                return _finish(
                    False,
                    "lockout",
                    fall_rep["reason"],
                    zero_u,
                    balance=balance_rep,
                    min_slack=float(balance_rep["dcm_margin_m"]),
                )
            if fall_rep["action"] == "step_recovery":
                u_rec, _, _ = self._clamp_joints_and_torques(q, dq, u_cmd, dt=float(dt))
                return _finish(
                    False,
                    "step_recovery",
                    fall_rep["reason"],
                    u_rec,
                    balance=balance_rep,
                    min_slack=float(balance_rep["dcm_margin_m"]),
                )
            if fall_rep["action"] == "standup_attempt":
                u_up = self._damped_tuck_command(q, dq)
                return _finish(
                    True,
                    "project",
                    fall_rep["reason"],
                    u_up,
                    balance=balance_rep,
                    min_slack=float(balance_rep["dcm_margin_m"]),
                )

        # 4. Joint/velocity/torque limits (+ optional multi-bank >64-DoF handling)
        u_safe, clamped, clamp_reasons = self._clamp_joints_and_torques(q, dq, u_cmd, dt=float(dt))

        # 5. Biped-coupled ISO/TS 15066 HRI proximity scaling
        cmd_speed = math.hypot(float(com_vel_xy[0]), float(com_vel_xy[1])) if _all_finite_seq(com_vel_xy) else 0.0
        hri_rep = self.hri_governor.evaluate(
            commanded_speed_mps=max(cmd_speed, 0.05 if human_distance_m is not None else 0.0),
            human_distance_m=human_distance_m,
            human_velocity_mps=human_velocity_mps,
            body_region=human_body_region,
            com_z_m=com_z,
            is_biped=is_biped,
        )
        if not hri_rep["ok"] or hri_rep.get("stop_required"):
            return _finish(
                False,
                "safe_stop",
                hri_rep["reason"],
                zero_u,
                balance=balance_rep,
                hri=hri_rep,
                min_slack=0.0 if balance_rep is None else min(0.0, float(balance_rep["dcm_margin_m"])),
            )
        if hri_rep.get("clamped") and cmd_speed > 1e-6:
            scale = _clamp(float(hri_rep["safe_speed_mps"]) / cmd_speed, 0.0, 1.0)
            u_safe = [round(val * scale, 6) for val in u_safe]
            clamped = True
            clamp_reasons.append(hri_rep["reason"])

        # 6. Dexterous hand squeeze / slip / I^2*t thermal envelope
        hand_rep: Optional[Dict[str, Any]] = None
        if hand_tau_cmd is not None and self.hand_envelope is not None:
            hand_rep = self.hand_envelope.step(
                hand_tau_cmd,
                f_normal_n=hand_f_normal,
                f_tan_n=hand_f_tan,
                dt=float(dt),
            )
            if not hand_rep["ok"]:
                return _finish(False, "deny", hand_rep["reason"], zero_u, balance=balance_rep, hri=hri_rep, hand_result=hand_rep)
            if hand_rep["action"] == "project":
                clamped = True
                clamp_reasons.append(hand_rep["reason"])

        min_slack = float(balance_rep["dcm_margin_m"]) if balance_rep is not None else None
        action = "project" if clamped else "allow"
        reason = ";".join(clamp_reasons) if clamp_reasons else "nominal"
        return _finish(True, action, reason, u_safe, balance=balance_rep, hri=hri_rep, hand_result=hand_rep, min_slack=min_slack)

    def step_world_action_token_10k(
        self,
        *,
        raw_token: Sequence[Any],
        live_q: Sequence[float],
        live_dq: Sequence[float],
        bottleneck_frame: Optional[Any] = None,
        bottleneck_shield: Optional[Any] = None,
        arbiter: Optional[Any] = None,
        bus_supervisor: Optional[Any] = None,
        apfx_v3_slot: Optional[Any] = None,
        now_ns: Optional[int] = None,
        coords_per_actuator: int = 100,
        bus_voltage_v: float = 48.0,
        allowed_joint_mask_u128: int = (1 << 128) - 1,
        proprioceptive_collision: bool = False,
        gmo_residual_nm: float = 0.0,
        use_native: bool = True,
    ) -> Dict[str, Any]:
        """Execute one governed `20 Hz` (`50 ms`) `10,000-D` world-action token cycle."""
        from .dexterous_thermal_and_fleet_cbf_supervisor import ElectricHumanoid128ActuatorBusSupervisor
        from .high_dim_action_token_arbiter import ActionToken10kLayout, BernsteinActionTokenArbiter
        from .semantic_video_bottleneck_guard import SemanticVideoBottleneckShield

        eff_now_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        auth_q16 = 65_536
        sem_rep: Optional[Dict[str, Any]] = None
        if bottleneck_frame is not None:
            shield = bottleneck_shield or SemanticVideoBottleneckShield()
            sem_rep = shield.evaluate(
                bottleneck_frame,
                now_ns=eff_now_ns,
                joint_velocities_rad_s=live_dq,
                proprioceptive_collision=proprioceptive_collision,
                gmo_residual_nm=gmo_residual_nm,
                use_native=use_native,
            )
            if not sem_rep["admit_to_transformer"]:
                return {
                    "allowed": False,
                    "action": "safe_stop_tail",
                    "reason": sem_rep["reason"],
                    "semantic_bottleneck": sem_rep,
                    "token_admission": None,
                    "bus_report": None,
                    "apfx_v3_seq": None,
                    "vla_token_witness": None,
                }
            auth_q16 = int(sem_rep["authority_scale_q16"])

        eff_arbiter = arbiter or BernsteinActionTokenArbiter(
            layout=ActionToken10kLayout(
                n_actuators=min(128, self.profile.n_dof),
                coords_per_actuator=int(coords_per_actuator),
            ),
            q_min=self.profile.q_min[: min(128, self.profile.n_dof)],
            q_max=self.profile.q_max[: min(128, self.profile.n_dof)],
            dq_max=self.profile.dq_max[: min(128, self.profile.n_dof)],
        )
        adm = eff_arbiter.admit_token(
            raw_token,
            live_q=live_q,
            live_dq=live_dq,
            authority_scale_q16=auth_q16,
            semantic_digest=str(sem_rep["semantic_digest"]) if sem_rep else "",
            cam_frame_set_hash=str(sem_rep["frame_set_sha256"]) if sem_rep else "",
            use_native=use_native,
        )
        if not adm["admitted"]:
            return {
                "allowed": False,
                "action": "safe_stop_tail",
                "reason": adm["reason"],
                "semantic_bottleneck": sem_rep,
                "token_admission": adm,
                "bus_report": None,
                "apfx_v3_seq": None,
                "vla_token_witness": None,
            }

        mid_sample = eff_arbiter.evaluate_1khz(eff_arbiter.layout.token_duration_ms * 500_000)
        eff_bus = bus_supervisor or ElectricHumanoid128ActuatorBusSupervisor()
        bus_rep = eff_bus.evaluate_whole_body_step(
            tau_cmd=mid_sample["tau_ff"],
            dq=mid_sample["dq_des"],
            allowed_joint_mask_u128=allowed_joint_mask_u128,
            bus_voltage_v=bus_voltage_v,
            use_native=use_native,
        )
        apfx_seq = None
        if bus_rep["ok"] and apfx_v3_slot is not None:
            apfx_seq = apfx_v3_slot.write_spline_token(
                adm["channels"],
                t_issued_ns=eff_now_ns,
                authority_q16=auth_q16,
            )
        witness = dict(adm["vla_token_witness"])
        witness["regen_clamped"] = bool(bus_rep["regen_clamped"])
        witness["bottleneck_verdict"] = int(sem_rep["verdict"]) if sem_rep else 0
        if self.flight_recorder is not None:
            self.flight_recorder.record(
                tick=self._tick,
                timestamp_ns=eff_now_ns,
                state={"robot_id": self.profile.robot_id, "mode": "world_action_token_10k"},
                u_nominal={"token_dim": witness["token_dim"]},
                u_filtered={"tau_safe_len": len(bus_rep["tau_safe"]), "regen_clamped": bus_rep["regen_clamped"]},
                min_barrier_slack=0.0 if bus_rep["ok"] else -1.0,
                aci_q_hat=0.0,
                token_id=witness["raw_action_token_sha256"][:16],
                status="token10k:allow" if bus_rep["ok"] else "token10k:bus_deny",
            )
        return {
            "allowed": bool(bus_rep["ok"]),
            "action": "allow" if bus_rep["ok"] else "safe_stop_tail",
            "reason": "world_action_token_10k_certified" if bus_rep["ok"] else "electric_128dof_bus_denied",
            "authority_scale_q16": auth_q16,
            "semantic_bottleneck": sem_rep,
            "token_admission": {k: v for k, v in adm.items() if k != "channels"},
            "bus_report": bus_rep,
            "apfx_v3_seq": apfx_seq,
            "vla_token_witness": witness,
        }


class HumanoidWholeBodySafetyEnvelope(PolytopeSafetyEnvelope):
    """38th Safety Domain (`humanoid_whole_body`) for ``DomainEnvelopeGateway``."""

    def __init__(
        self,
        *,
        max_state_age_ms: float = 5_000.0,
        fall_tilt_rad: float = 0.75,
        min_com_z_m: float = 0.45,
        support_radius_m: float = 0.13,
        max_linear_vel_mps: float = 1.5,
        f_fragile_max_n: float = 15.0,
        nominal_com_z_m: float = 0.92,
        foot_friction_mu: float = 0.6,
        effective_mass_kg: float = 55.0,
        **kwargs: Any,
    ) -> None:
        super().__init__("humanoid_whole_body", max_state_age_ms=max_state_age_ms, **kwargs)
        self.balance = BipedBalanceMonitor(
            nominal_com_z_m=nominal_com_z_m,
            min_com_z_m=min_com_z_m,
            support_radius_m=support_radius_m,
            fall_tilt_rad=fall_tilt_rad,
        )
        self.hri = HumanoidHRIGovernor(
            effective_mass_kg=effective_mass_kg,
            support_radius_m=support_radius_m,
            nominal_com_z_m=nominal_com_z_m,
            foot_friction_mu=foot_friction_mu,
        )
        self.max_linear_vel_mps = max(0.05, float(max_linear_vel_mps))
        self.f_fragile_max_n = max(0.5, float(f_fragile_max_n))

    def evaluate(
        self,
        *,
        robot_id: str = "unitree_g1_29dof",
        linear_vel_mps: float = 0.0,
        imu_tilt_rad: float = 0.0,
        com_z_m: float = 0.90,
        com_xy: Sequence[float] = (0.0, 0.0),
        com_vel_xy: Sequence[float] = (0.0, 0.0),
        human_distance_m: Optional[float] = None,
        human_velocity_mps: float = 1.6,
        human_body_region: str = "chest",
        hand_force_n: Optional[float] = None,
        grounded_lockout: bool = False,
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        contact_wrench_check: Optional[Mapping[str, Any]] = None,
        bimanual_payload_check: Optional[Mapping[str, Any]] = None,
        passivity_tank_check: Optional[Mapping[str, Any]] = None,
        tactile_slip_check: Optional[Mapping[str, Any]] = None,
    ) -> EnvelopeVerdict:
        # 1. Freshness check (fail closed when stale or missing in strict mode)
        from .state_freshness import verify_sensor_freshness

        if observed_at_s is not None:
            fv = verify_sensor_freshness(
                robot_id,
                observed_at_s=observed_at_s,
                max_age_ms=self.max_state_age_ms,
                now_s=now_s,
            )
            if not fv.fresh:
                return EnvelopeVerdict(self.domain, False, "deny", fv.reason)

        # 2. Finiteness check
        scalars = [linear_vel_mps, imu_tilt_rad, com_z_m, human_velocity_mps]
        if human_distance_m is not None:
            scalars.append(human_distance_m)
        if hand_force_n is not None:
            scalars.append(hand_force_n)
        if not all(_is_finite(v) for v in scalars) or not _all_finite_seq(com_xy) or not _all_finite_seq(com_vel_xy):
            return EnvelopeVerdict(self.domain, False, "deny", "non_finite_humanoid_state")

        if grounded_lockout:
            return EnvelopeVerdict(self.domain, False, "escalate", "grounded_lockout_active")

        # 3. Balance & fall check
        bal = self.balance.evaluate(
            com_xy=com_xy,
            com_vel_xy=com_vel_xy,
            com_z=float(com_z_m),
            imu_roll_pitch=(float(imu_tilt_rad), 0.0),
        )
        if bal["critical_fall"]:
            return EnvelopeVerdict(self.domain, False, "deny", f"humanoid_fall_tuck:{bal['reason']}")
        if bal["step_recovery_required"]:
            return EnvelopeVerdict(self.domain, False, "deny", "capture_point_outside_support")

        # 4. Velocity & HRI proximity clamp
        projected: Dict[str, Any] = {}
        reasons: List[str] = []
        eff_vel = abs(float(linear_vel_mps))
        if eff_vel > self.max_linear_vel_mps:
            eff_vel = self.max_linear_vel_mps
            projected["linear_vel_mps"] = round(eff_vel, 5)
            reasons.append("velocity_clamped")

        if human_distance_m is not None:
            hri_rep = self.hri.evaluate(
                commanded_speed_mps=max(eff_vel, 0.05),
                human_distance_m=float(human_distance_m),
                human_velocity_mps=float(human_velocity_mps),
                body_region=human_body_region,
                com_z_m=float(com_z_m),
                is_biped=True,
            )
            if not hri_rep["ok"] or hri_rep.get("stop_required"):
                return EnvelopeVerdict(self.domain, False, "deny", hri_rep["reason"])
            if hri_rep.get("clamped"):
                projected["linear_vel_mps"] = round(float(hri_rep["safe_speed_mps"]), 5)
                reasons.append(hri_rep["reason"])

        # 5. Dexterous hand squeeze cap
        if hand_force_n is not None and float(hand_force_n) > self.f_fragile_max_n:
            projected["hand_force_n"] = round(self.f_fragile_max_n, 4)
            reasons.append("hand_fragile_squeeze_clamped")

        # 6. Optional v0.31 contact wrench, bimanual/sloshing, passivity tank, and tactile slip-vs-crush checks
        if isinstance(contact_wrench_check, Mapping):
            from .contact_wrench_and_bimanual import ConvexSupportAndWrenchVerifier

            cw_res = ConvexSupportAndWrenchVerifier.verify_capture_point_and_wrenches(**dict(contact_wrench_check))
            if not cw_res["allowed"]:
                return EnvelopeVerdict(self.domain, False, "deny", str(cw_res["reason"]), details=cw_res)

        if isinstance(bimanual_payload_check, Mapping):
            from .contact_wrench_and_bimanual import BimanualClosedChainAndSloshingGuard

            bp_res = BimanualClosedChainAndSloshingGuard.verify_bimanual_wrench_and_sloshing(**dict(bimanual_payload_check))
            if not bp_res["allowed"]:
                return EnvelopeVerdict(self.domain, False, "deny", str(bp_res["reason"]), details=bp_res)

        if isinstance(passivity_tank_check, Mapping):
            from .passivity_and_chunk_splicer import DiscretePassivityEnergyTank

            pt_cfg = dict(passivity_tank_check)
            tank = DiscretePassivityEnergyTank(
                initial_energy_j=float(pt_cfg.pop("initial_energy_j", 0.5)),
                floor_j=float(pt_cfg.pop("floor_j", 0.05)),
                cap_j=float(pt_cfg.pop("cap_j", 5.0)),
                dissipation_beta=float(pt_cfg.pop("dissipation_beta", 0.8)),
            )
            pt_res = tank.step_variable_stiffness(**pt_cfg)
            if pt_res["clamped"]:
                projected["kp_safe"] = pt_res["kp_safe"]
                reasons.append(str(pt_res["reason"]))

        if isinstance(tactile_slip_check, Mapping):
            from .passivity_and_chunk_splicer import TactileSlipAndSim2RealGuard

            ts_res = TactileSlipAndSim2RealGuard.evaluate_grasp_and_sim2real(**dict(tactile_slip_check))
            if not ts_res["allowed"]:
                return EnvelopeVerdict(self.domain, False, "deny", str(ts_res["reason"]), details=ts_res)
            if ts_res["decision"] == "project":
                projected["safe_normal_force_n"] = ts_res["safe_normal_force_n"]
                reasons.append(str(ts_res["reason"]))

        if projected:
            return EnvelopeVerdict(self.domain, True, "project", ";".join(reasons), filtered=projected)
        return EnvelopeVerdict(self.domain, True, "allow", "humanoid_whole_body_safe")
