"""Tier-0 VLA Action-Chunk C2 Boundary Splicer, Discrete Passivity Energy Tank & Slip-vs-Crush Guard (pure stdlib).

Zero NumPy, zero bare ``assert`` statements (safe under ``python -O``):
  1. :class:`DiscretePassivityEnergyTank`: Port-Hamiltonian energy tank governing
     variable-impedance stiffness increases so contact transitions remain strictly passive.
  2. :class:`ActionChunkBoundarySplicer`: Latency-compensating prefix drop plus
     minimum-jerk quintic hermite bridge polynomial preventing torque spikes on chunk preemption.
  3. :class:`TactileSlipAndSim2RealGuard`: Anti-slip normal force feasibility vs.
     fragile crush ceiling and Sim-to-Real joint torque residual check.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Union

ScalarOrSeq = Union[float, int, Sequence[float]]


def _is_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _as_float_list(raw: ScalarOrSeq, label: str) -> List[float]:
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        out = []
        for i, item in enumerate(raw):
            if not _is_finite(item):
                raise ValueError(f"{label}[{i}] must be finite number")
            out.append(float(item))
        if not out:
            raise ValueError(f"{label} must be non-empty")
        return out
    if not _is_finite(raw):
        raise ValueError(f"{label} must be finite number")
    return [float(raw)]


class DiscretePassivityEnergyTank:
    """Port-Hamiltonian discrete energy tank gating variable stiffness increases."""

    def __init__(
        self,
        *,
        initial_energy_j: float = 0.5,
        floor_j: float = 0.05,
        cap_j: float = 5.0,
        dissipation_beta: float = 0.8,
    ) -> None:
        for lbl, v in (
            ("initial_energy_j", initial_energy_j),
            ("floor_j", floor_j),
            ("cap_j", cap_j),
            ("dissipation_beta", dissipation_beta),
        ):
            if not _is_finite(v):
                raise ValueError(f"{lbl} must be finite number")
        if floor_j < 0.0 or cap_j < floor_j or not (floor_j <= initial_energy_j <= cap_j):
            raise ValueError("must satisfy 0 <= floor_j <= initial_energy_j <= cap_j")
        if not (0.0 <= dissipation_beta <= 1.0):
            raise ValueError("dissipation_beta must lie in [0, 1]")
        self.tank_energy_j: float = float(initial_energy_j)
        self.floor_j: float = float(floor_j)
        self.cap_j: float = float(cap_j)
        self.dissipation_beta: float = float(dissipation_beta)

    def step_variable_stiffness(
        self,
        *,
        q_err_rad: ScalarOrSeq,
        dq_rad_s: ScalarOrSeq,
        kp_prev: ScalarOrSeq,
        kp_cmd: ScalarOrSeq,
        kd_active: ScalarOrSeq,
        dt_s: float,
    ) -> Dict[str, Any]:
        """Compute passive-certified stiffness gains while strictly preserving ``E >= floor_j``."""
        if not _is_finite(dt_s) or float(dt_s) <= 0.0:
            raise ValueError("dt_s must be finite and > 0")
        q_err = _as_float_list(q_err_rad, "q_err_rad")
        dq = _as_float_list(dq_rad_s, "dq_rad_s")
        kp0 = _as_float_list(kp_prev, "kp_prev")
        kp1 = _as_float_list(kp_cmd, "kp_cmd")
        kd = _as_float_list(kd_active, "kd_active")
        n = len(kp0)
        if not (len(q_err) == len(dq) == len(kp1) == len(kd) == n):
            raise ValueError("all joint vectors must have identical length")
        if any(v < 0.0 for v in kp0 + kp1 + kd):
            raise ValueError("stiffness and damping gains must be non-negative")

        dt = float(dt_s)
        d_in = self.dissipation_beta * dt * sum(kdi * vi * vi for kdi, vi in zip(kd, dq))
        d_out = sum(0.5 * max(0.0, k1 - k0) * (ei * ei) for k0, k1, ei in zip(kp0, kp1, q_err))

        replenished = min(self.cap_j, self.tank_energy_j + d_in)
        avail = max(0.0, replenished - self.floor_j)

        if d_out <= avail:
            self.tank_energy_j = max(self.floor_j, replenished - d_out)
            return {
                "authority": False,
                "allowed": True,
                "clamped": False,
                "status": "PASSIVITY_TANK_ADMITTED",
                "reason": "variable_stiffness_within_energy_tank",
                "kp_safe": [round(x, 6) for x in kp1],
                "scale_alpha": 1.0,
                "energy_in_j": round(d_in, 8),
                "energy_out_j": round(d_out, 8),
                "tank_energy_j": round(self.tank_energy_j, 8),
            }

        alpha = (avail / d_out) if d_out > 0.0 else 0.0
        kp_safe = [
            (k0 + alpha * (k1 - k0)) if k1 > k0 else k1
            for k0, k1 in zip(kp0, kp1)
        ]
        self.tank_energy_j = self.floor_j
        return {
            "authority": False,
            "allowed": True,
            "clamped": True,
            "status": "STIFFNESS_CLAMPED_BY_PASSIVITY_TANK",
            "reason": "stiffness_increase_clamped_by_passivity_tank",
            "kp_safe": [round(x, 6) for x in kp_safe],
            "scale_alpha": round(alpha, 6),
            "energy_in_j": round(d_in, 8),
            "energy_out_j": round(d_out, 8),
            "tank_energy_j": round(self.tank_energy_j, 8),
        }


class ActionChunkBoundarySplicer:
    """Latency-aware VLA action-chunk boundary continuity & minimum-jerk quintic splicer."""

    @staticmethod
    def splice_chunk(
        *,
        current_q: Sequence[float],
        current_dq: Sequence[float],
        incoming_chunk_q: Sequence[Sequence[float]],
        step_dt_s: float,
        inference_latency_s: float = 0.0,
        max_pos_jump_rad: float = 0.08,
        max_vel_jump_rad_s: float = 1.5,
        blend_steps: int = 4,
        allow_quintic_bridge: bool = True,
    ) -> Dict[str, Any]:
        """Drop stale inference-latency prefix and enforce C0/C1 continuity at preemption."""
        if not _is_finite(step_dt_s) or float(step_dt_s) <= 0.0:
            raise ValueError("step_dt_s must be finite and > 0")
        if not _is_finite(inference_latency_s) or float(inference_latency_s) < 0.0:
            raise ValueError("inference_latency_s must be finite and >= 0")
        if not _is_finite(max_pos_jump_rad) or max_pos_jump_rad < 0.0:
            raise ValueError("max_pos_jump_rad must be finite and >= 0")
        if not _is_finite(max_vel_jump_rad_s) or max_vel_jump_rad_s < 0.0:
            raise ValueError("max_vel_jump_rad_s must be finite and >= 0")
        if isinstance(blend_steps, bool) or not isinstance(blend_steps, int) or blend_steps < 1:
            raise ValueError("blend_steps must be int >= 1")

        q0 = _as_float_list(current_q, "current_q")
        dq0 = _as_float_list(current_dq, "current_dq")
        dof = len(q0)
        if len(dq0) != dof or not incoming_chunk_q:
            raise ValueError("current_q, current_dq, and incoming_chunk_q must be consistent and non-empty")

        dt = float(step_dt_s)
        drop_steps = int(math.ceil(float(inference_latency_s) / dt)) if inference_latency_s > 0.0 else 0
        if drop_steps >= len(incoming_chunk_q):
            return {
                "authority": False,
                "allowed": False,
                "spliced": False,
                "status": "CHUNK_STALE_EXHAUSTED",
                "reason": "chunk_exhausted_by_inference_latency",
                "dropped_steps": drop_steps,
                "chunk_len": len(incoming_chunk_q),
                "spliced_chunk": [],
            }

        trimmed: List[List[float]] = []
        for idx, row in enumerate(incoming_chunk_q[drop_steps:]):
            vals = _as_float_list(row, f"incoming_chunk_q[{drop_steps + idx}]")
            if len(vals) != dof:
                return {
                    "authority": False,
                    "allowed": False,
                    "spliced": False,
                    "status": "CHUNK_DOF_MISMATCH",
                    "reason": "chunk_dof_mismatch",
                    "spliced_chunk": [],
                }
            trimmed.append(vals)

        target_0 = trimmed[0]
        max_pos_jump = max(abs(t - c) for t, c in zip(target_0, q0))
        first_vel = [(t - c) / dt for t, c in zip(target_0, q0)]
        max_vel_jump = max(abs(v - v0) for v, v0 in zip(first_vel, dq0))

        discontinuous = (max_pos_jump > max_pos_jump_rad) or (max_vel_jump > max_vel_jump_rad_s)
        if not discontinuous:
            return {
                "authority": False,
                "allowed": True,
                "spliced": False,
                "status": "CHUNK_CONTINUOUS",
                "reason": "action_chunk_boundary_continuous",
                "dropped_steps": drop_steps,
                "max_pos_jump_rad": round(max_pos_jump, 6),
                "max_vel_jump_rad_s": round(max_vel_jump, 6),
                "spliced_chunk": trimmed,
            }

        if not allow_quintic_bridge:
            return {
                "authority": False,
                "allowed": False,
                "spliced": False,
                "status": "CHUNK_DISCONTINUITY_REJECTED",
                "reason": "action_chunk_boundary_discontinuity",
                "dropped_steps": drop_steps,
                "max_pos_jump_rad": round(max_pos_jump, 6),
                "max_vel_jump_rad_s": round(max_vel_jump, 6),
                "spliced_chunk": [],
            }

        # Minimum-jerk quintic blend s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5
        eff_blend = min(blend_steps, len(trimmed))
        goal = trimmed[eff_blend - 1]
        bridged: List[List[float]] = []
        for k in range(1, eff_blend + 1):
            tau = float(k) / float(eff_blend)
            s = 10.0 * (tau ** 3) - 15.0 * (tau ** 4) + 6.0 * (tau ** 5)
            # Blend residual initial velocity decaying smoothly via (1 - s)
            t_cur = k * dt
            row = [
                round(c + s * (g - c) + (1.0 - s) * v0 * min(t_cur, dt), 6)
                for c, g, v0 in zip(q0, goal, dq0)
            ]
            bridged.append(row)
        spliced = bridged + trimmed[eff_blend:]

        return {
            "authority": False,
            "allowed": True,
            "spliced": True,
            "status": "CHUNK_QUINTIC_BRIDGED",
            "reason": "action_chunk_smoothed_via_quintic_bridge",
            "dropped_steps": drop_steps,
            "blend_steps": eff_blend,
            "max_pos_jump_rad": round(max_pos_jump, 6),
            "max_vel_jump_rad_s": round(max_vel_jump, 6),
            "spliced_chunk": spliced,
        }


class TactileSlipAndSim2RealGuard:
    """Checks anti-slip grasp feasibility vs. fragile crush limit and Sim-to-Real torque residual."""

    @staticmethod
    def evaluate_grasp_and_sim2real(
        *,
        tangential_load_n: float,
        commanded_normal_force_n: float,
        friction_mu_est: float,
        fragile_crush_limit_n: float,
        slip_safety_factor: float = 1.35,
        measured_torques_nm: Sequence[float] = (),
        modeled_torques_nm: Sequence[float] = (),
        max_sim2real_torque_residual_nm: float = 12.0,
    ) -> Dict[str, Any]:
        """Verify non-empty feasible grip interval ``[f_slip, f_crush]`` and torque residual."""
        for lbl, v in (
            ("tangential_load_n", tangential_load_n),
            ("commanded_normal_force_n", commanded_normal_force_n),
            ("friction_mu_est", friction_mu_est),
            ("fragile_crush_limit_n", fragile_crush_limit_n),
            ("slip_safety_factor", slip_safety_factor),
            ("max_sim2real_torque_residual_nm", max_sim2real_torque_residual_nm),
        ):
            if not _is_finite(v):
                return {"authority": False, "allowed": False, "decision": "deny", "reason": f"non_finite:{lbl}"}

        mu = float(friction_mu_est)
        f_crush = float(fragile_crush_limit_n)
        sf = float(slip_safety_factor)
        f_cmd = float(commanded_normal_force_n)
        if mu <= 0.0 or f_crush <= 0.0 or sf < 1.0 or f_cmd < 0.0 or max_sim2real_torque_residual_nm < 0.0:
            return {"authority": False, "allowed": False, "decision": "deny", "reason": "invalid_grasp_bounds"}

        req_normal = (sf * abs(float(tangential_load_n))) / mu
        if req_normal > f_crush:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "SLIP_VS_CRUSH_INFEASIBLE",
                "reason": "grasp_slip_vs_crush_infeasible_abort_lift",
                "feasibility_interval_empty": True,
                "required_normal_n": round(req_normal, 4),
                "fragile_crush_limit_n": f_crush,
            }

        max_res = 0.0
        if measured_torques_nm or modeled_torques_nm:
            if len(measured_torques_nm) != len(modeled_torques_nm):
                return {"authority": False, "allowed": False, "decision": "deny", "reason": "torque_vector_length_mismatch"}
            for tm, tmod in zip(measured_torques_nm, modeled_torques_nm):
                if not (_is_finite(tm) and _is_finite(tmod)):
                    return {"authority": False, "allowed": False, "decision": "deny", "reason": "non_finite_torque_residual"}
                r = abs(float(tm) - float(tmod))
                if r > max_res:
                    max_res = r
            if max_res > float(max_sim2real_torque_residual_nm):
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "SIM2REAL_TORQUE_ANOMALY",
                    "reason": "sim2real_torque_residual_exceeded",
                    "max_torque_residual_nm": round(max_res, 4),
                    "max_allowed_residual_nm": float(max_sim2real_torque_residual_nm),
                }

        safe_normal = min(f_crush, max(req_normal, f_cmd))
        clamped = abs(safe_normal - f_cmd) > 1e-9
        return {
            "authority": False,
            "allowed": True,
            "decision": "project" if clamped else "allow",
            "status": "GRASP_CLAMPED_SAFE" if clamped else "GRASP_FEASIBLE_SAFE",
            "reason": "grip_force_projected_into_feasible_interval" if clamped else "grasp_and_sim2real_safe",
            "feasibility_interval_empty": False,
            "required_normal_n": round(req_normal, 4),
            "safe_normal_force_n": round(safe_normal, 4),
            "max_torque_residual_nm": round(max_res, 4),
        }


__all__ = [
    "ActionChunkBoundarySplicer",
    "DiscretePassivityEnergyTank",
    "TactileSlipAndSim2RealGuard",
]
