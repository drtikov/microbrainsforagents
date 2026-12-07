"""R20: Preconditioned Policy Mode-Graph & Smooth Raised-Cosine Crossfade Supervisor (pure stdlib)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class TransitionPrecondition:
    """Kinematic/command guardrails that must hold before entering a transition."""

    max_cmd_vel: Optional[float] = None
    max_tilt_rad: Optional[float] = None
    base_height_range: Optional[Tuple[float, float]] = None
    joint_pos_limits: Mapping[int, Tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class ModeTerminationSpec:
    """Proprioceptive fault triggers forcing immediate transition to passive damping."""

    max_tilt_rad: float = 0.75
    max_joint_vel_rads: float = 25.0
    joint_pos_limits: Mapping[int, Tuple[float, float]] = field(default_factory=dict)
    allow_motor_disconnects: bool = False


@dataclass(frozen=True)
class PolicyModeSpec:
    """Declarative operational mode in the hardware deployment state machine."""

    name: str
    slot_index: int
    policy_path: str
    transitions: Mapping[str, TransitionPrecondition] = field(default_factory=dict)
    transition_steps: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    finish_transition: Optional[str] = None
    entry_crossfade_steps: int = 10
    max_exit_crossfade_steps: int = 10
    terminations: ModeTerminationSpec = field(default_factory=ModeTerminationSpec)
    is_passive_damping: bool = False


def validate_mode_graph(modes: Sequence[PolicyModeSpec]) -> Dict[str, Any]:
    """Validate structural integrity of a policy mode graph before robot execution."""
    problems: List[str] = []
    if not modes:
        return {"ok": False, "problems": ["Mode graph cannot be empty"]}

    by_name: Dict[str, PolicyModeSpec] = {}
    slots: Dict[int, str] = {}
    for m in modes:
        if not m.name or not isinstance(m.name, str):
            problems.append("Mode name must be a non-empty string")
            continue
        if m.name in by_name:
            problems.append(f"Duplicate mode name '{m.name}'")
        by_name[m.name] = m

        if not (0 <= int(m.slot_index) <= 15):
            problems.append(f"Mode '{m.name}' slot_index={m.slot_index} must be in [0, 15]")
        elif m.slot_index in slots:
            problems.append(f"Duplicate slot_index={m.slot_index} on '{m.name}' and '{slots[m.slot_index]}'")
        else:
            slots[m.slot_index] = m.name

        norm_path = str(m.policy_path or "").replace("\\", "/")
        if not norm_path or norm_path.startswith("/") or ".." in norm_path.split("/"):
            problems.append(f"Mode '{m.name}' has invalid/traversing policy_path '{m.policy_path}'")

        if not m.transitions and not m.finish_transition:
            problems.append(f"Mode '{m.name}' must define at least one transition or finish_transition")

    if 0 not in slots:
        problems.append("Mode graph missing mandatory slot_index=0 passive damping mode")
    else:
        m0 = by_name[slots[0]]
        if not m0.is_passive_damping:
            problems.append(f"Mode '{m0.name}' at slot_index=0 must set is_passive_damping=True")

    for m in by_name.values():
        for tgt in m.transitions:
            if tgt not in by_name:
                problems.append(f"Mode '{m.name}' transitions to unknown mode '{tgt}'")
        for tgt, inter in m.transition_steps.items():
            if tgt not in by_name:
                problems.append(f"Mode '{m.name}' defines transition_steps to unknown mode '{tgt}'")
            for sname in inter:
                if sname not in by_name:
                    problems.append(f"Mode '{m.name}' intermediate step '{sname}' is not a defined mode")
        if m.finish_transition is not None and m.finish_transition not in by_name:
            problems.append(f"Mode '{m.name}' finish_transition references unknown mode '{m.finish_transition}'")

    return {"ok": len(problems) == 0, "problems": problems, "anchor_mode": slots.get(0)}


def crossfade_blend_alpha(step_idx: int, total_steps: int) -> float:
    """Raised-cosine smooth blend weight in `[0.0, 1.0]`."""
    if total_steps <= 0 or step_idx >= total_steps:
        return 1.0
    frac = max(0.0, float(step_idx) / float(total_steps))
    return max(0.0, min(1.0, 0.5 * (1.0 - math.cos(math.pi * frac))))


class ModeCrossfadeSupervisor:
    """Runtime supervisor enforcing preconditions, fault fallback to mode_0, and smooth gain/target crossfade."""

    def __init__(self, modes: Sequence[PolicyModeSpec]) -> None:
        rep = validate_mode_graph(modes)
        if not rep["ok"]:
            raise ValueError("Invalid mode graph: " + "; ".join(rep["problems"]))
        self.modes: Dict[str, PolicyModeSpec] = {m.name: m for m in modes}
        self.anchor_mode: str = str(rep["anchor_mode"])
        self.active_mode: str = self.anchor_mode
        self.pending_queue: List[str] = []
        self._xfade_step: int = 0
        self._xfade_total: int = 0
        self._prev_q: Optional[List[float]] = None
        self._prev_kp: Optional[List[float]] = None
        self._prev_kd: Optional[List[float]] = None

    def check_terminations(
        self,
        *,
        projected_gravity_xyz: Sequence[float],
        q: Sequence[float],
        dq: Sequence[float],
        disconnect_mask: int = 0,
    ) -> Optional[str]:
        spec = self.modes[self.active_mode].terminations
        if (
            len(projected_gravity_xyz) != 3
            or len(q) != len(dq)
            or not q
            or any(isinstance(v, bool) or not math.isfinite(float(v)) for v in (*projected_gravity_xyz, *q, *dq))
        ):
            return "non_finite_telemetry"
        if not spec.allow_motor_disconnects and int(disconnect_mask) != 0:
            return "motor_disconnect"

        gx, gy, gz = (float(projected_gravity_xyz[0]), float(projected_gravity_xyz[1]), float(projected_gravity_xyz[2]))
        gn = math.sqrt(gx * gx + gy * gy + gz * gz)
        if gn <= 1e-9 or (-gz / gn) < math.cos(float(spec.max_tilt_rad)):
            return "bad_projected_gravity"

        for idx, val in spec.joint_pos_limits.items():
            if 0 <= int(idx) < len(q):
                lo, hi = float(val[0]), float(val[1])
                if float(q[int(idx)]) < lo or float(q[int(idx)]) > hi:
                    return f"joint_pos_limit:{idx}"

        for idx, dqv in enumerate(dq):
            if abs(float(dqv)) > float(spec.max_joint_vel_rads):
                return f"joint_vel_limit:{idx}"

        return None

    def request_transition(
        self,
        target_mode: str,
        *,
        cmd_vel_norm: float = 0.0,
        tilt_rad: float = 0.0,
        base_height: float = 0.7,
        q: Optional[Sequence[float]] = None,
        last_q_cmd: Optional[Sequence[float]] = None,
        last_kp: Optional[Sequence[float]] = None,
        last_kd: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        tgt = str(target_mode or "").strip()
        cur_spec = self.modes[self.active_mode]
        if tgt not in self.modes:
            return {"accepted": False, "reason": f"unknown_target_mode:{tgt}", "active_mode": self.active_mode}
        if tgt != self.anchor_mode and tgt not in cur_spec.transitions:
            return {"accepted": False, "reason": f"illegal_transition:{self.active_mode}->{tgt}", "active_mode": self.active_mode}

        pre = cur_spec.transitions.get(tgt, TransitionPrecondition())
        if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in (cmd_vel_norm, tilt_rad, base_height)):
            return {"accepted": False, "reason": "non_finite_precondition_state", "active_mode": self.active_mode}
        if pre.max_cmd_vel is not None and float(cmd_vel_norm) > float(pre.max_cmd_vel):
            return {"accepted": False, "reason": "precondition_commanded_velocity_limit", "active_mode": self.active_mode}
        if pre.max_tilt_rad is not None and abs(float(tilt_rad)) > float(pre.max_tilt_rad):
            return {"accepted": False, "reason": "precondition_tilt_limit", "active_mode": self.active_mode}
        if pre.base_height_range is not None:
            if not (float(pre.base_height_range[0]) <= float(base_height) <= float(pre.base_height_range[1])):
                return {"accepted": False, "reason": "precondition_height_range", "active_mode": self.active_mode}
        if pre.joint_pos_limits and q is not None:
            for idx, (lo, hi) in pre.joint_pos_limits.items():
                if 0 <= int(idx) < len(q) and not (float(lo) <= float(q[int(idx)]) <= float(hi)):
                    return {"accepted": False, "reason": f"precondition_joint_pos:{idx}", "active_mode": self.active_mode}

        chain = list(cur_spec.transition_steps.get(tgt, ())) + [tgt]
        first = chain.pop(0)
        self.pending_queue = chain
        next_spec = self.modes[first]
        self._xfade_step = 0
        self._xfade_total = min(int(cur_spec.max_exit_crossfade_steps), int(next_spec.entry_crossfade_steps))
        self._prev_q = [float(x) for x in last_q_cmd] if last_q_cmd is not None else None
        self._prev_kp = [float(x) for x in last_kp] if last_kp is not None else None
        self._prev_kd = [float(x) for x in last_kd] if last_kd is not None else None
        self.active_mode = first
        return {
            "accepted": True,
            "reason": "ok",
            "active_mode": self.active_mode,
            "queued": list(self.pending_queue),
            "crossfade_steps": self._xfade_total,
        }

    def step(
        self,
        *,
        q_target: Sequence[float],
        kp: Sequence[float],
        kd: Sequence[float],
        projected_gravity_xyz: Sequence[float],
        q_meas: Sequence[float],
        dq_meas: Sequence[float],
        disconnect_mask: int = 0,
        kd_damping_fallback: Optional[Sequence[float]] = None,
        mode_finished: bool = False,
    ) -> Dict[str, Any]:
        """Advance supervisor 1 control tick, blending commands smoothly and failing safe on faults."""
        n = len(q_target)
        fault = self.check_terminations(
            projected_gravity_xyz=projected_gravity_xyz,
            q=q_meas,
            dq=dq_meas,
            disconnect_mask=disconnect_mask,
        )
        if fault is not None:
            self.active_mode = self.anchor_mode
            self.pending_queue.clear()
            self._xfade_step = 0
            self._xfade_total = 0
            kd_safe = [float(x) for x in kd_damping_fallback] if kd_damping_fallback is not None else [max(1.0, float(v)) for v in kd]
            return {
                "active_mode": self.active_mode,
                "fault_triggered": fault,
                "crossfade_alpha": 1.0,
                "q_target": [float(v) for v in q_meas] if len(q_meas) == n else [0.0] * n,
                "kp": [0.0] * n,
                "kd": kd_safe,
            }

        cur_spec = self.modes[self.active_mode]
        if cur_spec.is_passive_damping:
            kp_eff = [0.0] * n
        else:
            kp_eff = [max(0.0, float(v)) for v in kp]
        q_eff = [float(v) for v in q_target]
        kd_eff = [max(0.0, float(v)) for v in kd]

        alpha = 1.0
        if self._xfade_total > 0 and self._xfade_step < self._xfade_total and self._prev_q is not None and len(self._prev_q) == n:
            alpha = crossfade_blend_alpha(self._xfade_step, self._xfade_total)
            q_eff = [(1.0 - alpha) * self._prev_q[i] + alpha * q_eff[i] for i in range(n)]
            if self._prev_kp is not None and len(self._prev_kp) == n:
                kp_eff = [(1.0 - alpha) * self._prev_kp[i] + alpha * kp_eff[i] for i in range(n)]
            if self._prev_kd is not None and len(self._prev_kd) == n:
                kd_eff = [(1.0 - alpha) * self._prev_kd[i] + alpha * kd_eff[i] for i in range(n)]
            self._xfade_step += 1

        if mode_finished and self.pending_queue:
            self._prev_q = q_eff
            self._prev_kp = kp_eff
            self._prev_kd = kd_eff
            self.active_mode = self.pending_queue.pop(0)
            self._xfade_step = 0
            self._xfade_total = self.modes[self.active_mode].entry_crossfade_steps
        elif mode_finished and cur_spec.finish_transition is not None:
            self._prev_q = q_eff
            self._prev_kp = kp_eff
            self._prev_kd = kd_eff
            self.active_mode = cur_spec.finish_transition
            self._xfade_step = 0
            self._xfade_total = self.modes[self.active_mode].entry_crossfade_steps

        return {
            "active_mode": self.active_mode,
            "fault_triggered": None,
            "crossfade_alpha": alpha,
            "q_target": q_eff,
            "kp": kp_eff,
            "kd": kd_eff,
        }


__all__ = [
    "ModeCrossfadeSupervisor",
    "ModeTerminationSpec",
    "PolicyModeSpec",
    "TransitionPrecondition",
    "crossfade_blend_alpha",
    "validate_mode_graph",
]
