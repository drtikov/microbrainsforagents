"""Asynchronous VLA action-chunk C2 quintic splicing & committed Safe-Stop Braking Tail arbiter (pure stdlib).

Mirrors `rust/aetheris-rt-core/src/chunk_tail_arbiter.rs` and invokes native `#![no_std]`
quintic kernel math via `NativeRTCoreBridge` when available.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .contact_wrench_and_bimanual import signed_polygon_margin
from .native_rt_bridge import get_native_rt_bridge
from .whole_body_viability_cbf import evaluate_braking_viability


class ChunkArbiterMode:
    IDLE = "idle"
    ACTIVE_CHUNK = "active_chunk"
    SAFE_STOP_TAIL = "safe_stop_tail"
    HALTED_SAFE_HOLD = "halted_safe_hold"


def _is_finite_num(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def quintic_blend_c2(s: float) -> Tuple[float, float, float]:
    """Evaluate C2 quintic minimum-jerk blend `(alpha, dalpha, ddalpha)` on `s in [0, 1]`."""
    if not _is_finite_num(s):
        raise ValueError("s must be finite")
    sv = float(s)
    if sv < 0.0 or sv > 1.0:
        raise ValueError("s must lie in [0, 1]")
    bridge = get_native_rt_bridge()
    if bridge is not None:
        nat = bridge.quintic_blend_c2(sv)
        if nat is not None:
            return nat
    s2 = sv * sv
    s3 = s2 * sv
    alpha = s3 * (10.0 + sv * (-15.0 + 6.0 * sv))
    dalpha = 30.0 * s2 * (1.0 - sv) * (1.0 - sv)
    ddalpha = 60.0 * sv * (1.0 - 3.0 * sv + 2.0 * s2)
    return (alpha, dalpha, ddalpha)


def synthesize_safe_stop_tail(
    q_start: Sequence[float],
    dq_start: Sequence[float],
    *,
    dt_s: float = 0.02,
    a_brake_max: float = 2.0,
    steps: Optional[int] = None,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Synthesize a deterministic deceleration tail terminating at exact zero velocity."""
    if not q_start or len(q_start) != len(dq_start):
        raise ValueError("q_start and dq_start must be non-empty equal-length vectors")
    if not _is_finite_num(dt_s) or float(dt_s) <= 0.0:
        raise ValueError("dt_s must be positive and finite")
    if not _is_finite_num(a_brake_max) or float(a_brake_max) <= 0.0:
        raise ValueError("a_brake_max must be positive and finite")

    dt = float(dt_s)
    amax = float(a_brake_max)
    q_cur = [float(x) for x in q_start]
    dq_cur = [float(x) for x in dq_start]
    if any(not math.isfinite(x) for x in q_cur + dq_cur):
        raise ValueError("non-finite initial state for braking tail")

    max_speed = max((abs(v) for v in dq_cur), default=0.0)
    min_steps = max(1, int(math.ceil(max_speed / (amax * dt)))) if max_speed > 0.0 else 1
    n_steps = max(min_steps, int(steps)) if steps is not None else min_steps

    tail_q: List[List[float]] = []
    tail_dq: List[List[float]] = []
    for k in range(1, n_steps + 1):
        rem_frac = 1.0 - float(k) / float(n_steps)
        if k == n_steps:
            dq_next = [0.0 for _ in dq_cur]
        else:
            dq_next = [float(v0) * rem_frac for v0 in dq_start]
        q_next = [q_cur[j] + 0.5 * (dq_cur[j] + dq_next[j]) * dt for j in range(len(q_cur))]
        tail_q.append(q_next)
        tail_dq.append(dq_next)
        q_cur = q_next
        dq_cur = dq_next
    return tail_q, tail_dq


class VLAChunkHorizonArbiter:
    """Multi-DoF VLA action-chunk splicer requiring a pre-verified Safe-Stop Braking Tail."""

    def __init__(
        self,
        *,
        q_min: Sequence[float],
        q_max: Sequence[float],
        dq_max: Sequence[float],
        dt_s: float = 0.02,
        a_brake_max: float = 2.0,
        blend_steps: int = 4,
        max_staleness_s: float = 0.25,
        initial_q: Optional[Sequence[float]] = None,
        support_hull_xy: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> None:
        if not q_min or len(q_min) != len(q_max) or len(q_min) != len(dq_max):
            raise ValueError("q_min, q_max, and dq_max must be non-empty equal-length vectors")
        self.dim = len(q_min)
        self.q_min = [float(x) for x in q_min]
        self.q_max = [float(x) for x in q_max]
        self.dq_max = [float(x) for x in dq_max]
        self.dt_s = float(dt_s)
        self.a_brake_max = float(a_brake_max)
        self.blend_steps = max(0, int(blend_steps))
        self.max_staleness_s = float(max_staleness_s)
        self.support_hull_xy = list(support_hull_xy) if support_hull_xy is not None else None

        self.live_q = [float(x) for x in initial_q] if initial_q is not None else [0.0] * self.dim
        self.live_dq = [0.0] * self.dim
        self.active_q: List[List[float]] = []
        self.active_dq: List[List[float]] = []
        self.tail_q: List[List[float]] = []
        self.tail_dq: List[List[float]] = []
        self.cursor = 0
        self.mode = ChunkArbiterMode.IDLE
        self.hold_q = list(self.live_q)

    def _within_limits(self, q: Sequence[float], dq: Sequence[float]) -> bool:
        if len(q) != self.dim or len(dq) != self.dim:
            return False
        for j in range(self.dim):
            if not _is_finite_num(q[j]) or not _is_finite_num(dq[j]):
                return False
            if float(q[j]) < self.q_min[j] or float(q[j]) > self.q_max[j]:
                return False
            if abs(float(dq[j])) > self.dq_max[j]:
                return False
        return True

    def admit_chunk(
        self,
        *,
        q_steps: Sequence[Sequence[float]],
        dq_steps: Sequence[Sequence[float]],
        chunk_timestamp_s: float,
        now_s: float,
        tail_q_steps: Optional[Sequence[Sequence[float]]] = None,
        tail_dq_steps: Optional[Sequence[Sequence[float]]] = None,
        obstacle_clearance_m: Optional[float] = None,
        epistemic_margin_m: float = 0.05,
        friction_scale: float = 1.0,
        thermal_scale: float = 1.0,
        bus: Optional[Any] = None,
        lease_generation: int = 1,
    ) -> Dict[str, Any]:
        """Validate chunk freshness, limits, viability, and terminal zero-velocity braking tail."""
        if not _is_finite_num(chunk_timestamp_s) or not _is_finite_num(now_s):
            return {"admitted": False, "reason": "nonfinite_timestamp"}
        age_s = float(now_s) - float(chunk_timestamp_s)
        if age_s < -1e-6 or age_s > self.max_staleness_s:
            return {"admitted": False, "reason": "chunk_stale_or_future", "age_s": round(age_s, 6)}
        if not q_steps or len(q_steps) != len(dq_steps):
            return {"admitted": False, "reason": "invalid_chunk_shape"}

        # Trim stale prefix waypoints elapsed during inference latency.
        trim = max(0, int(math.floor(max(0.0, age_s) / self.dt_s)))
        if trim >= len(q_steps):
            return {"admitted": False, "reason": "chunk_fully_expired_during_inference"}
        trimmed_q = [[float(v) for v in row] for row in q_steps[trim:]]
        trimmed_dq = [[float(v) for v in row] for row in dq_steps[trim:]]

        # Apply C2 quintic cross-fade from live state into incoming chunk onset.
        blend_n = min(self.blend_steps, len(trimmed_q))
        blended_q: List[List[float]] = []
        blended_dq: List[List[float]] = []
        for i, (q_row, dq_row) in enumerate(zip(trimmed_q, trimmed_dq)):
            if not self._within_limits(q_row, dq_row):
                return {"admitted": False, "reason": "active_waypoint_out_of_bounds", "step": i}
            if i < blend_n:
                s = float(i + 1) / float(blend_n + 1)
                alpha, _, _ = quintic_blend_c2(s)
                bq = [self.live_q[j] + alpha * (q_row[j] - self.live_q[j]) for j in range(self.dim)]
                bdq = [self.live_dq[j] + alpha * (dq_row[j] - self.live_dq[j]) for j in range(self.dim)]
                if not self._within_limits(bq, bdq):
                    return {"admitted": False, "reason": "blended_waypoint_out_of_bounds", "step": i}
                blended_q.append(bq)
                blended_dq.append(bdq)
            else:
                blended_q.append(q_row)
                blended_dq.append(dq_row)

        if tail_q_steps is not None or tail_dq_steps is not None:
            if tail_q_steps is None or tail_dq_steps is None or not tail_q_steps or len(tail_q_steps) != len(tail_dq_steps):
                return {"admitted": False, "reason": "malformed_safe_stop_tail"}
            eff_tail_q = [[float(v) for v in row] for row in tail_q_steps]
            eff_tail_dq = [[float(v) for v in row] for row in tail_dq_steps]
        else:
            eff_tail_q, eff_tail_dq = synthesize_safe_stop_tail(
                blended_q[-1],
                blended_dq[-1],
                dt_s=self.dt_s,
                a_brake_max=max(1e-6, self.a_brake_max * float(friction_scale) * float(thermal_scale)),
            )

        # Terminal velocity invariant: committed tail MUST terminate at rest.
        if any(abs(v) > 1e-6 for v in eff_tail_dq[-1]):
            return {"admitted": False, "reason": "tail_terminal_velocity_nonzero"}
        for k, (tq, tdq) in enumerate(zip(eff_tail_q, eff_tail_dq)):
            if not self._within_limits(tq, tdq):
                return {"admitted": False, "reason": "safe_stop_tail_out_of_bounds", "step": k}

        if self.support_hull_xy is not None and self.dim >= 2:
            if signed_polygon_margin(eff_tail_q[-1][:2], self.support_hull_xy) < 0.0:
                return {"admitted": False, "reason": "tail_capture_point_outside_support_polygon"}

        if obstacle_clearance_m is not None:
            max_v = max(math.sqrt(sum(v * v for v in row)) for row in blended_dq)
            viab = evaluate_braking_viability(
                clearance_m=float(obstacle_clearance_m),
                epistemic_margin_m=float(epistemic_margin_m),
                approach_vel_m_s=max_v,
                latency_s=max(0.0, age_s) + self.dt_s,
                a_nominal_m_s2=self.a_brake_max,
                thermal_scale=float(thermal_scale),
                friction_scale=float(friction_scale),
            )
            if not viab["viable"]:
                return {"admitted": False, "reason": "braking_viability_violated", "viability": viab}

        self.active_q = blended_q
        self.active_dq = blended_dq
        self.tail_q = eff_tail_q
        self.tail_dq = eff_tail_dq
        self.cursor = 0
        self.mode = ChunkArbiterMode.ACTIVE_CHUNK
        self.hold_q = list(eff_tail_q[-1])

        if bus is not None:
            bus.publish_frame(
                state=blended_q[0],
                u_nominal=blended_dq[0],
                u_filtered=blended_dq[0],
                lease_generation=lease_generation,
            )

        return {
            "admitted": True,
            "reason": "ok",
            "trimmed_prefix_steps": trim,
            "active_steps": len(blended_q),
            "tail_steps": len(eff_tail_q),
            "mode": self.mode,
            "hold_q": list(self.hold_q),
        }

    def step_1khz(self, *, planner_alive: bool) -> Dict[str, Any]:
        """Advance one control tick, autonomously entering the Safe-Stop Tail on planner dropout."""
        if self.mode == ChunkArbiterMode.ACTIVE_CHUNK:
            if planner_alive and self.cursor < len(self.active_q):
                q = list(self.active_q[self.cursor])
                dq = list(self.active_dq[self.cursor])
                self.cursor += 1
                self.live_q, self.live_dq = q, dq
                return {"mode": self.mode, "q": q, "dq": dq, "tail_takeover": False}
            self.mode = ChunkArbiterMode.SAFE_STOP_TAIL
            self.cursor = 0
            q = list(self.tail_q[0])
            dq = list(self.tail_dq[0])
            self.cursor = 1
            self.live_q, self.live_dq = q, dq
            if self.cursor >= len(self.tail_q):
                self.mode = ChunkArbiterMode.HALTED_SAFE_HOLD
            return {"mode": ChunkArbiterMode.SAFE_STOP_TAIL, "q": q, "dq": dq, "tail_takeover": True}

        if self.mode == ChunkArbiterMode.SAFE_STOP_TAIL:
            if self.cursor < len(self.tail_q):
                q = list(self.tail_q[self.cursor])
                dq = list(self.tail_dq[self.cursor])
                self.cursor += 1
                self.live_q, self.live_dq = q, dq
                if self.cursor >= len(self.tail_q):
                    self.mode = ChunkArbiterMode.HALTED_SAFE_HOLD
                return {"mode": ChunkArbiterMode.SAFE_STOP_TAIL, "q": q, "dq": dq, "tail_takeover": True}
            self.mode = ChunkArbiterMode.HALTED_SAFE_HOLD

        self.live_q = list(self.hold_q)
        self.live_dq = [0.0] * self.dim
        return {"mode": self.mode, "q": list(self.hold_q), "dq": [0.0] * self.dim, "tail_takeover": True}
