"""Composed ``aetheris-rt`` reference pipeline.

One control tick flows through the real components in a documented order:

1. **freshness** - :class:`StateFreshnessContract` (AoI/OCC) on the LowState snapshot;
2. **esdf_cbf** - :class:`VoxelSDFBarrier` + :class:`StateCBFSafetyFilter` projecting the
   Cartesian velocity away from obstacles;
3. **iso15066** - :func:`iso15066_clamp_velocity` SSM/PFL clamp against a human distance;
4. **mode_crossfade** - :class:`ModeCrossfadeSupervisor` terminations/fallback to passive damping;
5. **health** - :class:`HealthEscalationSupervisor` degradation/quarantine state;
6. **asup_transport** - ASUP frame encode/decode and optional
   :class:`SharedMemorySensorimotorBus` publish;
7. **actuation_clamp** - Unitree joint torque limits plus damping-stop fallback;
8. **flight_recorder** - hash-chained evidence for the whole tick.

The pipeline is a reference composition, not a certified controller: it never
claims a physical stop guarantee and every stage fails closed.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .esdf_corridor_cbf import VoxelESDFGrid, VoxelSDFBarrier
from .flight_recorder import FlightDataRecorder
from .minios_supervisor import HealthEscalationSupervisor
from .mode_crossfade_supervisor import (
    ModeCrossfadeSupervisor,
    PolicyModeSpec,
    TransitionPrecondition,
)
from .robotics_iso15066_and_horizon import iso15066_clamp_velocity
from .shm_sensorimotor_bus import (
    SharedMemorySensorimotorBus,
    decode_asup_frame,
    encode_asup_frame,
)
from .state_cbf_filter import LinearDynamics, StateCBFSafetyFilter
from .state_freshness import StateFreshnessContract
from .unitree_safety_bridge import UNITREE_ROBOT_SPECS


def _default_mode_supervisor() -> ModeCrossfadeSupervisor:
    damping = PolicyModeSpec(
        name="damping",
        slot_index=0,
        policy_path="damping.npz",
        is_passive_damping=True,
        transitions={"nominal": TransitionPrecondition(max_cmd_vel=0.5)},
    )
    nominal = PolicyModeSpec(
        name="nominal",
        slot_index=1,
        policy_path="nominal.npz",
        transitions={"damping": TransitionPrecondition()},
    )
    return ModeCrossfadeSupervisor([damping, nominal])


@dataclass
class RTStageResult:
    name: str
    status: str
    latency_ms: float
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "latency_ms": round(float(self.latency_ms), 4),
            "detail": dict(self.detail),
        }


@dataclass
class RTStepResult:
    admitted: bool
    action: List[float]
    velocity: List[float]
    mode: str
    degraded: bool
    stop_reason: str
    stages: List[RTStageResult] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "admitted": bool(self.admitted),
            "action": [float(v) for v in self.action],
            "velocity": [float(v) for v in self.velocity],
            "mode": self.mode,
            "degraded": bool(self.degraded),
            "stop_reason": self.stop_reason,
            "stages": [s.to_dict() for s in self.stages],
            "evidence": dict(self.evidence),
        }


class AetherisRTPipeline:
    """Compose the real-time safety stages into one deterministic tick."""

    def __init__(
        self,
        robot: str = "go2",
        *,
        esdf_grid: Optional[VoxelESDFGrid] = None,
        max_state_age_ms: float = 20.0,
        robot_radius_m: float = 0.15,
        u_min: Sequence[float] = (-1.5, -1.5, -1.5),
        u_max: Sequence[float] = (1.5, 1.5, 1.5),
        bus: Optional[SharedMemorySensorimotorBus] = None,
        crossfade: Optional[ModeCrossfadeSupervisor] = None,
        health: Optional[HealthEscalationSupervisor] = None,
        recorder: Optional[FlightDataRecorder] = None,
        asup_timeout_ms: float = 50.0,
    ):
        key = str(robot).strip().lower()
        if key not in UNITREE_ROBOT_SPECS:
            raise KeyError(f"Unknown Unitree spec {robot!r}")
        if not (math.isfinite(max_state_age_ms) and max_state_age_ms > 0.0):
            raise ValueError("max_state_age_ms must be finite and positive")
        self.robot = key
        self.spec = UNITREE_ROBOT_SPECS[key]
        self.esdf_grid = esdf_grid
        self.max_state_age_ms = float(max_state_age_ms)
        self.barrier = VoxelSDFBarrier(esdf_grid, robot_radius=robot_radius_m) if esdf_grid is not None else None
        if self.barrier is not None:
            self.cbf: Optional[StateCBFSafetyFilter] = StateCBFSafetyFilter(
                LinearDynamics(np.zeros((3, 3)), np.eye(3)),
                [self.barrier],
                u_min=list(u_min),
                u_max=list(u_max),
            )
        else:
            self.cbf = None
        self.bus = bus
        self.crossfade = crossfade or _default_mode_supervisor()
        self.health = health or HealthEscalationSupervisor()
        self.recorder = recorder or FlightDataRecorder(capacity=2048)
        self.asup_timeout_ms = float(asup_timeout_ms)
        self._seq = 0
        self._tick = 0

    # -- helpers -----------------------------------------------------------
    def _damping_torque(self, dq: Sequence[float]) -> np.ndarray:
        tau_max = np.asarray(self.spec.tau_max, dtype=np.float64)
        try:
            dq_arr = np.asarray(dq, dtype=np.float64).flatten()
        except (TypeError, ValueError):
            return np.zeros_like(tau_max)
        if dq_arr.shape != tau_max.shape or not np.all(np.isfinite(dq_arr)):
            return np.zeros_like(tau_max)
        return np.clip(-2.0 * dq_arr, -tau_max, tau_max)

    def _clamp_torque(self, tau: Sequence[float]) -> Tuple[np.ndarray, bool]:
        tau_max = np.asarray(self.spec.tau_max, dtype=np.float64)
        arr = np.asarray(tau, dtype=np.float64).flatten()
        if arr.shape != tau_max.shape or not np.all(np.isfinite(arr)):
            return np.zeros_like(tau_max), False
        return np.clip(arr, -tau_max, tau_max), True

    # -- main tick ---------------------------------------------------------
    def step(
        self,
        *,
        position: Sequence[float],
        velocity: Sequence[float],
        tau_nominal: Sequence[float],
        q: Sequence[float],
        dq: Sequence[float],
        projected_gravity_xyz: Sequence[float],
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        human_distance_m: float = 10.0,
        human_speed_mps: float = 0.0,
        requested_mode: Optional[str] = None,
        disconnect_mask: int = 0,
    ) -> RTStepResult:
        now = float(time.monotonic() if now_s is None else now_s)
        stages: List[RTStageResult] = []
        stop_reason = ""
        degraded = False

        def stage(name: str, status: str, t0: float, **detail: Any) -> None:
            stages.append(RTStageResult(name, status, (time.perf_counter() - t0) * 1000.0, detail))

        def fail(reason: str) -> None:
            nonlocal stop_reason
            if not stop_reason:
                stop_reason = reason
            self.health.record_failure("rt_pipeline", now_s=now)

        pos = np.asarray(position, dtype=np.float64).flatten()
        vel = np.asarray(velocity, dtype=np.float64).flatten()
        if pos.shape[0] < 2 or vel.shape[0] < 2 or not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))):
            fail("invalid_input")
            pos = np.zeros(3)
            vel = np.zeros(3)

        # 1. freshness
        t0 = time.perf_counter()
        fresh = StateFreshnessContract(
            subject_id=f"unitree/{self.robot}/lowstate",
            observed_at_s=observed_at_s,
            max_age_ms=self.max_state_age_ms,
        ).verify(now_s=now)
        if not fresh.fresh:
            fail(f"stale_state:{fresh.reason}")
        stage("freshness", "ok" if fresh.fresh else "fail", t0, reason=fresh.reason, age_ms=fresh.age_ms)

        # 2. ESDF CBF projection
        t0 = time.perf_counter()
        h_val = math.inf
        vel3 = vel[:3] if vel.shape[0] >= 3 else np.array([vel[0], vel[1], 0.0])
        if self.cbf is not None and not stop_reason:
            pos3 = pos[:3] if pos.shape[0] >= 3 else np.array([pos[0], pos[1], 0.0])
            h_val = float(self.barrier.h(pos3))  # type: ignore[union-attr]
            proj = self.cbf.filter(pos3, vel3)
            if not proj.get("verified_safe", False):
                fail("esdf_cbf_infeasible")
            vel3 = np.asarray(proj.get("u_filtered", vel3), dtype=np.float64).flatten()
            stage("esdf_cbf", "ok" if proj.get("verified_safe") else "fail", t0,
                  barrier=round(h_val, 6), projection_status=proj.get("status"))
            if h_val < 0.0:
                fail("esdf_collision")
        else:
            stage("esdf_cbf", "skipped" if self.cbf is None else "blocked", t0,
                  reason="no_esdf_grid" if self.cbf is None else stop_reason)

        # 3. ISO/TS 15066 SSM/PFL clamp
        t0 = time.perf_counter()
        speed = float(np.linalg.norm(vel3))
        approach = -vel3 / speed if speed > 1e-9 else np.array([1.0, 0.0, 0.0])
        iso = iso15066_clamp_velocity(
            vel3, float(human_distance_m), approach.tolist(),
            v_human_closing_mps=float(human_speed_mps),
        )
        vel3 = np.asarray(iso.get("v_safe", vel3), dtype=np.float64).flatten()
        max_approach = float(iso.get("max_approach_speed_mps", 0.0))
        if not stop_reason and speed > 1e-9 and max_approach <= 0.0:
            fail("iso15066_human_too_close")
        stage("iso15066", "intervened" if iso.get("intervened") else "ok", t0,
              max_approach_speed_mps=round(max_approach, 6), reason=iso.get("reason", ""))

        # 4. mode crossfade / fault fallback
        t0 = time.perf_counter()
        try:
            fault = self.crossfade.check_terminations(
                projected_gravity_xyz=projected_gravity_xyz, q=q, dq=dq, disconnect_mask=disconnect_mask,
            )
        except (TypeError, ValueError):
            fault = "non_finite_telemetry"
        if requested_mode and not fault:
            self.crossfade.request_transition(str(requested_mode), q=q)
        if fault:
            self.crossfade.request_transition(self.crossfade.anchor_mode, q=q)
            degraded = True
            fail(f"mode_fault:{fault}")
        mode = self.crossfade.active_mode
        stage("mode_crossfade", "degraded" if fault else "ok", t0, mode=mode, fault=fault or "")

        # 5. health escalation
        t0 = time.perf_counter()
        health_state = str(self.health.evaluate_state("rt_pipeline", now_s=now)["state"])
        if health_state in ("QUARANTINED", "SAFE_HALT"):
            fail(f"health_{health_state.lower()}")
        elif health_state == "DEGRADED":
            degraded = True
        stage("health", health_state.lower(), t0, state=health_state)

        # 6. ASUP transport
        t0 = time.perf_counter()
        frame = encode_asup_frame(
            seq=self._seq, last_beat_ns=time.time_ns(), status=0 if not stop_reason else 2,
            timeout_ms=self.asup_timeout_ms,
        )
        decoded = decode_asup_frame(frame)
        if decoded is None:
            fail("asup_transport_fault")
        self._seq += 2
        bus_ok = True
        if self.bus is not None:
            try:
                tau_pre, _ = self._clamp_torque(tau_nominal)
                self.bus.publish_frame(
                    state=list(q),
                    u_nominal=list(np.asarray(tau_nominal, dtype=np.float64).flatten()),
                    u_filtered=list(tau_pre),
                    min_barrier_slack=h_val if math.isfinite(h_val) else 0.0,
                    watchdog_scale=0.0 if stop_reason else 1.0,
                )
            except (ValueError, IndexError, OSError) as exc:
                bus_ok = False
                fail(f"shm_publish_fault:{type(exc).__name__}")
        stage("asup_transport", "ok" if (decoded is not None and bus_ok) else "fail", t0,
              seq=decoded["seq"] if decoded else None, shm_published=self.bus is not None and bus_ok)

        # 7. actuation clamp (or damping stop)
        t0 = time.perf_counter()
        if stop_reason:
            action = self._damping_torque(dq)
            clamp_status = "damping_stop"
        else:
            action, valid = self._clamp_torque(tau_nominal)
            if not valid:
                fail("invalid_torque")
                action = self._damping_torque(dq)
                clamp_status = "invalid_torque_damping"
            else:
                clamp_status = "clamped"
        stage("actuation_clamp", clamp_status, t0, tau_max_norm=round(float(np.max(np.abs(action))), 6))

        # 8. flight recorder
        t0 = time.perf_counter()
        admitted = not stop_reason
        self._tick += 1
        try:
            self.recorder.record(
                tick=self._tick,
                timestamp_ns=time.time_ns(),
                state={"stages": {s.name: s.status for s in stages}, "mode": mode, "stop_reason": stop_reason},
                u_nominal=list(np.asarray(tau_nominal, dtype=np.float64).flatten()),
                u_filtered=list(action),
                min_barrier_slack=h_val if math.isfinite(h_val) else 0.0,
                aci_q_hat=0.0,
                token_id=None,
                status="rt:admit" if admitted else f"rt:{stop_reason}",
            )
            rec_status = "ok"
        except (ValueError, TypeError):
            # Evidence failure is itself a safety failure: stop.
            fail("flight_recorder_fault")
            admitted = False
            rec_status = "fail"
        stage("flight_recorder", rec_status, t0, ticks=self._tick)

        return RTStepResult(
            admitted=admitted,
            action=[float(v) for v in action],
            velocity=[float(v) for v in vel3],
            mode=mode,
            degraded=degraded,
            stop_reason=stop_reason,
            stages=stages,
            evidence={
                "barrier": h_val if math.isfinite(h_val) else None,
                "fault_latched": self.crossfade.active_mode != "nominal",
                "health": health_state,
                "asup_seq": decoded["seq"] if decoded else None,
            },
        )


__all__ = ["AetherisRTPipeline", "RTStageResult", "RTStepResult"]
