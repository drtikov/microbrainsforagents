"""Fleet coordination: assignment, bridge routing and delay-robust distributed CBF.

Ties the fleet pieces together end to end:

1. :class:`~aetheris_microbrains.hosts.rmf_fleet_adapter` assigns tasks to robots,
2. :class:`~aetheris_microbrains.hosts.zenoh_bridge` plans the ROS <-> Zenoh routes,
3. same-time-step path conflicts are detected and resolved by priority,
4. a per-robot control law adds pairwise CBF-style repulsion from a *delayed*
   neighbour snapshot, so the control remains defined under communication lag.

Pure stdlib; positions are 2-D tuples.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .rmf_fleet_adapter import (
    AssignmentResult,
    Conflict,
    Delay,
    FleetTask,
    RobotState,
    award,
    deconflict,
    resolve_conflicts,
)
from .zenoh_bridge import BridgeRoute, plan_bridge

Point = Tuple[float, float]


class DelayedNeighborBuffer:
    """Fixed-delay snapshot of fleet positions (models inter-robot comm latency)."""

    def __init__(self, delay_steps: int = 0):
        if delay_steps < 0:
            raise ValueError("delay_steps must be >= 0")
        self.delay_steps = int(delay_steps)
        self._history: Deque[Dict[str, Point]] = deque(maxlen=self.delay_steps + 1)

    def push(self, positions: Mapping[str, Sequence[float]]) -> None:
        snapshot = {str(k): (float(v[0]), float(v[1])) for k, v in positions.items()}
        self._history.append(snapshot)

    def latest(self) -> Dict[str, Point]:
        if not self._history:
            return {}
        return dict(self._history[0])


@dataclass
class FleetPlan:
    assignments: Dict[str, str] = field(default_factory=dict)
    unassigned: List[str] = field(default_factory=list)
    routes: List[BridgeRoute] = field(default_factory=list)
    conflicts: List[Conflict] = field(default_factory=list)
    delays: List[Delay] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "assignments": dict(self.assignments),
            "unassigned": list(self.unassigned),
            "routes": [r.to_dict() for r in self.routes],
            "conflicts": [{"a": c.robot_a, "b": c.robot_b, "step": c.step, "distance": c.distance} for c in self.conflicts],
            "delays": [{"robot": d.robot, "steps": d.steps, "reason": d.reason} for d in self.delays],
        }


def _project_2d(
    u_nominal: Sequence[float],
    rows: Sequence[Point],
    bounds: Sequence[float],
    lo: Point,
    hi: Point,
    *,
    iters: int = 300,
) -> Tuple[List[float], float, bool]:
    """Dykstra projection of a 2-D control onto halfspaces ``a . u >= b`` and a box."""
    u = [float(u_nominal[0]), float(u_nominal[1])]
    corrections = [[0.0, 0.0] for _ in range(len(rows) + 1)]
    for _ in range(max(1, iters)):
        for idx, (a, b) in enumerate(zip(rows, bounds)):
            z = [u[0] + corrections[idx][0], u[1] + corrections[idx][1]]
            norm2 = a[0] * a[0] + a[1] * a[1]
            if norm2 <= 0.0:
                continue
            excess = a[0] * z[0] + a[1] * z[1] - b
            y = [z[0] - excess * a[0] / norm2, z[1] - excess * a[1] / norm2] if excess < 0.0 else z
            corrections[idx] = [z[0] - y[0], z[1] - y[1]]
            u = y
        z = [u[0] + corrections[-1][0], u[1] + corrections[-1][1]]
        y = [min(hi[0], max(lo[0], z[0])), min(hi[1], max(lo[1], z[1]))]
        corrections[-1] = [z[0] - y[0], z[1] - y[1]]
        u = y
    residual = max([0.0] + [max(0.0, b - (a[0] * u[0] + a[1] * u[1])) for a, b in zip(rows, bounds)])
    feasible = residual <= 1e-6 and all(lo[i] - 1e-9 <= u[i] <= hi[i] + 1e-9 for i in range(2))
    return u, residual, feasible


class InfeasibleCBFError(RuntimeError):
    """Raised when no control satisfies the CBF constraints and the control box."""


def _finite(*values: float) -> bool:
    return all(math.isfinite(float(v)) for v in values)


@dataclass
class DistributedCBFResult:
    """Result of a delay-aware pairwise distance HOCBF projection."""

    u_safe: List[float]
    verified_safe: bool
    invariant_ok: bool
    min_barrier: float
    min_hdot: float
    min_psi1: float
    residual: float
    relative_degree: int = 2
    delayed_neighbors: Dict[str, Tuple[Point, Point]] = field(default_factory=dict)
    active_constraints: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "u_safe": list(self.u_safe),
            "verified_safe": self.verified_safe,
            "invariant_ok": self.invariant_ok,
            "min_barrier": round(self.min_barrier, 6) if math.isfinite(self.min_barrier) else None,
            "min_hdot": round(self.min_hdot, 6) if math.isfinite(self.min_hdot) else None,
            "min_psi1": round(self.min_psi1, 6) if math.isfinite(self.min_psi1) else None,
            "relative_degree": self.relative_degree,
            "residual": round(self.residual, 8),
            "delayed_neighbors": {k: [list(v[0]), list(v[1])] for k, v in self.delayed_neighbors.items()},
            "active_constraints": list(self.active_constraints),
            "reason": self.reason,
        }


@dataclass
class DistributedCBFFilter:
    """Second-order (HOCBF) pairwise distance filter for 2-D acceleration inputs.

    For ``r = p_i - p_j``, ``d = ||r||``, ``rhat = r/d`` and ``h = d - d_min``::

        hdot  = rhat . (v_i - v_j)
        hddot = rhat . (a_i - a_j) + (||v_rel||^2 - hdot^2) / d
        psi1  = hdot + k1 h
        psi2  = hddot + k1 hdot + k2 psi1  >= 0

    The decision variable is the acceleration ``a_i`` (relative degree 2), so
    the constraint row is ``rhat`` and::

        rhat . a_i >= -drift - k1 hdot - k2 psi1 + rhat . a_j

    When the neighbour acceleration ``a_j`` is unknown the last term is bounded
    by ``neighbor_accel_bound`` (worst case, conservative).  Neighbour states
    are the delayed snapshots, so any guarantee is relative to the information
    actually available (standard for networked CBFs).

    ``verified_safe`` means the projection onto the constraint intersection and
    the control box succeeded.  ``invariant_ok`` additionally requires
    ``h >= 0`` and ``psi1 >= 0``: a feasible projection can still exist after
    the invariant was already violated, in which case the filter pushes back
    but cannot certify safety.
    """

    min_separation: float = 0.5
    k1: float = 1.0
    k2: float = 1.0
    u_min: Point = (-2.0, -2.0)
    u_max: Point = (2.0, 2.0)
    neighbor_accel_bound: float = 2.0

    def filter(
        self,
        name: str,
        position: Point,
        velocity: Point,
        neighbors: Mapping[str, Tuple[Point, ...]],
        u_nominal: Sequence[float],
    ) -> DistributedCBFResult:
        pos = (float(position[0]), float(position[1]))
        vel = (float(velocity[0]), float(velocity[1]))
        u_nom = [float(u_nominal[0]), float(u_nominal[1])]
        zero = [min(self.u_max[0], max(self.u_min[0], 0.0)), min(self.u_max[1], max(self.u_min[1], 0.0))]
        if not _finite(*pos, *vel, *u_nom):
            return DistributedCBFResult(zero, False, False, -math.inf, -math.inf, -math.inf, math.inf,
                                        reason="non_finite_input")
        rows: List[Point] = []
        bounds: List[float] = []
        labels: List[str] = []
        delayed: Dict[str, Tuple[Point, Point]] = {}
        min_h = math.inf
        min_hdot = math.inf
        min_psi1 = math.inf
        for other in sorted(neighbors):
            if other == name:
                continue
            entry = tuple(neighbors[other])
            if len(entry) < 2:
                return DistributedCBFResult(zero, False, False, -math.inf, -math.inf, -math.inf, math.inf,
                                            reason=f"malformed_neighbor:{other}")
            pj = (float(entry[0][0]), float(entry[0][1]))
            vj = (float(entry[1][0]), float(entry[1][1]))
            aj = None
            if len(entry) > 2 and entry[2] is not None:
                aj = (float(entry[2][0]), float(entry[2][1]))
            if not _finite(*pj, *vj) or (aj is not None and not _finite(*aj)):
                return DistributedCBFResult(zero, False, False, -math.inf, -math.inf, -math.inf, math.inf,
                                            reason=f"non_finite_neighbor:{other}")
            delayed[other] = (pj, vj)
            dx, dy = pos[0] - pj[0], pos[1] - pj[1]
            dist = math.hypot(dx, dy)
            h = dist - self.min_separation
            vrx, vry = vel[0] - vj[0], vel[1] - vj[1]
            if dist < 1e-9:
                rx, ry = ((1.0, 0.0) if name <= other else (-1.0, 0.0))
                hdot = 0.0
                drift = 0.0
            else:
                rx, ry = dx / dist, dy / dist
                hdot = rx * vrx + ry * vry
                drift = (vrx * vrx + vry * vry - hdot * hdot) / dist
            psi1 = hdot + self.k1 * h
            min_h = min(min_h, h)
            min_hdot = min(min_hdot, hdot)
            min_psi1 = min(min_psi1, psi1)
            rhs = -drift - self.k1 * hdot - self.k2 * psi1
            if aj is not None:
                rhs += rx * aj[0] + ry * aj[1]
            else:
                rhs += abs(self.neighbor_accel_bound)
            rows.append((rx, ry))
            bounds.append(rhs)
            labels.append(other)
        u, residual, feasible = _project_2d(u_nom, rows, bounds, self.u_min, self.u_max)
        active = [
            labels[i] for i, (a, b) in enumerate(zip(rows, bounds))
            if a[0] * u[0] + a[1] * u[1] - b <= 1e-6
        ]
        invariant = (min_h >= -1e-9) and (min_psi1 >= -1e-9)
        return DistributedCBFResult(
            u_safe=u,
            verified_safe=feasible,
            invariant_ok=bool(feasible and invariant),
            min_barrier=min_h,
            min_hdot=min_hdot,
            min_psi1=min_psi1,
            residual=residual,
            delayed_neighbors=delayed,
            active_constraints=active,
            reason="" if feasible else "cbf_infeasible",
        )


@dataclass
class FleetRobot:
    name: str
    position: Point
    radius: float = 0.25
    max_speed: float = 1.0
    priority: int = 0
    battery_pct: float = 100.0
    capabilities: frozenset = frozenset()

    def to_rmf(self, available: bool = True) -> RobotState:
        return RobotState(
            name=self.name,
            position=self.position,
            battery_pct=self.battery_pct,
            capabilities=set(self.capabilities),
            available=available,
            max_speed=self.max_speed,
        )


@dataclass
class FleetControlResult:
    """Per-robot control decision with an explicit status and stop mode."""

    u: List[float]
    status: str  # "cbf_safe" | "conflict_delay_stop" | "cbf_infeasible_stop"
    verified_safe: bool
    invariant_ok: bool
    stop_mode: str = "none"  # "none" | "brake" | "validated_stop" | "zero_velocity_confirmed"
    cbf: Optional[DistributedCBFResult] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "u": list(self.u),
            "status": self.status,
            "verified_safe": self.verified_safe,
            "invariant_ok": self.invariant_ok,
            "stop_mode": self.stop_mode,
            "cbf": None if self.cbf is None else self.cbf.to_dict(),
        }


class FleetCoordinator:
    """Plan tasks/routes once and produce delay-robust per-robot controls."""

    def __init__(
        self,
        robots: Iterable[FleetRobot],
        *,
        zenoh_prefix: str = "fleet",
        min_separation: float = 0.5,
        delay_steps: int = 0,
        stop_fn: Optional[Callable[[Point], Sequence[float]]] = None,
        brake_dt: float = 0.05,
    ):
        self.robots: Dict[str, FleetRobot] = {r.name: r for r in robots}
        if not self.robots:
            raise ValueError("at least one robot is required")
        self.zenoh_prefix = str(zenoh_prefix)
        self.min_separation = float(min_separation)
        self.buffer = DelayedNeighborBuffer(delay_steps)
        self.buffer.push({name: r.position for name, r in self.robots.items()})
        self.cbf = DistributedCBFFilter(min_separation=self.min_separation)
        self._delay_counters: Dict[str, int] = {}
        self.last_cbf_result: Optional[DistributedCBFResult] = None
        self.last_control_result: Optional[FleetControlResult] = None
        self.last_plan: Optional[FleetPlan] = None
        self.stop_fn = stop_fn
        self.brake_dt = float(brake_dt)

    def _clip(self, u: Sequence[float]) -> List[float]:
        return [
            min(self.cbf.u_max[i], max(self.cbf.u_min[i], float(u[i])))
            for i in range(2)
        ]

    def _stop_command(self, velocity: Sequence[float]) -> Tuple[List[float], str]:
        """Return (acceleration command, stop_mode).

        ``validated_stop`` comes from a platform-supplied stop function;
        without one this is a bounded brake, explicitly *not* a validated
        emergency stop. Zero acceleration is never labeled as a stop.
        """
        v = (float(velocity[0]), float(velocity[1]))
        if not _finite(*v):
            return [0.0, 0.0], "invalid_velocity"
        if self.stop_fn is not None:
            raw = self.stop_fn(v)
            return self._clip([float(raw[0]), float(raw[1])]), "validated_stop"
        speed = math.hypot(v[0], v[1])
        if speed <= 1e-9:
            return [0.0, 0.0], "zero_velocity_confirmed"
        brake_cap = max(abs(self.cbf.u_min[0]), abs(self.cbf.u_max[0]))
        magnitude = min(speed / max(self.brake_dt, 1e-6), brake_cap)
        return self._clip([-v[0] / speed * magnitude, -v[1] / speed * magnitude]), "brake"

    def _neighbors(
        self,
        name: str,
        neighbor_velocities: Optional[Mapping[str, Sequence[float]]],
        neighbor_accelerations: Optional[Mapping[str, Sequence[float]]],
    ) -> Dict[str, Tuple[Point, ...]]:
        positions = self.buffer.latest()
        neighbors: Dict[str, Tuple[Point, ...]] = {}
        for other, pos in positions.items():
            if other == name:
                continue
            vel = (neighbor_velocities or {}).get(other, (0.0, 0.0))
            acc = (neighbor_accelerations or {}).get(other)
            if acc is None:
                neighbors[other] = (pos, (float(vel[0]), float(vel[1])))
            else:
                neighbors[other] = (pos, (float(vel[0]), float(vel[1])), (float(acc[0]), float(acc[1])))
        return neighbors

    def plan(self, tasks: Sequence[FleetTask], topics: Sequence[str] = ()) -> FleetPlan:
        assignment: AssignmentResult = award(tasks, [r.to_rmf() for r in self.robots.values()])
        task_by_id = {t.task_id: t for t in tasks}
        paths: Dict[str, List[Point]] = {}
        for task_id, robot_name in assignment.assignments.items():
            task = task_by_id[task_id]
            start = self.robots[robot_name].position
            steps = 20
            leg1 = [(start[0] + (task.pickup[0] - start[0]) * i / steps,
                     start[1] + (task.pickup[1] - start[1]) * i / steps) for i in range(steps)]
            leg2 = [(task.pickup[0] + (task.dropoff[0] - task.pickup[0]) * i / steps,
                     task.pickup[1] + (task.dropoff[1] - task.pickup[1]) * i / steps) for i in range(steps)]
            paths[robot_name] = leg1 + leg2
        conflicts = deconflict(paths, min_separation=self.min_separation) if len(paths) > 1 else []
        priorities = {name: r.priority for name, r in self.robots.items()}
        delays = resolve_conflicts(conflicts, priorities)
        cmd_topics = list(topics) if topics else [f"/{name}/cmd_vel" for name in sorted(self.robots)]
        routes = plan_bridge(cmd_topics, prefix=self.zenoh_prefix, command_topics=cmd_topics)
        plan = FleetPlan(
            assignments=dict(assignment.assignments),
            unassigned=list(assignment.unassigned),
            routes=routes,
            conflicts=conflicts,
            delays=delays,
        )
        self.last_plan = plan
        return plan

    def apply_plan(self, plan: Optional[FleetPlan] = None) -> Dict[str, int]:
        """Load conflict-resolution delays so subsequent controls honor them."""
        target = plan if plan is not None else self.last_plan
        if target is None:
            raise ValueError("no plan to apply")
        self._delay_counters = {d.robot: int(d.steps) for d in target.delays}
        return dict(self._delay_counters)

    def control(
        self,
        name: str,
        u_nominal: Sequence[float],
        *,
        velocity: Sequence[float] = (0.0, 0.0),
        neighbor_velocities: Optional[Mapping[str, Sequence[float]]] = None,
        neighbor_accelerations: Optional[Mapping[str, Sequence[float]]] = None,
    ) -> FleetControlResult:
        """Delay-aware HOCBF projection with an explicit failure policy.

        The returned object always carries ``status``, ``verified_safe`` and
        ``stop_mode``.  An unverified nominal action is never returned as if it
        were safe: on infeasibility (or during a conflict delay) a bounded stop
        command is issued and labeled ``brake`` or ``validated_stop``.
        """
        if name not in self.robots:
            raise KeyError(f"unknown robot {name!r}")
        if self._delay_counters.get(name, 0) > 0:
            self._delay_counters[name] -= 1
            u, stop_mode = self._stop_command(velocity)
            result = FleetControlResult(u, "conflict_delay_stop", False, False, stop_mode)
            self.last_control_result = result
            return result
        res = self.cbf.filter(
            name,
            self.robots[name].position,
            (float(velocity[0]), float(velocity[1])),
            self._neighbors(name, neighbor_velocities, neighbor_accelerations),
            u_nominal,
        )
        self.last_cbf_result = res
        if res.verified_safe:
            result = FleetControlResult(list(res.u_safe), "cbf_safe", True, res.invariant_ok, "none", res)
        else:
            u, stop_mode = self._stop_command(velocity)
            result = FleetControlResult(u, "cbf_infeasible_stop", False, False, stop_mode, res)
        self.last_control_result = result
        return result

    def certify(
        self,
        name: str,
        *,
        velocity: Sequence[float] = (0.0, 0.0),
        u_nominal: Sequence[float] = (0.0, 0.0),
        neighbor_velocities: Optional[Mapping[str, Sequence[float]]] = None,
        neighbor_accelerations: Optional[Mapping[str, Sequence[float]]] = None,
    ) -> Dict[str, Any]:
        """Report the second-order CBF margins and projection feasibility."""
        if name not in self.robots:
            raise KeyError(f"unknown robot {name!r}")
        if self._delay_counters.get(name, 0) > 0:
            _, stop_mode = self._stop_command(velocity)
            return {"robot": name, "min_barrier": None, "min_hdot": None, "min_psi1": None,
                    "invariant_ok": False, "projection_feasible": False, "residual": None,
                    "stop_mode": stop_mode, "reason": "conflict_delay_stop"}
        res = self.cbf.filter(
            name,
            self.robots[name].position,
            (float(velocity[0]), float(velocity[1])),
            self._neighbors(name, neighbor_velocities, neighbor_accelerations),
            u_nominal,
        )
        return {
            "robot": name,
            "min_barrier": None if not math.isfinite(res.min_barrier) else round(res.min_barrier, 6),
            "min_hdot": None if not math.isfinite(res.min_hdot) else round(res.min_hdot, 6),
            "min_psi1": None if not math.isfinite(res.min_psi1) else round(res.min_psi1, 6),
            "invariant_ok": res.invariant_ok,
            "projection_feasible": res.verified_safe,
            "residual": res.residual,
            "relative_degree": res.relative_degree,
            "reason": res.reason,
        }

    def heuristic_control(self, name: str, u_nominal: Sequence[float], *, gain: float = 2.0) -> List[float]:
        """Nominal control plus pairwise repulsion from delayed neighbour states.

        This is a heuristic only: it does not prove invariant separation under
        dynamics, acceleration limits or communication delay. Use
        :meth:`control` when a CBF guarantee is required.
        """
        if name not in self.robots:
            raise KeyError(f"unknown robot {name!r}")
        positions = self.buffer.latest()
        self_pos = positions.get(name, self.robots[name].position)
        u = [float(u_nominal[0]), float(u_nominal[1])]
        for other, pos in positions.items():
            if other == name:
                continue
            dx = self_pos[0] - pos[0]
            dy = self_pos[1] - pos[1]
            dist = math.hypot(dx, dy)
            if dist < self.min_separation:
                push = float(gain) * (self.min_separation - dist)
                denom = dist + 1e-9
                u[0] += push * dx / denom
                u[1] += push * dy / denom
        return u

    def step(self, positions: Mapping[str, Sequence[float]]) -> None:
        for name, pos in positions.items():
            if name not in self.robots:
                raise KeyError(f"unknown robot {name!r}")
            self.robots[name].position = (float(pos[0]), float(pos[1]))
        self.buffer.push(positions)
