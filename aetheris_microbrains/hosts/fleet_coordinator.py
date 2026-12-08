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
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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


@dataclass
class DistributedCBFResult:
    """Result of a delay-aware pairwise distance-CBF projection."""

    u_safe: List[float]
    verified_safe: bool
    min_barrier: float
    residual: float
    delayed_neighbors: Dict[str, Tuple[Point, Point]] = field(default_factory=dict)
    active_constraints: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "u_safe": list(self.u_safe),
            "verified_safe": self.verified_safe,
            "min_barrier": round(self.min_barrier, 6) if math.isfinite(self.min_barrier) else None,
            "residual": round(self.residual, 8),
            "delayed_neighbors": {k: [list(v[0]), list(v[1])] for k, v in self.delayed_neighbors.items()},
            "active_constraints": list(self.active_constraints),
        }


@dataclass
class DistributedCBFFilter:
    """Pairwise relative-degree-1 distance CBF over 2-D acceleration inputs.

    ``h_ij = ||p_i - p_j|| - d_min`` with ``hdot_ij = g . (v_i - v_j) + g . u_i``
    and the constraint ``hdot + alpha h >= 0``.  Neighbour states are the
    *delayed* snapshots, so the guarantee is stated with respect to the
    information actually available to the robot (standard for networked CBFs).
    The filter verifies feasibility of the projected input; it does not
    manufacture safety when the constraint set is infeasible.
    """

    min_separation: float = 0.5
    alpha: float = 1.0
    u_min: Point = (-2.0, -2.0)
    u_max: Point = (2.0, 2.0)

    def filter(
        self,
        name: str,
        position: Point,
        velocity: Point,
        neighbors: Mapping[str, Tuple[Point, Point]],
        u_nominal: Sequence[float],
    ) -> DistributedCBFResult:
        rows: List[Point] = []
        bounds: List[float] = []
        labels: List[str] = []
        min_h = math.inf
        delayed: Dict[str, Tuple[Point, Point]] = {}
        for other in sorted(neighbors):
            if other == name:
                continue
            pos_j, vel_j = neighbors[other]
            delayed[other] = (pos_j, vel_j)
            dx, dy = position[0] - pos_j[0], position[1] - pos_j[1]
            dist = math.hypot(dx, dy)
            h = dist - self.min_separation
            min_h = min(min_h, h)
            if dist < 1e-9:
                gx, gy = ((1.0, 0.0) if name <= other else (-1.0, 0.0))
            else:
                gx, gy = dx / dist, dy / dist
            drift = gx * (velocity[0] - vel_j[0]) + gy * (velocity[1] - vel_j[1])
            rows.append((gx, gy))
            bounds.append(-self.alpha * h - drift)
            labels.append(other)
        u, residual, feasible = _project_2d(u_nominal, rows, bounds, self.u_min, self.u_max)
        active = [
            labels[i] for i, (a, b) in enumerate(zip(rows, bounds))
            if a[0] * u[0] + a[1] * u[1] - b <= 1e-6
        ]
        return DistributedCBFResult(
            u_safe=u,
            verified_safe=feasible,
            min_barrier=min_h,
            residual=residual,
            delayed_neighbors=delayed,
            active_constraints=active,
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


class FleetCoordinator:
    """Plan tasks/routes once and produce delay-robust per-robot controls."""

    def __init__(
        self,
        robots: Iterable[FleetRobot],
        *,
        zenoh_prefix: str = "fleet",
        min_separation: float = 0.5,
        delay_steps: int = 0,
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
        self.last_plan: Optional[FleetPlan] = None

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
    ) -> List[float]:
        """Delay-aware distributed-CBF projection of the nominal acceleration.

        While a conflict delay from :meth:`apply_plan` is pending, the robot
        holds zero for that many control cycles. Neighbour states come from the
        delayed buffer; their velocities default to zero (worst-case assumption
        unless supplied).
        """
        if name not in self.robots:
            raise KeyError(f"unknown robot {name!r}")
        if self._delay_counters.get(name, 0) > 0:
            self._delay_counters[name] -= 1
            return [0.0, 0.0]
        positions = self.buffer.latest()
        neighbors: Dict[str, Tuple[Point, Point]] = {}
        for other, pos in positions.items():
            if other == name:
                continue
            vel = (neighbor_velocities or {}).get(other, (0.0, 0.0))
            neighbors[other] = (pos, (float(vel[0]), float(vel[1])))
        res = self.cbf.filter(
            name,
            self.robots[name].position,
            (float(velocity[0]), float(velocity[1])),
            neighbors,
            u_nominal,
        )
        self.last_cbf_result = res
        return list(res.u_safe)

    def certify(
        self,
        name: str,
        *,
        velocity: Sequence[float] = (0.0, 0.0),
        u_nominal: Sequence[float] = (0.0, 0.0),
    ) -> Dict[str, Any]:
        """Report the current pairwise-CBF margin and projection feasibility."""
        if self._delay_counters.get(name, 0) > 0:
            return {
                "robot": name,
                "min_barrier": None,
                "invariant_ok": False,
                "projection_feasible": False,
                "residual": None,
                "reason": "conflict_delay_hold",
            }
        self.control(name, u_nominal, velocity=velocity)
        res = self.last_cbf_result
        if res is None:
            return {"robot": name, "min_barrier": None, "invariant_ok": False,
                    "projection_feasible": False, "residual": None, "reason": "no_result"}
        return {
            "robot": name,
            "min_barrier": None if not math.isfinite(res.min_barrier) else round(res.min_barrier, 6),
            "invariant_ok": res.verified_safe and (not math.isfinite(res.min_barrier) or res.min_barrier >= 0.0),
            "projection_feasible": res.verified_safe,
            "residual": res.residual,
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
