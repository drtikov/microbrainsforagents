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
from typing import Any, Deque, Dict, Iterable, List, Mapping, Sequence, Tuple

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
        return FleetPlan(
            assignments=dict(assignment.assignments),
            unassigned=list(assignment.unassigned),
            routes=routes,
            conflicts=conflicts,
            delays=delays,
        )

    def control(self, name: str, u_nominal: Sequence[float], *, gain: float = 2.0) -> List[float]:
        """Nominal control plus pairwise repulsion from delayed neighbour states."""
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
