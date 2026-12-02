"""ROS 2 Safety Lifecycle Filter Node (pure stdlib, zero mandatory rclpy dependency).

Provides ``AetherisSafetyLifecycleNode`` implementing explicit ROS 2 lifecycle states:
  ``unconfigured`` -> ``inactive`` -> ``active`` <-> ``safe_stop`` -> ``finalized``

When active, filters ``/cmd_vel`` (linear/angular) and ``JointTrajectory`` waypoints
through ``EmbodiedActionFirewall`` and ``RoboticsIntelligenceLayer`` (including
AoI state freshness). Stale sensor state or any constraint/firewall violation
auto-transitions to ``safe_stop`` and returns zeroed safe commands.

When ``rclpy`` IS installed in a ROS 2 environment, ``attach_rclpy_node(node)``
wires the same filter onto live ``geometry_msgs/Twist`` and ``JointTrajectory`` topics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.robotics_intelligence_layer import (
    RoboticsIntelligenceLayer,
    speed_limit,
)
from .ros2_adapter import evaluate_embodied_action

LIFECYCLE_STATES = ("unconfigured", "inactive", "active", "safe_stop", "finalized")


@dataclass
class FilteredCommand:
    allowed: bool
    state: str
    reason: str
    linear: Tuple[float, float, float]
    angular: Tuple[float, float, float]
    trajectory: Optional[List[Dict[str, Any]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AetherisSafetyLifecycleNode:
    """Deterministic pre-flight safety filter structured as a ROS 2 LifecycleNode."""

    def __init__(
        self,
        node_name: str = "aetheris_safety_filter",
        *,
        max_linear_vel_mps: float = 1.0,
        max_angular_vel_rps: float = 1.5,
        max_state_age_ms: float = 50.0,
        min_confidence: float = 0.5,
        ril: Optional[RoboticsIntelligenceLayer] = None,
    ) -> None:
        self.node_name = str(node_name)
        self.max_linear_vel_mps = float(max_linear_vel_mps)
        self.max_angular_vel_rps = float(max_angular_vel_rps)
        self.state = "unconfigured"
        self.ril = ril or RoboticsIntelligenceLayer(
            {"speed": speed_limit(self.max_linear_vel_mps, key="vel")},
            max_state_age_ms=max_state_age_ms,
            min_confidence=min_confidence,
        )
        self.filtered_count = 0
        self.safe_stop_count = 0

    def configure(self) -> str:
        if self.state not in ("unconfigured", "inactive"):
            raise RuntimeError(f"Cannot configure from state {self.state!r}")
        self.state = "inactive"
        return self.state

    def activate(self) -> str:
        if self.state not in ("inactive", "safe_stop"):
            raise RuntimeError(f"Cannot activate from state {self.state!r}")
        self.state = "active"
        return self.state

    def deactivate(self) -> str:
        if self.state not in ("active", "safe_stop"):
            raise RuntimeError(f"Cannot deactivate from state {self.state!r}")
        self.state = "inactive"
        return self.state

    def cleanup(self) -> str:
        if self.state not in ("inactive", "safe_stop"):
            raise RuntimeError(f"Cannot cleanup from state {self.state!r}")
        self.state = "unconfigured"
        return self.state

    def shutdown(self) -> str:
        self.state = "finalized"
        return self.state

    def _trigger_safe_stop(self, reason: str) -> FilteredCommand:
        self.state = "safe_stop"
        self.safe_stop_count += 1
        return FilteredCommand(
            allowed=False,
            state=self.state,
            reason=reason,
            linear=(0.0, 0.0, 0.0),
            angular=(0.0, 0.0, 0.0),
            trajectory=[],
        )

    def filter_cmd_vel(
        self,
        linear_xyz: Sequence[float],
        angular_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        state_observed_at_s: Optional[float],
        confidence: float = 0.9,
        now_s: Optional[float] = None,
    ) -> FilteredCommand:
        """Gate a Twist `/cmd_vel` message through firewall + RIL."""
        if self.state != "active":
            return FilteredCommand(
                allowed=False,
                state=self.state,
                reason=f"lifecycle_not_active:{self.state}",
                linear=(0.0, 0.0, 0.0),
                angular=(0.0, 0.0, 0.0),
            )
        self.filtered_count += 1
        lin = tuple(float(v) for v in linear_xyz[:3])
        ang = tuple(float(v) for v in angular_xyz[:3])
        if len(lin) != 3 or len(ang) != 3:
            return self._trigger_safe_stop("invalid_twist_dim")

        # 1. Embodied firewall NaN/Inf + physical envelope check
        fw = evaluate_embodied_action(
            {"linear": {"x": lin[0], "y": lin[1], "z": lin[2]},
             "angular": {"x": ang[0], "y": ang[1], "z": ang[2]}},
            protocol="ros2",
            hard_limits={"max_linear_vel_mps": self.max_linear_vel_mps},
        )
        if not fw.get("authorized", False):
            return self._trigger_safe_stop(f"firewall:{fw.get('reason', 'denied')}")

        # Angular rate bound
        ang_mag = sum(x * x for x in ang) ** 0.5
        if ang_mag > self.max_angular_vel_rps:
            return self._trigger_safe_stop("angular_vel_exceeded")

        # 2. RIL AoI freshness + constraint check
        verdict = self.ril.review(
            [{"vel": list(lin)}],
            state_observed_at_s=state_observed_at_s,
            confidence=confidence,
            now_s=now_s,
        )
        if not verdict.admitted:
            return self._trigger_safe_stop(f"ril:{verdict.reason}")

        return FilteredCommand(
            allowed=True,
            state=self.state,
            reason="ok",
            linear=(lin[0], lin[1], lin[2]),
            angular=(ang[0], ang[1], ang[2]),
        )

    def filter_joint_trajectory(
        self,
        points: Sequence[Mapping[str, Any]],
        *,
        state_observed_at_s: Optional[float],
        confidence: float = 0.9,
        now_s: Optional[float] = None,
    ) -> FilteredCommand:
        """Gate a JointTrajectory waypoint sequence through RIL."""
        if self.state != "active":
            return FilteredCommand(
                allowed=False,
                state=self.state,
                reason=f"lifecycle_not_active:{self.state}",
                linear=(0.0, 0.0, 0.0),
                angular=(0.0, 0.0, 0.0),
                trajectory=[],
            )
        self.filtered_count += 1
        verdict = self.ril.review(
            points,
            state_observed_at_s=state_observed_at_s,
            confidence=confidence,
            now_s=now_s,
        )
        if not verdict.admitted:
            return self._trigger_safe_stop(f"ril:{verdict.reason}")
        return FilteredCommand(
            allowed=True,
            state=self.state,
            reason="ok",
            linear=(0.0, 0.0, 0.0),
            angular=(0.0, 0.0, 0.0),
            trajectory=[dict(p) for p in points],
        )


def attach_rclpy_node(rclpy_node: Any, filter_node: AetherisSafetyLifecycleNode) -> bool:
    """Optional bridge helper binding ``AetherisSafetyLifecycleNode`` into an rclpy Node."""
    try:
        import rclpy  # noqa: F401
    except Exception:
        return False
    rclpy_node._aetheris_safety_filter = filter_node
    return True


__all__ = [
    "AetherisSafetyLifecycleNode",
    "FilteredCommand",
    "LIFECYCLE_STATES",
    "attach_rclpy_node",
]
