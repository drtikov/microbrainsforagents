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
    joint_command: Optional[Dict[str, Any]] = None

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

    def filter_joint_command(
        self,
        positions: Sequence[float],
        *,
        velocities: Optional[Sequence[float]] = None,
        efforts: Optional[Sequence[float]] = None,
        names: Optional[Sequence[str]] = None,
        q_min: Optional[Sequence[float]] = None,
        q_max: Optional[Sequence[float]] = None,
        state_observed_at_s: Optional[float] = None,
        confidence: float = 0.9,
        now_s: Optional[float] = None,
    ) -> FilteredCommand:
        """Gate an Isaac Sim / ROS 2 ``sensor_msgs/JointState`` `/joint_command` message."""
        if self.state != "active":
            return FilteredCommand(
                allowed=False,
                state=self.state,
                reason=f"lifecycle_not_active:{self.state}",
                linear=(0.0, 0.0, 0.0),
                angular=(0.0, 0.0, 0.0),
                joint_command={"names": list(names or ()), "positions": []},
            )
        self.filtered_count += 1
        q_vals = [float(x) for x in positions]
        fw = evaluate_embodied_action(
            {"positions": q_vals, "velocities": list(velocities) if velocities is not None else [], "efforts": list(efforts) if efforts is not None else []},
            protocol="isaac",
        )
        if not fw.get("authorized", False):
            return self._trigger_safe_stop(f"firewall:{fw.get('reason', 'denied')}")
        if q_min is not None and q_max is not None and len(q_min) == len(q_vals) and len(q_max) == len(q_vals):
            q_vals = [min(max(q_vals[i], float(q_min[i])), float(q_max[i])) for i in range(len(q_vals))]
        vel_list = [float(v) for v in velocities] if velocities is not None else [0.0]
        verdict = self.ril.review(
            [{"q": q_vals, "vel": vel_list}],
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
            joint_command={
                "names": list(names or ()),
                "positions": q_vals,
                "velocities": [float(v) for v in velocities] if velocities is not None else None,
                "efforts": [float(e) for e in efforts] if efforts is not None else None,
            },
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


def attach_rclpy_node(
    rclpy_node: Any,
    filter_node: AetherisSafetyLifecycleNode,
    *,
    cmd_vel_in: str = "/cmd_vel_raw",
    cmd_vel_out: str = "/cmd_vel",
    traj_in: str = "/joint_trajectory_raw",
    traj_out: str = "/joint_trajectory",
    odom_topic: str = "/odom",
    joint_states_topic: Optional[str] = None,
    joint_cmd_in: Optional[str] = None,
    joint_cmd_out: Optional[str] = None,
    q_min: Optional[Sequence[float]] = None,
    q_max: Optional[Sequence[float]] = None,
    require_rclpy_import: bool = True,
    now_fn: Optional[Any] = None,
) -> bool:
    """Bind ``AetherisSafetyLifecycleNode`` into an rclpy (or compatible duck-typed) Node."""
    import time

    if require_rclpy_import:
        try:
            import rclpy  # noqa: F401
        except Exception:
            return False

    clock_fn = now_fn or time.monotonic
    state_rx: Dict[str, Optional[float]] = {"last_odom_s": None}

    rclpy_node._aetheris_safety_filter = filter_node
    if hasattr(rclpy_node, "create_publisher") and hasattr(rclpy_node, "create_subscription"):
        pub_cmd = rclpy_node.create_publisher(Any, cmd_vel_out, 10)
        pub_traj = rclpy_node.create_publisher(Any, traj_out, 10)

        def _on_odom(_msg: Any) -> None:
            state_rx["last_odom_s"] = float(clock_fn())

        def _on_cmd_vel(msg: Any) -> FilteredCommand:
            now_val = float(clock_fn())
            obs_s = state_rx["last_odom_s"] if state_rx["last_odom_s"] is not None else now_val
            lin = getattr(msg, "linear", None)
            ang = getattr(msg, "angular", None)
            lin_xyz = (
                (float(getattr(lin, "x", 0.0)), float(getattr(lin, "y", 0.0)), float(getattr(lin, "z", 0.0)))
                if lin is not None
                else tuple(msg.get("linear", (0.0, 0.0, 0.0))) if isinstance(msg, Mapping) else (0.0, 0.0, 0.0)
            )
            ang_xyz = (
                (float(getattr(ang, "x", 0.0)), float(getattr(ang, "y", 0.0)), float(getattr(ang, "z", 0.0)))
                if ang is not None
                else tuple(msg.get("angular", (0.0, 0.0, 0.0))) if isinstance(msg, Mapping) else (0.0, 0.0, 0.0)
            )
            fc = filter_node.filter_cmd_vel(lin_xyz, ang_xyz, state_observed_at_s=obs_s, now_s=now_val)
            pub_cmd.publish({"linear": fc.linear, "angular": fc.angular, "allowed": fc.allowed, "reason": fc.reason})
            return fc

        def _on_traj(msg: Any) -> FilteredCommand:
            now_val = float(clock_fn())
            obs_s = state_rx["last_odom_s"] if state_rx["last_odom_s"] is not None else now_val
            pts = getattr(msg, "points", None) if not isinstance(msg, Mapping) else msg.get("points", [])
            norm_pts = [dict(p) if isinstance(p, Mapping) else {"q": list(getattr(p, "positions", []))} for p in (pts or [])]
            fc = filter_node.filter_joint_trajectory(norm_pts, state_observed_at_s=obs_s, now_s=now_val)
            pub_traj.publish({"points": fc.trajectory or [], "allowed": fc.allowed, "reason": fc.reason})
            return fc

        rclpy_node.create_subscription(Any, odom_topic, _on_odom, 10)
        rclpy_node.create_subscription(Any, cmd_vel_in, _on_cmd_vel, 10)
        rclpy_node.create_subscription(Any, traj_in, _on_traj, 10)
        rclpy_node._aetheris_callbacks = {
            "on_odom": _on_odom,
            "on_cmd_vel": _on_cmd_vel,
            "on_traj": _on_traj,
        }
        if joint_cmd_in and joint_cmd_out:
            pub_jcmd = rclpy_node.create_publisher(Any, joint_cmd_out, 10)
            if joint_states_topic:
                def _on_jstate(_msg: Any) -> None:
                    state_rx["last_odom_s"] = float(clock_fn())
                rclpy_node.create_subscription(Any, joint_states_topic, _on_jstate, 10)
                rclpy_node._aetheris_callbacks["on_joint_states"] = _on_jstate

            def _on_jcmd(msg: Any) -> FilteredCommand:
                now_val = float(clock_fn())
                obs_s = state_rx["last_odom_s"] if state_rx["last_odom_s"] is not None else now_val
                pos = msg.get("position", msg.get("positions", ())) if isinstance(msg, Mapping) else getattr(msg, "position", ())
                vel = msg.get("velocity", msg.get("velocities", None)) if isinstance(msg, Mapping) else getattr(msg, "velocity", None)
                eff = msg.get("effort", msg.get("efforts", None)) if isinstance(msg, Mapping) else getattr(msg, "effort", None)
                names = msg.get("name", None) if isinstance(msg, Mapping) else getattr(msg, "name", None)
                fc = filter_node.filter_joint_command(
                    list(pos or ()),
                    velocities=vel,
                    efforts=eff,
                    names=names,
                    q_min=q_min,
                    q_max=q_max,
                    state_observed_at_s=obs_s,
                    now_s=now_val,
                )
                pub_jcmd.publish({"command": fc.joint_command, "allowed": fc.allowed, "reason": fc.reason})
                return fc

            rclpy_node.create_subscription(Any, joint_cmd_in, _on_jcmd, 10)
            rclpy_node._aetheris_callbacks["on_joint_command"] = _on_jcmd
    return True


__all__ = [
    "AetherisSafetyLifecycleNode",
    "FilteredCommand",
    "LIFECYCLE_STATES",
    "attach_rclpy_node",
]
