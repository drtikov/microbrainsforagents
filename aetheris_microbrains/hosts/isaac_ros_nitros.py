"""NVIDIA Isaac ROS 3.x / NITROS Composable Graph Verifier & Launch Generator (pure stdlib).

Validates zero-copy NITROS ``ComposableNodeContainer`` pipelines combining
``nvblox``, ``cumotion``, and ``aetheris_safety_controller`` so no unshielded
planner/VLA topic can bypass the safety controller and reach physical actuators.

Verification Scope:
    Pure-stdlib static graph auditor and ROS 2 launch generator. Full ``colcon build``
    against ``rclcpp_lifecycle``, Isaac ROS 3.x NITROS negotiated buffers, live
    ``nvblox``, and ``cuMotion`` execution remain ROS 2/GPU-environment-gated.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

ACTUATOR_TOPICS: Tuple[str, ...] = (
    "/joint_command",
    "/effort_controller/commands",
    "/position_controller/commands",
    "/cmd_vel",
)
SAFETY_NODE_NAMES = frozenset({"aetheris_safety_controller", "aetheris_safety_node"})
CONTROL_CRITICAL_TOPICS: Tuple[str, ...] = (*ACTUATOR_TOPICS, "/estop", "/emergency_stop")


def verify_isaac_ros_nitros_graph(
    graph: Mapping[str, Any],
    *,
    actuator_topics: Sequence[str] = ACTUATOR_TOPICS,
    require_nitros: bool = True,
) -> Dict[str, Any]:
    """Audit an Isaac ROS 3.x composable node graph for NITROS, QoS, and bypass safety."""
    errors: List[str] = []
    warnings: List[str] = []

    container = graph.get("composable_container")
    if not isinstance(container, Mapping):
        return {
            "schema": "aetheris-isaac-ros-nitros-audit/v1",
            "ok": False,
            "errors": ["missing_composable_container"],
            "warnings": [],
        }

    if not bool(container.get("use_intra_process_comms", False)):
        errors.append("intra_process_comms_disabled")

    nodes = list(container.get("nodes") or ())
    if not nodes:
        errors.append("empty_composable_nodes")

    act_set = {str(t).strip() for t in actuator_topics}
    crit_set = {*act_set, "/estop", "/emergency_stop"}
    seen_safety = False
    actuator_publishers: Dict[str, List[str]] = {}

    for node in nodes:
        if not isinstance(node, Mapping):
            errors.append("invalid_node_entry")
            continue
        name = str(node.get("name") or "").strip()
        plugin = str(node.get("plugin") or "").strip()
        is_safety = name in SAFETY_NODE_NAMES or "aetheris_safety_controller" in plugin.lower()
        if is_safety:
            seen_safety = True

        if require_nitros and any(k in name.lower() or k in plugin.lower() for k in ("nvblox", "cumotion")):
            if not bool(node.get("nitros_enabled", False)):
                errors.append(f"nitros_not_enabled:{name}")

        for pub in list(node.get("publishers") or ()):
            if not isinstance(pub, Mapping):
                continue
            topic = str(pub.get("topic") or "").strip()
            reliability = str(pub.get("qos_reliability") or "").strip().upper()
            deadline_ms = pub.get("qos_deadline_ms")

            if topic in act_set:
                actuator_publishers.setdefault(topic, []).append(name)
                if not is_safety:
                    errors.append(f"unshielded_actuator_bypass:{name}->{topic}")

            if topic in crit_set and reliability != "RELIABLE":
                errors.append(f"non_reliable_qos_on_critical_topic:{name}:{topic}:{reliability or 'unset'}")
            elif topic not in crit_set and reliability in ("BEST_EFFORT", "SENSOR_DATA"):
                if deadline_ms is None or float(deadline_ms) <= 0.0:
                    warnings.append(f"missing_sensor_deadline_ms:{name}:{topic}")

    if not seen_safety:
        errors.append("missing_aetheris_safety_controller_node")

    return {
        "schema": "aetheris-isaac-ros-nitros-audit/v1",
        "ok": not errors,
        "node_count": len(nodes),
        "actuator_publishers": actuator_publishers,
        "errors": errors,
        "warnings": warnings,
    }


def generate_nitros_safety_launch(
    robot: str = "unitree_g1_29dof",
    *,
    apfx_shm_path: str = "/dev/shm/aetheris_apfx",
    command_contract: str = "impedance_apfx_v3",
    deadline_ms: float = 20.0,
) -> Dict[str, Any]:
    """Generate a verified Isaac ROS 3.x composable graph descriptor and ROS 2 Python launch text."""
    graph: Dict[str, Any] = {
        "robot": str(robot),
        "composable_container": {
            "name": "aetheris_isaac_ros_container",
            "package": "rclcpp_components",
            "executable": "component_container_mt",
            "use_intra_process_comms": True,
            "nodes": [
                {
                    "name": "nvblox_node",
                    "plugin": "nvblox::NvbloxNode",
                    "nitros_enabled": True,
                    "publishers": [
                        {
                            "topic": "/nvblox_node/static_esdf_pointcloud",
                            "qos_reliability": "SENSOR_DATA",
                            "qos_deadline_ms": float(deadline_ms),
                        }
                    ],
                },
                {
                    "name": "cumotion_planner_node",
                    "plugin": "isaac_ros::cumotion::CuMotionNode",
                    "nitros_enabled": True,
                    "publishers": [
                        {
                            "topic": "/joint_command_raw",
                            "qos_reliability": "RELIABLE",
                            "qos_deadline_ms": float(deadline_ms),
                        }
                    ],
                },
                {
                    "name": "aetheris_safety_controller",
                    "plugin": "aetheris_safety_controller::AetherisSafetyController",
                    "nitros_enabled": True,
                    "parameters": {
                        "command_contract": command_contract,
                        "apfx_shm_path": apfx_shm_path,
                        "stop_damping": 2.0,
                    },
                    "publishers": [
                        {
                            "topic": "/joint_command",
                            "qos_reliability": "RELIABLE",
                            "qos_deadline_ms": 2.0,
                        }
                    ],
                },
            ],
        },
    }
    launch_py = f'''"""Auto-generated Isaac ROS 3.x NITROS + Aetheris Safety Controller launch file ({robot})."""
from launch import LaunchDescription
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    container = ComposableNodeContainer(
        name="aetheris_isaac_ros_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        composable_node_descriptions=[
            ComposableNode(
                package="nvblox_ros",
                plugin="nvblox::NvbloxNode",
                name="nvblox_node",
                extra_arguments=[{{"use_intra_process_comms": True}}],
            ),
            ComposableNode(
                package="isaac_ros_cumotion",
                plugin="isaac_ros::cumotion::CuMotionNode",
                name="cumotion_planner_node",
                remappings=[("/joint_command", "/joint_command_raw")],
                extra_arguments=[{{"use_intra_process_comms": True}}],
            ),
            ComposableNode(
                package="aetheris_safety_controller",
                plugin="aetheris_safety_controller::AetherisSafetyController",
                name="aetheris_safety_controller",
                parameters=[{{
                    "command_contract": "{command_contract}",
                    "apfx_shm_path": "{apfx_shm_path}",
                    "stop_damping": 2.0,
                }}],
                extra_arguments=[{{"use_intra_process_comms": True}}],
            ),
        ],
        output="screen",
    )
    return LaunchDescription([container])
'''
    audit = verify_isaac_ros_nitros_graph(graph)
    return {
        "graph": graph,
        "launch_py": launch_py,
        "audit": audit,
    }


__all__ = [
    "ACTUATOR_TOPICS",
    "generate_nitros_safety_launch",
    "verify_isaac_ros_nitros_graph",
]
