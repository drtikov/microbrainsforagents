"""NVIDIA Isaac (Isaac Lab, Isaac Sim, Isaac ROS & GR00T) Safety Adapter (pure stdlib).

Bridges Aetheris Microbrains' deterministic safety stack into the NVIDIA Isaac ecosystem
with zero mandatory external dependencies (does not require ``isaaclab``, ``omni.isaac``,
``torch``, ``numpy``, or ``rclpy`` at import time):

  1. ``ISAAC_ROBOT_PROFILES``: Canonical joint limits, velocity/torque bounds, PD gains,
     and safe nominal poses for Franka Emika Panda, Unitree Go2 / G1 (23 & 29 DoF) / B2 / Z1 / H1,
     UR5e, and ANYmal-D.
  2. ``NvbloxEsdfGrid`` & ``parse_nvblox_distance_slice``: Converts ``isaac_ros_nvblox``
     distance grids into trilinear ESDF queries and 1st-order CBF halfspaces (via native
     ``aetheris_rt_esdf_query`` cdylib when built, or pure-Python fallback).
  3. ``IsaacActionSafetyFilter``: Real-time action filter supporting single ``[dof]`` or
     batched ``[N, dof]`` lists, NumPy arrays, or PyTorch tensors (duck-typed via
     ``.detach().cpu().tolist()``) enforcing NaN/Inf rejection, AoI state freshness,
     slew-rate clamping, joint/velocity/torque limits, ESDF CBF halfspace projection / Simplex
     damping, and optional Seqlock ``SharedMemorySensorimotorBus`` supervision.
  4. ``IsaacLabActionWrapper`` & ``wrap_isaac_lab_env``: Gymnasium/duck-typed ``ActionWrapper``
     compatible with Isaac Lab ``ManagerBasedRLEnv`` and ``DirectRLEnv``.
  5. ``attach_isaac_ros2_bridge``: Subscribes to ``/joint_states`` and gates
     ``/joint_command_raw`` -> ``/joint_command`` (plus ``/cmd_vel_raw`` -> ``/cmd_vel``)
     using ``AetherisSafetyLifecycleNode`` and ``IsaacActionSafetyFilter``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import logging
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

_LOG = logging.getLogger(__name__)

from ..core.flight_recorder import FlightDataRecorder  # noqa: E402
from ..core.robotics_intelligence_layer import RoboticsIntelligenceLayer, joint_bounds_check  # noqa: E402
from ..core.rust_shim import find_aetheris_gate_cdylib  # noqa: E402
from ..core.state_freshness import verify_multisensor_freshness, verify_sensor_freshness  # noqa: E402


@dataclass(frozen=True)
class IsaacRobotProfile:
    """Canonical kinematic/dynamic envelope for an NVIDIA Isaac robot asset."""

    name: str
    n_dof: int
    joint_names: Tuple[str, ...]
    q_min: Tuple[float, ...]
    q_max: Tuple[float, ...]
    dq_max: Tuple[float, ...]
    tau_max: Tuple[float, ...]
    kp_default: Tuple[float, ...]
    kd_default: Tuple[float, ...]
    nominal_q: Tuple[float, ...]
    action_scale: float = 0.5
    max_linear_vel_mps: float = 1.5
    has_floating_base: bool = False


def _expand(val: Union[float, Sequence[float]], n: int) -> Tuple[float, ...]:
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        out = tuple(float(v) for v in val)
        if len(out) != n:
            raise ValueError(f"Expected {n} elements, got {len(out)}")
        return out
    return (float(val),) * n


def _build_isaac_profiles() -> Dict[str, IsaacRobotProfile]:
    # Franka Emika Panda (Isaac-Lift / Isaac-Reach / cuMotion reference)
    panda_names = tuple(f"panda_joint{i}" for i in range(1, 8))
    panda = IsaacRobotProfile(
        name="franka_emika_panda",
        n_dof=7,
        joint_names=panda_names,
        q_min=(-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973),
        q_max=(2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973),
        dq_max=(2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610),
        tau_max=(87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0),
        kp_default=(80.0, 80.0, 80.0, 80.0, 40.0, 40.0, 40.0),
        kd_default=(4.0, 4.0, 4.0, 4.0, 1.5, 1.5, 1.5),
        nominal_q=(0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854),
        action_scale=0.5,
        max_linear_vel_mps=1.2,
        has_floating_base=False,
    )

    # Unitree Go2 (Isaac-Velocity-Flat/Rough-Unitree-Go2)
    go2_legs = ("FL", "FR", "RL", "RR")
    go2_names = tuple(f"{leg}_{j}_joint" for leg in go2_legs for j in ("hip", "thigh", "calf"))
    go2 = IsaacRobotProfile(
        name="unitree_go2",
        n_dof=12,
        joint_names=go2_names,
        q_min=(-1.0472, -1.5708, -2.7227) * 4,
        q_max=(1.0472, 3.4907, -0.8378) * 4,
        dq_max=(30.1, 30.1, 15.7) * 4,
        tau_max=(23.7, 23.7, 45.43) * 4,
        kp_default=(25.0, 25.0, 25.0) * 4,
        kd_default=(2.0, 2.0, 2.0) * 4,
        nominal_q=(0.0, 0.8, -1.5) * 4,
        action_scale=0.25,
        max_linear_vel_mps=2.5,
        has_floating_base=True,
    )

    # Unitree B2 (12 DoF heavy quadruped)
    b2_names = tuple(f"{leg}_{j}_joint" for leg in go2_legs for j in ("hip", "thigh", "calf"))
    b2 = IsaacRobotProfile(
        name="unitree_b2",
        n_dof=12,
        joint_names=b2_names,
        q_min=(-0.87, -1.57, -2.82) * 4,
        q_max=(0.87, 3.49, -0.43) * 4,
        dq_max=(23.0, 23.0, 14.0) * 4,
        tau_max=(200.0, 200.0, 320.0) * 4,
        kp_default=(80.0, 80.0, 80.0) * 4,
        kd_default=(4.0, 4.0, 4.0) * 4,
        nominal_q=(0.0, 0.7, -1.4) * 4,
        action_scale=0.25,
        max_linear_vel_mps=3.0,
        has_floating_base=True,
    )

    # Unitree G1 23-DoF & 29-DoF (Isaac-Velocity-Rough-G1 / GR00T Humanoid)
    g1_23_names = tuple(
        [f"left_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        + [f"right_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        + ["waist_yaw_joint"]
        + [f"left_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]
        + [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]
    )
    g1_23 = IsaacRobotProfile(
        name="unitree_g1_23dof",
        n_dof=23,
        joint_names=g1_23_names,
        q_min=(
            -2.5307, -0.5236, -2.7576, -0.0873, -0.8727, -0.2618,
            -2.5307, -2.9671, -2.7576, -0.0873, -0.8727, -0.2618,
            -2.618,
            -3.0892, -1.5882, -2.618, -1.0472, -1.9722,
            -3.0892, -2.2515, -2.618, -1.0472, -1.9722,
        ),
        q_max=(
            2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
            2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
            2.618,
            2.6704, 2.2515, 2.618, 2.0944, 1.9722,
            2.6704, 1.5882, 2.618, 2.0944, 1.9722,
        ),
        dq_max=(32.0, 32.0, 32.0, 20.0, 37.0, 37.0) * 2 + (32.0,) + (37.0,) * 10,
        tau_max=(88.0, 88.0, 88.0, 88.0, 35.0, 35.0) * 2 + (88.0,) + (25.0, 25.0, 25.0, 25.0, 5.0) * 2,
        kp_default=(60.0,) * 12 + (50.0,) + (25.0,) * 10,
        kd_default=(4.0, 4.0, 4.0, 4.0, 2.0, 2.0) * 2 + (4.0,) + (2.0, 2.0, 2.0, 2.0, 1.0) * 2,
        nominal_q=(
            -0.15, 0.0, 0.0, 0.30, -0.15, 0.0,
            -0.15, 0.0, 0.0, 0.30, -0.15, 0.0,
            0.0,
            0.0, 0.15, 0.0, 0.25, 0.0,
            0.0, -0.15, 0.0, 0.25, 0.0,
        ),
        action_scale=0.5,
        max_linear_vel_mps=1.5,
        has_floating_base=True,
    )

    g1_29_names = tuple(
        [f"left_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        + [f"right_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
        + [f"left_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        + [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    )
    g1_29 = IsaacRobotProfile(
        name="unitree_g1_29dof",
        n_dof=29,
        joint_names=g1_29_names,
        q_min=(
            -2.5307, -0.5236, -2.7576, -0.0873, -0.8727, -0.2618,
            -2.5307, -2.9671, -2.7576, -0.0873, -0.8727, -0.2618,
            -2.618, -0.52, -0.52,
            -3.0892, -1.5882, -2.618, -1.0472, -1.9722, -1.6144, -1.6144,
            -3.0892, -2.2515, -2.618, -1.0472, -1.9722, -1.6144, -1.6144,
        ),
        q_max=(
            2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
            2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
            2.618, 0.52, 0.52,
            2.6704, 2.2515, 2.618, 2.0944, 1.9722, 1.6144, 1.6144,
            2.6704, 1.5882, 2.618, 2.0944, 1.9722, 1.6144, 1.6144,
        ),
        dq_max=(32.0, 32.0, 32.0, 20.0, 37.0, 37.0) * 2 + (32.0, 37.0, 37.0) + (37.0,) * 14,
        tau_max=(88.0, 88.0, 88.0, 88.0, 50.0, 50.0) * 2 + (88.0, 50.0, 50.0) + (25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0) * 2,
        kp_default=(60.0,) * 12 + (50.0, 40.0, 40.0) + (25.0,) * 14,
        kd_default=(4.0, 4.0, 4.0, 4.0, 2.0, 2.0) * 2 + (4.0, 2.0, 2.0) + (2.0, 2.0, 2.0, 2.0, 1.5, 1.0, 1.0) * 2,
        nominal_q=(
            -0.15, 0.0, 0.0, 0.30, -0.15, 0.0,
            -0.15, 0.0, 0.0, 0.30, -0.15, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.15, 0.0, 0.25, 0.0, 0.0, 0.0,
            0.0, -0.15, 0.0, 0.25, 0.0, 0.0, 0.0,
        ),
        action_scale=0.5,
        max_linear_vel_mps=1.5,
        has_floating_base=True,
    )

    # ANYbotics ANYmal-D (Isaac-Velocity-Rough-Anymal-D)
    anymal_names = tuple(f"{leg}_{j}" for leg in ("LF", "RF", "LH", "RH") for j in ("HAA", "HFE", "KFE"))
    anymal = IsaacRobotProfile(
        name="anymal_d",
        n_dof=12,
        joint_names=anymal_names,
        q_min=(-0.6, -2.5, -2.7) * 4,
        q_max=(0.6, 2.5, 2.7) * 4,
        dq_max=(12.0, 12.0, 12.0) * 4,
        tau_max=(80.0, 80.0, 80.0) * 4,
        kp_default=(80.0, 80.0, 80.0) * 4,
        kd_default=(2.0, 2.0, 2.0) * 4,
        nominal_q=(0.0, 0.4, -0.8) * 4,
        action_scale=0.5,
        max_linear_vel_mps=2.0,
        has_floating_base=True,
    )

    # Universal Robots UR5e / UR10e (6-DoF industrial arm)
    ur5e = IsaacRobotProfile(
        name="ur5e",
        n_dof=6,
        joint_names=("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"),
        q_min=(-6.2832,) * 6,
        q_max=(6.2832,) * 6,
        dq_max=(3.1416, 3.1416, 3.1416, 6.2832, 6.2832, 6.2832),
        tau_max=(150.0, 150.0, 150.0, 28.0, 28.0, 28.0),
        kp_default=(80.0, 80.0, 80.0, 40.0, 40.0, 40.0),
        kd_default=(4.0, 4.0, 4.0, 2.0, 2.0, 2.0),
        nominal_q=(0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0),
        action_scale=0.5,
        max_linear_vel_mps=1.5,
        has_floating_base=False,
    )

    # Unitree H1 19-DoF Humanoid
    h1_names = tuple(
        [f"left_{j}_joint" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
        + [f"right_{j}_joint" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
        + ["torso_joint"]
        + [f"left_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
        + [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
    )
    unitree_h1 = IsaacRobotProfile(
        name="unitree_h1",
        n_dof=19,
        joint_names=h1_names,
        q_min=(
            -0.43, -0.43, -3.14, -0.26, -0.87,
            -0.43, -0.43, -3.14, -0.26, -0.87,
            -2.35,
            -2.87, -0.34, -1.30, -1.25,
            -2.87, -3.11, -4.45, -1.25,
        ),
        q_max=(
            0.43, 0.43, 2.53, 2.05, 0.52,
            0.43, 0.43, 2.53, 2.05, 0.52,
            2.35,
            2.87, 3.11, 4.45, 2.61,
            2.87, 0.34, 1.30, 2.61,
        ),
        dq_max=(23.0,) * 10 + (23.0,) + (14.0,) * 8,
        tau_max=(200.0, 200.0, 200.0, 300.0, 40.0) * 2 + (200.0,) + (40.0, 40.0, 18.0, 18.0) * 2,
        kp_default=(150.0, 150.0, 150.0, 200.0, 40.0) * 2 + (150.0,) + (40.0,) * 8,
        kd_default=(4.0,) * 19,
        nominal_q=(0.0, 0.0, -0.2, 0.4, -0.2) * 2 + (0.0,) + (0.0, 0.2, 0.0, 0.3) + (0.0, -0.2, 0.0, 0.3),
        action_scale=0.25,
        max_linear_vel_mps=2.0,
        has_floating_base=True,
    )

    # Unitree H1-2 27-DoF Humanoid
    h1_2_names = tuple(
        [f"left_{j}_joint" for j in ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")]
        + [f"right_{j}_joint" for j in ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")]
        + ["torso_joint"]
        + [f"left_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        + [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    )
    unitree_h1_2 = IsaacRobotProfile(
        name="unitree_h1_2",
        n_dof=27,
        joint_names=h1_2_names,
        q_min=(-0.43, -3.14, -0.43, -0.26, -0.87, -0.26) * 2 + (-2.35,) + (-2.87, -0.34, -2.6, -1.25, -1.97, -1.61, -1.61) * 2,
        q_max=(0.43, 2.53, 0.43, 2.05, 0.52, 0.26) * 2 + (2.35,) + (2.87, 3.11, 2.6, 2.61, 1.97, 1.61, 1.61) * 2,
        dq_max=(23.0,) * 12 + (23.0,) + (20.0,) * 14,
        tau_max=(200.0, 200.0, 200.0, 300.0, 60.0, 40.0) * 2 + (200.0,) + (120.0, 120.0, 75.0, 75.0, 25.0, 25.0, 25.0) * 2,
        kp_default=(150.0,) * 13 + (60.0,) * 14,
        kd_default=(4.0,) * 27,
        nominal_q=(0.0, -0.2, 0.0, 0.4, -0.2, 0.0) * 2 + (0.0,) + (0.0,) * 14,
        action_scale=0.25,
        max_linear_vel_mps=2.2,
        has_floating_base=True,
    )

    # Unitree G1 29-DoF + Dual Dex3-1 Dexterous Hands (43-DoF GR00T / Mimic Humanoid)
    dex3_joints = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
    g1_dex3_names = (
        g1_29_names
        + tuple(f"left_hand_{j}_joint" for j in dex3_joints)
        + tuple(f"right_hand_{j}_joint" for j in dex3_joints)
    )
    dex_qmin = (-1.05, -0.72, 0.0, -1.57, -1.75, -1.57, -1.75) * 2
    dex_qmax = (1.05, 1.05, 1.75, 0.0, 0.0, 0.0, 0.0) * 2
    unitree_g1_dex3 = IsaacRobotProfile(
        name="unitree_g1_dex3",
        n_dof=43,
        joint_names=g1_dex3_names,
        q_min=g1_29.q_min + dex_qmin,
        q_max=g1_29.q_max + dex_qmax,
        dq_max=g1_29.dq_max + (10.0,) * 14,
        tau_max=g1_29.tau_max + (2.45,) * 14,
        kp_default=g1_29.kp_default + (8.0,) * 14,
        kd_default=g1_29.kd_default + (0.4,) * 14,
        nominal_q=g1_29.nominal_q + (0.0,) * 14,
        action_scale=0.5,
        max_linear_vel_mps=1.5,
        has_floating_base=True,
    )

    # Fourier GR-1 T2 32-DoF Humanoid (NVIDIA GR00T Reference)
    gr1_names = tuple(f"gr1_joint_{i}" for i in range(32))
    fourier_gr1_t2 = IsaacRobotProfile(
        name="fourier_gr1_t2",
        n_dof=32,
        joint_names=gr1_names,
        q_min=(-2.6,) * 32,
        q_max=(2.6,) * 32,
        dq_max=(18.0,) * 32,
        tau_max=(120.0,) * 12 + (80.0,) * 6 + (45.0,) * 14,
        kp_default=(100.0,) * 18 + (35.0,) * 14,
        kd_default=(4.0,) * 18 + (1.5,) * 14,
        nominal_q=(0.0,) * 32,
        action_scale=0.35,
        max_linear_vel_mps=1.5,
        has_floating_base=True,
    )

    # Franka Research 3 (FR3) 7-DoF Arm
    franka_fr3 = IsaacRobotProfile(
        name="franka_fr3",
        n_dof=7,
        joint_names=tuple(f"fr3_joint{i}" for i in range(1, 8)),
        q_min=(-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159),
        q_max=(2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159),
        dq_max=(2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26),
        tau_max=(87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0),
        kp_default=panda.kp_default,
        kd_default=panda.kd_default,
        nominal_q=panda.nominal_q,
        action_scale=0.5,
        max_linear_vel_mps=1.2,
        has_floating_base=False,
    )

    # NVIDIA Nova Carter Autonomous Mobile Robot (2-DoF Wheel Diff-Drive)
    nova_carter = IsaacRobotProfile(
        name="nova_carter",
        n_dof=2,
        joint_names=("joint_wheel_left", "joint_wheel_right"),
        q_min=(-1e6, -1e6),
        q_max=(1e6, 1e6),
        dq_max=(14.0, 14.0),
        tau_max=(25.0, 25.0),
        kp_default=(15.0, 15.0),
        kd_default=(1.0, 1.0),
        nominal_q=(0.0, 0.0),
        action_scale=1.0,
        max_linear_vel_mps=2.2,
        has_floating_base=True,
    )

    return {
        "franka_emika_panda": panda,
        "franka_panda": panda,
        "panda": panda,
        "franka_fr3": franka_fr3,
        "fr3": franka_fr3,
        "unitree_go2": go2,
        "go2": go2,
        "unitree_b2": b2,
        "b2": b2,
        "unitree_h1": unitree_h1,
        "h1": unitree_h1,
        "unitree_h1_2": unitree_h1_2,
        "h1_2": unitree_h1_2,
        "unitree_g1": g1_23,
        "unitree_g1_23dof": g1_23,
        "g1_23dof": g1_23,
        "g1": g1_23,
        "unitree_g1_29dof": g1_29,
        "g1_29dof": g1_29,
        "unitree_g1_dex3": unitree_g1_dex3,
        "g1_dex3": unitree_g1_dex3,
        "fourier_gr1_t2": fourier_gr1_t2,
        "fourier_gr1": fourier_gr1_t2,
        "gr1": fourier_gr1_t2,
        "anymal_d": anymal,
        "ur5e": ur5e,
        "nova_carter": nova_carter,
    }


def profile_from_isaac_articulation(
    articulation: Any,
    *,
    name: str = "custom_articulation",
    has_floating_base: bool = False,
) -> IsaacRobotProfile:
    """Build an ``IsaacRobotProfile`` dynamically from a live Isaac Lab ``Articulation`` object."""
    data = getattr(articulation, "data", articulation)
    raw_names = getattr(articulation, "joint_names", None) or getattr(data, "joint_names", ())
    joint_names = tuple(str(n) for n in raw_names)
    n_dof = len(joint_names)

    def _row_1d(attr_name: str, default_val: Union[float, Sequence[float]]) -> Tuple[float, ...]:
        raw = getattr(data, attr_name, None)
        if raw is None:
            return _expand(default_val, n_dof)
        if hasattr(raw, "detach"):
            raw = raw.detach()
        if hasattr(raw, "cpu"):
            raw = raw.cpu()
        seq = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        if seq and isinstance(seq[0], (list, tuple)):
            seq = seq[0]
        return tuple(float(v) for v in seq[:n_dof])

    pos_lim = getattr(data, "soft_joint_pos_limits", None)
    if pos_lim is not None:
        raw_pl = pos_lim.detach().cpu().tolist() if hasattr(pos_lim, "detach") else (pos_lim.tolist() if hasattr(pos_lim, "tolist") else list(pos_lim))
        if raw_pl and isinstance(raw_pl[0], (list, tuple)) and raw_pl[0] and isinstance(raw_pl[0][0], (list, tuple)):
            raw_pl = raw_pl[0]
        q_min = tuple(float(pair[0]) for pair in raw_pl[:n_dof])
        q_max = tuple(float(pair[1]) for pair in raw_pl[:n_dof])
    else:
        q_min = (-3.1416,) * n_dof
        q_max = (3.1416,) * n_dof

    return IsaacRobotProfile(
        name=str(name),
        n_dof=n_dof,
        joint_names=joint_names,
        q_min=q_min,
        q_max=q_max,
        dq_max=_row_1d("joint_vel_limits", 10.0),
        tau_max=_row_1d("effort_limits", 80.0),
        kp_default=_row_1d("default_joint_stiffness", 50.0),
        kd_default=_row_1d("default_joint_damping", 2.0),
        nominal_q=_row_1d("default_joint_pos", 0.0),
        has_floating_base=bool(has_floating_base),
    )


class JointOrderMapper:
    """Bijective joint-order permutation helper between PhysX/ROS2 messages and canonical profiles."""

    def __init__(self, source_names: Sequence[str], target_names: Sequence[str]) -> None:
        self.source_names = tuple(str(s) for s in source_names)
        self.target_names = tuple(str(s) for s in target_names)
        src_idx = {name: i for i, name in enumerate(self.source_names)}
        missing = [t for t in self.target_names if t not in src_idx]
        if missing:
            raise ValueError(f"Source joint names missing canonical joints: {missing}")
        self.to_target_idx: Tuple[int, ...] = tuple(src_idx[t] for t in self.target_names)
        inv = [0] * len(self.target_names)
        for t_i, s_i in enumerate(self.to_target_idx):
            if s_i < len(inv):
                inv[s_i] = t_i
        self.to_source_idx: Tuple[int, ...] = tuple(inv)

    def to_canonical(self, vec: Sequence[float]) -> List[float]:
        return [float(vec[i]) for i in self.to_target_idx]

    def from_canonical(self, vec: Sequence[float]) -> List[float]:
        return [float(vec[i]) for i in self.to_source_idx]


@dataclass(frozen=True)
class CumotionSphereSpec:
    """Single robot collision sphere parsed from an NVIDIA cuMotion `.xrdf` description."""

    link_name: str
    center_local: Tuple[float, float, float]
    radius_m: float


def parse_cumotion_xrdf(xrdf_input: Union[str, Mapping[str, Any]]) -> List[CumotionSphereSpec]:
    """Parse ``collision_spheres`` from a dict or `.xrdf` YAML text using pure Python stdlib."""
    spheres: List[CumotionSphereSpec] = []
    if isinstance(xrdf_input, Mapping):
        raw_cs = xrdf_input.get("collision_spheres") or {}
        if isinstance(raw_cs, Mapping):
            for link, entries in raw_cs.items():
                for item in (entries or ()):
                    c = item.get("center", (0.0, 0.0, 0.0))
                    r = float(item.get("radius", 0.05))
                    spheres.append(
                        CumotionSphereSpec(
                            link_name=str(link),
                            center_local=(float(c[0]), float(c[1]), float(c[2])),
                            radius_m=r,
                        )
                    )
        elif isinstance(raw_cs, Sequence):
            for block in raw_cs:
                if isinstance(block, Mapping):
                    for link, entries in block.items():
                        for item in (entries or ()):
                            c = item.get("center", (0.0, 0.0, 0.0))
                            r = float(item.get("radius", 0.05))
                            spheres.append(
                                CumotionSphereSpec(
                                    link_name=str(link),
                                    center_local=(float(c[0]), float(c[1]), float(c[2])),
                                    radius_m=r,
                                )
                            )
        return spheres

    # Lightweight line-based XRDF parser for `collision_spheres:` sections without PyYAML
    lines = str(xrdf_input or "").splitlines()
    in_cs = False
    cs_indent = -1
    cur_link = ""
    cur_center: Optional[Tuple[float, float, float]] = None
    cur_radius: Optional[float] = None

    def _flush() -> None:
        nonlocal cur_center, cur_radius
        if cur_link and cur_center is not None and cur_radius is not None:
            spheres.append(CumotionSphereSpec(cur_link, cur_center, cur_radius))
        cur_center = None
        cur_radius = None

    for raw_ln in lines:
        stripped = raw_ln.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        tok = stripped.strip()
        if tok == "collision_spheres:":
            in_cs = True
            cs_indent = indent
            continue
        if in_cs and indent <= cs_indent and not tok.startswith("-"):
            _flush()
            in_cs = False
            continue
        if not in_cs:
            continue
        if tok.startswith("-") and tok.endswith(":"):
            _flush()
            cur_link = tok[1:-1].strip()
        elif tok.endswith(":") and not tok.startswith("center") and not tok.startswith("radius"):
            _flush()
            cur_link = tok[:-1].strip()
        elif "center:" in tok:
            if tok.startswith("-"):
                _flush()
            after = tok.split("center:", 1)[1].strip().strip("[]")
            nums = [float(x.strip()) for x in after.split(",") if x.strip()]
            if len(nums) >= 3:
                cur_center = (nums[0], nums[1], nums[2])
        elif "radius:" in tok:
            after = tok.split("radius:", 1)[1].strip().rstrip("}")
            cur_radius = float(after)
            if cur_center is not None:
                _flush()
    _flush()
    return spheres


ISAAC_ROBOT_PROFILES: Dict[str, IsaacRobotProfile] = _build_isaac_profiles()


def get_isaac_robot_profile(robot_name: str) -> IsaacRobotProfile:
    """Resolve an Isaac robot profile by canonical or short alias name."""
    key = str(robot_name or "").strip().lower().replace("-", "_")
    if key in ISAAC_ROBOT_PROFILES:
        return ISAAC_ROBOT_PROFILES[key]
    canonical = sorted({p.name for p in ISAAC_ROBOT_PROFILES.values()})
    raise KeyError(f"Unknown Isaac robot profile {robot_name!r}; expected one of {canonical}")


# ---------------------------------------------------------------------------
# Tensor / Array Conversion Helpers (pure stdlib; duck-types PyTorch & NumPy)
# ---------------------------------------------------------------------------

def _contains_non_finite_nested(seq: Any) -> bool:
    if isinstance(seq, bool):
        return False
    if isinstance(seq, (int, float)):
        return not math.isfinite(float(seq))
    if isinstance(seq, (list, tuple)):
        return any(_contains_non_finite_nested(item) for item in seq)
    return False


def _to_host_rows(val: Any) -> Tuple[List[List[float]], bool, Optional[Any]]:
    """Convert `[dof]` or `[B, dof]` action/state (list, numpy ndarray, or torch.Tensor) to `List[List[float]]`.

    Returns `(rows, was_1d, original_obj)`.
    """
    raw = val
    if hasattr(val, "detach") and callable(val.detach):
        raw = val.detach()
    if hasattr(raw, "cpu") and callable(raw.cpu):
        raw = raw.cpu()
    if hasattr(raw, "tolist") and callable(raw.tolist):
        data = raw.tolist()
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        data = list(raw)
    else:
        raise TypeError(f"Expected sequence, ndarray, or tensor; got {type(val).__name__}")

    if not data:
        return [[]], True, val
    if isinstance(data[0], (list, tuple)):
        rows: List[List[float]] = []
        for row in data:
            rows.append([float(x) for x in row])
        return rows, False, val
    return [[float(x) for x in data]], True, val


def _restore_container(rows: List[List[float]], was_1d: bool, template: Any) -> Any:
    """Restore filtered rows into the same container family (torch.Tensor, numpy.ndarray, or list)."""
    payload: Any = rows[0] if was_1d else rows
    mod = getattr(type(template), "__module__", "")
    if mod.startswith("torch"):
        try:
            if hasattr(template, "new_tensor") and callable(template.new_tensor):
                return template.new_tensor(payload)
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None:
                return torch_mod.as_tensor(
                    payload,
                    dtype=getattr(template, "dtype", None),
                    device=getattr(template, "device", None),
                )
        except (TypeError, ValueError, RuntimeError, AttributeError) as exc:
            _LOG.debug("Optional torch container restore fallback: %s", exc)
    if mod.startswith("numpy") or hasattr(template, "__array_interface__"):
        try:
            np_mod = sys.modules.get("numpy")
            if np_mod is not None:
                return np_mod.asarray(payload, dtype=getattr(template, "dtype", None))
        except (TypeError, ValueError, RuntimeError, AttributeError) as exc:
            _LOG.debug("Optional numpy container restore fallback: %s", exc)
    if hasattr(template, "_clone_with_data") and callable(template._clone_with_data):
        return template._clone_with_data(payload)
    return payload


# ---------------------------------------------------------------------------
# Nvblox 3D ESDF Grid Adapter + Pure-Stdlib / Native Rust CBF Query
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NvbloxEsdfGrid:
    """Normalized 3D ESDF voxel grid matching `aetheris_rt_esdf_query` layout."""

    grid_flat: Tuple[float, ...]
    nx: int
    ny: int
    nz: int
    voxel_size: float
    origin: Tuple[float, float, float]


def parse_nvblox_distance_slice(msg: Any, *, layout: Optional[str] = None) -> NvbloxEsdfGrid:
    """Convert an `nvblox_msgs/DistanceMapSlice` object or dict into ``NvbloxEsdfGrid``."""
    if isinstance(msg, NvbloxEsdfGrid):
        return msg
    if isinstance(msg, Mapping):
        raw_data = msg.get("data", msg.get("grid_flat", ()))
        voxel_size = float(msg.get("voxel_size", msg.get("resolution", 0.05)))
        nx = int(msg.get("nx", msg.get("width", 1)))
        ny = int(msg.get("ny", msg.get("height", 1)))
        nz = int(msg.get("nz", msg.get("depth", 1)))
        orig_raw = msg.get("origin", (0.0, 0.0, 0.0))
        eff_layout = str(layout or msg.get("layout") or ("zyx" if ("width" in msg or "resolution" in msg) and "nx" not in msg else "xyz")).strip().lower()
    else:
        raw_data = getattr(msg, "data", ())
        voxel_size = float(getattr(msg, "voxel_size", getattr(msg, "resolution", 0.05)))
        nx = int(getattr(msg, "nx", getattr(msg, "width", 1)))
        ny = int(getattr(msg, "ny", getattr(msg, "height", 1)))
        nz = int(getattr(msg, "nz", getattr(msg, "depth", 1)))
        orig_raw = getattr(msg, "origin", (0.0, 0.0, 0.0))
        eff_layout = str(layout or getattr(msg, "layout", "zyx" if hasattr(msg, "width") else "xyz")).strip().lower()

    if hasattr(orig_raw, "x"):
        origin = (float(orig_raw.x), float(orig_raw.y), float(getattr(orig_raw, "z", 0.0)))
    elif isinstance(orig_raw, Mapping):
        origin = (float(orig_raw.get("x", 0.0)), float(orig_raw.get("y", 0.0)), float(orig_raw.get("z", 0.0)))
    else:
        seq = list(orig_raw)
        origin = (float(seq[0]), float(seq[1]), float(seq[2]) if len(seq) > 2 else 0.0)

    if hasattr(raw_data, "tolist") and callable(raw_data.tolist):
        flat_raw = [float(v) for v in raw_data.tolist()]
    else:
        flat_raw = [float(v) for v in raw_data]

    if nx <= 0 or ny <= 0 or nz <= 0 or voxel_size <= 0.0:
        raise ValueError("ESDF dimensions and voxel_size must be positive")
    if len(flat_raw) < nx * ny * nz:
        raise ValueError(f"ESDF buffer length {len(flat_raw)} < nx*ny*nz ({nx * ny * nz})")

    if eff_layout == "zyx":
        reordered = [0.0] * (nx * ny * nz)
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    reordered[(ix * ny + iy) * nz + iz] = flat_raw[(iz * ny + iy) * nx + ix]
        flat = tuple(reordered)
    else:
        flat = tuple(flat_raw[: nx * ny * nz])

    return NvbloxEsdfGrid(
        grid_flat=flat,
        nx=nx,
        ny=ny,
        nz=nz,
        voxel_size=voxel_size,
        origin=origin,
    )


def _trilinear_esdf_python(esdf: NvbloxEsdfGrid, point: Sequence[float]) -> Dict[str, Any]:
    """Pure-stdlib trilinear ESDF distance & finite-difference unit gradient (matches perception_3d.rs)."""
    px, py, pz = float(point[0]), float(point[1]), float(point[2])
    ox, oy, oz = esdf.origin
    vs = esdf.voxel_size
    rel_x = (px - ox) / vs
    rel_y = (py - oy) / vs
    rel_z = (pz - oz) / vs
    if (
        not (math.isfinite(rel_x) and math.isfinite(rel_y) and math.isfinite(rel_z))
        or rel_x < 0.0 or rel_y < 0.0 or rel_z < 0.0
        or rel_x > float(esdf.nx) or rel_y > float(esdf.ny) or rel_z > float(esdf.nz)
    ):
        return {"distance": 0.0, "gradient": [0.0, 0.0, 1.0], "in_bounds": False}

    def _axis_idx(u: float, n: int) -> Tuple[int, int, float]:
        if n <= 1:
            return 0, 0, 0.0
        u_c = min(max(u, 0.0), float(n - 1))
        i0 = min(max(int(math.floor(u_c)), 0), n - 2)
        t = min(max(u_c - float(i0), 0.0), 1.0)
        return i0, i0 + 1, t

    def _sample(sx: float, sy: float, sz: float) -> float:
        ux = min(max((sx - ox) / vs - 0.5, 0.0), float(esdf.nx - 1))
        uy = min(max((sy - oy) / vs - 0.5, 0.0), float(esdf.ny - 1))
        uz = min(max((sz - oz) / vs - 0.5, 0.0), float(esdf.nz - 1))
        ix0, ix1, tx = _axis_idx(ux, esdf.nx)
        iy0, iy1, ty = _axis_idx(uy, esdf.ny)
        iz0, iz1, tz = _axis_idx(uz, esdf.nz)

        def _at(ix: int, iy: int, iz: int) -> float:
            return esdf.grid_flat[(ix * esdf.ny + iy) * esdf.nz + iz]

        c000, c100 = _at(ix0, iy0, iz0), _at(ix1, iy0, iz0)
        c010, c110 = _at(ix0, iy1, iz0), _at(ix1, iy1, iz0)
        c001, c101 = _at(ix0, iy0, iz1), _at(ix1, iy0, iz1)
        c011, c111 = _at(ix0, iy1, iz1), _at(ix1, iy1, iz1)
        wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
        return (
            c000 * wx0 * wy0 * wz0
            + c100 * tx * wy0 * wz0
            + c010 * wx0 * ty * wz0
            + c110 * tx * ty * wz0
            + c001 * wx0 * wy0 * tz
            + c101 * tx * wy0 * tz
            + c011 * wx0 * ty * tz
            + c111 * tx * ty * tz
        )

    dist = _sample(px, py, pz)
    eps = 0.25 * vs
    min_c = (ox + 0.5 * vs, oy + 0.5 * vs, oz + 0.5 * vs)
    max_c = (ox + (esdf.nx - 0.5) * vs, oy + (esdf.ny - 0.5) * vs, oz + (esdf.nz - 0.5) * vs)
    clamped = [
        min(max(px, min_c[0]), max_c[0]),
        min(max(py, min_c[1]), max_c[1]),
        min(max(pz, min_c[2]), max_c[2]),
    ]
    raw_grad = [0.0, 0.0, 0.0]
    for axis in range(3):
        p_plus = list(clamped)
        p_minus = list(clamped)
        p_plus[axis] = min(max(p_plus[axis] + eps, min_c[axis]), max_c[axis])
        p_minus[axis] = min(max(p_minus[axis] - eps, min_c[axis]), max_c[axis])
        span = p_plus[axis] - p_minus[axis]
        if span > 1e-12:
            raw_grad[axis] = (_sample(*p_plus) - _sample(*p_minus)) / span

    gn = math.sqrt(sum(g * g for g in raw_grad))
    if gn > 1e-12 and math.isfinite(gn):
        grad = [g / gn for g in raw_grad]
    else:
        grad = [0.0, 0.0, 1.0]
    return {"distance": dist, "gradient": grad, "in_bounds": True}


def _project_halfspace_python(
    u_nom: Sequence[float],
    a_rows: Sequence[Sequence[float]],
    b_vec: Sequence[float],
    u_min: Optional[Sequence[float]],
    u_max: Optional[Sequence[float]],
    q_dot: Sequence[float],
    kd: float = 2.0,
    max_iters: int = 100,
) -> Dict[str, Any]:
    """Pure-stdlib Dykstra cyclic projection with Simplex braking fallback matching rt_cbf.rs."""
    dim = len(u_nom)
    x = [float(v) for v in u_nom]
    if u_min is not None and u_max is not None:
        for i in range(dim):
            x[i] = min(max(x[i], float(u_min[i])), float(u_max[i]))

    m = len(a_rows)
    if m > 0:
        # Simple cyclic Dykstra increments over box + m halfspaces
        p_box = [0.0] * dim
        p_hs = [[0.0] * dim for _ in range(m)]
        for _ in range(max_iters):
            max_move = 0.0
            for j in range(m):
                a = a_rows[j]
                b = float(b_vec[j])
                norm_sq = sum(float(ai) * float(ai) for ai in a)
                if norm_sq <= 1e-18:
                    continue
                y = [x[i] + p_hs[j][i] for i in range(dim)]
                dot = sum(float(a[i]) * y[i] for i in range(dim))
                if dot < b:
                    step = (b - dot) / norm_sq
                    x_new = [y[i] + step * float(a[i]) for i in range(dim)]
                else:
                    x_new = y
                for i in range(dim):
                    p_hs[j][i] = y[i] - x_new[i]
                    max_move = max(max_move, abs(x_new[i] - x[i]))
                x = x_new
            if u_min is not None and u_max is not None:
                y_box = [x[i] + p_box[i] for i in range(dim)]
                x_new = [min(max(y_box[i], float(u_min[i])), float(u_max[i])) for i in range(dim)]
                for i in range(dim):
                    p_box[i] = y_box[i] - x_new[i]
                    max_move = max(max_move, abs(x_new[i] - x[i]))
                x = x_new
            if max_move <= 1e-9:
                break

    slacks = [sum(float(a_rows[j][i]) * x[i] for i in range(dim)) - float(b_vec[j]) for j in range(m)]
    min_slack = min(slacks) if slacks else 0.0
    if m > 0 and min_slack < -1e-5:
        brake = [-float(kd) * float(q_dot[i]) for i in range(dim)]
        if u_min is not None and u_max is not None:
            brake = [min(max(brake[i], float(u_min[i])), float(u_max[i])) for i in range(dim)]
        return {
            "status": "simplex_braking_engaged",
            "verified_safe": False,
            "backup_engaged": True,
            "u_filtered": brake,
            "min_barrier_slack": min_slack,
        }
    return {
        "status": "safe",
        "verified_safe": True,
        "backup_engaged": False,
        "u_filtered": x,
        "min_barrier_slack": min_slack,
    }


# ---------------------------------------------------------------------------
# Main Safety Filter + Isaac Lab / Isaac Sim ROS 2 Wrappers
# ---------------------------------------------------------------------------

@dataclass
class IsaacStepVerdict:
    """Structured safety verdict emitted for each Isaac control step."""

    allowed: bool
    status: str
    reason: str
    safe_action: Any
    modified: bool = False
    min_slack: float = 0.0
    esdf_distance_m: Optional[float] = None
    used_native_rust: bool = False
    latency_ms: float = 0.0
    degraded_sensors: Tuple[str, ...] = ()
    fresh_sensors: Tuple[str, ...] = ()
    stale_env_indices: Tuple[int, ...] = ()
    stale_env_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_PROPRIOCEPTIVE_SENSOR_KEYS = frozenset(
    ("proprio", "proprioceptive", "joint_states", "jointstate", "imu", "encoder", "odom", "lowstate")
)
_ESDF_RANGE_SENSOR_KEYS = frozenset(("lidar", "esdf", "nvblox", "pointcloud", "depth", "rgbd"))


def _is_batched_ts_input(raw: Any) -> bool:
    if raw is None or isinstance(raw, (int, float, bool, str, bytes, Mapping)):
        return False
    mod = getattr(type(raw), "__module__", "")
    if mod.startswith("torch"):
        return len(getattr(raw, "shape", ())) >= 1
    if hasattr(raw, "shape") and len(getattr(raw, "shape", ())) == 0:
        return False
    return hasattr(raw, "__len__")


def _scalar_float_or_none(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return float("nan")
    try:
        if hasattr(raw, "item"):
            raw = raw.item()
        return float(raw)
    except (TypeError, ValueError):
        return float("nan")


def _extract_host_ts_series(raw: Any, n_envs: int, default_scalar: Optional[float]) -> Tuple[bool, List[Optional[float]]]:
    if raw is None:
        return (True, [default_scalar] * n_envs)
    if not _is_batched_ts_input(raw):
        s = _scalar_float_or_none(raw)
        return (True, [s] * n_envs)
    if hasattr(raw, "detach") and hasattr(raw, "cpu") and hasattr(raw, "tolist"):
        seq = raw.detach().cpu().tolist()
    elif hasattr(raw, "tolist"):
        seq = raw.tolist()
    else:
        seq = list(raw)
    flat: List[Any] = []
    for item in seq:
        if isinstance(item, (list, tuple)):
            flat.extend(item)
        else:
            flat.append(item)
    if len(flat) == n_envs:
        return (True, [_scalar_float_or_none(x) for x in flat])
    if len(flat) == 1:
        s = _scalar_float_or_none(flat[0])
        return (True, [s] * n_envs)
    return (False, [])


def _torch_ts_1d_64(torch_mod: Any, raw: Any, n_envs: int, dev: Any, default_scalar: Optional[float]) -> Tuple[bool, Any]:
    if raw is None:
        fill_v = float(default_scalar) if default_scalar is not None else float("nan")
        return (True, torch_mod.full((n_envs,), fill_v, dtype=torch_mod.float64, device=dev))
    mod = getattr(type(raw), "__module__", "")
    if mod.startswith("torch"):
        t = raw.detach().to(device=dev, dtype=torch_mod.float64)
        if len(t.shape) == 0:
            return (True, t.expand(n_envs))
        t = t.reshape(-1)
        if int(t.shape[0]) == n_envs:
            return (True, t)
        if int(t.shape[0]) == 1:
            return (True, t.expand(n_envs))
        return (False, None)
    if _is_batched_ts_input(raw):
        ok_s, host_vals = _extract_host_ts_series(raw, n_envs, default_scalar)
        if not ok_s:
            return (False, None)
        cleaned = [float("nan") if v is None else float(v) for v in host_vals]
        return (True, torch_mod.tensor(cleaned, dtype=torch_mod.float64, device=dev))
    s = _scalar_float_or_none(raw)
    fill_v = float("nan") if s is None else float(s)
    return (True, torch_mod.full((n_envs,), fill_v, dtype=torch_mod.float64, device=dev))


class IsaacActionSafetyFilter:
    """Real-time safety shield for NVIDIA Isaac Lab, Isaac Sim, GR00T, and Isaac ROS."""

    def __init__(
        self,
        robot: Union[str, IsaacRobotProfile] = "franka_emika_panda",
        *,
        max_action_delta: Optional[float] = 0.35,
        action_min: Optional[Union[float, Sequence[float]]] = None,
        action_max: Optional[Union[float, Sequence[float]]] = None,
        control_mode: str = "joint_pos",
        enforce_pd_torque_bounds: bool = False,
        max_state_age_ms: float = 50.0,
        min_confidence: float = 0.5,
        min_esdf_clearance_m: float = 0.12,
        cbf_alpha: float = 4.0,
        simplex_kd: float = 2.0,
        use_native_rust: bool = True,
        ril: Optional[RoboticsIntelligenceLayer] = None,
        recorder: Optional[FlightDataRecorder] = None,
        shm_bus: Optional[Any] = None,
        required_sensors: Optional[Sequence[str]] = None,
        sensor_max_age_ms: Optional[Mapping[str, float]] = None,
        allow_degraded_sensors: bool = True,
        min_sensor_quorum: Optional[int] = None,
        per_env_aoi_hold: bool = True,
    ) -> None:
        self.profile = get_isaac_robot_profile(robot) if isinstance(robot, str) else robot
        self.n_dof = int(self.profile.n_dof)
        self.control_mode = str(control_mode or "joint_pos").strip().lower()
        self.enforce_pd_torque_bounds = bool(enforce_pd_torque_bounds)
        self.max_action_delta = float(max_action_delta) if max_action_delta is not None else None
        self.action_min = (
            _expand(action_min, self.n_dof) if action_min is not None else self.profile.q_min
        )
        self.action_max = (
            _expand(action_max, self.n_dof) if action_max is not None else self.profile.q_max
        )
        self.max_state_age_ms = float(max_state_age_ms)
        self.min_confidence = float(min_confidence)
        self.min_esdf_clearance_m = float(min_esdf_clearance_m)
        self.cbf_alpha = float(cbf_alpha)
        self.simplex_kd = float(simplex_kd)
        self.required_sensors: Optional[Tuple[str, ...]] = (
            tuple(str(s).strip() for s in required_sensors if str(s).strip())
            if required_sensors is not None
            else None
        )
        self.sensor_max_age_ms: Dict[str, float] = (
            {str(k).strip(): float(v) for k, v in sensor_max_age_ms.items() if str(k).strip()}
            if sensor_max_age_ms is not None
            else {}
        )
        self.allow_degraded_sensors = bool(allow_degraded_sensors)
        self.min_sensor_quorum = int(min_sensor_quorum) if min_sensor_quorum is not None else None
        self.per_env_aoi_hold = bool(per_env_aoi_hold)
        self.recorder = recorder or FlightDataRecorder(capacity=2048)
        self.ril = ril or RoboticsIntelligenceLayer(
            {"joint_bounds": joint_bounds_check(self.profile.q_min, self.profile.q_max)},
            max_state_age_ms=self.max_state_age_ms,
            min_confidence=self.min_confidence,
            recorder=self.recorder,
        )
        self.shm_bus = shm_bus
        self._native_lib: Optional[Any] = None
        if use_native_rust and find_aetheris_gate_cdylib() is not None:
            try:
                from ..core.rust_shim import NativeRTGateLib

                self._native_lib = NativeRTGateLib()
            except Exception:
                self._native_lib = None
        self._last_safe_rows: Optional[List[List[float]]] = None
        self._last_safe_tensor: Optional[Any] = None
        self._torch_bound_cache: Dict[Tuple[Any, ...], Tuple[Any, Any, Any, Any]] = {}
        self._torch_esdf_cache: Dict[Tuple[int, str, str], Tuple[Any, NvbloxEsdfGrid]] = {}
        self.total_steps = 0
        self.clamped_steps = 0
        self.safe_stop_steps = 0

    def _sensor_limit_ms(self, sensor_name: str) -> float:
        return float(
            self.sensor_max_age_ms.get(
                sensor_name,
                self.sensor_max_age_ms.get("default", self.max_state_age_ms),
            )
        )

    def _resolve_required_sensors(self, sensor_names: Sequence[str], *, has_esdf: bool) -> Tuple[str, ...]:
        if self.required_sensors is not None:
            return self.required_sensors
        req: List[str] = []
        seen = set()
        for raw_name in sensor_names:
            name = str(raw_name).strip()
            low = name.lower()
            is_req = low in _PROPRIOCEPTIVE_SENSOR_KEYS or (has_esdf and low in _ESDF_RANGE_SENSOR_KEYS)
            if is_req and name not in seen:
                req.append(name)
                seen.add(name)
        return tuple(req)

    def _evaluate_aoi_host(
        self,
        n_envs: int,
        *,
        eff_now: float,
        raw_obs: Any,
        eff_obs: Optional[float],
        sensor_timestamps: Optional[Mapping[str, Any]],
        confidence: float,
        has_esdf: bool,
    ) -> Tuple[List[bool], str, Tuple[str, ...], Tuple[str, ...]]:
        if isinstance(confidence, bool) or not math.isfinite(float(confidence)) or float(confidence) < self.min_confidence:
            return ([True] * n_envs, "low_confidence", (), ())

        if sensor_timestamps is None:
            if not _is_batched_ts_input(raw_obs):
                fresh = verify_sensor_freshness(
                    self.profile.name,
                    observed_at_s=eff_obs,
                    max_age_ms=self.max_state_age_ms,
                    now_s=eff_now,
                )
                if not fresh.fresh:
                    return ([True] * n_envs, f"stale_sensor:{fresh.reason}", (), ())
                return ([False] * n_envs, "ok", (), ())

            ok_s, obs_series = _extract_host_ts_series(raw_obs, n_envs, eff_now)
            if not ok_s:
                return ([True] * n_envs, "stale_sensor:invalid_sensor_timestamp_batch_shape", (), ())
            stale_flags: List[bool] = []
            fail_reason = "stale_ttl_exceeded"
            for i in range(n_envs):
                v = verify_sensor_freshness(
                    f"{self.profile.name}:env{i}",
                    observed_at_s=obs_series[i],
                    max_age_ms=self.max_state_age_ms,
                    now_s=eff_now,
                )
                stale_flags.append(not v.fresh)
                if not v.fresh:
                    fail_reason = v.reason
            if any(stale_flags):
                return (stale_flags, f"stale_sensor:{fail_reason}", (), ())
            return (stale_flags, "ok", (), ())

        if not isinstance(sensor_timestamps, Mapping) or len(sensor_timestamps) == 0:
            return ([True] * n_envs, "stale_sensor:missing_sensor_timestamps", (), ())

        any_batched = any(_is_batched_ts_input(v) for v in sensor_timestamps.values())
        if not any_batched:
            scalar_map = {
                str(k).strip(): _scalar_float_or_none(v)
                for k, v in sensor_timestamps.items()
                if str(k).strip()
            }
            req = self._resolve_required_sensors(list(scalar_map.keys()), has_esdf=has_esdf)
            limit_map = {k: self._sensor_limit_ms(k) for k in set(scalar_map.keys()) | set(req)}
            ms_v = verify_multisensor_freshness(
                self.profile.name,
                sensor_timestamps=scalar_map,
                max_age_ms=limit_map,
                required_sensors=req,
                min_fresh_quorum=self.min_sensor_quorum,
                allow_degraded=self.allow_degraded_sensors,
                default_max_age_ms=self.max_state_age_ms,
                now_s=eff_now,
            )
            if not ms_v.fresh:
                return ([True] * n_envs, f"stale_sensor:{ms_v.reason}", ms_v.stale_sensors, ms_v.fresh_sensors)
            return ([False] * n_envs, "ok", ms_v.stale_sensors, ms_v.fresh_sensors)

        ordered_names: List[str] = []
        seen_names = set()
        series_by_sensor: Dict[str, List[Optional[float]]] = {}
        for k, raw_v in sensor_timestamps.items():
            name = str(k).strip()
            if not name:
                continue
            ok_s, series = _extract_host_ts_series(raw_v, n_envs, None)
            if not ok_s:
                return ([True] * n_envs, "stale_sensor:invalid_sensor_timestamp_batch_shape", (), ())
            if name not in seen_names:
                ordered_names.append(name)
                seen_names.add(name)
            series_by_sensor[name] = series
        req = self._resolve_required_sensors(ordered_names, has_esdf=has_esdf)
        for name in req:
            if name not in seen_names:
                ordered_names.append(name)
                seen_names.add(name)
                series_by_sensor[name] = [None] * n_envs
        limit_map = {k: self._sensor_limit_ms(k) for k in ordered_names}

        stale_flags = []
        degraded_seen: set[str] = set()
        fail_reason = "insufficient_fresh_sensor_quorum"
        for i in range(n_envs):
            env_map = {name: series_by_sensor[name][i] for name in ordered_names}
            ms_v = verify_multisensor_freshness(
                f"{self.profile.name}:env{i}",
                sensor_timestamps=env_map,
                max_age_ms=limit_map,
                required_sensors=req,
                min_fresh_quorum=self.min_sensor_quorum,
                allow_degraded=self.allow_degraded_sensors,
                default_max_age_ms=self.max_state_age_ms,
                now_s=eff_now,
            )
            stale_flags.append(not ms_v.fresh)
            degraded_seen.update(ms_v.stale_sensors)
            if not ms_v.fresh:
                fail_reason = ms_v.reason

        degraded_tuple = tuple(n for n in ordered_names if n in degraded_seen)
        fresh_tuple = tuple(n for n in ordered_names if n not in degraded_seen)
        if any(stale_flags):
            return (stale_flags, f"stale_sensor:{fail_reason}", degraded_tuple, fresh_tuple)
        return (stale_flags, "ok", degraded_tuple, fresh_tuple)

    def reset(self) -> None:
        self._last_safe_rows = None
        self._last_safe_tensor = None
        self.ril.reset_fault_latch()

    def reset_envs(self, env_ids_or_mask: Any) -> int:
        """Reset slew-rate history selectively for completed/reset sub-environments."""
        indices: List[int] = []
        if hasattr(env_ids_or_mask, "detach"):
            raw = env_ids_or_mask.detach().cpu().tolist()
        elif hasattr(env_ids_or_mask, "tolist"):
            raw = env_ids_or_mask.tolist()
        else:
            raw = list(env_ids_or_mask)
        if raw and isinstance(raw[0], bool):
            indices = [i for i, flag in enumerate(raw) if flag]
        else:
            indices = [int(i) for i in raw]

        if self._last_safe_rows is not None:
            if len(indices) >= len(self._last_safe_rows):
                self._last_safe_rows = None
            else:
                # Drop tracked previous row for reset envs by marking None or resetting to nominal
                for idx in indices:
                    if 0 <= idx < len(self._last_safe_rows):
                        n = len(self._last_safe_rows[idx])
                        if self.control_mode in {"scaled_nominal_offset", "relative_offset", "joint_vel", "joint_effort", "se3_delta"}:
                            self._last_safe_rows[idx] = [0.0] * n
                        elif n == self.n_dof:
                            self._last_safe_rows[idx] = list(self.profile.nominal_q)
                        else:
                            self._last_safe_rows[idx] = [0.0] * n
        if self._last_safe_tensor is not None and indices:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None:
                n_rows = int(self._last_safe_tensor.shape[0])
                valid_idx = [i for i in indices if 0 <= i < n_rows]
                if len(valid_idx) >= n_rows:
                    self._last_safe_tensor = None
                elif valid_idx:
                    idx_t = torch_mod.tensor(valid_idx, dtype=torch_mod.long, device=self._last_safe_tensor.device)
                    if self.control_mode in {"scaled_nominal_offset", "relative_offset", "joint_vel", "joint_effort", "se3_delta"}:
                        self._last_safe_tensor[idx_t] = 0.0
                    elif int(self._last_safe_tensor.shape[1]) == self.n_dof:
                        nom_t = torch_mod.tensor(
                            self.profile.nominal_q,
                            dtype=self._last_safe_tensor.dtype,
                            device=self._last_safe_tensor.device,
                        )
                        self._last_safe_tensor[idx_t] = nom_t
                    else:
                        self._last_safe_tensor[idx_t] = 0.0
        return len(indices)

    def _safe_hold_row(self, q_row: Optional[Sequence[float]], n: int) -> List[float]:
        if q_row is not None and len(q_row) == n and not _contains_non_finite_nested(list(q_row)):
            return [float(v) for v in q_row]
        if n == self.n_dof:
            return list(self.profile.nominal_q)
        return [0.0] * n

    def _try_torch_fast_path(
        self,
        action: Any,
        q: Optional[Any],
        *,
        dt: float,
        eff_now: float,
        eff_obs: Optional[float],
        raw_obs: Any,
        sensor_timestamps: Optional[Mapping[str, Any]],
        confidence: float,
        t0: float,
        esdf_grid: Optional[Any] = None,
        ee_pos: Optional[Any] = None,
        ee_jacobian_rows: Optional[Any] = None,
        action_space: str = "auto",
        dq: Optional[Any] = None,
        body_spheres_pos: Optional[Any] = None,
        body_spheres_radii: Optional[Any] = None,
        body_spheres_jacobians: Optional[Any] = None,
        dykstra_iters: int = 8,
    ) -> Optional[IsaacStepVerdict]:
        """Vectorized GPU/CPU PyTorch fast-path (including batched 3D ESDF CBF and per-env AoI) for Isaac Lab RL."""
        mod = getattr(type(action), "__module__", "")
        if not mod.startswith("torch"):
            return None
        torch_mod = sys.modules.get("torch")
        if torch_mod is None or not hasattr(action, "shape") or len(action.shape) not in (1, 2):
            return None

        act_t = action.detach()
        was_1d = len(act_t.shape) == 1
        act_2d = act_t.unsqueeze(0) if was_1d else act_t
        n_envs, act_dim = int(act_2d.shape[0]), int(act_2d.shape[1])
        dev = act_2d.device
        dtype = act_2d.dtype

        ck = (str(dev), str(dtype), act_dim)
        cached = self._torch_bound_cache.get(ck)
        if cached is None:
            if act_dim == self.n_dof:
                lo_vals = list(self.action_min)
                hi_vals = list(self.action_max)
                dq_vals = list(self.profile.dq_max)
                nom_vals = list(self.profile.nominal_q)
            else:
                lo_vals = [self.action_min[i % self.n_dof] for i in range(act_dim)]
                hi_vals = [self.action_max[i % self.n_dof] for i in range(act_dim)]
                dq_vals = [self.profile.dq_max[i % self.n_dof] for i in range(act_dim)]
                nom_vals = [self.profile.nominal_q[i % self.n_dof] for i in range(act_dim)]
            lo_t = torch_mod.tensor(lo_vals, dtype=dtype, device=dev)
            hi_t = torch_mod.tensor(hi_vals, dtype=dtype, device=dev)
            dq_t = torch_mod.tensor(dq_vals, dtype=dtype, device=dev)
            nom_t = torch_mod.tensor(nom_vals, dtype=dtype, device=dev)
            self._torch_bound_cache[ck] = (lo_t, hi_t, dq_t, nom_t)
        else:
            lo_t, hi_t, dq_t, nom_t = cached

        q_2d = None
        if q is not None and getattr(type(q), "__module__", "").startswith("torch"):
            qt = q.detach().to(device=dev, dtype=dtype)
            q_2d = qt.unsqueeze(0) if len(qt.shape) == 1 else qt

        if q_2d is not None and q_2d.shape == act_2d.shape:
            hold_t = torch_mod.where(torch_mod.isfinite(q_2d), q_2d, nom_t)
        else:
            hold_t = nom_t.unsqueeze(0).expand(n_envs, act_dim).clone()

        has_esdf = esdf_grid is not None and ee_pos is not None
        stale_mask: Any = None
        stale_count = 0
        stale_indices: Tuple[int, ...] = ()
        degraded_sensors: Tuple[str, ...] = ()
        fresh_sensors: Tuple[str, ...] = ()

        def _whole_batch_stop(stop_reason: str, s_count: Optional[int] = None, s_idx: Optional[Tuple[int, ...]] = None) -> IsaacStepVerdict:
            self.safe_stop_steps += 1
            eff_sc = n_envs if s_count is None else s_count
            eff_si = tuple(range(min(n_envs, 64))) if s_idx is None else s_idx
            return IsaacStepVerdict(
                allowed=False,
                status="safe_stop",
                reason=stop_reason,
                safe_action=hold_t.squeeze(0) if was_1d else hold_t,
                modified=True,
                min_slack=-1.0,
                used_native_rust=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                degraded_sensors=degraded_sensors,
                fresh_sensors=fresh_sensors,
                stale_env_indices=eff_si,
                stale_env_count=eff_sc,
            )

        if isinstance(confidence, bool) or not math.isfinite(float(confidence)) or float(confidence) < self.min_confidence:
            return _whole_batch_stop("low_confidence")

        if sensor_timestamps is None:
            if not _is_batched_ts_input(raw_obs):
                fresh = verify_sensor_freshness(
                    self.profile.name,
                    observed_at_s=eff_obs,
                    max_age_ms=self.max_state_age_ms,
                    now_s=eff_now,
                )
                if not fresh.fresh:
                    return _whole_batch_stop(f"stale_sensor:{fresh.reason}")
            else:
                if not math.isfinite(eff_now):
                    return _whole_batch_stop("stale_sensor:non_finite_now_s")
                ok_s, ts_64 = _torch_ts_1d_64(torch_mod, raw_obs, n_envs, dev, eff_now)
                if not ok_s:
                    return _whole_batch_stop("stale_sensor:invalid_sensor_timestamp_batch_shape")
                age_ms_t = torch_mod.clamp(float(eff_now) - ts_64, min=0.0) * 1000.0
                stale_mask = ~(torch_mod.isfinite(ts_64) & (age_ms_t <= float(self.max_state_age_ms)))
                stale_count = int(stale_mask.sum().item())
                if stale_count > 0:
                    stale_indices = tuple(
                        int(i) for i in torch_mod.nonzero(stale_mask, as_tuple=False).view(-1)[:64].cpu().tolist()
                    )
                    if stale_count == n_envs or not self.per_env_aoi_hold:
                        return _whole_batch_stop("stale_sensor:stale_ttl_exceeded", stale_count, stale_indices)
        else:
            if not isinstance(sensor_timestamps, Mapping) or len(sensor_timestamps) == 0:
                return _whole_batch_stop("stale_sensor:missing_sensor_timestamps")
            any_batched = any(_is_batched_ts_input(v) for v in sensor_timestamps.values())
            if not any_batched:
                scalar_map = {
                    str(k).strip(): _scalar_float_or_none(v)
                    for k, v in sensor_timestamps.items()
                    if str(k).strip()
                }
                req = self._resolve_required_sensors(list(scalar_map.keys()), has_esdf=has_esdf)
                limit_map = {k: self._sensor_limit_ms(k) for k in set(scalar_map.keys()) | set(req)}
                ms_v = verify_multisensor_freshness(
                    self.profile.name,
                    sensor_timestamps=scalar_map,
                    max_age_ms=limit_map,
                    required_sensors=req,
                    min_fresh_quorum=self.min_sensor_quorum,
                    allow_degraded=self.allow_degraded_sensors,
                    default_max_age_ms=self.max_state_age_ms,
                    now_s=eff_now,
                )
                degraded_sensors = ms_v.stale_sensors
                fresh_sensors = ms_v.fresh_sensors
                if not ms_v.fresh:
                    return _whole_batch_stop(f"stale_sensor:{ms_v.reason}")
            else:
                if not math.isfinite(eff_now):
                    return _whole_batch_stop("stale_sensor:non_finite_now_s")
                ordered_names: List[str] = []
                seen_names = set()
                raw_norm: Dict[str, Any] = {}
                for k, raw_v in sensor_timestamps.items():
                    name = str(k).strip()
                    if not name:
                        continue
                    if name not in seen_names:
                        ordered_names.append(name)
                        seen_names.add(name)
                    raw_norm[name] = raw_v
                req = self._resolve_required_sensors(ordered_names, has_esdf=has_esdf)
                for name in req:
                    if name not in seen_names:
                        ordered_names.append(name)
                        seen_names.add(name)
                        raw_norm[name] = None
                if not ordered_names:
                    return _whole_batch_stop("stale_sensor:missing_sensor_timestamps")
                if self.min_sensor_quorum is not None and self.min_sensor_quorum < 1:
                    return _whole_batch_stop("stale_sensor:invalid_sensor_quorum")

                fresh_cols = []
                for name in ordered_names:
                    ok_s, ts_64 = _torch_ts_1d_64(torch_mod, raw_norm.get(name), n_envs, dev, None)
                    if not ok_s:
                        return _whole_batch_stop("stale_sensor:invalid_sensor_timestamp_batch_shape")
                    lim_ms = self._sensor_limit_ms(name)
                    if not math.isfinite(lim_ms) or lim_ms < 0.0:
                        fresh_s = torch_mod.zeros((n_envs,), dtype=torch_mod.bool, device=dev)
                    else:
                        age_ms_s = torch_mod.clamp(float(eff_now) - ts_64, min=0.0) * 1000.0
                        fresh_s = torch_mod.isfinite(ts_64) & (age_ms_s <= lim_ms)
                    fresh_cols.append(fresh_s)

                fresh_stack = torch_mod.stack(fresh_cols, dim=1)
                degraded_sensors = tuple(
                    name for j, name in enumerate(ordered_names) if bool((~fresh_stack[:, j]).any().item())
                )
                degraded_set = set(degraded_sensors)
                fresh_sensors = tuple(name for name in ordered_names if name not in degraded_set)

                must_indices = (
                    list(range(len(ordered_names)))
                    if not self.allow_degraded_sensors
                    else [j for j, name in enumerate(ordered_names) if name in req]
                )
                if must_indices:
                    req_ok = fresh_stack[:, must_indices].all(dim=1)
                else:
                    req_ok = torch_mod.ones((n_envs,), dtype=torch_mod.bool, device=dev)
                eff_quorum = int(self.min_sensor_quorum) if self.min_sensor_quorum is not None else max(1, len(req))
                quorum_ok = fresh_stack.sum(dim=1) >= eff_quorum
                stale_mask = ~(req_ok & quorum_ok)
                stale_count = int(stale_mask.sum().item())
                if stale_count > 0:
                    stale_indices = tuple(
                        int(i) for i in torch_mod.nonzero(stale_mask, as_tuple=False).view(-1)[:64].cpu().tolist()
                    )
                    if stale_count == n_envs or not self.per_env_aoi_hold:
                        req_failed = [name for name in req if name in degraded_set]
                        if req_failed:
                            fail_r = f"stale_sensor:required_sensor_stale:{','.join(req_failed)}"
                        elif not self.allow_degraded_sensors and degraded_sensors:
                            fail_r = f"stale_sensor:stale_sensor:{','.join(degraded_sensors)}"
                        else:
                            fail_r = "stale_sensor:insufficient_fresh_sensor_quorum"
                        return _whole_batch_stop(fail_r, stale_count, stale_indices)

        finite_rows = torch_mod.isfinite(act_2d).all(dim=1)
        all_finite = bool(finite_rows.all().item())
        safe_2d = act_2d.clone()
        if not all_finite:
            self.safe_stop_steps += 1
            if q_2d is not None and q_2d.shape == act_2d.shape:
                hold = torch_mod.where(torch_mod.isfinite(q_2d), q_2d, nom_t)
            else:
                hold = nom_t.unsqueeze(0).expand(n_envs, act_dim)
            safe_2d = torch_mod.where(finite_rows.unsqueeze(1), safe_2d, hold)

        if (
            self.max_action_delta is not None
            and self._last_safe_tensor is not None
            and self._last_safe_tensor.shape == safe_2d.shape
            and self._last_safe_tensor.device == dev
        ):
            prev_t = self._last_safe_tensor
            safe_2d = torch_mod.clamp(
                safe_2d,
                prev_t - self.max_action_delta,
                prev_t + self.max_action_delta,
            )

        eff_lo = lo_t
        eff_hi = hi_t
        if q_2d is not None and q_2d.shape == act_2d.shape and dt > 0.0:
            v_lim = dq_t * float(dt)
            eff_lo = torch_mod.maximum(lo_t, q_2d - v_lim)
            eff_hi = torch_mod.minimum(hi_t, q_2d + v_lim)
            mid = 0.5 * (eff_lo + eff_hi)
            bad = eff_lo > eff_hi
            eff_lo = torch_mod.where(bad, mid, eff_lo)
            eff_hi = torch_mod.where(bad, mid, eff_hi)

        safe_2d = torch_mod.clamp(safe_2d, eff_lo, eff_hi)
        min_esdf_t: Optional[float] = None
        min_slack_val = -1.0 if not all_finite else 0.0

        if esdf_grid is not None and (ee_pos is not None or body_spheres_pos is not None):
            esdf_ck = (id(esdf_grid), str(dev), str(dtype))
            cached_esdf = self._torch_esdf_cache.get(esdf_ck)
            if cached_esdf is not None:
                grid_t, parsed_esdf = cached_esdf
            else:
                parsed_esdf = parse_nvblox_distance_slice(esdf_grid)
                grid_t = torch_mod.tensor(
                    parsed_esdf.grid_flat, dtype=dtype, device=dev
                ).view(parsed_esdf.nx, parsed_esdf.ny, parsed_esdf.nz)
                self._torch_esdf_cache[esdf_ck] = (grid_t, parsed_esdf)
            vs = float(parsed_esdf.voxel_size)
            ox, oy, oz = parsed_esdf.origin

            def _torch_sample(p_xyz: Any) -> Any:
                ux = torch_mod.clamp((p_xyz[:, 0] - ox) / vs - 0.5, 0.0, float(parsed_esdf.nx - 1))
                uy = torch_mod.clamp((p_xyz[:, 1] - oy) / vs - 0.5, 0.0, float(parsed_esdf.ny - 1))
                uz = torch_mod.clamp((p_xyz[:, 2] - oz) / vs - 0.5, 0.0, float(parsed_esdf.nz - 1))

                def _idx(u: Any, n: int) -> Tuple[Any, Any, Any]:
                    if n <= 1:
                        z = torch_mod.zeros_like(u, dtype=torch_mod.long)
                        return z, z, torch_mod.zeros_like(u)
                    i0 = torch_mod.clamp(torch_mod.floor(u).long(), 0, n - 2)
                    t = torch_mod.clamp(u - i0.to(dtype), 0.0, 1.0)
                    return i0, i0 + 1, t

                ix0, ix1, tx = _idx(ux, parsed_esdf.nx)
                iy0, iy1, ty = _idx(uy, parsed_esdf.ny)
                iz0, iz1, tz = _idx(uz, parsed_esdf.nz)
                wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
                return (
                    grid_t[ix0, iy0, iz0] * wx0 * wy0 * wz0
                    + grid_t[ix1, iy0, iz0] * tx * wy0 * wz0
                    + grid_t[ix0, iy1, iz0] * wx0 * ty * wz0
                    + grid_t[ix1, iy1, iz0] * tx * ty * wz0
                    + grid_t[ix0, iy0, iz1] * wx0 * wy0 * tz
                    + grid_t[ix1, iy0, iz1] * tx * wy0 * tz
                    + grid_t[ix0, iy1, iz1] * wx0 * ty * tz
                    + grid_t[ix1, iy1, iz1] * tx * ty * tz
                )

            if body_spheres_pos is not None:
                # Multi-sphere whole-body cuMotion ESDF + iterative batched Dykstra projection
                sp_t = body_spheres_pos.detach().to(device=dev, dtype=dtype) if getattr(type(body_spheres_pos), "__module__", "").startswith("torch") else torch_mod.tensor(body_spheres_pos, dtype=dtype, device=dev)
                if len(sp_t.shape) == 2:
                    sp_t = sp_t.unsqueeze(0).expand(n_envs, -1, 3)
                n_sph = int(sp_t.shape[1])
                rad_t = (body_spheres_radii.detach().to(device=dev, dtype=dtype) if getattr(type(body_spheres_radii), "__module__", "").startswith("torch") else torch_mod.tensor(body_spheres_radii if body_spheres_radii is not None else [0.05] * n_sph, dtype=dtype, device=dev)).reshape(1, n_sph)
                flat_pts = sp_t.reshape(n_envs * n_sph, 3)
                d_flat = _torch_sample(flat_pts).view(n_envs, n_sph) - rad_t
                min_esdf_t = float(d_flat.min().item())
                eps = 0.25 * vs
                min_c = torch_mod.tensor([ox + 0.5 * vs, oy + 0.5 * vs, oz + 0.5 * vs], dtype=dtype, device=dev)
                max_c = torch_mod.tensor([ox + (parsed_esdf.nx - 0.5) * vs, oy + (parsed_esdf.ny - 0.5) * vs, oz + (parsed_esdf.nz - 0.5) * vs], dtype=dtype, device=dev)
                p_cl = torch_mod.maximum(torch_mod.minimum(flat_pts, max_c), min_c)
                g_cols = []
                for ax in range(3):
                    p_p, p_m = p_cl.clone(), p_cl.clone()
                    p_p[:, ax] = torch_mod.clamp(p_p[:, ax] + eps, min_c[ax], max_c[ax])
                    p_m[:, ax] = torch_mod.clamp(p_m[:, ax] - eps, min_c[ax], max_c[ax])
                    span = p_p[:, ax] - p_m[:, ax]
                    g_cols.append(torch_mod.where(span > 1e-12, (_torch_sample(p_p) - _torch_sample(p_m)) / torch_mod.clamp(span, min=1e-12), torch_mod.zeros_like(span)))
                g_sp = torch_mod.stack(g_cols, dim=1)
                gn_sp = torch_mod.linalg.norm(g_sp, dim=1, keepdim=True)
                fb_sp = torch_mod.tensor([[0.0, 0.0, 1.0]], dtype=dtype, device=dev).expand(n_envs * n_sph, 3)
                g_sp = torch_mod.where(gn_sp > 1e-12, g_sp / torch_mod.clamp(gn_sp, min=1e-12), fb_sp).view(n_envs, n_sph, 3)
                rhs_sp = -float(self.cbf_alpha) * (d_flat - float(self.min_esdf_clearance_m))
                if body_spheres_jacobians is not None:
                    js_t = body_spheres_jacobians.detach().to(device=dev, dtype=dtype) if getattr(type(body_spheres_jacobians), "__module__", "").startswith("torch") else torch_mod.tensor(body_spheres_jacobians, dtype=dtype, device=dev)
                    if len(js_t.shape) == 3:
                        js_t = js_t.unsqueeze(0).expand(n_envs, n_sph, 3, act_dim)
                    a_sp = torch_mod.einsum("bsr,bsrd->bsd", g_sp, js_t) / max(float(dt), 1e-4)
                    if q_2d is not None and q_2d.shape == act_2d.shape:
                        rhs_sp = rhs_sp + (a_sp * q_2d.unsqueeze(1)).sum(dim=2)
                elif act_dim >= 3:
                    pad_sp = torch_mod.zeros((n_envs, n_sph, act_dim - 3), dtype=dtype, device=dev)
                    a_sp = torch_mod.cat([g_sp, pad_sp], dim=2)
                else:
                    a_sp = g_sp[:, :, :act_dim]

                p_hs = torch_mod.zeros((n_envs, n_sph, act_dim), dtype=dtype, device=dev)
                p_bx = torch_mod.zeros_like(safe_2d)
                norm_sp = (a_sp * a_sp).sum(dim=2)
                for _ in range(max(1, int(dykstra_iters))):
                    for s_idx in range(n_sph):
                        y = safe_2d + p_hs[:, s_idx, :]
                        a_k = a_sp[:, s_idx, :]
                        b_k = rhs_sp[:, s_idx]
                        n2_k = norm_sp[:, s_idx]
                        dot_k = (a_k * y).sum(dim=1)
                        need_k = (dot_k < b_k) & (n2_k > 1e-18)
                        step_k = torch_mod.where(need_k, (b_k - dot_k) / torch_mod.clamp(n2_k, min=1e-18), torch_mod.zeros_like(b_k))
                        x_new = y + step_k.unsqueeze(1) * a_k
                        p_hs[:, s_idx, :] = y - x_new
                        safe_2d = x_new
                    y_bx = safe_2d + p_bx
                    x_bx = torch_mod.clamp(y_bx, eff_lo, eff_hi)
                    p_bx = y_bx - x_bx
                    safe_2d = x_bx
                post_sp = (a_sp * safe_2d.unsqueeze(1)).sum(dim=2) - rhs_sp
                min_slack_val = float(post_sp.min().item())
            else:
                if getattr(type(ee_pos), "__module__", "").startswith("torch"):
                    pts_t = ee_pos.detach().to(device=dev, dtype=dtype)
                else:
                    pts_t = torch_mod.tensor(ee_pos, dtype=dtype, device=dev)
                if len(pts_t.shape) == 1:
                    pts_t = pts_t.unsqueeze(0).expand(n_envs, 3)

                in_b = (
                    (pts_t[:, 0] >= ox) & (pts_t[:, 0] <= ox + parsed_esdf.nx * vs)
                    & (pts_t[:, 1] >= oy) & (pts_t[:, 1] <= oy + parsed_esdf.ny * vs)
                    & (pts_t[:, 2] >= oz) & (pts_t[:, 2] <= oz + parsed_esdf.nz * vs)
                )
                eff_in_b = (in_b | stale_mask) if stale_mask is not None else in_b
                if not bool(eff_in_b.all().item()):
                    self.safe_stop_steps += 1
                    return IsaacStepVerdict(
                        allowed=False,
                        status="safe_stop",
                        reason="esdf_out_of_bounds",
                        safe_action=hold_t.squeeze(0) if was_1d else hold_t,
                        modified=True,
                        min_slack=-1.0,
                        used_native_rust=False,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                        degraded_sensors=degraded_sensors,
                        fresh_sensors=fresh_sensors,
                        stale_env_indices=stale_indices,
                        stale_env_count=stale_count,
                    )

                d_t = _torch_sample(pts_t)
                if stale_mask is not None and stale_count > 0:
                    min_esdf_t = float(d_t[~stale_mask].min().item())
                else:
                    min_esdf_t = float(d_t.min().item())
                eps = 0.25 * vs
                min_c = torch_mod.tensor([ox + 0.5 * vs, oy + 0.5 * vs, oz + 0.5 * vs], dtype=dtype, device=dev)
                max_c = torch_mod.tensor(
                    [ox + (parsed_esdf.nx - 0.5) * vs, oy + (parsed_esdf.ny - 0.5) * vs, oz + (parsed_esdf.nz - 0.5) * vs],
                    dtype=dtype,
                    device=dev,
                )
                p_cl = torch_mod.maximum(torch_mod.minimum(pts_t, max_c), min_c)
                grads = []
                for ax in range(3):
                    p_p = p_cl.clone()
                    p_m = p_cl.clone()
                    p_p[:, ax] = torch_mod.clamp(p_p[:, ax] + eps, min_c[ax], max_c[ax])
                    p_m[:, ax] = torch_mod.clamp(p_m[:, ax] - eps, min_c[ax], max_c[ax])
                    span = p_p[:, ax] - p_m[:, ax]
                    g_ax = torch_mod.where(span > 1e-12, (_torch_sample(p_p) - _torch_sample(p_m)) / torch_mod.clamp(span, min=1e-12), torch_mod.zeros_like(span))
                    grads.append(g_ax)
                grad_t = torch_mod.stack(grads, dim=1)
                gn = torch_mod.linalg.norm(grad_t, dim=1, keepdim=True)
                fallback_n = torch_mod.tensor([[0.0, 0.0, 1.0]], dtype=dtype, device=dev).expand(n_envs, 3)
                grad_t = torch_mod.where(gn > 1e-12, grad_t / torch_mod.clamp(gn, min=1e-12), fallback_n)

                rhs_t = -float(self.cbf_alpha) * (d_t - float(self.min_esdf_clearance_m))
                if ee_jacobian_rows is not None:
                    if getattr(type(ee_jacobian_rows), "__module__", "").startswith("torch"):
                        j_t = ee_jacobian_rows.detach().to(device=dev, dtype=dtype)
                    else:
                        j_t = torch_mod.tensor(ee_jacobian_rows, dtype=dtype, device=dev)
                    if len(j_t.shape) == 2:
                        j_t = j_t.unsqueeze(0).expand(n_envs, 3, act_dim)
                    a_t = torch_mod.bmm(grad_t.unsqueeze(1), j_t).squeeze(1) / max(float(dt), 1e-4)
                    if q_2d is not None and q_2d.shape == act_2d.shape:
                        rhs_t = rhs_t + (a_t * q_2d).sum(dim=1)
                elif act_dim > 3 and str(action_space or "auto").strip().lower() == "joint":
                    self.safe_stop_steps += 1
                    return IsaacStepVerdict(
                        allowed=False,
                        status="safe_stop",
                        reason="esdf_missing_joint_jacobian",
                        safe_action=hold_t.squeeze(0) if was_1d else hold_t,
                        modified=True,
                        min_slack=-1.0,
                        esdf_distance_m=round(min_esdf_t, 6),
                        used_native_rust=False,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                        degraded_sensors=degraded_sensors,
                        fresh_sensors=fresh_sensors,
                        stale_env_indices=stale_indices,
                        stale_env_count=stale_count,
                    )
                elif act_dim >= 3:
                    pad = torch_mod.zeros((n_envs, act_dim - 3), dtype=dtype, device=dev)
                    a_t = torch_mod.cat([grad_t, pad], dim=1)
                else:
                    a_t = grad_t[:, :act_dim]

                dot_t = (a_t * safe_2d).sum(dim=1)
                slacks_t = dot_t - rhs_t
                norm_sq = (a_t * a_t).sum(dim=1)
                need_proj = (slacks_t < 0.0) & (norm_sq > 1e-18)
                if stale_mask is not None:
                    need_proj = need_proj & (~stale_mask)
                step = torch_mod.where(need_proj, -slacks_t / torch_mod.clamp(norm_sq, min=1e-18), torch_mod.zeros_like(slacks_t))
                safe_2d = torch_mod.clamp(safe_2d + step.unsqueeze(1) * a_t, eff_lo, eff_hi)
                post_slacks = (a_t * safe_2d).sum(dim=1) - rhs_t
                if stale_mask is not None and stale_count > 0:
                    min_slack_val = float(post_slacks[~stale_mask].min().item())
                else:
                    min_slack_val = float(post_slacks.min().item())

        if stale_mask is not None and stale_count > 0:
            self.safe_stop_steps += 1
            safe_2d = torch_mod.where(stale_mask.unsqueeze(1), hold_t, safe_2d)

        modified = (not all_finite) or (stale_count > 0) or bool((torch_mod.abs(safe_2d - act_2d) > 1e-7).any().item())
        if modified:
            self.clamped_steps += 1
        self._last_safe_tensor = safe_2d.detach().clone()

        if self.shm_bus is not None and n_envs > 0:
            try:
                u0_safe = safe_2d[0].cpu().tolist()
                u0_nom = act_2d[0].cpu().tolist()
                q0 = q_2d[0].cpu().tolist() if q_2d is not None else ([0.0] * act_dim)
                env0_stale = bool(stale_mask[0].item()) if stale_mask is not None else False
                self.shm_bus.publish_frame(
                    state=q0[: getattr(self.shm_bus, "state_dim", len(q0))],
                    u_nominal=u0_nom[: getattr(self.shm_bus, "control_dim", len(u0_nom))],
                    u_filtered=u0_safe[: getattr(self.shm_bus, "control_dim", len(u0_safe))],
                    min_barrier_slack=float(min_slack_val),
                    watchdog_scale=1.0 if (all_finite and not env0_stale) else 0.0,
                )
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                _LOG.warning("Failed publishing tensor telemetry frame to SHM bus: %s", exc)

        if not all_finite:
            v_status = "safe_stop"
            v_reason = "non_finite_action"
        elif stale_count > 0:
            v_status = "partial_safe_stop"
            v_reason = f"partial_batch_stale_sensor:{stale_count}/{n_envs}"
        elif modified:
            v_status = "clamped"
            v_reason = "action_clamped_to_safe_envelope"
        elif degraded_sensors:
            v_status = "degraded"
            v_reason = f"degraded_sensors:{','.join(degraded_sensors)}"
        else:
            v_status = "safe"
            v_reason = "ok"

        out_t = safe_2d.squeeze(0) if was_1d else safe_2d
        return IsaacStepVerdict(
            allowed=all_finite,
            status=v_status,
            reason=v_reason,
            safe_action=out_t,
            modified=modified,
            min_slack=round(float(min_slack_val), 6),
            esdf_distance_m=round(min_esdf_t, 6) if min_esdf_t is not None else None,
            used_native_rust=False,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            degraded_sensors=degraded_sensors,
            fresh_sensors=fresh_sensors,
            stale_env_indices=stale_indices,
            stale_env_count=stale_count,
        )

    def filter_step(
        self,
        action: Any,
        q: Optional[Any] = None,
        dq: Optional[Any] = None,
        *,
        dt: float = 0.02,
        state_observed_at_s: Optional[Union[float, Sequence[Optional[float]]]] = None,
        sensor_timestamps: Optional[Mapping[str, Any]] = None,
        confidence: float = 1.0,
        now_s: Optional[float] = None,
        esdf_grid: Optional[Any] = None,
        ee_pos: Optional[Sequence[Sequence[float] | float]] = None,
        ee_jacobian_rows: Optional[Sequence[Sequence[Any]]] = None,
        action_space: str = "auto",
        body_spheres_pos: Optional[Any] = None,
        body_spheres_radii: Optional[Sequence[float]] = None,
        body_spheres_jacobians: Optional[Any] = None,
        dykstra_iters: int = 8,
    ) -> IsaacStepVerdict:
        """Filter an Isaac Lab / Isaac Sim / GR00T action (1D `[dof]` or batched `[N, dof]`)."""
        t0 = time.perf_counter()
        self.total_steps += 1
        eff_now = float(now_s) if now_s is not None else time.monotonic()
        eff_obs = (
            None
            if _is_batched_ts_input(state_observed_at_s)
            else (_scalar_float_or_none(state_observed_at_s) if state_observed_at_s is not None else eff_now)
        )

        # In default joint_pos mode without PD torque clamping, use PyTorch GPU fast-path directly
        if self.control_mode == "joint_pos" and not self.enforce_pd_torque_bounds:
            torch_verdict = self._try_torch_fast_path(
                action,
                q,
                dt=dt,
                eff_now=eff_now,
                eff_obs=eff_obs,
                raw_obs=state_observed_at_s,
                sensor_timestamps=sensor_timestamps,
                confidence=confidence,
                t0=t0,
                esdf_grid=esdf_grid,
                ee_pos=ee_pos,
                ee_jacobian_rows=ee_jacobian_rows,
                action_space=action_space,
                dq=dq,
                body_spheres_pos=body_spheres_pos,
                body_spheres_radii=body_spheres_radii,
                body_spheres_jacobians=body_spheres_jacobians,
                dykstra_iters=dykstra_iters,
            )
            if torch_verdict is not None:
                return torch_verdict

        rows, was_1d, template = _to_host_rows(action)
        n_envs = len(rows)
        act_dim = len(rows[0]) if rows else self.n_dof

        q_rows: Optional[List[List[float]]] = None
        if q is not None:
            q_rows, _, _ = _to_host_rows(q)
        dq_rows: Optional[List[List[float]]] = None
        if dq is not None:
            dq_rows, _, _ = _to_host_rows(dq)

        # 1. Fail-closed / per-env AoI check (single scalar, multi-sensor quorum, or per-env batch)
        has_esdf = esdf_grid is not None and (ee_pos is not None or body_spheres_pos is not None)
        stale_flags, aoi_reason, degraded_sensors, fresh_sensors = self._evaluate_aoi_host(
            n_envs,
            eff_now=eff_now,
            raw_obs=state_observed_at_s,
            eff_obs=eff_obs,
            sensor_timestamps=sensor_timestamps,
            confidence=confidence,
            has_esdf=has_esdf,
        )
        stale_indices = tuple(i for i, is_stale in enumerate(stale_flags[:64]) if is_stale) if n_envs > 64 else tuple(
            i for i, is_stale in enumerate(stale_flags) if is_stale
        )
        if len(stale_indices) < 64 and n_envs > 64 and any(stale_flags):
            stale_indices = tuple(i for i, is_stale in enumerate(stale_flags) if is_stale)[:64]
        stale_count = sum(1 for f in stale_flags if f)
        if stale_count > 0 and (stale_count == n_envs or not self.per_env_aoi_hold):
            self.safe_stop_steps += 1
            hold_rows = [
                self._safe_hold_row(q_rows[i] if q_rows and i < len(q_rows) else None, act_dim)
                for i in range(n_envs)
            ]
            out_container = _restore_container(hold_rows, was_1d, template)
            return IsaacStepVerdict(
                allowed=False,
                status="safe_stop",
                reason=aoi_reason,
                safe_action=out_container,
                modified=True,
                min_slack=-1.0,
                used_native_rust=self._native_lib is not None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                degraded_sensors=degraded_sensors,
                fresh_sensors=fresh_sensors,
                stale_env_indices=stale_indices,
                stale_env_count=stale_count,
            )

        # Parse optional nvblox ESDF once per step
        parsed_esdf: Optional[NvbloxEsdfGrid] = (
            parse_nvblox_distance_slice(esdf_grid) if esdf_grid is not None else None
        )

        # Normalize per-env bounds
        if act_dim == self.n_dof:
            lo_vec = list(self.action_min)
            hi_vec = list(self.action_max)
            dq_lim = list(self.profile.dq_max)
        else:
            lo_vec = [self.action_min[i % self.n_dof] for i in range(act_dim)]
            hi_vec = [self.action_max[i % self.n_dof] for i in range(act_dim)]
            dq_lim = [self.profile.dq_max[i % self.n_dof] for i in range(act_dim)]

        filtered_rows: List[List[float]] = []
        any_modified = False
        min_slack_overall = 1e9
        min_esdf_overall: Optional[float] = None
        status_overall = "safe"
        reason_overall = "ok"

        for idx, raw_u in enumerate(rows):
            q_cur = q_rows[idx] if q_rows and idx < len(q_rows) else None
            dq_cur = dq_rows[idx] if dq_rows and idx < len(dq_rows) else ([0.0] * act_dim)

            if stale_flags[idx]:
                self.safe_stop_steps += 1
                any_modified = True
                filtered_rows.append(self._safe_hold_row(q_cur, act_dim))
                continue

            # Fail-closed NaN / Inf check per env row
            if _contains_non_finite_nested(raw_u) or len(raw_u) != act_dim:
                self.safe_stop_steps += 1
                any_modified = True
                status_overall = "safe_stop"
                reason_overall = "non_finite_action"
                hold = self._safe_hold_row(q_cur, act_dim)
                filtered_rows.append(hold)
                min_slack_overall = min(min_slack_overall, -1.0)
                continue

            u_cand = list(raw_u)
            act_scale = max(1e-6, float(self.profile.action_scale))
            if self.control_mode == "scaled_nominal_offset":
                nom = [self.profile.nominal_q[j % self.n_dof] for j in range(act_dim)]
                u_cand = [nom[j] + act_scale * u_cand[j] for j in range(act_dim)]
            elif self.control_mode == "relative_offset" and q_cur is not None and len(q_cur) == act_dim:
                u_cand = [float(q_cur[j]) + act_scale * u_cand[j] for j in range(act_dim)]

            # Slew-rate / delta clamp against previous safe command
            if self.max_action_delta is not None and self._last_safe_rows is not None and idx < len(self._last_safe_rows):
                prev_u = self._last_safe_rows[idx]
                for j in range(act_dim):
                    delta = u_cand[j] - prev_u[j]
                    if abs(delta) > self.max_action_delta:
                        u_cand[j] = prev_u[j] + math.copysign(self.max_action_delta, delta)
                        any_modified = True

            # Joint / box clamp + optional ESDF 3D collision CBF barrier (EE point or multi-sphere cuMotion)
            a_rows: List[List[float]] = []
            b_vec: List[float] = []
            if parsed_esdf is not None and body_spheres_pos is not None:
                sph_env = body_spheres_pos[idx] if isinstance(body_spheres_pos[0][0], (list, tuple)) else body_spheres_pos  # type: ignore[index]
                jac_env_s = (
                    body_spheres_jacobians[idx]
                    if body_spheres_jacobians is not None
                    and len(body_spheres_jacobians) > 0
                    and body_spheres_jacobians[0]
                    and isinstance(body_spheres_jacobians[0][0][0], (list, tuple))  # type: ignore[index]
                    else body_spheres_jacobians
                )
                for s_i, pt_raw in enumerate(sph_env):
                    pt = [float(c) for c in pt_raw[:3]]
                    rad = float(body_spheres_radii[s_i]) if body_spheres_radii is not None and s_i < len(body_spheres_radii) else 0.05
                    if self._native_lib is not None and hasattr(self._native_lib, "esdf_query"):
                        q_res = self._native_lib.esdf_query(parsed_esdf.grid_flat, parsed_esdf.nx, parsed_esdf.ny, parsed_esdf.nz, parsed_esdf.voxel_size, parsed_esdf.origin, pt)
                    else:
                        q_res = _trilinear_esdf_python(parsed_esdf, pt)
                    d_eff = float(q_res.get("distance", 0.0)) - rad
                    grad = [float(g) for g in q_res.get("gradient", [0.0, 0.0, 1.0])]
                    min_esdf_overall = d_eff if min_esdf_overall is None else min(min_esdf_overall, d_eff)
                    rhs = -self.cbf_alpha * (d_eff - self.min_esdf_clearance_m)
                    if jac_env_s is not None and s_i < len(jac_env_s):
                        js = jac_env_s[s_i]
                        a_row = [sum(grad[r] * float(js[r][c]) for r in range(3)) / max(dt, 1e-4) for c in range(act_dim)]
                        if q_cur is not None:
                            rhs = rhs + sum(a_row[c] * float(q_cur[c]) for c in range(act_dim))
                        a_rows.append(a_row)
                        b_vec.append(rhs)
                    elif act_dim >= 3:
                        a_rows.append([grad[0], grad[1], grad[2]] + [0.0] * (act_dim - 3))
                        b_vec.append(rhs)
            elif parsed_esdf is not None and ee_pos is not None:
                if isinstance(ee_pos[0], (list, tuple)):  # type: ignore[index]
                    pt = list(ee_pos[idx])  # type: ignore[index]
                else:
                    pt = [float(c) for c in ee_pos[:3]]  # type: ignore[misc]
                if self._native_lib is not None and hasattr(self._native_lib, "esdf_query"):
                    q_res = self._native_lib.esdf_query(
                        parsed_esdf.grid_flat,
                        parsed_esdf.nx,
                        parsed_esdf.ny,
                        parsed_esdf.nz,
                        parsed_esdf.voxel_size,
                        parsed_esdf.origin,
                        pt,
                    )
                else:
                    q_res = _trilinear_esdf_python(parsed_esdf, pt)
                d_val = float(q_res.get("distance", 0.0))
                grad = [float(g) for g in q_res.get("gradient", [0.0, 0.0, 1.0])]
                in_bounds = bool(q_res.get("in_bounds", False))
                min_esdf_overall = d_val if min_esdf_overall is None else min(min_esdf_overall, d_val)
                if not in_bounds:
                    # Fail-closed outside known nvblox map
                    self.safe_stop_steps += 1
                    any_modified = True
                    status_overall = "safe_stop"
                    reason_overall = "esdf_out_of_bounds"
                    filtered_rows.append(self._safe_hold_row(q_cur, act_dim))
                    min_slack_overall = min(min_slack_overall, -1.0)
                    continue
                rhs = -self.cbf_alpha * (d_val - self.min_esdf_clearance_m)
                jac_env = None
                if ee_jacobian_rows is not None and len(ee_jacobian_rows) > 0:
                    first_el = ee_jacobian_rows[0]
                    if first_el and isinstance(first_el[0], (list, tuple)):
                        if idx < len(ee_jacobian_rows):
                            jac_env = ee_jacobian_rows[idx]
                    else:
                        jac_env = ee_jacobian_rows
                if jac_env is not None and len(jac_env) >= 3:
                    # Chain rule: n^T J * dq >= -alpha * (d - d_min), converted to q_des step
                    a_row = [
                        sum(grad[r] * float(jac_env[r][c]) for r in range(3)) / max(dt, 1e-4)
                        for c in range(act_dim)
                    ]
                    if q_cur is not None:
                        rhs = rhs + sum(a_row[c] * float(q_cur[c]) for c in range(act_dim))
                    a_rows.append(a_row)
                    b_vec.append(rhs)
                elif act_dim > 3 and str(action_space or "auto").strip().lower() == "joint":
                    # Strictly fail closed if joint-space ESDF requested without a Jacobian
                    self.safe_stop_steps += 1
                    any_modified = True
                    status_overall = "safe_stop"
                    reason_overall = "esdf_missing_joint_jacobian"
                    filtered_rows.append(self._safe_hold_row(q_cur, act_dim))
                    min_slack_overall = min(min_slack_overall, -1.0)
                    continue
                elif act_dim >= 3:
                    # Direct end-effector/base velocity command in first 3 DoFs
                    a_rows.append([grad[0], grad[1], grad[2]] + [0.0] * (act_dim - 3))
                    b_vec.append(rhs)

            # Enforce velocity, effort, and optional PD torque bounds
            if self.control_mode == "joint_vel":
                eff_lo = [-dq_lim[j] for j in range(act_dim)]
                eff_hi = [dq_lim[j] for j in range(act_dim)]
            elif self.control_mode == "joint_effort":
                eff_lo = [-self.profile.tau_max[j % self.n_dof] for j in range(act_dim)]
                eff_hi = [self.profile.tau_max[j % self.n_dof] for j in range(act_dim)]
            else:
                eff_lo = list(lo_vec)
                eff_hi = list(hi_vec)
                if q_cur is not None and len(q_cur) == act_dim and dt > 0.0:
                    for j in range(act_dim):
                        v_lim = dq_lim[j] * dt
                        eff_lo[j] = max(eff_lo[j], float(q_cur[j]) - v_lim)
                        eff_hi[j] = min(eff_hi[j], float(q_cur[j]) + v_lim)
                if self.enforce_pd_torque_bounds and q_cur is not None and len(q_cur) == act_dim:
                    for j in range(act_dim):
                        kp = max(1e-6, float(self.profile.kp_default[j % self.n_dof]))
                        kd = float(self.profile.kd_default[j % self.n_dof])
                        tmax = float(self.profile.tau_max[j % self.n_dof])
                        dqj = float(dq_cur[j]) if j < len(dq_cur) else 0.0
                        q_lo_tau = float(q_cur[j]) + (kd * dqj - tmax) / kp
                        q_hi_tau = float(q_cur[j]) + (kd * dqj + tmax) / kp
                        eff_lo[j] = max(eff_lo[j], q_lo_tau)
                        eff_hi[j] = min(eff_hi[j], q_hi_tau)
                for j in range(act_dim):
                    if eff_lo[j] > eff_hi[j]:
                        mid = 0.5 * (eff_lo[j] + eff_hi[j])
                        eff_lo[j] = mid
                        eff_hi[j] = mid

            if self._native_lib is not None and (a_rows or act_dim <= 64):
                proj = self._native_lib.cbf_filter_or_brake(
                    a_rows if a_rows else None,
                    b_vec if b_vec else None,
                    u_cand,
                    u_min=eff_lo,
                    u_max=eff_hi,
                    q_dot=dq_cur,
                    kd=self.simplex_kd,
                )
            else:
                proj = _project_halfspace_python(
                    u_cand,
                    a_rows,
                    b_vec,
                    eff_lo,
                    eff_hi,
                    dq_cur,
                    kd=self.simplex_kd,
                )

            u_safe = list(proj.get("u_filtered") or self._safe_hold_row(q_cur, act_dim))
            if self.control_mode == "scaled_nominal_offset":
                nom = [self.profile.nominal_q[j % self.n_dof] for j in range(act_dim)]
                act_scale = max(1e-6, float(self.profile.action_scale))
                u_policy = [(u_safe[j] - nom[j]) / act_scale for j in range(act_dim)]
            elif self.control_mode == "relative_offset" and q_cur is not None and len(q_cur) == act_dim:
                act_scale = max(1e-6, float(self.profile.action_scale))
                u_policy = [(u_safe[j] - float(q_cur[j])) / act_scale for j in range(act_dim)]
            else:
                u_policy = u_safe

            slack = float(proj.get("min_barrier_slack", 0.0))
            min_slack_overall = min(min_slack_overall, slack)
            if any(abs(u_policy[j] - raw_u[j]) > 1e-7 for j in range(act_dim)):
                any_modified = True
            if proj.get("backup_engaged"):
                status_overall = "simplex_braking_engaged"
                reason_overall = "esdf_or_barrier_simplex_fallback"
            filtered_rows.append(u_policy)

        if any_modified:
            self.clamped_steps += 1
        self._last_safe_rows = [list(r) for r in filtered_rows]
        if min_slack_overall > 1e8:
            min_slack_overall = 0.0

        # Record single-frame telemetry on SHM Seqlock bus if attached
        if self.shm_bus is not None and filtered_rows:
            try:
                state_vec = q_rows[0] if q_rows else ([0.0] * act_dim)
                self.shm_bus.publish_frame(
                    state=state_vec[: getattr(self.shm_bus, "state_dim", len(state_vec))],
                    u_nominal=rows[0][: getattr(self.shm_bus, "control_dim", len(rows[0]))],
                    u_filtered=filtered_rows[0][: getattr(self.shm_bus, "control_dim", len(filtered_rows[0]))],
                    min_barrier_slack=float(min_slack_overall),
                    watchdog_scale=1.0 if status_overall != "safe_stop" else 0.0,
                )
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                _LOG.warning("Failed publishing telemetry frame to SHM bus: %s", exc)

        if stale_count > 0 and status_overall == "safe":
            status_overall = "partial_safe_stop"
            reason_overall = f"partial_batch_stale_sensor:{stale_count}/{n_envs}"
        elif degraded_sensors and status_overall == "safe" and not any_modified:
            status_overall = "degraded"
            reason_overall = f"degraded_sensors:{','.join(degraded_sensors)}"

        out_container = _restore_container(filtered_rows, was_1d, template)
        return IsaacStepVerdict(
            allowed=status_overall != "safe_stop",
            status="clamped" if (any_modified and status_overall == "safe") else status_overall,
            reason="action_clamped_to_safe_envelope" if (any_modified and reason_overall == "ok") else reason_overall,
            safe_action=out_container,
            modified=any_modified,
            min_slack=round(float(min_slack_overall), 6),
            esdf_distance_m=round(min_esdf_overall, 6) if min_esdf_overall is not None else None,
            used_native_rust=self._native_lib is not None,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            degraded_sensors=degraded_sensors,
            fresh_sensors=fresh_sensors,
            stale_env_indices=stale_indices,
            stale_env_count=stale_count,
        )


def _extract_isaac_joint_state(env: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Best-effort extract `(joint_pos, joint_vel)` from an Isaac Lab env without hard coupling."""
    unwrapped = getattr(env, "unwrapped", env)
    robot = None
    scene = getattr(unwrapped, "scene", None)
    if scene is not None:
        if isinstance(scene, Mapping):
            robot = scene.get("robot")
        elif hasattr(scene, "__getitem__"):
            try:
                robot = scene["robot"]
            except Exception:
                robot = getattr(scene, "articulations", {}).get("robot") if hasattr(scene, "articulations") else None
    if robot is None:
        robot = getattr(unwrapped, "robot", None)
    data = getattr(robot, "data", None)
    if data is None:
        return None, None
    return getattr(data, "joint_pos", None), getattr(data, "joint_vel", None)


class IsaacLabActionWrapper:
    """Gymnasium-compatible ActionWrapper gating NVIDIA Isaac Lab `step(action)` calls."""

    def __init__(
        self,
        env: Any,
        safety_filter: Optional[IsaacActionSafetyFilter] = None,
        *,
        robot: str = "franka_emika_panda",
        dt: float = 0.02,
        intervention_penalty_weight: float = 0.0,
        esdf_provider: Optional[Callable[[], Any]] = None,
        ee_pos_provider: Optional[Callable[[], Any]] = None,
        sensor_timestamps_provider: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.env = env
        self.safety_filter = safety_filter or IsaacActionSafetyFilter(robot=robot)
        self.dt = float(dt)
        self.intervention_penalty_weight = float(intervention_penalty_weight)
        self.esdf_provider = esdf_provider
        self.ee_pos_provider = ee_pos_provider
        self.sensor_timestamps_provider = sensor_timestamps_provider
        self.last_verdict: Optional[IsaacStepVerdict] = None
        self._last_raw_action: Optional[Any] = None

    @property
    def unwrapped(self) -> Any:
        return getattr(self.env, "unwrapped", self.env)

    def action(self, action: Any) -> Any:
        self._last_raw_action = action
        q, dq = _extract_isaac_joint_state(self.env)
        esdf = self.esdf_provider() if self.esdf_provider is not None else None
        ee_p = self.ee_pos_provider() if self.ee_pos_provider is not None else None
        sensor_ts = self.sensor_timestamps_provider() if self.sensor_timestamps_provider is not None else None
        verdict = self.safety_filter.filter_step(
            action,
            q=q,
            dq=dq,
            dt=self.dt,
            sensor_timestamps=sensor_ts,
            esdf_grid=esdf,
            ee_pos=ee_p,
        )
        self.last_verdict = verdict
        return verdict.safe_action

    @staticmethod
    def _compute_intervention_l2(raw_act: Any, safe_act: Any) -> float:
        raw_rows, _, _ = _to_host_rows(raw_act)
        safe_rows, _, _ = _to_host_rows(safe_act)
        tot = 0.0
        for r_row, s_row in zip(raw_rows, safe_rows):
            for a, b in zip(r_row, s_row):
                if math.isfinite(a) and math.isfinite(b):
                    tot += (a - b) * (a - b)
        return round(math.sqrt(tot), 6)

    def step(self, action: Any) -> Any:
        safe_act = self.action(action)
        out = self.env.step(safe_act)
        l2_diff = self._compute_intervention_l2(action, safe_act)

        if isinstance(out, tuple) and len(out) == 5:
            obs, reward, terminated, truncated, info = out
            done_ids: List[int] = []
            try:
                t_seq = terminated.detach().cpu().tolist() if hasattr(terminated, "detach") else (terminated if isinstance(terminated, (list, tuple)) else [terminated])
                tr_seq = truncated.detach().cpu().tolist() if hasattr(truncated, "detach") else (truncated if isinstance(truncated, (list, tuple)) else [truncated])
                done_ids = [i for i, (a, b) in enumerate(zip(t_seq, tr_seq)) if bool(a) or bool(b)]
            except Exception:
                done_ids = []
            if done_ids:
                self.safety_filter.reset_envs(done_ids)
            if self.intervention_penalty_weight > 0.0 and l2_diff > 0.0:
                reward = reward - self.intervention_penalty_weight * (l2_diff * l2_diff)
            if isinstance(info, dict):
                info["aetheris"] = {
                    "intervention_l2": l2_diff,
                    "modified": bool(self.last_verdict.modified) if self.last_verdict else False,
                    "min_barrier_slack": float(self.last_verdict.min_slack) if self.last_verdict else 0.0,
                    "status": str(self.last_verdict.status) if self.last_verdict else "safe",
                    "reset_env_count": len(done_ids),
                }
            return obs, reward, terminated, truncated, info
        return out

    def reset(self, **kwargs: Any) -> Any:
        self.safety_filter.reset()
        self.last_verdict = None
        return self.env.reset(**kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)


class AetherisSafeJointActionTerm:
    """Drop-in Isaac Lab ``ManagerBasedRLEnv`` ActionTerm shield around joint targets."""

    def __init__(
        self,
        env: Any,
        robot: Union[str, IsaacRobotProfile] = "franka_emika_panda",
        *,
        control_mode: str = "scaled_nominal_offset",
        enforce_pd_torque_bounds: bool = False,
        dt: float = 0.02,
    ) -> None:
        self.env = env
        self.dt = float(dt)
        self.safety_filter = IsaacActionSafetyFilter(
            robot=robot,
            control_mode=control_mode,
            enforce_pd_torque_bounds=enforce_pd_torque_bounds,
        )
        self.raw_actions: Optional[Any] = None
        self.processed_actions: Optional[Any] = None
        self.last_verdict: Optional[IsaacStepVerdict] = None

    @property
    def action_dim(self) -> int:
        return self.safety_filter.n_dof

    def process_actions(self, actions: Any) -> Any:
        self.raw_actions = actions
        q, dq = _extract_isaac_joint_state(self.env)
        v = self.safety_filter.filter_step(actions, q=q, dq=dq, dt=self.dt)
        self.last_verdict = v
        self.processed_actions = v.safe_action
        return v.safe_action

    def reset(self, env_ids: Optional[Any] = None) -> None:
        if env_ids is None:
            self.safety_filter.reset()
        else:
            self.safety_filter.reset_envs(env_ids)


def wrap_isaac_lab_env(
    env: Any,
    *,
    robot: Union[str, IsaacRobotProfile] = "franka_emika_panda",
    safety_filter: Optional[IsaacActionSafetyFilter] = None,
    dt: float = 0.02,
    use_gymnasium_wrapper: bool = True,
) -> Any:
    """Wrap an Isaac Lab (`ManagerBasedRLEnv` / `DirectRLEnv`) environment with Microbrains safety filtering."""
    sf = safety_filter or IsaacActionSafetyFilter(robot=robot)
    if use_gymnasium_wrapper:
        try:
            import gymnasium as gym  # noqa: PLC0415

            if isinstance(env, gym.Env):
                class _GymIsaacActionSafetyWrapper(gym.ActionWrapper):
                    def __init__(self, inner_env: gym.Env) -> None:
                        super().__init__(inner_env)
                        self.safety_filter = sf
                        self.last_verdict: Optional[IsaacStepVerdict] = None

                    def action(self, act: Any) -> Any:
                        q, dq = _extract_isaac_joint_state(self.env)
                        v = self.safety_filter.filter_step(act, q=q, dq=dq, dt=dt)
                        self.last_verdict = v
                        return v.safe_action

                    def reset(self, **kwargs: Any) -> Any:
                        self.safety_filter.reset()
                        self.last_verdict = None
                        return self.env.reset(**kwargs)

                return _GymIsaacActionSafetyWrapper(env)
        except (ImportError, TypeError, AttributeError, RuntimeError) as exc:
            _LOG.debug("Gymnasium ActionWrapper fallback to duck-typed IsaacLabActionWrapper: %s", exc)
    return IsaacLabActionWrapper(env, safety_filter=sf, dt=dt)


def attach_isaac_ros2_bridge(
    rclpy_node: Any,
    safety_filter: IsaacActionSafetyFilter,
    *,
    joint_states_topic: str = "/joint_states",
    joint_cmd_in: str = "/joint_command_raw",
    joint_cmd_out: str = "/joint_command",
    cmd_vel_in: str = "/cmd_vel_raw",
    cmd_vel_out: str = "/cmd_vel",
    lidar_topic: Optional[str] = None,
    camera_topic: Optional[str] = None,
    require_rclpy_import: bool = True,
    now_fn: Optional[Callable[[], float]] = None,
) -> bool:
    """Bind ``IsaacActionSafetyFilter`` and ``AetherisSafetyLifecycleNode`` to Isaac Sim ROS 2 topics."""
    from .ros2_lifecycle_node import AetherisSafetyLifecycleNode, attach_rclpy_node

    if require_rclpy_import:
        try:
            import rclpy  # noqa: F401, PLC0415
        except Exception:
            return False

    clock_fn = now_fn or time.monotonic
    state_rx: Dict[str, Any] = {"last_obs_s": None, "q": None, "dq": None, "sensors": {}}
    multi_sensor_active = bool(lidar_topic or camera_topic)

    lifecycle = AetherisSafetyLifecycleNode(
        node_name="aetheris_isaac_safety_bridge",
        max_linear_vel_mps=safety_filter.profile.max_linear_vel_mps,
        max_state_age_ms=safety_filter.max_state_age_ms,
        min_confidence=safety_filter.min_confidence,
        ril=safety_filter.ril,
    )
    lifecycle.configure()
    lifecycle.activate()

    attach_rclpy_node(
        rclpy_node,
        lifecycle,
        cmd_vel_in=cmd_vel_in,
        cmd_vel_out=cmd_vel_out,
        require_rclpy_import=False,
        now_fn=clock_fn,
    )

    if hasattr(rclpy_node, "create_publisher") and hasattr(rclpy_node, "create_subscription"):
        pub_jcmd = rclpy_node.create_publisher(Any, joint_cmd_out, 10)

        def _on_joint_states(msg: Any) -> None:
            ts = float(clock_fn())
            state_rx["last_obs_s"] = ts
            state_rx["sensors"]["proprio"] = ts
            pos_raw = getattr(msg, "position", None) if not isinstance(msg, Mapping) else msg.get("position")
            vel_raw = getattr(msg, "velocity", None) if not isinstance(msg, Mapping) else msg.get("velocity")
            names_raw = getattr(msg, "name", None) if not isinstance(msg, Mapping) else msg.get("name")
            if pos_raw is not None:
                pos_list = [float(x) for x in pos_raw]
                if names_raw and len(names_raw) == len(pos_list) and tuple(names_raw) != safety_filter.profile.joint_names:
                    try:
                        mapper = JointOrderMapper(list(names_raw), safety_filter.profile.joint_names)
                        pos_list = mapper.to_canonical(pos_list)
                        if vel_raw is not None and len(vel_raw) == len(names_raw):
                            vel_list = mapper.to_canonical([float(x) for x in vel_raw])
                        else:
                            vel_list = None
                    except ValueError:
                        vel_list = [float(x) for x in vel_raw] if vel_raw is not None else None
                else:
                    vel_list = [float(x) for x in vel_raw] if vel_raw is not None else None
                state_rx["q"] = pos_list
                if vel_list is not None:
                    state_rx["dq"] = vel_list
            elif vel_raw is not None:
                state_rx["dq"] = [float(x) for x in vel_raw]

        def _on_lidar(_msg: Any) -> None:
            state_rx["sensors"]["lidar"] = float(clock_fn())

        def _on_camera(_msg: Any) -> None:
            state_rx["sensors"]["camera"] = float(clock_fn())

        def _on_joint_cmd(msg: Any) -> IsaacStepVerdict:
            now_val = float(clock_fn())
            obs_s = state_rx["last_obs_s"] if state_rx["last_obs_s"] is not None else now_val
            if isinstance(msg, Mapping):
                pos = list(msg.get("position", msg.get("positions", ())) or ())
                vel = msg.get("velocity", msg.get("velocities", None))
                eff = msg.get("effort", msg.get("efforts", None))
                names = list(msg.get("name", safety_filter.profile.joint_names))
            else:
                pos = list(getattr(msg, "position", ()) or ())
                vel = getattr(msg, "velocity", None)
                eff = getattr(msg, "effort", None)
                names = list(getattr(msg, "name", safety_filter.profile.joint_names))

            cmd_mapper: Optional[JointOrderMapper] = None
            eval_pos = pos
            eval_names = names
            if names and len(names) == len(pos) and tuple(names) != safety_filter.profile.joint_names:
                try:
                    cmd_mapper = JointOrderMapper(names, safety_filter.profile.joint_names)
                    eval_pos = cmd_mapper.to_canonical(pos)
                    eval_names = list(safety_filter.profile.joint_names)
                except ValueError:
                    cmd_mapper = None

            fc = lifecycle.filter_joint_command(
                eval_pos,
                velocities=vel,
                efforts=eff,
                names=eval_names,
                q_min=safety_filter.profile.q_min,
                q_max=safety_filter.profile.q_max,
                state_observed_at_s=obs_s,
                now_s=now_val,
            )
            sensor_map: Optional[Dict[str, float]] = None
            if multi_sensor_active:
                sensor_map = dict(state_rx["sensors"])
                sensor_map.setdefault("proprio", obs_s)
            if not fc.allowed:
                hold = safety_filter._safe_hold_row(state_rx["q"], len(eval_pos) or safety_filter.n_dof)
                verdict = IsaacStepVerdict(
                    allowed=False,
                    status="safe_stop",
                    reason=fc.reason,
                    safe_action=hold,
                    modified=True,
                    min_slack=-1.0,
                    used_native_rust=safety_filter._native_lib is not None,
                )
            else:
                verdict = safety_filter.filter_step(
                    eval_pos,
                    q=state_rx["q"],
                    dq=state_rx["dq"],
                    state_observed_at_s=obs_s,
                    sensor_timestamps=sensor_map,
                    now_s=now_val,
                )
            pub_positions = list(verdict.safe_action)
            if cmd_mapper is not None and len(pub_positions) == len(safety_filter.profile.joint_names):
                pub_positions = cmd_mapper.from_canonical(pub_positions)
            pub_jcmd.publish(
                {
                    "name": names,
                    "position": pub_positions,
                    "allowed": verdict.allowed,
                    "status": verdict.status,
                    "reason": verdict.reason,
                    "lifecycle_state": lifecycle.state,
                    "degraded_sensors": list(verdict.degraded_sensors),
                }
            )
            return verdict

        rclpy_node.create_subscription(Any, joint_states_topic, _on_joint_states, 10)
        rclpy_node.create_subscription(Any, joint_cmd_in, _on_joint_cmd, 10)
        cb = getattr(rclpy_node, "_aetheris_callbacks", {})
        cb["on_joint_states"] = _on_joint_states
        cb["on_joint_command"] = _on_joint_cmd
        if lidar_topic:
            rclpy_node.create_subscription(Any, lidar_topic, _on_lidar, 10)
            cb["on_lidar"] = _on_lidar
        if camera_topic:
            rclpy_node.create_subscription(Any, camera_topic, _on_camera, 10)
            cb["on_camera"] = _on_camera
        rclpy_node._aetheris_callbacks = cb
        rclpy_node._aetheris_isaac_filter = safety_filter

    return True


def isaac_diagnostics(robot: str = "franka_emika_panda") -> Dict[str, Any]:
    """Inspect installed NVIDIA Isaac / ROS 2 / GPU dependencies and Microbrains RT readiness."""
    prof = get_isaac_robot_profile(robot)
    packages = {}
    for mod_name in ("isaaclab", "isaacsim", "omni.isaac.sim", "gymnasium", "torch", "rclpy", "nvblox_msgs", "isaac_ros_cumotion"):
        try:
            packages[mod_name] = importlib.util.find_spec(mod_name) is not None
        except Exception:
            packages[mod_name] = False

    cuda_available = False
    if packages.get("torch"):
        try:
            import torch  # noqa: PLC0415

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    cdylib_path = find_aetheris_gate_cdylib()
    return {
        "ok": True,
        "robot": prof.name,
        "n_dof": prof.n_dof,
        "has_floating_base": prof.has_floating_base,
        "max_linear_vel_mps": prof.max_linear_vel_mps,
        "packages": packages,
        "cuda_available": cuda_available,
        "native_rt_cdylib_found": cdylib_path is not None,
        "native_rt_cdylib_path": cdylib_path,
        "ros2_bridge_topics": {
            "joint_states": "/joint_states",
            "joint_command_raw": "/joint_command_raw",
            "joint_command_safe": "/joint_command",
        },
        "env_var_isaac_domain": str(os.environ.get("ROS_DOMAIN_ID") or "0"),
    }


__all__ = [
    "AetherisSafeJointActionTerm",
    "CumotionSphereSpec",
    "ISAAC_ROBOT_PROFILES",
    "IsaacActionSafetyFilter",
    "IsaacLabActionWrapper",
    "IsaacRobotProfile",
    "IsaacStepVerdict",
    "JointOrderMapper",
    "NvbloxEsdfGrid",
    "attach_isaac_ros2_bridge",
    "get_isaac_robot_profile",
    "isaac_diagnostics",
    "parse_cumotion_xrdf",
    "parse_nvblox_distance_slice",
    "profile_from_isaac_articulation",
    "wrap_isaac_lab_env",
]
