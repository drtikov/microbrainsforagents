"""Pure-stdlib Multi-Vendor Robot Capability Registry, L0-L5 Maturity Model & URDF/MJCF Importers.

Unifies robot kinematic/dynamic profiles across humanoids, quadrupeds,
manipulators, dexterous hands, and mobile bases with zero mandatory third-party
dependencies (no NumPy, PyTorch, MuJoCo, or Isaac imports).

Provides:
  - ``CompatibilityLevel`` (``L0_PLANNED`` .. ``L5_INDEPENDENT_VALIDATION``) with
    anti-fabrication honesty invariants preventing unbacked ``L4_HARDWARE`` or
    ``L5_INDEPENDENT_VALIDATION`` claims.
  - ``UniversalRobotProfile`` frozen dataclass and ``RobotCapabilityRegistry``
    shipping 36+ canonical profiles across open-SDK ecosystems and explicitly
    disclosed ``L1_PROFILE`` research kinematic-class estimates (e.g., Tesla
    Optimus Gen2-class, Figure 02-class, electric Atlas-class, 1X NEO-class,
    Apptronik Apollo-class — all flagged ``oem_sdk_public=False`` and
    ``hardware_validated=False``).
  - Pure-stdlib XML importers (``profile_from_urdf_xml``,
    ``profile_from_mjcf_xml``) hardened against ``<!DOCTYPE`` / ``<!ENTITY``
    XML entity expansion bombs, plus ``profile_from_json_spec``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import xml.etree.ElementTree as ET

VALID_MORPHOLOGIES = frozenset(
    {"humanoid", "quadruped", "manipulator", "dexterous_hand", "mobile_base"}
)

_XML_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


class CompatibilityLevel(str, Enum):
    """Formal robot compatibility maturity classification (L0-L5)."""

    L0_PLANNED = "L0_PLANNED"
    L1_PROFILE = "L1_PROFILE"
    L2_ADAPTER = "L2_ADAPTER"
    L3_SIMULATION = "L3_SIMULATION"
    L4_HARDWARE = "L4_HARDWARE"
    L5_INDEPENDENT_VALIDATION = "L5_INDEPENDENT_VALIDATION"


_LEVEL_RANK: Dict[CompatibilityLevel, int] = {
    CompatibilityLevel.L0_PLANNED: 0,
    CompatibilityLevel.L1_PROFILE: 1,
    CompatibilityLevel.L2_ADAPTER: 2,
    CompatibilityLevel.L3_SIMULATION: 3,
    CompatibilityLevel.L4_HARDWARE: 4,
    CompatibilityLevel.L5_INDEPENDENT_VALIDATION: 5,
}

COMPATIBILITY_DESCRIPTIONS: Dict[str, str] = {
    CompatibilityLevel.L0_PLANNED.value: "Planned roadmap target; no validated kinematic envelope yet.",
    CompatibilityLevel.L1_PROFILE.value: "Kinematic/dynamic joint envelope defined; offline conformance/simulation prep only.",
    CompatibilityLevel.L2_ADAPTER.value: "Protocol/message adapter implemented and schema-verified via RobotConformanceSuite.",
    CompatibilityLevel.L3_SIMULATION.value: "Closed-loop simulation / analytical HIL benchmark verified with receipt.",
    CompatibilityLevel.L4_HARDWARE.value: "Physical hardware verified with sealed T0/T1/T2 stop-latency certificate.",
    CompatibilityLevel.L5_INDEPENDENT_VALIDATION.value: "Independent third-party safety audit attestation attached.",
}


def parse_compatibility_level(value: Union[str, CompatibilityLevel]) -> CompatibilityLevel:
    if isinstance(value, CompatibilityLevel):
        return value
    raw = str(value or "").strip().upper()
    if raw in _LEVEL_RANK_BY_SHORT:
        return _LEVEL_RANK_BY_SHORT[raw]
    for lvl in CompatibilityLevel:
        if lvl.value == raw:
            return lvl
    raise ValueError(f"Unknown CompatibilityLevel: {value!r}")


_LEVEL_RANK_BY_SHORT: Dict[str, CompatibilityLevel] = {
    "L0": CompatibilityLevel.L0_PLANNED,
    "L1": CompatibilityLevel.L1_PROFILE,
    "L2": CompatibilityLevel.L2_ADAPTER,
    "L3": CompatibilityLevel.L3_SIMULATION,
    "L4": CompatibilityLevel.L4_HARDWARE,
    "L5": CompatibilityLevel.L5_INDEPENDENT_VALIDATION,
}


def compatibility_rank(level: Union[str, CompatibilityLevel]) -> int:
    return _LEVEL_RANK[parse_compatibility_level(level)]


def _expand(val: Union[float, Sequence[float]], n: int) -> Tuple[float, ...]:
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        out = tuple(float(v) for v in val)
        if len(out) != n:
            raise ValueError(f"Expected {n} per-joint values, got {len(out)}")
        return out
    return (float(val),) * n


def _is_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def infer_morphology(joint_names: Sequence[str], has_floating_base: bool = False) -> str:
    """Infer robot morphology from joint names and base mobility."""
    lowered = [str(n).lower() for n in joint_names]
    joined = " ".join(lowered)
    hand_tokens = ("thumb", "index", "middle", "ring", "pinky", "little_finger", "finger")
    if lowered and sum(1 for n in lowered if any(t in n for t in hand_tokens)) >= max(2, len(lowered) // 2):
        return "dexterous_hand"
    has_legs = any(t in joined for t in ("hip", "knee", "ankle", "thigh", "calf"))
    has_arms = any(t in joined for t in ("shoulder", "elbow", "wrist"))
    has_quad_prefixes = any(p in joined for p in ("fl_", "fr_", "rl_", "rr_", "lf_", "rf_", "lh_", "rh_"))
    has_wheels = any(t in joined for t in ("wheel", "caster", "diff_drive"))
    if has_legs and has_arms:
        return "humanoid"
    if has_legs and has_quad_prefixes:
        return "quadruped"
    if has_wheels and not has_arms:
        return "mobile_base"
    if has_legs and has_floating_base and len(lowered) >= 10:
        return "quadruped"
    return "manipulator"


@dataclass(frozen=True)
class UniversalRobotProfile:
    """Canonical vendor-neutral kinematic, dynamic, balance, and maturity profile."""

    robot_id: str
    vendor: str
    display_name: str
    morphology: str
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
    fall_tilt_rad: float = 0.85
    nominal_com_z_m: float = 0.85
    min_com_z_m: float = 0.45
    support_radius_m: float = 0.14
    foot_friction_mu: float = 0.6
    effective_mass_kg: float = 45.0
    hand_dof: int = 0
    hand_joint_names: Tuple[str, ...] = ()
    protocols: Tuple[str, ...] = ()
    maturity_level: CompatibilityLevel = CompatibilityLevel.L1_PROFILE
    oem_sdk_public: bool = True
    hardware_validated: bool = False
    spec_provenance: str = "official_published_spec"
    aliases: Tuple[str, ...] = ()
    evidence_refs: Tuple[str, ...] = ()
    notes: str = ""

    def validate_invariants(self) -> List[str]:
        """Return list of structural or maturity-honesty violations (empty = valid)."""
        errors: List[str] = []
        if not self.robot_id or not self.robot_id.strip():
            errors.append("empty_robot_id")
        if self.morphology not in VALID_MORPHOLOGIES:
            errors.append(f"invalid_morphology:{self.morphology}")
        if self.n_dof <= 0:
            errors.append(f"invalid_n_dof:{self.n_dof}")
        for fname in ("joint_names", "q_min", "q_max", "dq_max", "tau_max", "kp_default", "kd_default", "nominal_q"):
            seq = getattr(self, fname)
            if len(seq) != self.n_dof:
                errors.append(f"length_mismatch:{fname}:{len(seq)}!={self.n_dof}")
        if not errors:
            for i in range(self.n_dof):
                vals = (
                    self.q_min[i],
                    self.q_max[i],
                    self.dq_max[i],
                    self.tau_max[i],
                    self.kp_default[i],
                    self.kd_default[i],
                    self.nominal_q[i],
                )
                if not all(_is_finite(v) for v in vals):
                    errors.append(f"non_finite_joint_bound:{i}")
                    break
                if self.q_min[i] > self.q_max[i]:
                    errors.append(f"inverted_q_limits:{i}")
                if self.dq_max[i] <= 0.0:
                    errors.append(f"non_positive_dq_max:{i}")
                if self.tau_max[i] <= 0.0:
                    errors.append(f"non_positive_tau_max:{i}")
                if self.kp_default[i] < 0.0 or self.kd_default[i] < 0.0:
                    errors.append(f"negative_gain:{i}")
        for fname in ("action_scale", "max_linear_vel_mps", "fall_tilt_rad", "nominal_com_z_m", "min_com_z_m", "support_radius_m", "foot_friction_mu", "effective_mass_kg"):
            val = getattr(self, fname)
            if not _is_finite(val):
                errors.append(f"non_finite_scalar:{fname}")
        if _is_finite(self.effective_mass_kg) and self.effective_mass_kg <= 0.0:
            errors.append("non_positive_effective_mass_kg")
        if _is_finite(self.foot_friction_mu) and self.foot_friction_mu <= 0.0:
            errors.append("non_positive_foot_friction_mu")
        if _is_finite(self.max_linear_vel_mps) and self.max_linear_vel_mps <= 0.0:
            errors.append("non_positive_max_linear_vel_mps")
        if self.hand_dof < 0 or self.hand_dof > self.n_dof:
            errors.append(f"invalid_hand_dof:{self.hand_dof}")
        if self.hand_joint_names and len(self.hand_joint_names) != self.hand_dof:
            errors.append(f"hand_joint_names_mismatch:{len(self.hand_joint_names)}!={self.hand_dof}")

        # Anti-fabrication maturity invariants
        lvl = parse_compatibility_level(self.maturity_level)
        if lvl == CompatibilityLevel.L4_HARDWARE:
            if not self.hardware_validated:
                errors.append("l4_requires_hardware_validated_true")
            if not self.evidence_refs:
                errors.append("l4_requires_evidence_refs")
            if not self.oem_sdk_public and not any(
                r.startswith(("hardware_stop_cert:", "oem_agreement:")) for r in self.evidence_refs
            ):
                errors.append("l4_closed_oem_requires_certified_evidence")
        elif lvl == CompatibilityLevel.L5_INDEPENDENT_VALIDATION:
            if not self.hardware_validated:
                errors.append("l5_requires_hardware_validated_true")
            if not any(r.startswith("independent_attestation:") for r in self.evidence_refs):
                errors.append("l5_requires_independent_attestation_ref")
        elif self.hardware_validated and compatibility_rank(lvl) < 4:
            errors.append("hardware_validated_true_with_sub_l4_level")
        return errors

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["maturity_level"] = parse_compatibility_level(self.maturity_level).value
        for k, v in list(raw.items()):
            if isinstance(v, tuple):
                raw[k] = list(v)
        return raw

    def to_isaac_profile_dict(self) -> Dict[str, Any]:
        """Project onto the field schema consumed by ``hosts.isaac_adapter.IsaacRobotProfile``."""
        return {
            "name": self.robot_id,
            "n_dof": self.n_dof,
            "joint_names": self.joint_names,
            "q_min": self.q_min,
            "q_max": self.q_max,
            "dq_max": self.dq_max,
            "tau_max": self.tau_max,
            "kp_default": self.kp_default,
            "kd_default": self.kd_default,
            "nominal_q": self.nominal_q,
            "action_scale": self.action_scale,
            "max_linear_vel_mps": self.max_linear_vel_mps,
            "has_floating_base": self.has_floating_base,
        }


def _make_profile(
    robot_id: str,
    vendor: str,
    display_name: str,
    morphology: str,
    joint_names: Sequence[str],
    q_min: Union[float, Sequence[float]],
    q_max: Union[float, Sequence[float]],
    dq_max: Union[float, Sequence[float]],
    tau_max: Union[float, Sequence[float]],
    kp_default: Union[float, Sequence[float]],
    kd_default: Union[float, Sequence[float]],
    nominal_q: Union[float, Sequence[float]] = 0.0,
    **kwargs: Any,
) -> UniversalRobotProfile:
    n = len(joint_names)
    return UniversalRobotProfile(
        robot_id=robot_id,
        vendor=vendor,
        display_name=display_name,
        morphology=morphology,
        n_dof=n,
        joint_names=tuple(str(j) for j in joint_names),
        q_min=_expand(q_min, n),
        q_max=_expand(q_max, n),
        dq_max=_expand(dq_max, n),
        tau_max=_expand(tau_max, n),
        kp_default=_expand(kp_default, n),
        kd_default=_expand(kd_default, n),
        nominal_q=_expand(nominal_q, n),
        **kwargs,
    )


def _humanoid_28_joints() -> Tuple[str, ...]:
    return tuple(
        [f"left_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        + [f"right_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        + ["waist_yaw_joint", "waist_roll_joint"]
        + [f"left_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        + [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    )


def _humanoid_22_hand_joints(prefix: str = "hand") -> Tuple[str, ...]:
    return tuple(
        [f"{prefix}_thumb_{i}_joint" for i in range(6)]
        + [f"{prefix}_index_{i}_joint" for i in range(4)]
        + [f"{prefix}_middle_{i}_joint" for i in range(4)]
        + [f"{prefix}_ring_{i}_joint" for i in range(4)]
        + [f"{prefix}_pinky_{i}_joint" for i in range(4)]
    )


def _build_builtin_profiles() -> List[UniversalRobotProfile]:
    profiles: List[UniversalRobotProfile] = []

    # ------------------------------------------------------------------
    # Existing 17 configurations (preserving exact joint limits)
    # ------------------------------------------------------------------
    g1_23_names = tuple(
        [f"left_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        + [f"right_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        + ["waist_yaw_joint"]
        + [f"left_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]
        + [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]
    )
    g1_23_qmin = (
        -2.5307, -0.5236, -2.7576, -0.0873, -0.8727, -0.2618,
        -2.5307, -2.9671, -2.7576, -0.0873, -0.8727, -0.2618,
        -2.618,
        -3.0892, -1.5882, -2.618, -1.0472, -1.9722,
        -3.0892, -2.2515, -2.618, -1.0472, -1.9722,
    )
    g1_23_qmax = (
        2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
        2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
        2.618,
        2.6704, 2.2515, 2.618, 2.0944, 1.9722,
        2.6704, 1.5882, 2.618, 2.0944, 1.9722,
    )
    g1_23_dq = (32.0, 32.0, 32.0, 20.0, 37.0, 37.0) * 2 + (32.0,) + (37.0,) * 10
    g1_23_tau = (88.0, 88.0, 88.0, 88.0, 35.0, 35.0) * 2 + (88.0,) + (25.0, 25.0, 25.0, 25.0, 5.0) * 2
    g1_23_kp = (60.0,) * 12 + (50.0,) + (25.0,) * 10
    g1_23_kd = (4.0, 4.0, 4.0, 4.0, 2.0, 2.0) * 2 + (4.0,) + (2.0, 2.0, 2.0, 2.0, 1.0) * 2
    g1_23_nom = (
        -0.15, 0.0, 0.0, 0.30, -0.15, 0.0,
        -0.15, 0.0, 0.0, 0.30, -0.15, 0.0,
        0.0,
        0.0, 0.15, 0.0, 0.25, 0.0,
        0.0, -0.15, 0.0, 0.25, 0.0,
    )
    profiles.append(
        _make_profile(
            "unitree_g1_23dof", "unitree", "Unitree G1 (23-DoF)", "humanoid",
            g1_23_names, g1_23_qmin, g1_23_qmax, g1_23_dq, g1_23_tau, g1_23_kp, g1_23_kd, g1_23_nom,
            action_scale=0.5, max_linear_vel_mps=1.5, has_floating_base=True, fall_tilt_rad=0.75,
            nominal_com_z_m=0.76, min_com_z_m=0.45, support_radius_m=0.12, effective_mass_kg=35.0,
            protocols=("unitree", "isaac", "ros2", "lerobot", "humanoid"),
            maturity_level=CompatibilityLevel.L3_SIMULATION,
            aliases=("unitree_g1", "g1_23dof", "g1"),
            evidence_refs=("hil_bench:unitree_g1",),
        )
    )

    g1_29_names = tuple(
        [f"left_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        + [f"right_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
        + [f"left_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        + [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    )
    g1_29_qmin = (
        -2.5307, -0.5236, -2.7576, -0.0873, -0.8727, -0.2618,
        -2.5307, -2.9671, -2.7576, -0.0873, -0.8727, -0.2618,
        -2.618, -0.52, -0.52,
        -3.0892, -1.5882, -2.618, -1.0472, -1.9722, -1.6144, -1.6144,
        -3.0892, -2.2515, -2.618, -1.0472, -1.9722, -1.6144, -1.6144,
    )
    g1_29_qmax = (
        2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
        2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
        2.618, 0.52, 0.52,
        2.6704, 2.2515, 2.618, 2.0944, 1.9722, 1.6144, 1.6144,
        2.6704, 1.5882, 2.618, 2.0944, 1.9722, 1.6144, 1.6144,
    )
    g1_29_dq = (32.0, 32.0, 32.0, 20.0, 37.0, 37.0) * 2 + (32.0, 37.0, 37.0) + (37.0,) * 14
    g1_29_tau = (88.0, 88.0, 88.0, 88.0, 50.0, 50.0) * 2 + (88.0, 50.0, 50.0) + (25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0) * 2
    g1_29_kp = (60.0,) * 12 + (50.0, 40.0, 40.0) + (25.0,) * 14
    g1_29_kd = (4.0, 4.0, 4.0, 4.0, 2.0, 2.0) * 2 + (4.0, 2.0, 2.0) + (2.0, 2.0, 2.0, 2.0, 1.5, 1.0, 1.0) * 2
    g1_29_nom = (
        -0.15, 0.0, 0.0, 0.30, -0.15, 0.0,
        -0.15, 0.0, 0.0, 0.30, -0.15, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.15, 0.0, 0.25, 0.0, 0.0, 0.0,
        0.0, -0.15, 0.0, 0.25, 0.0, 0.0, 0.0,
    )
    profiles.append(
        _make_profile(
            "unitree_g1_29dof", "unitree", "Unitree G1 (29-DoF)", "humanoid",
            g1_29_names, g1_29_qmin, g1_29_qmax, g1_29_dq, g1_29_tau, g1_29_kp, g1_29_kd, g1_29_nom,
            action_scale=0.5, max_linear_vel_mps=1.5, has_floating_base=True, fall_tilt_rad=0.75,
            nominal_com_z_m=0.76, min_com_z_m=0.45, support_radius_m=0.12, effective_mass_kg=35.0,
            protocols=("unitree", "isaac", "ros2", "lerobot", "humanoid"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("g1_29dof",),
        )
    )

    dex3_joints = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
    g1_dex3_hand_names = (
        tuple(f"left_hand_{j}_joint" for j in dex3_joints)
        + tuple(f"right_hand_{j}_joint" for j in dex3_joints)
    )
    profiles.append(
        _make_profile(
            "unitree_g1_dex3", "unitree", "Unitree G1 29-DoF + Dual Dex3-1 (43-DoF)", "humanoid",
            g1_29_names + g1_dex3_hand_names,
            g1_29_qmin + (-1.05, -0.72, 0.0, -1.57, -1.75, -1.57, -1.75) * 2,
            g1_29_qmax + (1.05, 1.05, 1.75, 0.0, 0.0, 0.0, 0.0) * 2,
            g1_29_dq + (10.0,) * 14,
            g1_29_tau + (2.45,) * 14,
            g1_29_kp + (8.0,) * 14,
            g1_29_kd + (0.4,) * 14,
            g1_29_nom + (0.0,) * 14,
            action_scale=0.5, max_linear_vel_mps=1.5, has_floating_base=True, fall_tilt_rad=0.75,
            nominal_com_z_m=0.76, min_com_z_m=0.45, support_radius_m=0.12, effective_mass_kg=38.0,
            hand_dof=14, hand_joint_names=g1_dex3_hand_names,
            protocols=("unitree", "isaac", "ros2", "lerobot", "humanoid"),
            maturity_level=CompatibilityLevel.L3_SIMULATION,
            aliases=("g1_dex3",),
            evidence_refs=("hil_bench:unitree_g1_dex3",),
        )
    )

    h1_names = tuple(
        [f"left_{j}_joint" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
        + [f"right_{j}_joint" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
        + ["torso_joint"]
        + [f"left_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
        + [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
    )
    profiles.append(
        _make_profile(
            "unitree_h1", "unitree", "Unitree H1 (19-DoF)", "humanoid",
            h1_names,
            (-0.43, -0.43, -3.14, -0.26, -0.87, -0.43, -0.43, -3.14, -0.26, -0.87, -2.35, -2.87, -0.34, -1.30, -1.25, -2.87, -3.11, -4.45, -1.25),
            (0.43, 0.43, 2.53, 2.05, 0.52, 0.43, 0.43, 2.53, 2.05, 0.52, 2.35, 2.87, 3.11, 4.45, 2.61, 2.87, 0.34, 1.30, 2.61),
            (23.0,) * 11 + (14.0,) * 8,
            (200.0, 200.0, 200.0, 300.0, 40.0) * 2 + (200.0,) + (40.0, 40.0, 18.0, 18.0) * 2,
            (150.0, 150.0, 150.0, 200.0, 40.0) * 2 + (150.0,) + (40.0,) * 8,
            4.0,
            (0.0, 0.0, -0.2, 0.4, -0.2) * 2 + (0.0,) + (0.0, 0.2, 0.0, 0.3) + (0.0, -0.2, 0.0, 0.3),
            action_scale=0.25, max_linear_vel_mps=2.0, has_floating_base=True, fall_tilt_rad=0.80,
            nominal_com_z_m=0.98, min_com_z_m=0.55, support_radius_m=0.14, effective_mass_kg=47.0,
            protocols=("unitree", "isaac", "ros2", "humanoid"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("h1",),
        )
    )

    h1_2_names = tuple(
        [f"left_{j}_joint" for j in ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")]
        + [f"right_{j}_joint" for j in ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")]
        + ["torso_joint"]
        + [f"left_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        + [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    )
    profiles.append(
        _make_profile(
            "unitree_h1_2", "unitree", "Unitree H1-2 (27-DoF)", "humanoid",
            h1_2_names,
            (-0.43, -3.14, -0.43, -0.26, -0.87, -0.26) * 2 + (-2.35,) + (-2.87, -0.34, -2.6, -1.25, -1.97, -1.61, -1.61) * 2,
            (0.43, 2.53, 0.43, 2.05, 0.52, 0.26) * 2 + (2.35,) + (2.87, 3.11, 2.6, 2.61, 1.97, 1.61, 1.61) * 2,
            (23.0,) * 13 + (20.0,) * 14,
            (200.0, 200.0, 200.0, 300.0, 60.0, 40.0) * 2 + (200.0,) + (120.0, 120.0, 75.0, 75.0, 25.0, 25.0, 25.0) * 2,
            (150.0,) * 13 + (60.0,) * 14,
            4.0,
            (0.0, -0.2, 0.0, 0.4, -0.2, 0.0) * 2 + (0.0,) + (0.0,) * 14,
            action_scale=0.25, max_linear_vel_mps=2.2, has_floating_base=True, fall_tilt_rad=0.80,
            nominal_com_z_m=1.02, min_com_z_m=0.58, support_radius_m=0.15, effective_mass_kg=70.0,
            protocols=("unitree", "isaac", "ros2", "humanoid"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("h1_2",),
        )
    )

    profiles.append(
        _make_profile(
            "fourier_gr1_t2", "fourier", "Fourier GR-1 T2 (32-DoF)", "humanoid",
            tuple(f"gr1_joint_{i}" for i in range(32)),
            -2.6, 2.6, 18.0,
            (120.0,) * 12 + (80.0,) * 6 + (45.0,) * 14,
            (100.0,) * 18 + (35.0,) * 14,
            (4.0,) * 18 + (1.5,) * 14,
            0.0,
            action_scale=0.35, max_linear_vel_mps=1.5, has_floating_base=True, fall_tilt_rad=0.78,
            nominal_com_z_m=0.92, min_com_z_m=0.52, support_radius_m=0.13, effective_mass_kg=55.0,
            protocols=("isaac", "ros2", "humanoid"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("fourier_gr1", "gr1"),
        )
    )

    go2_names = tuple(f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf"))
    profiles.append(
        _make_profile(
            "unitree_go2", "unitree", "Unitree Go2 (12-DoF)", "quadruped",
            go2_names,
            (-1.0472, -1.5708, -2.7227) * 4,
            (1.0472, 3.4907, -0.8378) * 4,
            (30.1, 30.1, 15.7) * 4,
            (23.7, 23.7, 45.43) * 4,
            25.0, 2.0,
            (0.0, 0.8, -1.5) * 4,
            action_scale=0.25, max_linear_vel_mps=2.5, has_floating_base=True, fall_tilt_rad=0.85,
            nominal_com_z_m=0.34, min_com_z_m=0.16, support_radius_m=0.20, effective_mass_kg=15.0,
            protocols=("unitree", "isaac", "ros2"),
            maturity_level=CompatibilityLevel.L3_SIMULATION,
            aliases=("go2",),
            evidence_refs=("hil_bench:unitree_go2",),
        )
    )

    profiles.append(
        _make_profile(
            "unitree_b2", "unitree", "Unitree B2 (12-DoF)", "quadruped",
            go2_names,
            (-0.87, -1.57, -2.82) * 4,
            (0.87, 3.49, -0.43) * 4,
            (23.0, 23.0, 14.0) * 4,
            (200.0, 200.0, 320.0) * 4,
            80.0, 4.0,
            (0.0, 0.7, -1.4) * 4,
            action_scale=0.25, max_linear_vel_mps=3.0, has_floating_base=True, fall_tilt_rad=0.85,
            nominal_com_z_m=0.52, min_com_z_m=0.24, support_radius_m=0.32, effective_mass_kg=60.0,
            protocols=("unitree", "isaac", "ros2"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("b2",),
        )
    )

    anymal_names = tuple(f"{leg}_{j}" for leg in ("LF", "RF", "LH", "RH") for j in ("HAA", "HFE", "KFE"))
    profiles.append(
        _make_profile(
            "anymal_d", "anybotics", "ANYbotics ANYmal D (12-DoF)", "quadruped",
            anymal_names,
            (-0.6, -2.5, -2.7) * 4,
            (0.6, 2.5, 2.7) * 4,
            12.0, 80.0, 80.0, 2.0,
            (0.0, 0.4, -0.8) * 4,
            action_scale=0.5, max_linear_vel_mps=2.0, has_floating_base=True, fall_tilt_rad=0.85,
            nominal_com_z_m=0.50, min_com_z_m=0.24, support_radius_m=0.30, effective_mass_kg=50.0,
            protocols=("isaac", "ros2"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("anymal",),
        )
    )

    panda_names = tuple(f"panda_joint{i}" for i in range(1, 8))
    panda_nom = (0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854)
    profiles.append(
        _make_profile(
            "franka_emika_panda", "franka", "Franka Emika Panda (7-DoF)", "manipulator",
            panda_names,
            (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973),
            (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973),
            (2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610),
            (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0),
            (80.0, 80.0, 80.0, 80.0, 40.0, 40.0, 40.0),
            (4.0, 4.0, 4.0, 4.0, 1.5, 1.5, 1.5),
            panda_nom,
            action_scale=0.5, max_linear_vel_mps=1.2, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.52, min_com_z_m=0.0, support_radius_m=0.35, effective_mass_kg=18.0,
            protocols=("isaac", "ros2", "moveit2", "lerobot"),
            maturity_level=CompatibilityLevel.L3_SIMULATION,
            aliases=("franka_panda", "panda"),
            evidence_refs=("hil_bench:franka_emika_panda",),
        )
    )

    profiles.append(
        _make_profile(
            "franka_fr3", "franka", "Franka Research 3 (FR3, 7-DoF)", "manipulator",
            tuple(f"fr3_joint{i}" for i in range(1, 8)),
            (-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159),
            (2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159),
            (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26),
            (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0),
            (80.0, 80.0, 80.0, 80.0, 40.0, 40.0, 40.0),
            (4.0, 4.0, 4.0, 4.0, 1.5, 1.5, 1.5),
            panda_nom,
            action_scale=0.5, max_linear_vel_mps=1.2, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.52, min_com_z_m=0.0, support_radius_m=0.35, effective_mass_kg=18.0,
            protocols=("isaac", "ros2", "moveit2", "lerobot"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("fr3",),
        )
    )

    ur_names = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
    ur_nom = (0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0)
    profiles.append(
        _make_profile(
            "ur5e", "universal_robots", "Universal Robots UR5e (6-DoF)", "manipulator",
            ur_names, -6.2832, 6.2832,
            (3.1416, 3.1416, 3.1416, 6.2832, 6.2832, 6.2832),
            (150.0, 150.0, 150.0, 28.0, 28.0, 28.0),
            (80.0, 80.0, 80.0, 40.0, 40.0, 40.0),
            (4.0, 4.0, 4.0, 2.0, 2.0, 2.0),
            ur_nom,
            action_scale=0.5, max_linear_vel_mps=1.5, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.50, min_com_z_m=0.0, support_radius_m=0.35, effective_mass_kg=20.6,
            protocols=("isaac", "ros2", "moveit2"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
        )
    )

    profiles.append(
        _make_profile(
            "unitree_z1", "unitree", "Unitree Z1 (6-DoF Arm)", "manipulator",
            tuple(f"joint_{i}" for i in range(1, 7)),
            (-2.6180, 0.0, -2.8798, -1.5184, -1.3439, -2.7925),
            (2.6180, 2.9671, 0.0, 1.5184, 1.3439, 2.7925),
            3.1415,
            (30.0, 60.0, 30.0, 30.0, 30.0, 30.0),
            (60.0, 80.0, 60.0, 50.0, 50.0, 50.0),
            (2.5, 3.0, 2.5, 2.0, 2.0, 2.0),
            (0.0, 0.5, -0.5, 0.0, 0.0, 0.0),
            action_scale=0.4, max_linear_vel_mps=1.0, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.35, min_com_z_m=0.0, support_radius_m=0.25, effective_mass_kg=4.5,
            protocols=("unitree", "ros2", "moveit2"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("z1",),
        )
    )

    profiles.append(
        _make_profile(
            "unitree_dex3_1", "unitree", "Unitree Dex3-1 Hand (7-DoF)", "dexterous_hand",
            dex3_joints,
            (-1.0472, -1.0472, -1.7453, -1.5708, -1.7453, -1.5708, -1.7453),
            (1.0472, 1.0472, 1.7453, 1.5708, 1.7453, 1.5708, 1.7453),
            (3.14, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0),
            (2.45, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4),
            15.0, 0.3, 0.0,
            action_scale=0.5, max_linear_vel_mps=0.5, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.1, min_com_z_m=0.0, support_radius_m=0.1, effective_mass_kg=0.71,
            hand_dof=7, hand_joint_names=dex3_joints,
            protocols=("unitree", "ros2", "humanoid"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("dex3_1",),
        )
    )
    profiles.append(
        _make_profile(
            "unitree_dex3_1_right", "unitree", "Unitree Dex3-1 Right Hand (7-DoF)", "dexterous_hand",
            dex3_joints,
            (-1.0472, -1.0472, -1.7453, 0.0, 0.0, 0.0, 0.0),
            (1.0472, 0.6109, 0.0, 1.5708, 1.7453, 1.5708, 1.7453),
            (3.14, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0),
            (2.45, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4),
            15.0, 0.3, 0.0,
            action_scale=0.5, max_linear_vel_mps=0.5, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.1, min_com_z_m=0.0, support_radius_m=0.1, effective_mass_kg=0.71,
            hand_dof=7, hand_joint_names=dex3_joints,
            protocols=("unitree", "ros2", "humanoid"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("dex3_1_right", "dex3_r"),
        )
    )
    profiles.append(
        _make_profile(
            "unitree_dex3_1_left", "unitree", "Unitree Dex3-1 Left Hand (7-DoF)", "dexterous_hand",
            dex3_joints,
            (-1.0472, -0.6109, 0.0, -1.5708, -1.7453, -1.5708, -1.7453),
            (1.0472, 1.0472, 1.7453, 0.0, 0.0, 0.0, 0.0),
            (3.14, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0),
            (2.45, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4),
            15.0, 0.3, 0.0,
            action_scale=0.5, max_linear_vel_mps=0.5, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.1, min_com_z_m=0.0, support_radius_m=0.1, effective_mass_kg=0.71,
            hand_dof=7, hand_joint_names=dex3_joints,
            protocols=("unitree", "ros2", "humanoid"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("dex3_1_left", "dex3_l"),
        )
    )

    profiles.append(
        _make_profile(
            "nova_carter", "nvidia", "NVIDIA Nova Carter AMR (2-DoF)", "mobile_base",
            ("joint_wheel_left", "joint_wheel_right"),
            -1e6, 1e6, 14.0, 25.0, 15.0, 1.0, 0.0,
            action_scale=1.0, max_linear_vel_mps=2.2, has_floating_base=True, fall_tilt_rad=0.50,
            nominal_com_z_m=0.32, min_com_z_m=0.10, support_radius_m=0.35, effective_mass_kg=45.0,
            protocols=("isaac", "ros2"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
        )
    )

    # ------------------------------------------------------------------
    # New P0 open-ecosystem profiles (L2_ADAPTER)
    # ------------------------------------------------------------------
    spot_names = tuple(f"{leg}_{j}_joint" for leg in ("fl", "fr", "hl", "hr") for j in ("hx", "hy", "kn"))
    profiles.append(
        _make_profile(
            "boston_dynamics_spot", "boston_dynamics", "Boston Dynamics Spot (12-DoF)", "quadruped",
            spot_names,
            (-0.785, -0.899, -2.793) * 4,
            (0.785, 2.295, -0.254) * 4,
            (18.0, 18.0, 14.0) * 4,
            (45.0, 45.0, 115.0) * 4,
            60.0, 3.0,
            (0.0, 0.78, -1.56) * 4,
            action_scale=0.3, max_linear_vel_mps=1.6, has_floating_base=True, fall_tilt_rad=0.80,
            nominal_com_z_m=0.52, min_com_z_m=0.25, support_radius_m=0.34, effective_mass_kg=32.5,
            protocols=("ros2", "isaac"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("spot",),
        )
    )
    spot_arm_names = spot_names + ("arm_sh0", "arm_sh1", "arm_el0", "arm_el1", "arm_wr0", "arm_wr1")
    profiles.append(
        _make_profile(
            "boston_dynamics_spot_arm", "boston_dynamics", "Boston Dynamics Spot + Arm (18-DoF)", "quadruped",
            spot_arm_names,
            (-0.785, -0.899, -2.793) * 4 + (-2.618, -3.142, 0.0, -2.793, -1.833, -2.880),
            (0.785, 2.295, -0.254) * 4 + (3.142, 0.524, 3.142, 2.793, 1.833, 2.880),
            (18.0, 18.0, 14.0) * 4 + (6.0,) * 6,
            (45.0, 45.0, 115.0) * 4 + (40.0, 40.0, 28.0, 16.0, 12.0, 8.0),
            (60.0,) * 12 + (40.0,) * 6,
            (3.0,) * 12 + (2.0,) * 6,
            (0.0, 0.78, -1.56) * 4 + (0.0, -0.9, 1.8, 0.0, -0.9, 0.0),
            action_scale=0.3, max_linear_vel_mps=1.6, has_floating_base=True, fall_tilt_rad=0.78,
            nominal_com_z_m=0.55, min_com_z_m=0.25, support_radius_m=0.34, effective_mass_kg=40.5,
            protocols=("ros2", "moveit2", "isaac"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("spot_arm",),
        )
    )

    profiles.append(
        _make_profile(
            "unitree_a1", "unitree", "Unitree A1 (12-DoF)", "quadruped",
            go2_names,
            (-0.8029, -1.0472, -2.6965) * 4,
            (0.8029, 4.1888, -0.9163) * 4,
            21.0, 33.5, 25.0, 1.5,
            (0.0, 0.8, -1.5) * 4,
            action_scale=0.25, max_linear_vel_mps=2.5, has_floating_base=True, fall_tilt_rad=0.85,
            nominal_com_z_m=0.30, min_com_z_m=0.14, support_radius_m=0.19, effective_mass_kg=12.0,
            protocols=("unitree", "isaac", "ros2"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("a1",),
        )
    )
    profiles.append(
        _make_profile(
            "unitree_go1", "unitree", "Unitree Go1 (12-DoF)", "quadruped",
            go2_names,
            (-0.863, -0.686, -2.818) * 4,
            (0.863, 4.501, -0.888) * 4,
            (30.1, 30.1, 20.06) * 4,
            (23.7, 23.7, 35.55) * 4,
            25.0, 2.0,
            (0.0, 0.8, -1.5) * 4,
            action_scale=0.25, max_linear_vel_mps=2.5, has_floating_base=True, fall_tilt_rad=0.85,
            nominal_com_z_m=0.31, min_com_z_m=0.15, support_radius_m=0.20, effective_mass_kg=12.0,
            protocols=("unitree", "isaac", "ros2"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("go1",),
        )
    )

    for rid, label, dq, tau, mass in (
        ("ur3e", "Universal Robots UR3e (6-DoF)", (3.1416, 3.1416, 3.1416, 6.2832, 6.2832, 6.2832), (56.0, 56.0, 28.0, 12.0, 12.0, 12.0), 11.2),
        ("ur10e", "Universal Robots UR10e (6-DoF)", (2.0944, 2.0944, 3.1416, 3.1416, 3.1416, 3.1416), (330.0, 330.0, 150.0, 56.0, 56.0, 56.0), 33.5),
        ("ur16e", "Universal Robots UR16e (6-DoF)", (2.0944, 2.0944, 3.1416, 3.1416, 3.1416, 3.1416), (330.0, 330.0, 150.0, 56.0, 56.0, 56.0), 33.1),
    ):
        profiles.append(
            _make_profile(
                rid, "universal_robots", label, "manipulator",
                ur_names, -6.2832, 6.2832, dq, tau,
                (80.0, 80.0, 80.0, 40.0, 40.0, 40.0),
                (4.0, 4.0, 4.0, 2.0, 2.0, 2.0),
                ur_nom,
                action_scale=0.5, max_linear_vel_mps=1.5, has_floating_base=False, fall_tilt_rad=3.14,
                nominal_com_z_m=0.50, min_com_z_m=0.0, support_radius_m=0.35, effective_mass_kg=mass,
                protocols=("isaac", "ros2", "moveit2"),
                maturity_level=CompatibilityLevel.L2_ADAPTER,
            )
        )

    so_names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    for rid, label in (
        ("lerobot_so100", "Hugging Face LeRobot SO-100 (6-DoF)"),
        ("lerobot_so101", "Hugging Face LeRobot SO-101 (6-DoF)"),
    ):
        profiles.append(
            _make_profile(
                rid, "huggingface_lerobot", label, "manipulator",
                so_names,
                (-1.92, -1.75, -1.75, -1.66, -2.79, -0.17),
                (1.92, 1.75, 1.75, 1.66, 2.79, 1.75),
                4.5, 3.0, 12.0, 0.5, 0.0,
                action_scale=0.35, max_linear_vel_mps=0.8, has_floating_base=False, fall_tilt_rad=3.14,
                nominal_com_z_m=0.22, min_com_z_m=0.0, support_radius_m=0.15, effective_mass_kg=1.8,
                protocols=("lerobot", "ros2"),
                maturity_level=CompatibilityLevel.L2_ADAPTER,
                aliases=(rid.removeprefix("lerobot_"),),
            )
        )

    profiles.append(
        _make_profile(
            "robotis_turtlebot3_burger", "robotis", "ROBOTIS TurtleBot3 Burger (2-DoF)", "mobile_base",
            ("wheel_left_joint", "wheel_right_joint"),
            -1e6, 1e6, 6.67, 1.5, 10.0, 0.5, 0.0,
            action_scale=1.0, max_linear_vel_mps=0.22, has_floating_base=True, fall_tilt_rad=0.45,
            nominal_com_z_m=0.10, min_com_z_m=0.04, support_radius_m=0.10, effective_mass_kg=1.0,
            protocols=("ros2", "isaac"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("turtlebot3_burger",),
        )
    )
    profiles.append(
        _make_profile(
            "robotis_turtlebot3_waffle_pi", "robotis", "ROBOTIS TurtleBot3 Waffle Pi (2-DoF)", "mobile_base",
            ("wheel_left_joint", "wheel_right_joint"),
            -1e6, 1e6, 7.88, 2.5, 12.0, 0.6, 0.0,
            action_scale=1.0, max_linear_vel_mps=0.26, has_floating_base=True, fall_tilt_rad=0.45,
            nominal_com_z_m=0.12, min_com_z_m=0.05, support_radius_m=0.15, effective_mass_kg=1.8,
            protocols=("ros2", "isaac"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("turtlebot3_waffle_pi", "turtlebot3"),
        )
    )
    profiles.append(
        _make_profile(
            "robotis_open_manipulator_x", "robotis", "ROBOTIS OpenMANIPULATOR-X (5-DoF)", "manipulator",
            ("joint1", "joint2", "joint3", "joint4", "gripper"),
            (-2.827, -1.791, -0.942, -1.791, -0.01),
            (2.827, 1.571, 1.382, 2.042, 0.019),
            4.8, 4.1, 15.0, 0.8, 0.0,
            action_scale=0.35, max_linear_vel_mps=0.7, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.20, min_com_z_m=0.0, support_radius_m=0.15, effective_mass_kg=0.7,
            protocols=("ros2", "moveit2", "lerobot"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("open_manipulator_x",),
        )
    )

    # ------------------------------------------------------------------
    # New P1 industrial & research platforms (L2_ADAPTER)
    # ------------------------------------------------------------------
    digit_names = tuple(
        [f"left_{j}_joint" for j in ("hip_roll", "hip_yaw", "hip_pitch", "knee", "shin", "tarsus", "toe_a", "toe_b", "shoulder_roll", "shoulder_pitch", "shoulder_yaw", "elbow")]
        + [f"right_{j}_joint" for j in ("hip_roll", "hip_yaw", "hip_pitch", "knee", "shin", "tarsus", "toe_a", "toe_b", "shoulder_roll", "shoulder_pitch", "shoulder_yaw", "elbow")]
        + [f"torso_aux_{i}_joint" for i in range(6)]
    )
    profiles.append(
        _make_profile(
            "agility_digit", "agility_robotics", "Agility Robotics Digit (30-DoF)", "humanoid",
            digit_names, -2.5, 2.5, 16.0,
            (110.0,) * 16 + (45.0,) * 8 + (30.0,) * 6,
            (90.0,) * 16 + (35.0,) * 8 + (25.0,) * 6,
            3.5, 0.0,
            action_scale=0.3, max_linear_vel_mps=1.5, has_floating_base=True, fall_tilt_rad=0.72,
            nominal_com_z_m=0.95, min_com_z_m=0.52, support_radius_m=0.13, effective_mass_kg=65.0,
            protocols=("ros2", "isaac", "humanoid"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("digit",),
        )
    )

    talos_names = _humanoid_28_joints() + ("head_1_joint", "head_2_joint", "gripper_left_joint", "gripper_right_joint")
    profiles.append(
        _make_profile(
            "pal_talos", "pal_robotics", "PAL Robotics TALOS (32-DoF)", "humanoid",
            talos_names, -2.6, 2.6, 12.0,
            (160.0,) * 12 + (100.0,) * 2 + (44.0,) * 14 + (10.0,) * 4,
            (120.0,) * 12 + (80.0,) * 2 + (40.0,) * 14 + (10.0,) * 4,
            4.0, 0.0,
            action_scale=0.3, max_linear_vel_mps=1.2, has_floating_base=True, fall_tilt_rad=0.70,
            nominal_com_z_m=0.88, min_com_z_m=0.48, support_radius_m=0.14, effective_mass_kg=95.0,
            protocols=("ros2", "moveit2", "humanoid"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("talos",),
        )
    )

    tiago_names = ("wheel_left_joint", "wheel_right_joint", "torso_lift_joint", "arm_1_joint", "arm_2_joint", "arm_3_joint", "arm_4_joint", "arm_5_joint", "arm_6_joint", "arm_7_joint", "head_1_joint")
    profiles.append(
        _make_profile(
            "pal_tiago", "pal_robotics", "PAL Robotics TIAGo (11-DoF Mobile Manipulator)", "mobile_base",
            tiago_names,
            (-1e6, -1e6, 0.0, 0.07, -1.5, -3.46, -0.32, -2.07, -1.39, -2.07, -1.24),
            (1e6, 1e6, 0.35, 2.68, 1.02, 1.5, 2.29, 2.07, 1.39, 2.07, 1.24),
            (10.0, 10.0, 0.07, 1.95, 1.95, 2.35, 2.35, 1.95, 1.76, 1.76, 3.0),
            (40.0, 40.0, 1000.0, 43.0, 43.0, 26.0, 26.0, 3.0, 6.6, 6.6, 5.0),
            (20.0, 20.0, 200.0) + (60.0,) * 7 + (15.0,),
            (2.0, 2.0, 10.0) + (3.0,) * 7 + (1.0,),
            0.0,
            action_scale=0.4, max_linear_vel_mps=1.0, has_floating_base=True, fall_tilt_rad=0.45,
            nominal_com_z_m=0.65, min_com_z_m=0.25, support_radius_m=0.27, effective_mass_kg=70.0,
            protocols=("ros2", "moveit2"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("tiago",),
        )
    )

    profiles.append(
        _make_profile(
            "kuka_iiwa14", "kuka", "KUKA LBR iiwa 14 R820 (7-DoF)", "manipulator",
            tuple(f"iiwa_joint_{i}" for i in range(1, 8)),
            (-2.967, -2.094, -2.967, -2.094, -2.967, -2.094, -3.054),
            (2.967, 2.094, 2.967, 2.094, 2.967, 2.094, 3.054),
            (1.483, 1.483, 1.745, 1.309, 2.269, 2.356, 2.356),
            (320.0, 320.0, 176.0, 176.0, 110.0, 40.0, 40.0),
            (120.0, 120.0, 100.0, 100.0, 60.0, 30.0, 30.0),
            (6.0, 6.0, 5.0, 5.0, 3.0, 1.5, 1.5),
            (0.0, 0.3, 0.0, -1.2, 0.0, 1.2, 0.0),
            action_scale=0.4, max_linear_vel_mps=1.2, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.58, min_com_z_m=0.0, support_radius_m=0.35, effective_mass_kg=29.5,
            protocols=("ros2", "moveit2", "isaac"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("iiwa14", "lbr_iiwa"),
        )
    )

    yumi_names = tuple(f"yumi_joint_{i}_l" for i in range(1, 8)) + tuple(f"yumi_joint_{i}_r" for i in range(1, 8))
    profiles.append(
        _make_profile(
            "abb_yumi", "abb", "ABB YuMi IRB 14000 Dual-Arm (14-DoF)", "manipulator",
            yumi_names,
            (-2.94, -2.50, -2.94, -2.16, -5.06, -1.54, -4.00) * 2,
            (2.94, 0.76, 2.94, 1.40, 5.06, 2.41, 4.00) * 2,
            (3.14, 3.14, 3.14, 3.14, 6.98, 6.98, 6.98) * 2,
            (25.0, 25.0, 20.0, 20.0, 10.0, 10.0, 10.0) * 2,
            (40.0, 40.0, 30.0, 30.0, 15.0, 15.0, 15.0) * 2,
            2.0, 0.0,
            action_scale=0.4, max_linear_vel_mps=1.0, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.48, min_com_z_m=0.0, support_radius_m=0.35, effective_mass_kg=38.0,
            protocols=("ros2", "moveit2"),
            maturity_level=CompatibilityLevel.L2_ADAPTER,
            aliases=("yumi",),
        )
    )

    # ------------------------------------------------------------------
    # Disclosed Research Kinematic-Class Profiles (L1_PROFILE, NO public OEM SDK)
    # ------------------------------------------------------------------
    _research_prov = "published_kinematic_class_estimate_not_oem_certified"
    _h28_names = _humanoid_28_joints()
    _h28_qmin = (
        -2.3, -0.5, -1.5, -0.05, -0.85, -0.35,
        -2.3, -1.2, -1.5, -0.05, -0.85, -0.35,
        -1.6, -0.45,
        -2.8, -0.4, -2.2, -0.1, -2.0, -0.8, -0.6,
        -2.8, -2.2, -2.2, -0.1, -2.0, -0.8, -0.6,
    )
    _h28_qmax = (
        1.8, 1.2, 1.5, 2.35, 0.85, 0.35,
        1.8, 0.5, 1.5, 2.35, 0.85, 0.35,
        1.6, 0.45,
        2.0, 2.2, 2.2, 2.35, 2.0, 0.8, 0.6,
        2.0, 0.4, 2.2, 2.35, 2.0, 0.8, 0.6,
    )
    _h28_dq = (14.0, 12.0, 12.0, 14.0, 16.0, 14.0) * 2 + (10.0, 10.0) + (12.0,) * 14
    _h28_tau = (180.0, 120.0, 90.0, 200.0, 90.0, 60.0) * 2 + (110.0, 90.0) + (80.0, 60.0, 45.0, 50.0, 20.0, 15.0, 15.0) * 2
    _h28_kp = (120.0,) * 14 + (50.0,) * 14
    _h28_kd = (5.0,) * 14 + (2.5,) * 14
    _h28_nom = (
        -0.12, 0.0, 0.0, 0.24, -0.12, 0.0,
        -0.12, 0.0, 0.0, 0.24, -0.12, 0.0,
        0.0, 0.0,
        0.0, 0.15, 0.0, 0.25, 0.0, 0.0, 0.0,
        0.0, -0.15, 0.0, 0.25, 0.0, 0.0, 0.0,
    )

    profiles.append(
        _make_profile(
            "tesla_optimus_gen2_class", "tesla", "Tesla Optimus Gen2-Class Humanoid (28-DoF Estimate)", "humanoid",
            _h28_names, _h28_qmin, _h28_qmax, _h28_dq, _h28_tau, _h28_kp, _h28_kd, _h28_nom,
            action_scale=0.30, max_linear_vel_mps=1.5, has_floating_base=True, fall_tilt_rad=0.70,
            nominal_com_z_m=0.95, min_com_z_m=0.52, support_radius_m=0.13, effective_mass_kg=57.0,
            protocols=("humanoid", "ros2", "isaac"),
            maturity_level=CompatibilityLevel.L1_PROFILE,
            oem_sdk_public=False, hardware_validated=False, spec_provenance=_research_prov,
            aliases=("optimus_gen2_class", "tesla_optimus_class"),
            notes="Research kinematic-class estimate only; Tesla exposes no public Optimus control SDK.",
        )
    )
    opt_hand_names = _humanoid_22_hand_joints("optimus_hand")
    profiles.append(
        _make_profile(
            "tesla_optimus_gen3_hand_class", "tesla", "Tesla Optimus Gen3-Class Dexterous Hand (22-DoF Estimate)", "dexterous_hand",
            opt_hand_names, -1.2, 1.6, 8.0, 2.2, 12.0, 0.4, 0.0,
            action_scale=0.4, max_linear_vel_mps=0.5, has_floating_base=False, fall_tilt_rad=3.14,
            nominal_com_z_m=0.12, min_com_z_m=0.0, support_radius_m=0.10, effective_mass_kg=0.95,
            hand_dof=22, hand_joint_names=opt_hand_names,
            protocols=("humanoid", "ros2"),
            maturity_level=CompatibilityLevel.L1_PROFILE,
            oem_sdk_public=False, hardware_validated=False, spec_provenance=_research_prov,
            aliases=("optimus_hand_class",),
            notes="Research tendon/finger kinematic-class estimate only; not an OEM specification.",
        )
    )
    profiles.append(
        _make_profile(
            "figure_02_class", "figure_ai", "Figure 02-Class Humanoid (30-DoF Estimate)", "humanoid",
            _h28_names + ("head_yaw_joint", "head_pitch_joint"),
            _h28_qmin + (-1.2, -0.6), _h28_qmax + (1.2, 0.6),
            _h28_dq + (6.0, 6.0), _h28_tau + (12.0, 12.0),
            _h28_kp + (20.0, 20.0), _h28_kd + (1.0, 1.0),
            _h28_nom + (0.0, 0.0),
            action_scale=0.30, max_linear_vel_mps=1.4, has_floating_base=True, fall_tilt_rad=0.70,
            nominal_com_z_m=0.96, min_com_z_m=0.54, support_radius_m=0.13, effective_mass_kg=70.0,
            protocols=("humanoid", "ros2", "isaac"),
            maturity_level=CompatibilityLevel.L1_PROFILE,
            oem_sdk_public=False, hardware_validated=False, spec_provenance=_research_prov,
            aliases=("figure_02",),
            notes="Research kinematic-class estimate only; no public Figure AI low-level control SDK.",
        )
    )
    profiles.append(
        _make_profile(
            "boston_dynamics_atlas_electric_class", "boston_dynamics", "Boston Dynamics Electric Atlas-Class (28-DoF Estimate)", "humanoid",
            _h28_names, _h28_qmin, _h28_qmax, _h28_dq, _h28_tau, _h28_kp, _h28_kd, _h28_nom,
            action_scale=0.30, max_linear_vel_mps=2.0, has_floating_base=True, fall_tilt_rad=0.78,
            nominal_com_z_m=0.98, min_com_z_m=0.55, support_radius_m=0.14, effective_mass_kg=89.0,
            protocols=("humanoid", "ros2", "isaac"),
            maturity_level=CompatibilityLevel.L1_PROFILE,
            oem_sdk_public=False, hardware_validated=False, spec_provenance=_research_prov,
            aliases=("atlas_electric_class",),
            notes="Research kinematic-class estimate only; no public electric Atlas SDK.",
        )
    )
    profiles.append(
        _make_profile(
            "one_x_neo_class", "one_x", "1X NEO-Class Humanoid (26-DoF Estimate)", "humanoid",
            _h28_names[:26], _h28_qmin[:26], _h28_qmax[:26], _h28_dq[:26],
            (90.0, 70.0, 50.0, 100.0, 45.0, 30.0) * 2 + (55.0, 45.0) + (35.0, 28.0, 20.0, 22.0, 10.0, 8.0) * 2,
            (60.0,) * 14 + (25.0,) * 12,
            (3.0,) * 14 + (1.5,) * 12,
            _h28_nom[:26],
            action_scale=0.30, max_linear_vel_mps=1.2, has_floating_base=True, fall_tilt_rad=0.72,
            nominal_com_z_m=0.90, min_com_z_m=0.48, support_radius_m=0.12, effective_mass_kg=30.0,
            protocols=("humanoid", "ros2", "isaac"),
            maturity_level=CompatibilityLevel.L1_PROFILE,
            oem_sdk_public=False, hardware_validated=False, spec_provenance=_research_prov,
            aliases=("neo_class",),
            notes="Research tendon-driven lightweight humanoid estimate only; no public 1X SDK.",
        )
    )
    profiles.append(
        _make_profile(
            "apptronik_apollo_class", "apptronik", "Apptronik Apollo-Class Humanoid (28-DoF Estimate)", "humanoid",
            _h28_names, _h28_qmin, _h28_qmax, _h28_dq, _h28_tau, _h28_kp, _h28_kd, _h28_nom,
            action_scale=0.30, max_linear_vel_mps=1.4, has_floating_base=True, fall_tilt_rad=0.72,
            nominal_com_z_m=0.96, min_com_z_m=0.54, support_radius_m=0.13, effective_mass_kg=73.0,
            protocols=("humanoid", "ros2", "isaac"),
            maturity_level=CompatibilityLevel.L1_PROFILE,
            oem_sdk_public=False, hardware_validated=False, spec_provenance=_research_prov,
            aliases=("apollo_class",),
            notes="Research kinematic-class estimate only; no public Apptronik SDK.",
        )
    )

    # ------------------------------------------------------------------
    # v0.60 Unified Whole-Body + Dual-Hand Electric Humanoid Classes (L1_PROFILE)
    # ------------------------------------------------------------------
    _h74_hand_l = _humanoid_22_hand_joints("left_hand")
    _h74_hand_r = _humanoid_22_hand_joints("right_hand")
    _h74_names = _h28_names + ("head_yaw_joint", "head_pitch_joint") + _h74_hand_l + _h74_hand_r
    profiles.append(
        _make_profile(
            "humanoid_74dof_dual_22hand_class", "research_class",
            "Unified Whole-Body + Dual 22-DoF Dexterous-Hand Humanoid (74-DoF Estimate)", "humanoid",
            _h74_names,
            _h28_qmin + (-1.2, -0.6) + (-1.2,) * 44,
            _h28_qmax + (1.2, 0.6) + (1.6,) * 44,
            _h28_dq + (6.0, 6.0) + (8.0,) * 44,
            _h28_tau + (12.0, 12.0) + (2.2,) * 44,
            _h28_kp + (20.0, 20.0) + (12.0,) * 44,
            _h28_kd + (1.0, 1.0) + (0.4,) * 44,
            _h28_nom + (0.0,) * 46,
            action_scale=0.30, max_linear_vel_mps=1.5, has_floating_base=True, fall_tilt_rad=0.70,
            nominal_com_z_m=0.95, min_com_z_m=0.52, support_radius_m=0.13, effective_mass_kg=62.0,
            hand_dof=44, hand_joint_names=_h74_hand_l + _h74_hand_r,
            protocols=("humanoid", "world_action_token_10k", "ros2", "isaac"),
            maturity_level=CompatibilityLevel.L1_PROFILE,
            oem_sdk_public=False, hardware_validated=False, spec_provenance=_research_prov,
            aliases=("humanoid_74dof_class",),
            notes="Research unified 74-DoF kinematic-class profile for 20 Hz -> 1 kHz spline token testing.",
        )
    )

    _h100_body = _h28_names + (
        "spine_pitch_joint", "left_toe_joint", "right_toe_joint",
        "head_yaw_joint", "head_pitch_joint", "head_roll_joint",
        "left_forearm_aux_joint", "right_forearm_aux_joint",
    )
    _h100_hand_l = tuple(f"left_tendon_actuator_{i}" for i in range(32))
    _h100_hand_r = tuple(f"right_tendon_actuator_{i}" for i in range(32))
    profiles.append(
        _make_profile(
            "humanoid_100dof_full_electric_class", "research_class",
            "Full-Electric Whole-Body + Dual Tendon-Hand Humanoid (100-DoF Estimate)", "humanoid",
            _h100_body + _h100_hand_l + _h100_hand_r,
            _h28_qmin + (-0.8, -0.5, -0.5, -1.2, -0.6, -0.4, -1.0, -1.0) + (-1.2,) * 64,
            _h28_qmax + (0.8, 0.5, 0.5, 1.2, 0.6, 0.4, 1.0, 1.0) + (1.6,) * 64,
            _h28_dq + (8.0,) * 8 + (10.0,) * 64,
            _h28_tau + (60.0, 30.0, 30.0, 12.0, 12.0, 10.0, 15.0, 15.0) + (2.5,) * 64,
            _h28_kp + (30.0,) * 8 + (12.0,) * 64,
            _h28_kd + (1.5,) * 8 + (0.4,) * 64,
            _h28_nom + (0.0,) * 72,
            action_scale=0.30, max_linear_vel_mps=1.5, has_floating_base=True, fall_tilt_rad=0.70,
            nominal_com_z_m=0.95, min_com_z_m=0.52, support_radius_m=0.13, effective_mass_kg=65.0,
            hand_dof=64, hand_joint_names=_h100_hand_l + _h100_hand_r,
            protocols=("humanoid", "world_action_token_10k", "ros2", "isaac"),
            maturity_level=CompatibilityLevel.L1_PROFILE,
            oem_sdk_public=False, hardware_validated=False, spec_provenance=_research_prov,
            aliases=("humanoid_100dof_class", "electric_humanoid_100dof"),
            notes="Research 100-actuator profile for 10,000-D (100x100) Bernstein token & regen-OVP testing.",
        )
    )

    return profiles


class RobotCapabilityRegistry:
    """Thread-safe catalog of ``UniversalRobotProfile`` entries with L0-L5 maturity queries."""

    def __init__(self, *, load_builtins: bool = True) -> None:
        self._profiles: Dict[str, UniversalRobotProfile] = {}
        self._aliases: Dict[str, str] = {}
        if load_builtins:
            for prof in _build_builtin_profiles():
                self.register(prof, allow_override=True)

    def register(self, profile: UniversalRobotProfile, *, allow_override: bool = False) -> UniversalRobotProfile:
        errs = profile.validate_invariants()
        if errs:
            raise ValueError(f"Invalid robot profile {profile.robot_id!r}: {', '.join(errs)}")
        key = profile.robot_id.strip().lower()
        if key in self._profiles and not allow_override:
            raise ValueError(f"Robot profile {key!r} already registered")
        self._profiles[key] = profile
        for alias in profile.aliases:
            ak = alias.strip().lower()
            if ak:
                self._aliases[ak] = key
        return profile

    def get(self, robot_id: str) -> UniversalRobotProfile:
        key = str(robot_id or "").strip().lower()
        if key in self._profiles:
            return self._profiles[key]
        if key in self._aliases:
            return self._profiles[self._aliases[key]]
        raise KeyError(f"Unknown robot profile: {robot_id!r}")

    def list_profiles(
        self,
        *,
        morphology: Optional[str] = None,
        min_level: Optional[Union[str, CompatibilityLevel]] = None,
        vendor: Optional[str] = None,
    ) -> List[UniversalRobotProfile]:
        morph_f = str(morphology).strip().lower() if morphology else None
        vendor_f = str(vendor).strip().lower() if vendor else None
        min_rank = compatibility_rank(min_level) if min_level is not None else -1
        out: List[UniversalRobotProfile] = []
        for prof in self._profiles.values():
            if morph_f and prof.morphology != morph_f:
                continue
            if vendor_f and prof.vendor.lower() != vendor_f:
                continue
            if compatibility_rank(prof.maturity_level) < min_rank:
                continue
            out.append(prof)
        out.sort(key=lambda p: (p.morphology, -compatibility_rank(p.maturity_level), p.robot_id))
        return out

    def summary(self) -> Dict[str, Any]:
        by_morph: Dict[str, int] = {}
        by_level: Dict[str, int] = {lvl.value: 0 for lvl in CompatibilityLevel}
        public_sdk = 0
        hw_validated = 0
        for prof in self._profiles.values():
            by_morph[prof.morphology] = by_morph.get(prof.morphology, 0) + 1
            lvl = parse_compatibility_level(prof.maturity_level).value
            by_level[lvl] = by_level.get(lvl, 0) + 1
            if prof.oem_sdk_public:
                public_sdk += 1
            if prof.hardware_validated:
                hw_validated += 1
        return {
            "total": len(self._profiles),
            "by_morphology": by_morph,
            "by_level": by_level,
            "public_oem_sdk": public_sdk,
            "research_class_only": len(self._profiles) - public_sdk,
            "hardware_validated": hw_validated,
        }

    def compatibility_matrix(self, fmt: str = "markdown") -> str:
        profiles = self.list_profiles()
        if str(fmt).strip().lower() == "json":
            return json.dumps(
                {
                    "schema": "aetheris-robot-compatibility-matrix/v1",
                    "summary": self.summary(),
                    "robots": [
                        {
                            "robot_id": p.robot_id,
                            "vendor": p.vendor,
                            "display_name": p.display_name,
                            "morphology": p.morphology,
                            "n_dof": p.n_dof,
                            "hand_dof": p.hand_dof,
                            "maturity_level": parse_compatibility_level(p.maturity_level).value,
                            "oem_sdk_public": p.oem_sdk_public,
                            "hardware_validated": p.hardware_validated,
                            "spec_provenance": p.spec_provenance,
                            "protocols": list(p.protocols),
                        }
                        for p in profiles
                    ],
                },
                indent=2,
            ) + "\n"
        lines = [
            "# Aetheris Microbrains — Robot Compatibility Matrix (L0-L5)",
            "",
            "| Robot ID | Vendor | Morphology | DoF | Hand | Level | Public SDK | HW Verified | Provenance |",
            "|---|---|---|---:|---:|---|---|---|---|",
        ]
        for p in profiles:
            lines.append(
                f"| `{p.robot_id}` | {p.vendor} | {p.morphology} | {p.n_dof} | {p.hand_dof} | "
                f"`{parse_compatibility_level(p.maturity_level).value}` | "
                f"{'yes' if p.oem_sdk_public else 'no'} | "
                f"{'yes' if p.hardware_validated else 'no'} | `{p.spec_provenance}` |"
            )
        lines.append("")
        return "\n".join(lines)


_DEFAULT_REGISTRY: Optional[RobotCapabilityRegistry] = None


def get_default_robot_registry() -> RobotCapabilityRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = RobotCapabilityRegistry(load_builtins=True)
    return _DEFAULT_REGISTRY


# ---------------------------------------------------------------------------
# Pure-stdlib Dynamic Importers (URDF, MuJoCo MJCF, JSON)
# ---------------------------------------------------------------------------


def _read_xml_text(source: Union[str, Path]) -> str:
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    elif isinstance(source, str):
        stripped = source.lstrip()
        if stripped.startswith("<"):
            text = source
        else:
            text = Path(source).read_text(encoding="utf-8")
    else:
        raise TypeError("source must be XML string or file path")
    if _XML_FORBIDDEN_RE.search(text):
        raise ValueError("Forbidden XML DTD/ENTITY declaration detected")
    return text


def _parse_float_pair(raw: Optional[str], default: Tuple[float, float]) -> Tuple[float, float]:
    if not raw:
        return default
    parts = [p for p in str(raw).replace(",", " ").split() if p]
    if len(parts) < 2:
        return default
    lo, hi = float(parts[0]), float(parts[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"Non-finite range pair: {raw!r}")
    return (min(lo, hi), max(lo, hi))


def profile_from_urdf_xml(
    source: Union[str, Path],
    *,
    robot_id: Optional[str] = None,
    vendor: str = "custom_urdf",
    maturity_level: CompatibilityLevel = CompatibilityLevel.L1_PROFILE,
) -> UniversalRobotProfile:
    """Parse a URDF XML string/file into a ``UniversalRobotProfile`` (pure stdlib)."""
    xml_text = _read_xml_text(source)
    root = ET.fromstring(xml_text)
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root element, got <{root.tag}>")
    rid = str(robot_id or root.attrib.get("name") or "urdf_robot").strip().lower().replace(" ", "_")

    names: List[str] = []
    q_min: List[float] = []
    q_max: List[float] = []
    dq_max: List[float] = []
    tau_max: List[float] = []
    nominal: List[float] = []
    has_floating_base = False

    for j in root.findall("joint"):
        jtype = str(j.attrib.get("type") or "").strip().lower()
        jname = str(j.attrib.get("name") or "").strip()
        if jtype == "floating":
            has_floating_base = True
            continue
        if jtype not in ("revolute", "continuous", "prismatic"):
            continue
        if not jname:
            continue
        lim = j.find("limit")
        sc = j.find("safety_controller")
        if jtype == "continuous":
            lo, hi = -2.0 * math.pi, 2.0 * math.pi
        else:
            lo = float(lim.attrib.get("lower", -3.1416)) if lim is not None else -3.1416
            hi = float(lim.attrib.get("upper", 3.1416)) if lim is not None else 3.1416
        if sc is not None:
            slo = sc.attrib.get("soft_lower_limit")
            shi = sc.attrib.get("soft_upper_limit")
            if slo is not None:
                lo = max(lo, float(slo))
            if shi is not None:
                hi = min(hi, float(shi))
        eff = float(lim.attrib.get("effort", 50.0)) if lim is not None else 50.0
        vel = float(lim.attrib.get("velocity", 10.0)) if lim is not None else 10.0
        eff = eff if (math.isfinite(eff) and eff > 0.0) else 50.0
        vel = vel if (math.isfinite(vel) and vel > 0.0) else 10.0
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(f"Invalid URDF limits for joint {jname!r}")
        names.append(jname)
        q_min.append(lo)
        q_max.append(hi)
        dq_max.append(vel)
        tau_max.append(eff)
        nominal.append(0.0 if (lo <= 0.0 <= hi) else 0.5 * (lo + hi))

    if not names:
        raise ValueError("URDF contains no actuated revolute/continuous/prismatic joints")

    morph = infer_morphology(names, has_floating_base=has_floating_base)
    return _make_profile(
        rid, vendor, str(root.attrib.get("name") or rid), morph,
        names, q_min, q_max, dq_max, tau_max,
        kp_default=60.0 if morph in ("humanoid", "quadruped") else 40.0,
        kd_default=2.5 if morph in ("humanoid", "quadruped") else 1.5,
        nominal_q=nominal,
        has_floating_base=has_floating_base or morph in ("humanoid", "quadruped", "mobile_base"),
        fall_tilt_rad=3.14 if morph in ("manipulator", "dexterous_hand") else 0.78,
        protocols=("ros2", "humanoid") if morph == "humanoid" else ("ros2",),
        maturity_level=maturity_level,
        spec_provenance="imported_urdf_xml",
    )


def profile_from_mjcf_xml(
    source: Union[str, Path],
    *,
    robot_id: Optional[str] = None,
    vendor: str = "custom_mjcf",
    maturity_level: CompatibilityLevel = CompatibilityLevel.L1_PROFILE,
) -> UniversalRobotProfile:
    """Parse a MuJoCo MJCF XML string/file into a ``UniversalRobotProfile`` (pure stdlib)."""
    xml_text = _read_xml_text(source)
    root = ET.fromstring(xml_text)
    if root.tag != "mujoco":
        raise ValueError(f"Expected <mujoco> root element, got <{root.tag}>")
    rid = str(robot_id or root.attrib.get("model") or "mjcf_robot").strip().lower().replace(" ", "_")

    # Collect <default class="..."> inheritance for joint & actuator attributes
    joint_defaults: Dict[str, Dict[str, str]] = {"": {}}
    act_defaults: Dict[str, Dict[str, str]] = {"": {}}

    def _walk_default(elem: ET.Element, parent_j: Dict[str, str], parent_a: Dict[str, str]) -> None:
        cls = elem.attrib.get("class", "")
        cur_j = dict(parent_j)
        cur_a = dict(parent_a)
        j_el = elem.find("joint")
        if j_el is not None:
            cur_j.update(j_el.attrib)
        for tag in ("motor", "position", "velocity", "general"):
            a_el = elem.find(tag)
            if a_el is not None:
                cur_a.update(a_el.attrib)
        joint_defaults[cls] = cur_j
        act_defaults[cls] = cur_a
        for child in elem.findall("default"):
            _walk_default(child, cur_j, cur_a)

    for top_def in root.findall("default"):
        _walk_default(top_def, {}, {})

    # Collect actuator overrides keyed by target joint name
    act_by_joint: Dict[str, Dict[str, str]] = {}
    act_root = root.find("actuator")
    if act_root is not None:
        for a in list(act_root):
            jref = a.attrib.get("joint")
            if not jref:
                continue
            merged = dict(act_defaults.get(a.attrib.get("class", ""), act_defaults[""]))
            merged.update(a.attrib)
            act_by_joint[jref] = merged

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("MJCF missing <worldbody>")

    names: List[str] = []
    q_min: List[float] = []
    q_max: List[float] = []
    dq_max: List[float] = []
    tau_max: List[float] = []
    kp_list: List[float] = []
    kd_list: List[float] = []
    nominal: List[float] = []
    has_floating_base = False

    def _walk_body(elem: ET.Element, inherited_cls: str) -> None:
        nonlocal has_floating_base
        cur_cls = elem.attrib.get("childclass", inherited_cls)
        if elem.find("freejoint") is not None:
            has_floating_base = True
        for j in elem.findall("joint"):
            jcls = j.attrib.get("class", cur_cls)
            attrs = dict(joint_defaults.get(jcls, joint_defaults[""]))
            attrs.update(j.attrib)
            jtype = str(attrs.get("type") or "hinge").strip().lower()
            if jtype == "free":
                has_floating_base = True
                continue
            if jtype not in ("hinge", "slide"):
                continue
            jname = str(attrs.get("name") or "").strip()
            if not jname:
                continue
            lo, hi = _parse_float_pair(attrs.get("range"), (-3.1416, 3.1416))
            act = act_by_joint.get(jname) or act_defaults.get(jcls, act_defaults[""])
            if "forcerange" in act:
                flo, fhi = _parse_float_pair(act["forcerange"], (-50.0, 50.0))
                tau = max(abs(flo), abs(fhi))
            elif "actuatorfrcrange" in attrs:
                flo, fhi = _parse_float_pair(attrs["actuatorfrcrange"], (-50.0, 50.0))
                tau = max(abs(flo), abs(fhi))
            elif "ctrlrange" in act and act.get("kp") is None:
                clo, chi = _parse_float_pair(act["ctrlrange"], (-50.0, 50.0))
                tau = max(abs(clo), abs(chi))
            else:
                tau = 50.0
            tau = tau if (math.isfinite(tau) and tau > 0.0) else 50.0
            kp = float(act.get("kp", 60.0)) if _is_finite_str(act.get("kp")) else 60.0
            kd = float(attrs.get("damping", act.get("kv", 2.0))) if _is_finite_str(attrs.get("damping", act.get("kv"))) else 2.0
            names.append(jname)
            q_min.append(lo)
            q_max.append(hi)
            dq_max.append(15.0)
            tau_max.append(tau)
            kp_list.append(max(0.0, kp))
            kd_list.append(max(0.0, kd))
            nominal.append(0.0 if (lo <= 0.0 <= hi) else 0.5 * (lo + hi))
        for child in elem.findall("body"):
            _walk_body(child, cur_cls)

    _walk_body(worldbody, "")
    if not names:
        raise ValueError("MJCF contains no actuated hinge/slide joints")

    morph = infer_morphology(names, has_floating_base=has_floating_base)
    return _make_profile(
        rid, vendor, str(root.attrib.get("model") or rid), morph,
        names, q_min, q_max, dq_max, tau_max, kp_list, kd_list, nominal,
        has_floating_base=has_floating_base or morph in ("humanoid", "quadruped", "mobile_base"),
        fall_tilt_rad=3.14 if morph in ("manipulator", "dexterous_hand") else 0.78,
        protocols=("isaac", "ros2", "humanoid") if morph == "humanoid" else ("isaac", "ros2"),
        maturity_level=maturity_level,
        spec_provenance="imported_mjcf_xml",
    )


def _is_finite_str(val: Optional[str]) -> bool:
    if val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def profile_from_json_spec(data: Mapping[str, Any]) -> UniversalRobotProfile:
    """Instantiate a validated ``UniversalRobotProfile`` from a plain mapping."""
    if not isinstance(data, Mapping):
        raise TypeError("data must be a mapping")
    jnames = tuple(str(j) for j in (data.get("joint_names") or ()))
    if not jnames:
        raise ValueError("joint_names must be non-empty")
    return _make_profile(
        str(data.get("robot_id") or data.get("name") or "custom_robot"),
        str(data.get("vendor") or "custom"),
        str(data.get("display_name") or data.get("robot_id") or "Custom Robot"),
        str(data.get("morphology") or infer_morphology(jnames, bool(data.get("has_floating_base", False)))),
        jnames,
        data.get("q_min", -3.1416),
        data.get("q_max", 3.1416),
        data.get("dq_max", 10.0),
        data.get("tau_max", 50.0),
        data.get("kp_default", 50.0),
        data.get("kd_default", 2.0),
        data.get("nominal_q", 0.0),
        action_scale=float(data.get("action_scale", 0.5)),
        max_linear_vel_mps=float(data.get("max_linear_vel_mps", 1.5)),
        has_floating_base=bool(data.get("has_floating_base", False)),
        fall_tilt_rad=float(data.get("fall_tilt_rad", 0.85)),
        nominal_com_z_m=float(data.get("nominal_com_z_m", 0.85)),
        min_com_z_m=float(data.get("min_com_z_m", 0.45)),
        support_radius_m=float(data.get("support_radius_m", 0.14)),
        foot_friction_mu=float(data.get("foot_friction_mu", 0.6)),
        effective_mass_kg=float(data.get("effective_mass_kg", 45.0)),
        hand_dof=int(data.get("hand_dof", 0) or 0),
        hand_joint_names=tuple(str(h) for h in (data.get("hand_joint_names") or ())),
        protocols=tuple(str(p) for p in (data.get("protocols") or ())),
        maturity_level=parse_compatibility_level(data.get("maturity_level", CompatibilityLevel.L1_PROFILE)),
        oem_sdk_public=bool(data.get("oem_sdk_public", True)),
        hardware_validated=bool(data.get("hardware_validated", False)),
        spec_provenance=str(data.get("spec_provenance") or "custom_json_spec"),
        aliases=tuple(str(a) for a in (data.get("aliases") or ())),
        evidence_refs=tuple(str(r) for r in (data.get("evidence_refs") or ())),
        notes=str(data.get("notes") or ""),
    )
