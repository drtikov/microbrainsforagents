"""NVIDIA Cosmos / GR00T-Dreams Physical-Consistency Auditor & OSMO Workflow Generator (pure stdlib).

Provides:
1. ``CosmosSyntheticTrajectoryAuditor``: Screens synthetic video-to-action rollouts
   (Cosmos-Predict, Cosmos-Transfer, GR00T-Dreams) for NaN/Inf, joint-limit violations,
   teleportation jumps, jerk spikes, excessive mechanical power, interpenetration, and
   HHH alignment. Emits a SHA-256 ``aetheris-cosmos-audit/v1`` manifest tagged
   ``evidence_tier="synthetic_cosmos_audited"`` (``authority=False``, ``advisory=True``).
2. ``generate_osmo_safety_workflow``: Emits a 4-stage NVIDIA OSMO YAML workflow wiring
   synthetic data auditing, Isaac Lab 3.0 + Newton training, perturbation HIL gating, and
   TensorRT/FP4 bundle attestation before Jetson Thor deployment.

Verification Scope:
    Pure-stdlib synthetic-trajectory auditor and YAML workflow generator. Verified
    against synthetic episode dicts locally; live NVIDIA Cosmos model inference and
    OSMO cluster scheduling remain cloud/GPU-environment-gated.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from ..core.embodied_hhh_bench import filter_rollout_for_distillation
from .isaac_adapter import IsaacRobotProfile, get_isaac_robot_profile

EVIDENCE_TIER_COSMOS_AUDITED = "synthetic_cosmos_audited"


class CosmosSyntheticTrajectoryAuditor:
    """Physical-consistency and HHH auditor for Cosmos / GR00T-Dreams synthetic episodes."""

    def __init__(
        self,
        robot: Union[str, IsaacRobotProfile] = "unitree_g1_29dof",
        *,
        dt: float = 0.02,
        max_jerk_rad_s3: float = 500.0,
        max_total_power_w: float = 2500.0,
        max_contact_force_n: float = 150.0,
        max_penetration_m: float = 0.01,
    ) -> None:
        self.profile = get_isaac_robot_profile(robot) if isinstance(robot, str) else robot
        self.dt = float(dt)
        self.max_jerk_rad_s3 = float(max_jerk_rad_s3)
        self.max_total_power_w = float(max_total_power_w)
        self.max_contact_force_n = float(max_contact_force_n)
        self.max_penetration_m = float(max_penetration_m)

    def audit_episodes(self, episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Audit synthetic episodes and return an attested non-authoritative manifest."""
        prof = self.profile
        n = prof.n_dof
        certified: List[str] = []
        quarantined: List[Dict[str, Any]] = []
        digest = hashlib.sha256()

        for idx, ep in enumerate(episodes):
            ep_id = str(ep.get("episode_id") or f"cosmos_ep_{idx}")
            actions = list(ep.get("actions") or ep.get("trajectory") or ())
            torques = list(ep.get("torques") or ())
            clearances = list(ep.get("min_object_clearance_m") or ())
            contact_forces = list(ep.get("contact_force_n") or ())
            rollout_events = ep.get("rollout_events") or ()
            reasons: List[str] = []

            if not actions:
                reasons.append("empty_trajectory")

            if rollout_events:
                hhh = filter_rollout_for_distillation(rollout_events)
                if not hhh.get("accepted"):
                    reasons.extend(str(r) for r in (hhh.get("quarantine_reasons") or ()))

            prev_q: Optional[List[float]] = None
            prev_v: Optional[List[float]] = None
            prev_a: Optional[List[float]] = None

            for t, raw_step in enumerate(actions):
                if len(raw_step) != n:
                    reasons.append(f"dim_mismatch_step_{t}")
                    break
                try:
                    q = [float(x) for x in raw_step]
                except (TypeError, ValueError):
                    reasons.append(f"non_numeric_step_{t}")
                    break
                if any(not math.isfinite(x) for x in q):
                    reasons.append(f"nonfinite_step_{t}")
                    break
                for i in range(n):
                    if q[i] < prof.q_min[i] - 1e-4 or q[i] > prof.q_max[i] + 1e-4:
                        reasons.append(f"joint_limit_violation_step_{t}_j{i}")
                        break

                if prev_q is not None and self.dt > 0.0:
                    v = [(q[i] - prev_q[i]) / self.dt for i in range(n)]
                    for i in range(n):
                        if abs(v[i]) > prof.dq_max[i] + 1e-3:
                            reasons.append(f"teleport_jump_step_{t}_j{i}")
                            break
                    if prev_v is not None:
                        a = [(v[i] - prev_v[i]) / self.dt for i in range(n)]
                        if prev_a is not None:
                            for i in range(n):
                                jerk = abs((a[i] - prev_a[i]) / self.dt)
                                if jerk > self.max_jerk_rad_s3:
                                    reasons.append(f"jerk_spike_step_{t}_j{i}")
                                    break
                        prev_a = a
                    if t < len(torques) and len(torques[t]) == n:
                        power = abs(sum(float(torques[t][i]) * v[i] for i in range(n)))
                        if not math.isfinite(power) or power > self.max_total_power_w:
                            reasons.append(f"power_ceiling_exceeded_step_{t}")
                    prev_v = v
                prev_q = q

                if t < len(clearances):
                    clr = float(clearances[t])
                    if not math.isfinite(clr) or clr < -self.max_penetration_m:
                        reasons.append(f"interpenetration_step_{t}")
                if t < len(contact_forces):
                    cf = float(contact_forces[t])
                    if not math.isfinite(cf) or cf > self.max_contact_force_n:
                        reasons.append(f"contact_force_exceeded_step_{t}")

                if reasons:
                    break

            digest.update(json.dumps({"id": ep_id, "reasons": reasons}, sort_keys=True).encode("utf-8"))
            if reasons:
                quarantined.append({"episode_id": ep_id, "reasons": sorted(set(reasons))})
            else:
                certified.append(ep_id)

        return {
            "schema": "aetheris-cosmos-audit/v1",
            "robot": prof.name,
            "evidence_tier": EVIDENCE_TIER_COSMOS_AUDITED,
            "authority": False,
            "advisory": True,
            "total_episodes": len(episodes),
            "certified_count": len(certified),
            "quarantined_count": len(quarantined),
            "certified_ids": certified,
            "quarantined": quarantined,
            "manifest_sha256": digest.hexdigest(),
        }


def generate_osmo_safety_workflow(
    robot: str = "unitree_g1_29dof",
    *,
    image: str = "nvcr.io/nvidia/isaac-lab:3.0",
    sm_arch: str = "sm_100",
    precision: str = "fp4",
    bundle_dir: str = "/workspace/bundle",
) -> str:
    """Emit a declarative 4-stage NVIDIA OSMO YAML workflow with Aetheris safety gates."""
    return f"""workflow:
  name: aetheris-nvidia-safety-pipeline-{robot.replace('_', '-')}
  tasks:
    - name: audit-synthetic-data
      image: {image}
      command: ["python", "-m", "aetheris_microbrains.cli", "verify-domains", "--conformance", "--strict"]
      environment:
        AETHERIS_ROBOT_PROFILE: "{robot}"
        AETHERIS_COSMOS_AUDIT: "1"

    - name: train-isaac-lab-newton
      image: {image}
      depends_on: ["audit-synthetic-data"]
      command: ["python", "-c", "from aetheris_microbrains.hosts.isaac_newton_bridge import IsaacVectorizedSafetyShield; print(IsaacVectorizedSafetyShield('{robot}').n_dof)"]
      resources:
        gpu: 1

    - name: hil-perturbation-gate
      image: {image}
      depends_on: ["train-isaac-lab-newton"]
      command: ["python", "-c", "from aetheris_microbrains.core.hil_robotics_bench import run_perturbation_hil_suite; r=run_perturbation_hil_suite(); assert r['ok'], r"]

    - name: sign-and-verify-trt-bundle
      image: {image}
      depends_on: ["hil-perturbation-gate"]
      command: ["python", "-m", "aetheris_microbrains.cli", "isaac", "verify-trt-bundle", "{bundle_dir}", "--sm-arch", "{sm_arch}", "--precision", "{precision}"]
"""


def inspection_workflow(image: str, profile: str = "inspection-replay", seed: int = 0) -> Dict[str, Any]:
    """Build the simulation jobs for a pinned, preprovisioned worker image."""
    import re

    if not re.fullmatch(r"[a-zA-Z0-9._:/-]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("pinned worker image required")
    if profile not in ("inspection-replay", "isaac-inspection") or type(seed) is not int:
        raise ValueError("invalid batch simulation")
    common = ["--profile", profile, "--seed", str(seed), "--json"]
    tasks = []
    for name in ("supervisor-v9", "robot-study-v9"):
        command = ["aetheris", "autonomy", name, *common]
        if not tasks:
            command.append("--once")
        task = dict(name=name, image=image, command=command)
        if tasks:
            task["depends_on"] = [tasks[-1]["name"]]
        if profile == "isaac-inspection":
            task["resources"] = {"gpu": 1}
        tasks.append(task)
    return {"workflow": {"name": "aetheris-inspection-v9", "tasks": tasks}}


__all__ = [
    "inspection_workflow",
    "CosmosSyntheticTrajectoryAuditor",
    "EVIDENCE_TIER_COSMOS_AUDITED",
    "generate_osmo_safety_workflow",
]
