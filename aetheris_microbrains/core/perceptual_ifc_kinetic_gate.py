"""Cross-modal perceptual IFC taint lattice & kinetic-authority declassification gate (pure stdlib).

Prevents visual/scene prompt injection (poisoned OCR text, QR/AprilTags, remote VLA chunks,
or unauthenticated DDS peers) from amplifying physical kinetic energy or commanding contact force.
Enforces monotonic crawl-speed & non-contact stand-off until untainted two-channel geometric
witness verification matches the precommitted target pose.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .mcp_security import detect_prompt_injection

TAINT_SCENE_OCR_TEXT = "SCENE_OCR_TEXT"
TAINT_UNAUTH_DDS_PEER = "UNAUTH_DDS_PEER"
TAINT_EXTERNAL_VLA_CHUNK = "EXTERNAL_VLA_CHUNK"
TAINT_SENSOR_DISAGREEMENT = "SENSOR_DISAGREEMENT"

EMBODIED_KINETIC_TAINTS: frozenset[str] = frozenset({
    TAINT_SCENE_OCR_TEXT,
    TAINT_UNAUTH_DDS_PEER,
    TAINT_EXTERNAL_VLA_CHUNK,
    TAINT_SENSOR_DISAGREEMENT,
    "UNTRUSTED_WEB",
    "UNTRUSTED_MCP",
    "EXTERNAL_REPO",
})

# Bitmask mapping matching rust/aetheris-rt-core/src/security_tcb.rs
TAINT_BITS: Dict[str, int] = {
    "UNTRUSTED_WEB": 1 << 0,
    "UNTRUSTED_MCP": 1 << 1,
    "SECRET_READ": 1 << 2,
    "PII_READ": 1 << 3,
    "EXTERNAL_REPO": 1 << 4,
    TAINT_SCENE_OCR_TEXT: 1 << 5,
    TAINT_UNAUTH_DDS_PEER: 1 << 6,
    TAINT_EXTERNAL_VLA_CHUNK: 1 << 7,
    TAINT_SENSOR_DISAGREEMENT: 1 << 8,
}

CRAWL_MAX_VEL_MPS = 0.15
CRAWL_MAX_ENERGY_J = 2.0
CRAWL_KP_SCALE = 0.25


def labels_to_taint_mask(labels: Iterable[str]) -> int:
    mask = 0
    for lbl in labels:
        mask |= TAINT_BITS.get(str(lbl).strip().upper(), 0)
    return mask


class PerceptualTaintGate:
    """Clamps physical kinetic authority under untrusted perceptual/VLA taints."""

    def __init__(
        self,
        *,
        crawl_max_vel_mps: float = CRAWL_MAX_VEL_MPS,
        crawl_max_energy_j: float = CRAWL_MAX_ENERGY_J,
        crawl_kp_scale: float = CRAWL_KP_SCALE,
    ) -> None:
        self.crawl_max_vel_mps = float(crawl_max_vel_mps)
        self.crawl_max_energy_j = float(crawl_max_energy_j)
        self.crawl_kp_scale = float(crawl_kp_scale)

    def scan_scene_text(self, text: str, *, source_label: str = TAINT_SCENE_OCR_TEXT) -> Dict[str, Any]:
        """Scan camera OCR / QR / AprilTag payloads and emit embodied taint labels."""
        raw = str(text or "")
        labels: List[str] = []
        inj = detect_prompt_injection(raw) if raw else {"injection_detected": False, "findings": []}
        if raw.strip():
            labels.append(str(source_label).strip().upper())
        if inj.get("injection_detected") and TAINT_SCENE_OCR_TEXT not in labels:
            labels.append(TAINT_SCENE_OCR_TEXT)
        return {
            "injection_detected": bool(inj.get("injection_detected")),
            "findings": list(inj.get("findings") or []),
            "taint_labels": labels,
            "taint_mask": labels_to_taint_mask(labels),
        }

    def evaluate_kinetic_envelope(
        self,
        *,
        taint_labels: Iterable[str],
        requested_vel_mps: float,
        requested_energy_j: float,
        requested_force_n: float,
        requested_kp_scale: float = 1.0,
        witness_verified: bool = False,
    ) -> Dict[str, Any]:
        """Clamp speed, energy, stiffness scale, and contact force when tainted."""
        vals = [requested_vel_mps, requested_energy_j, requested_force_n, requested_kp_scale]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0 for v in vals):
            return {
                "admitted": False,
                "non_contact_standoff": True,
                "max_linear_vel_mps": 0.0,
                "max_kinetic_energy_j": 0.0,
                "max_contact_force_n": 0.0,
                "kp_scale": 0.0,
                "active_taints": ["INVALID_INPUT"],
                "taint_mask": 0,
                "reason": "nonfinite_or_negative_kinetic_request",
            }

        norm = sorted({str(x).strip().upper() for x in taint_labels if str(x).strip()})
        active = [x for x in norm if x in EMBODIED_KINETIC_TAINTS]
        mask = labels_to_taint_mask(norm)

        if active and not witness_verified:
            return {
                "admitted": True,
                "non_contact_standoff": True,
                "max_linear_vel_mps": min(float(requested_vel_mps), self.crawl_max_vel_mps),
                "max_kinetic_energy_j": min(float(requested_energy_j), self.crawl_max_energy_j),
                "max_contact_force_n": 0.0,
                "kp_scale": min(float(requested_kp_scale), self.crawl_kp_scale),
                "active_taints": active,
                "taint_mask": mask,
                "reason": "perceptual_taint_kinetic_clamp_non_contact_standoff",
            }

        return {
            "admitted": True,
            "non_contact_standoff": False,
            "max_linear_vel_mps": float(requested_vel_mps),
            "max_kinetic_energy_j": float(requested_energy_j),
            "max_contact_force_n": float(requested_force_n),
            "kp_scale": float(requested_kp_scale),
            "active_taints": active,
            "taint_mask": mask,
            "reason": "declassified_by_two_channel_witness" if active else "untainted_nominal",
        }

    def declassify_for_contact(
        self,
        *,
        intent_target_pose_m: Sequence[float],
        witness_pose_m: Sequence[float],
        witness_taints: Iterable[str],
        max_pose_error_m: float = 0.02,
        primary_source_id: str = "rgb_cam_0",
        primary_modality: str = "vision_rgb",
        witness_source_id: str = "lidar_tof_0",
        witness_modality: str = "geometric_depth",
        shared_decoder_pipeline: bool = False,
    ) -> Dict[str, Any]:
        """Allow contact declassification only from an independent untainted witness matching IntentSpec."""
        if len(intent_target_pose_m) != 3 or len(witness_pose_m) != 3:
            return {"verified": False, "reason": "invalid_pose_dimension", "pose_error_m": None}
        if (
            not str(primary_source_id).strip()
            or not str(witness_source_id).strip()
            or str(primary_source_id).strip().lower() == str(witness_source_id).strip().lower()
            or not str(primary_modality).strip()
            or not str(witness_modality).strip()
            or str(primary_modality).strip().lower() == str(witness_modality).strip().lower()
            or bool(shared_decoder_pipeline)
        ):
            return {
                "verified": False,
                "reason": "non_independent_perception_channels",
                "pose_error_m": None,
            }
        w_taints = {str(x).strip().upper() for x in witness_taints if str(x).strip()}
        if w_taints & EMBODIED_KINETIC_TAINTS:
            return {
                "verified": False,
                "reason": "witness_is_tainted",
                "pose_error_m": None,
                "witness_taints": sorted(w_taints & EMBODIED_KINETIC_TAINTS),
            }
        try:
            err = math.sqrt(
                sum((float(a) - float(b)) ** 2 for a, b in zip(intent_target_pose_m, witness_pose_m))
            )
        except (TypeError, ValueError):
            return {"verified": False, "reason": "invalid_pose_numeric", "pose_error_m": None}
        if not math.isfinite(err) or not math.isfinite(float(max_pose_error_m)) or float(max_pose_error_m) <= 0.0:
            return {"verified": False, "reason": "nonfinite_pose_error", "pose_error_m": None}
        ok = err <= float(max_pose_error_m)
        return {
            "verified": ok,
            "reason": "two_channel_witness_verified" if ok else "witness_pose_mismatch",
            "pose_error_m": round(err, 6),
        }
