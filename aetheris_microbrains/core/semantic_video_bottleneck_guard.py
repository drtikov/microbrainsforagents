"""Ultra-Dense Semantic Video Bottleneck Firewall & Visuo-Proprioceptive Authority Kernel (pure stdlib).

Implements `semantic-bottleneck-shield/1` for `20 Hz` (`50 ms`) World-Action Transformers
consuming compressed multi-camera latent vectors `Z_t in R^{K x d_z}`.

Zero NumPy, zero bare `assert` statements (safe under `python -O`).
Delegates core decision invariants to `#![no_std]` Rust (`0x003C0001`) via `NativeRTCoreBridge`
with bit-exact pure-Python fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .native_rt_bridge import eval_semantic_video_bottleneck_shield_py

Q16_ONE = 65_536

VERDICT_REASONS: Dict[int, str] = {
    0: "semantic_bottleneck_clean",
    1: "missing_camera_quorum",
    2: "camera_frame_aoi_stale",
    3: "inter_camera_ptp_skew_exceeded",
    4: "visual_bottleneck_frozen_while_moving",
    5: "latent_token_norm_collapse_or_explosion",
    6: "visuo_proprioceptive_collision_contradiction",
    7: "critical_conformal_ood_drift",
    8: "mild_conformal_ood_authority_derated",
}


def _is_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _clamp_u32(val: float) -> int:
    if not math.isfinite(val) or val <= 0.0:
        return 0
    return min(0xFFFF_FFFF, int(round(val)))


def _to_q16(val: float) -> int:
    return _clamp_u32(float(val) * Q16_ONE)


@dataclass(frozen=True)
class SemanticVideoBottleneckFrame:
    """Compressed multi-camera semantic vector set entering a `20 Hz` World-Action Transformer."""

    vectors: Tuple[Tuple[float, ...], ...]
    camera_timestamps_ns: Mapping[str, int]
    active_camera_mask: int
    frame_set_sha256: str = ""
    predicted_free_space: bool = True
    ood_energy: Optional[float] = None

    def compute_digest(self) -> str:
        payload = {
            "active_camera_mask": int(self.active_camera_mask),
            "camera_timestamps_ns": {str(k): int(v) for k, v in sorted(self.camera_timestamps_ns.items())},
            "frame_set_sha256": str(self.frame_set_sha256),
            "predicted_free_space": bool(self.predicted_free_space),
            "ood_energy": None if self.ood_energy is None else round(float(self.ood_energy), 6),
            "vectors": [[round(float(x), 6) for x in row] for row in self.vectors],
        }
        canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(canon).hexdigest()


class SemanticVideoBottleneckShield:
    """Stateful firewall auditing compressed semantic video vectors before action generation."""

    def __init__(
        self,
        *,
        required_camera_mask: int = 0b11,
        max_cam_age_ms: float = 35.0,
        max_cam_skew_ms: float = 5.0,
        freeze_delta_floor: float = 1e-3,
        moving_speed_floor_rad_s: float = 0.05,
        max_frozen_ticks: int = 2,
        norm_floor: float = 0.05,
        norm_ceil: float = 500.0,
        min_dispersion_floor: float = 1e-4,
        ood_warn: float = 1.0,
        ood_crit: float = 2.0,
        gmo_collision_threshold_nm: float = 8.0,
        contact_collision_threshold_n: float = 15.0,
    ) -> None:
        self.required_camera_mask = max(0, int(required_camera_mask)) & 0xFFFF_FFFF
        self.max_cam_age_us = max(1, int(round(float(max_cam_age_ms) * 1000.0)))
        self.max_skew_us = max(0, int(round(float(max_cam_skew_ms) * 1000.0)))
        self.freeze_delta_floor_q16 = _to_q16(max(0.0, float(freeze_delta_floor)))
        self.moving_speed_floor_mrad_s = _clamp_u32(max(0.0, float(moving_speed_floor_rad_s)) * 1000.0)
        self.max_frozen_ticks = max(1, int(max_frozen_ticks))
        self.norm_floor_q16 = _to_q16(max(0.0, float(norm_floor)))
        self.norm_ceil_q16 = _to_q16(max(float(norm_floor), float(norm_ceil)))
        self.min_dispersion_floor = max(0.0, float(min_dispersion_floor))
        self.ood_warn_q16 = _to_q16(max(0.0, float(ood_warn)))
        self.ood_crit_q16 = max(self.ood_warn_q16 + 1, _to_q16(max(0.0, float(ood_crit))))
        self.gmo_collision_threshold_nm = max(0.0, float(gmo_collision_threshold_nm))
        self.contact_collision_threshold_n = max(0.0, float(contact_collision_threshold_n))
        self._prev_vectors: Optional[Tuple[Tuple[float, ...], ...]] = None
        self._consecutive_frozen_ticks: int = 0

    def reset(self) -> None:
        self._prev_vectors = None
        self._consecutive_frozen_ticks = 0

    def evaluate(
        self,
        frame: SemanticVideoBottleneckFrame,
        *,
        now_ns: int,
        joint_velocities_rad_s: Sequence[float] = (),
        proprioceptive_collision: bool = False,
        gmo_residual_nm: float = 0.0,
        unexpected_contact_force_n: float = 0.0,
        use_native: bool = True,
    ) -> Dict[str, Any]:
        """Validate semantic bottleneck freshness, liveness, diversity, OOD, and physical consistency."""
        vecs = frame.vectors
        if not vecs or len(vecs) > 64:
            return {
                "schema": "semantic-bottleneck-shield/1",
                "verdict": 5,
                "reason": "invalid_latent_token_count",
                "admit_to_transformer": False,
                "force_safe_stop_tail": True,
                "authority_scale": 0.0,
                "authority_scale_q16": 0,
                "flags": 1 << 4,
                "semantic_digest": "",
            }
        dim = len(vecs[0])
        if dim < 1 or dim > 4096:
            return {
                "schema": "semantic-bottleneck-shield/1",
                "verdict": 5,
                "reason": "invalid_latent_vector_dim",
                "admit_to_transformer": False,
                "force_safe_stop_tail": True,
                "authority_scale": 0.0,
                "authority_scale_q16": 0,
                "flags": 1 << 4,
                "semantic_digest": "",
            }

        norms: list[float] = []
        for row in vecs:
            if len(row) != dim or not all(_is_finite(x) for x in row):
                return {
                    "schema": "semantic-bottleneck-shield/1",
                    "verdict": 5,
                    "reason": "non_finite_or_ragged_latent_vector",
                    "admit_to_transformer": False,
                    "force_safe_stop_tail": True,
                    "authority_scale": 0.0,
                    "authority_scale_q16": 0,
                    "flags": 1 << 4,
                    "semantic_digest": "",
                }
            norms.append(math.sqrt(sum(float(x) * float(x) for x in row)))

        min_norm = min(norms)
        max_norm = max(norms)

        # Rank-1 constant-token collapse check when K >= 2.
        if len(vecs) >= 2:
            v0 = vecs[0]
            max_disp = 0.0
            for row in vecs[1:]:
                disp = sum(abs(float(a) - float(b)) for a, b in zip(v0, row)) / float(dim)
                if disp > max_disp:
                    max_disp = disp
            if max_disp < self.min_dispersion_floor:
                min_norm = 0.0

        # Camera timestamps & skew.
        cam_ts = [int(v) for v in frame.camera_timestamps_ns.values()]
        if cam_ts:
            oldest_ns = min(cam_ts)
            newest_ns = max(cam_ts)
            oldest_age_us = max(0, (int(now_ns) - oldest_ns) // 1000)
            if oldest_ns > int(now_ns) + 500_000:
                oldest_age_us = self.max_cam_age_us + 1
            skew_us = max(0, (newest_ns - oldest_ns) // 1000)
        else:
            oldest_age_us = self.max_cam_age_us + 1
            skew_us = 0

        # Joint speed L1 & temporal latent delta.
        speed_l1 = sum(abs(float(v)) for v in joint_velocities_rad_s if _is_finite(v))
        speed_l1_mrad_s = _clamp_u32(speed_l1 * 1000.0)

        if self._prev_vectors is not None and len(self._prev_vectors) == len(vecs) and len(self._prev_vectors[0]) == dim:
            total_diff = 0.0
            for prev_row, cur_row in zip(self._prev_vectors, vecs):
                for a, b in zip(prev_row, cur_row):
                    total_diff += abs(float(b) - float(a))
            mean_l1_delta = total_diff / float(len(vecs) * dim)
            latent_l1_delta_q16 = _to_q16(mean_l1_delta)
        else:
            mean_l1_delta = 1.0
            latent_l1_delta_q16 = Q16_ONE

        if (
            self._prev_vectors is not None
            and speed_l1_mrad_s > self.moving_speed_floor_mrad_s
            and latent_l1_delta_q16 <= self.freeze_delta_floor_q16
        ):
            self._consecutive_frozen_ticks += 1
        else:
            self._consecutive_frozen_ticks = 0

        self._prev_vectors = tuple(tuple(float(x) for x in r) for r in vecs)

        if frame.ood_energy is not None:
            if not _is_finite(frame.ood_energy):
                ood_score_q16 = self.ood_crit_q16
            else:
                ood_score_q16 = _to_q16(max(0.0, float(frame.ood_energy)))
        else:
            ood_score_q16 = 0

        coll_detected = bool(
            proprioceptive_collision
            or (
                _is_finite(gmo_residual_nm)
                and abs(float(gmo_residual_nm)) > self.gmo_collision_threshold_nm
            )
            or (
                _is_finite(unexpected_contact_force_n)
                and float(unexpected_contact_force_n) > self.contact_collision_threshold_n
            )
        )

        verdict, admit, force_tail, auth_q16, flags = eval_semantic_video_bottleneck_shield_py(
            oldest_cam_age_us=oldest_age_us,
            max_cam_age_us=self.max_cam_age_us,
            inter_cam_skew_us=skew_us,
            max_skew_us=self.max_skew_us,
            required_cam_mask=self.required_camera_mask,
            active_cam_mask=frame.active_camera_mask,
            latent_l1_delta_q16=latent_l1_delta_q16,
            freeze_delta_floor_q16=self.freeze_delta_floor_q16,
            joint_speed_l1_mrad_s=speed_l1_mrad_s,
            moving_speed_floor_mrad_s=self.moving_speed_floor_mrad_s,
            consecutive_frozen_ticks=min(0xFFFF, self._consecutive_frozen_ticks),
            max_frozen_ticks=self.max_frozen_ticks,
            min_token_norm_q16=_to_q16(min_norm),
            max_token_norm_q16=_to_q16(max_norm),
            norm_floor_q16=self.norm_floor_q16,
            norm_ceil_q16=self.norm_ceil_q16,
            ood_score_q16=ood_score_q16,
            ood_warn_q16=self.ood_warn_q16,
            ood_crit_q16=self.ood_crit_q16,
            visual_claims_free_space=bool(frame.predicted_free_space),
            proprioceptive_collision_detected=coll_detected,
            use_native=use_native,
        )
        return {
            "schema": "semantic-bottleneck-shield/1",
            "verdict": int(verdict),
            "reason": VERDICT_REASONS.get(int(verdict), f"semantic_fault_{verdict}"),
            "admit_to_transformer": bool(admit),
            "force_safe_stop_tail": bool(force_tail),
            "authority_scale": round(float(auth_q16) / float(Q16_ONE), 6),
            "authority_scale_q16": int(auth_q16),
            "flags": int(flags),
            "oldest_cam_age_us": int(oldest_age_us),
            "inter_cam_skew_us": int(skew_us),
            "mean_latent_l1_delta": round(float(mean_l1_delta), 6),
            "consecutive_frozen_ticks": int(self._consecutive_frozen_ticks),
            "semantic_digest": frame.compute_digest(),
            "frame_set_sha256": str(frame.frame_set_sha256),
        }


__all__ = [
    "Q16_ONE",
    "SemanticVideoBottleneckFrame",
    "SemanticVideoBottleneckShield",
    "VERDICT_REASONS",
]
