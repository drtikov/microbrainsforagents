"""Ultra-Dense Semantic Video Bottleneck Firewall & Visuo-Proprioceptive Authority Kernel (pure stdlib).

Implements `semantic-bottleneck-shield/1` (`v0.61.0` hardened) for `20 Hz` (`50 ms`)
World-Action Transformers consuming compressed multi-camera latent vectors `Z_t in R^{K x d_z}`.

Features:
- Contiguous IEEE-754 streaming binary digest (`semantic-digest-bin/2`, `< 1.5 ms` on `64 x 4096`).
- Every-camera AoI freshness, future timestamp rejection, and `active_camera_mask` vs. timestamp
  quorum anti-spoofing (with optional explicit `camera_bit_map`).
- Fail-closed rejection of non-finite joint velocities.
- Optional unit-direction cosine diversity check catching collinear scaled-copy collapse.

Zero NumPy, zero bare `assert` statements (safe under `python -O`).
Delegates core decision invariants to `#![no_std]` Rust (`0x003D0001`) via `NativeRTCoreBridge`
with bit-exact pure-Python fallback.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from .native_rt_bridge import NativeRTCoreBridge, eval_semantic_video_bottleneck_shield_py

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

    vectors: Union[Tuple[Tuple[float, ...], ...], Sequence[Sequence[float]], array, memoryview, bytes]
    camera_timestamps_ns: Mapping[str, int]
    active_camera_mask: int
    frame_set_sha256: str = ""
    predicted_free_space: bool = True
    ood_energy: Optional[float] = None
    n_tokens: int = 0
    token_dim: int = 0

    @classmethod
    def from_flat_buffer(
        cls,
        buffer: Union[Sequence[float], array, memoryview, bytes],
        *,
        n_tokens: int,
        token_dim: int,
        camera_timestamps_ns: Mapping[str, int],
        active_camera_mask: int,
        frame_set_sha256: str = "",
        predicted_free_space: bool = True,
        ood_energy: Optional[float] = None,
    ) -> "SemanticVideoBottleneckFrame":
        """Construct a frame directly from a contiguous row-major `float64` buffer."""
        if isinstance(buffer, (bytes, bytearray, memoryview)):
            mv = memoryview(buffer)
            if mv.format != "d":
                arr = array("d")
                arr.frombytes(mv.tobytes())
            else:
                arr = array("d", mv)
        elif isinstance(buffer, array) and buffer.typecode == "d":
            arr = buffer
        else:
            arr = array("d", (float(x) for x in buffer))
        expected = int(n_tokens) * int(token_dim)
        if len(arr) != expected:
            raise ValueError(f"flat buffer length {len(arr)} != {n_tokens} * {token_dim}")
        return cls(
            vectors=arr,
            camera_timestamps_ns=camera_timestamps_ns,
            active_camera_mask=active_camera_mask,
            frame_set_sha256=frame_set_sha256,
            predicted_free_space=predicted_free_space,
            ood_energy=ood_energy,
            n_tokens=int(n_tokens),
            token_dim=int(token_dim),
        )

    def _to_flat_array(self) -> Tuple[Optional[array], int, int, str]:
        vecs = self.vectors
        if isinstance(vecs, array) and vecs.typecode == "d":
            nt = int(self.n_tokens)
            td = int(self.token_dim)
            if nt < 1 or nt > 64:
                return None, 0, 0, "invalid_latent_token_count"
            if td < 1 or td > 4096 or len(vecs) != nt * td:
                return None, 0, 0, "invalid_latent_vector_dim"
            return vecs, nt, td, ""
        if isinstance(vecs, (bytes, bytearray, memoryview)):
            nt = int(self.n_tokens)
            td = int(self.token_dim)
            if nt < 1 or nt > 64:
                return None, 0, 0, "invalid_latent_token_count"
            if td < 1 or td > 4096:
                return None, 0, 0, "invalid_latent_vector_dim"
            raw_b = bytes(vecs)
            if len(raw_b) != nt * td * 8:
                return None, 0, 0, "invalid_latent_vector_dim"
            arr = array("d")
            arr.frombytes(raw_b)
            return arr, nt, td, ""
        if not vecs or len(vecs) > 64:
            return None, 0, 0, "invalid_latent_token_count"
        nt = len(vecs)
        first = vecs[0]
        if isinstance(first, (int, float)) or not hasattr(first, "__len__"):
            return None, 0, 0, "invalid_latent_vector_dim"
        td = len(first)
        if td < 1 or td > 4096:
            return None, 0, 0, "invalid_latent_vector_dim"
        arr = array("d")
        for row in vecs:  # type: ignore[union-attr]
            if len(row) != td:
                return None, 0, 0, "non_finite_or_ragged_latent_vector"
            try:
                arr.extend(float(x) for x in row)
            except (TypeError, ValueError, OverflowError):
                return None, 0, 0, "non_finite_or_ragged_latent_vector"
        return arr, nt, td, ""

    def compute_binary_digest(self) -> str:
        """Fast canonical streaming IEEE-754 SHA-256 digest (`semantic-digest-bin/2`)."""
        arr, nt, td, err = self._to_flat_array()
        meta = {
            "schema": "semantic-digest-bin/2",
            "n_tokens": int(nt),
            "token_dim": int(td),
            "active_camera_mask": int(self.active_camera_mask),
            "camera_timestamps_ns": {str(k): int(v) for k, v in sorted(self.camera_timestamps_ns.items())},
            "frame_set_sha256": str(self.frame_set_sha256),
            "predicted_free_space": bool(self.predicted_free_space),
            "ood_energy": None if self.ood_energy is None else round(float(self.ood_energy), 6),
        }
        h = hashlib.sha256()
        h.update(json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
        h.update(b"\x00")
        if arr is not None and not err:
            h.update(memoryview(arr).cast("B"))
        return h.hexdigest()

    def compute_legacy_json_digest(self) -> str:
        """Legacy `v0.60.0` rounded-float JSON SHA-256 digest retained for replay compatibility."""
        arr, nt, td, err = self._to_flat_array()
        rows: list[list[float]] = []
        if arr is not None and not err:
            for i in range(nt):
                off = i * td
                rows.append([round(float(arr[off + k]), 6) for k in range(td)])
        payload = {
            "active_camera_mask": int(self.active_camera_mask),
            "camera_timestamps_ns": {str(k): int(v) for k, v in sorted(self.camera_timestamps_ns.items())},
            "frame_set_sha256": str(self.frame_set_sha256),
            "predicted_free_space": bool(self.predicted_free_space),
            "ood_energy": None if self.ood_energy is None else round(float(self.ood_energy), 6),
            "vectors": rows,
        }
        canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(canon).hexdigest()

    def compute_digest(self, mode: str = "binary_v2") -> str:
        """Compute canonical frame digest (defaults to fast `semantic-digest-bin/2`)."""
        if mode == "legacy_json_v1":
            return self.compute_legacy_json_digest()
        return self.compute_binary_digest()


class SemanticVideoBottleneckShield:
    """Stateful firewall auditing compressed semantic video vectors before action generation."""

    def __init__(
        self,
        *,
        required_camera_mask: int = 0b11,
        camera_bit_map: Optional[Mapping[str, int]] = None,
        max_cam_age_ms: float = 35.0,
        max_cam_skew_ms: float = 5.0,
        max_future_skew_ns: int = 500_000,
        freeze_delta_floor: float = 1e-3,
        moving_speed_floor_rad_s: float = 0.05,
        max_frozen_ticks: int = 2,
        norm_floor: float = 0.05,
        norm_ceil: float = 500.0,
        min_dispersion_floor: float = 1e-4,
        enforce_directional_diversity: bool = False,
        min_cosine_diversity: float = 1e-4,
        ood_warn: float = 1.0,
        ood_crit: float = 2.0,
        gmo_collision_threshold_nm: float = 8.0,
        contact_collision_threshold_n: float = 15.0,
    ) -> None:
        self.required_camera_mask = max(0, int(required_camera_mask)) & 0xFFFF_FFFF
        self.camera_bit_map = (
            {str(k): int(v) for k, v in camera_bit_map.items()}
            if camera_bit_map is not None
            else None
        )
        self.max_cam_age_us = max(1, int(round(float(max_cam_age_ms) * 1000.0)))
        self.max_skew_us = max(0, int(round(float(max_cam_skew_ms) * 1000.0)))
        self.max_future_skew_ns = max(0, int(max_future_skew_ns))
        self.freeze_delta_floor_q16 = _to_q16(max(0.0, float(freeze_delta_floor)))
        self.moving_speed_floor_mrad_s = _clamp_u32(max(0.0, float(moving_speed_floor_rad_s)) * 1000.0)
        self.max_frozen_ticks = max(1, int(max_frozen_ticks))
        self.norm_floor_q16 = _to_q16(max(0.0, float(norm_floor)))
        self.norm_ceil_q16 = _to_q16(max(float(norm_floor), float(norm_ceil)))
        self.min_dispersion_floor = max(0.0, float(min_dispersion_floor))
        self.enforce_directional_diversity = bool(enforce_directional_diversity)
        self.min_cosine_diversity = max(0.0, float(min_cosine_diversity))
        self.ood_warn_q16 = _to_q16(max(0.0, float(ood_warn)))
        self.ood_crit_q16 = max(self.ood_warn_q16 + 1, _to_q16(max(0.0, float(ood_crit))))
        self.gmo_collision_threshold_nm = max(0.0, float(gmo_collision_threshold_nm))
        self.contact_collision_threshold_n = max(0.0, float(contact_collision_threshold_n))
        self._prev_flat: Optional[array] = None
        self._prev_nt: int = 0
        self._prev_td: int = 0
        self._consecutive_frozen_ticks: int = 0

    def reset(self) -> None:
        self._prev_flat = None
        self._prev_nt = 0
        self._prev_td = 0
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
        bridge: Optional[NativeRTCoreBridge] = None,
        digest_mode: str = "binary_v2",
    ) -> Dict[str, Any]:
        """Validate semantic bottleneck freshness, quorum, liveness, diversity, OOD, and physical consistency."""
        arr, nt, td, err = frame._to_flat_array()
        if arr is None or err:
            return {
                "schema": "semantic-bottleneck-shield/1",
                "verdict": 5,
                "reason": err or "invalid_latent_vector_dim",
                "admit_to_transformer": False,
                "force_safe_stop_tail": True,
                "authority_scale": 0.0,
                "authority_scale_q16": 0,
                "flags": 1 << 4,
                "semantic_digest": "",
            }

        # Check finiteness & norms over contiguous float64 buffer.
        norms: list[float] = []
        for i in range(nt):
            off = i * td
            sq = 0.0
            for k in range(td):
                x = arr[off + k]
                if not math.isfinite(x):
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
                sq += x * x
            norms.append(math.sqrt(sq))

        min_norm = min(norms)
        max_norm = max(norms)

        # Rank-1 constant-token collapse check & optional unit-direction cosine diversity.
        max_disp = 1.0
        max_cos_disp = 1.0
        if nt >= 2:
            max_disp = 0.0
            max_cos_disp = 0.0
            n0 = norms[0]
            for i in range(1, nt):
                off = i * td
                ni = norms[i]
                l1 = 0.0
                dot = 0.0
                for k in range(td):
                    a = arr[k]
                    b = arr[off + k]
                    l1 += abs(a - b)
                    dot += a * b
                disp = l1 / float(td)
                if disp > max_disp:
                    max_disp = disp
                if n0 > 1e-12 and ni > 1e-12:
                    cdisp = max(0.0, 1.0 - (dot / (n0 * ni)))
                    if cdisp > max_cos_disp:
                        max_cos_disp = cdisp
            if max_disp < self.min_dispersion_floor:
                min_norm = 0.0
            if self.enforce_directional_diversity and max_cos_disp < self.min_cosine_diversity:
                min_norm = 0.0

        # Non-finite joint velocity check (fail closed).
        speed_l1 = 0.0
        for v in joint_velocities_rad_s:
            if not _is_finite(v):
                return {
                    "schema": "semantic-bottleneck-shield/1",
                    "verdict": 6,
                    "reason": "non_finite_joint_velocity",
                    "admit_to_transformer": False,
                    "force_safe_stop_tail": True,
                    "authority_scale": 0.0,
                    "authority_scale_q16": 0,
                    "flags": 1 << 5,
                    "semantic_digest": "",
                }
            speed_l1 += abs(float(v))
        speed_l1_mrad_s = _clamp_u32(speed_l1 * 1000.0)

        # Camera timestamps, anti-spoof mask check, future skew, and inter-camera PTP skew.
        now_i = int(now_ns)
        claimed_mask = int(frame.active_camera_mask) & 0xFFFF_FFFF
        cam_map = frame.camera_timestamps_ns
        mask_spoofed = False
        future_ts_detected = False
        valid_ts: list[int] = []
        if self.camera_bit_map is not None:
            derived_mask = 0
            for cname, ts_raw in cam_map.items():
                if isinstance(ts_raw, bool) or not isinstance(ts_raw, int):
                    mask_spoofed = True
                    continue
                if ts_raw > now_i + self.max_future_skew_ns:
                    future_ts_detected = True
                    continue
                age_us = max(0, (now_i - ts_raw) // 1000)
                bit = self.camera_bit_map.get(str(cname))
                if bit is not None:
                    valid_ts.append(ts_raw)
                    if age_us <= self.max_cam_age_us:
                        derived_mask |= 1 << int(bit)
            effective_active_mask = derived_mask & claimed_mask
            if (self.required_camera_mask & ~effective_active_mask) != 0:
                mask_spoofed = True
        else:
            effective_active_mask = claimed_mask
            for ts_raw in cam_map.values():
                if isinstance(ts_raw, bool) or not isinstance(ts_raw, int):
                    mask_spoofed = True
                    continue
                if ts_raw > now_i + self.max_future_skew_ns:
                    future_ts_detected = True
                valid_ts.append(ts_raw)
            claimed_req_bits = (claimed_mask & self.required_camera_mask).bit_count()
            if claimed_req_bits > len(valid_ts):
                mask_spoofed = True

        if valid_ts:
            oldest_ns = min(valid_ts)
            newest_ns = max(valid_ts)
            oldest_age_us = max(0, (now_i - oldest_ns) // 1000)
            if future_ts_detected or newest_ns > now_i + self.max_future_skew_ns:
                oldest_age_us = self.max_cam_age_us + 1
            skew_us = max(0, (newest_ns - oldest_ns) // 1000)
        else:
            oldest_age_us = self.max_cam_age_us + 1
            skew_us = 0

        if mask_spoofed:
            effective_active_mask &= ~self.required_camera_mask

        # Temporal latent delta against previous frame on this stream.
        if self._prev_flat is not None and self._prev_nt == nt and self._prev_td == td:
            total_diff = 0.0
            prev = self._prev_flat
            total_n = nt * td
            for idx in range(total_n):
                total_diff += abs(arr[idx] - prev[idx])
            mean_l1_delta = total_diff / float(total_n)
            latent_l1_delta_q16 = _to_q16(mean_l1_delta)
        else:
            mean_l1_delta = 1.0
            latent_l1_delta_q16 = Q16_ONE

        if (
            self._prev_flat is not None
            and speed_l1_mrad_s > self.moving_speed_floor_mrad_s
            and latent_l1_delta_q16 <= self.freeze_delta_floor_q16
        ):
            self._consecutive_frozen_ticks += 1
        else:
            self._consecutive_frozen_ticks = 0

        self._prev_flat = array("d", arr)
        self._prev_nt = nt
        self._prev_td = td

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

        # Call Rust bridge directly when pinned, else standard dispatcher.
        if use_native and bridge is not None:
            verdict, admit, force_tail, auth_q16, flags = bridge.eval_semantic_video_bottleneck_shield(
                oldest_cam_age_us=oldest_age_us,
                max_cam_age_us=self.max_cam_age_us,
                inter_cam_skew_us=skew_us,
                max_skew_us=self.max_skew_us,
                required_cam_mask=self.required_camera_mask,
                active_cam_mask=effective_active_mask,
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
            )
        else:
            verdict, admit, force_tail, auth_q16, flags = eval_semantic_video_bottleneck_shield_py(
                oldest_cam_age_us=oldest_age_us,
                max_cam_age_us=self.max_cam_age_us,
                inter_cam_skew_us=skew_us,
                max_skew_us=self.max_skew_us,
                required_cam_mask=self.required_camera_mask,
                active_cam_mask=effective_active_mask,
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

        reason = VERDICT_REASONS.get(int(verdict), f"semantic_fault_{verdict}")
        if int(verdict) == 1 and mask_spoofed:
            reason = "camera_mask_timestamp_mismatch"
        elif int(verdict) == 2 and future_ts_detected:
            reason = "camera_timestamp_in_future"

        return {
            "schema": "semantic-bottleneck-shield/1",
            "verdict": int(verdict),
            "reason": reason,
            "admit_to_transformer": bool(admit),
            "force_safe_stop_tail": bool(force_tail),
            "authority_scale": round(float(auth_q16) / float(Q16_ONE), 6),
            "authority_scale_q16": int(auth_q16),
            "flags": int(flags),
            "oldest_cam_age_us": int(oldest_age_us),
            "inter_cam_skew_us": int(skew_us),
            "mean_latent_l1_delta": round(float(mean_l1_delta), 6),
            "cosine_dispersion": round(float(max_cos_disp), 6),
            "consecutive_frozen_ticks": int(self._consecutive_frozen_ticks),
            "semantic_digest": frame.compute_digest(mode=digest_mode),
            "frame_set_sha256": str(frame.frame_set_sha256),
        }


__all__ = [
    "Q16_ONE",
    "SemanticVideoBottleneckFrame",
    "SemanticVideoBottleneckShield",
    "VERDICT_REASONS",
]
