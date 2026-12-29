"""Cross-modal sensor-spoof detection & CSPRNG micro-dither replay liveness challenger (pure stdlib).

Defends embodied robots against:
  1. Frozen/looped camera or depth streams (`sensor_replay_freeze_detected`)
  2. Phantom exteroceptive ego-motion injection while joints & IMU are stationary
     (`exteroceptive_phantom_spoof_detected`)
  3. Pre-recorded visual streams lacking causal correlation with a secret HMAC-keyed
     sub-milliradian micro-dither modulation schedule (`liveness_challenge_failed`)
"""

from __future__ import annotations

import hashlib
import hmac
import math
from typing import Any, Dict, List, Optional, Sequence


class CrossModalSpoofDetector:
    """Compares joint forward-kinematics displacement against exteroceptive flow and IMU acceleration."""

    def __init__(
        self,
        *,
        move_thresh_m: float = 0.005,
        static_eps_m: float = 0.0005,
        imu_static_eps_mps2: float = 0.05,
        spoof_jump_thresh: float = 0.10,
        freeze_window_ticks: int = 3,
    ) -> None:
        self.move_thresh_m = float(move_thresh_m)
        self.static_eps_m = float(static_eps_m)
        self.imu_static_eps_mps2 = float(imu_static_eps_mps2)
        self.spoof_jump_thresh = float(spoof_jump_thresh)
        self.freeze_window_ticks = max(1, int(freeze_window_ticks))
        self._last_frame_digest: Optional[str] = None
        self._frozen_streak: int = 0

    def observe(
        self,
        *,
        fk_delta_norm_m: float,
        perceptual_flow_norm: float,
        frame_sha256: str,
        imu_accel_norm_mps2: float = 0.0,
    ) -> Dict[str, Any]:
        for v in (fk_delta_norm_m, perceptual_flow_norm, imu_accel_norm_mps2):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
                return {"authentic": False, "alert": "invalid_sensor_reading", "frozen_streak": self._frozen_streak}

        digest = str(frame_sha256 or "").strip()
        same_frame = bool(digest and self._last_frame_digest == digest)
        self._last_frame_digest = digest or self._last_frame_digest

        if float(fk_delta_norm_m) > self.move_thresh_m and (same_frame or float(perceptual_flow_norm) == 0.0):
            self._frozen_streak += 1
        else:
            self._frozen_streak = 0

        if self._frozen_streak >= self.freeze_window_ticks:
            return {
                "authentic": False,
                "alert": "sensor_replay_freeze_detected",
                "frozen_streak": self._frozen_streak,
            }

        if (
            float(fk_delta_norm_m) <= self.static_eps_m
            and float(imu_accel_norm_mps2) <= self.imu_static_eps_mps2
            and float(perceptual_flow_norm) > self.spoof_jump_thresh
        ):
            return {
                "authentic": False,
                "alert": "exteroceptive_phantom_spoof_detected",
                "frozen_streak": self._frozen_streak,
            }

        return {"authentic": True, "alert": "", "frozen_streak": self._frozen_streak}


class MicroDitherLivenessChallenger:
    """HMAC-keyed zero-net-drift sub-milliradian micro-dither challenge-response verifier."""

    def __init__(self, secret_key: bytes, *, amplitude_rad: float = 0.0004) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key must be at least 16 bytes")
        if not (0.0 < float(amplitude_rad) <= 0.0005):
            raise ValueError("amplitude_rad must be in (0, 0.0005] rad")
        self._secret_key = bytes(secret_key)
        self.amplitude_rad = float(amplitude_rad)

    def probe_sign(self, tick: int) -> int:
        """Deterministic {-1, +1} sign derived from HMAC-SHA256(secret_key, tick)."""
        digest = hmac.new(
            self._secret_key,
            int(tick).to_bytes(8, "little", signed=False),
            hashlib.sha256,
        ).digest()
        return 1 if (digest[0] & 1) == 0 else -1

    def generate_dither_schedule(self, start_tick: int, count: int) -> List[float]:
        return [self.probe_sign(start_tick + i) * self.amplitude_rad for i in range(max(0, int(count)))]

    def verify_response(
        self,
        *,
        start_tick: int,
        observed_responses: Sequence[float],
        min_lag_ticks: int = 0,
        max_lag_ticks: int = 2,
        min_correlation: float = 0.75,
    ) -> Dict[str, Any]:
        """Verify returning sensor signal correlates with the secret micro-dither schedule within lag bounds."""
        obs = [float(x) for x in observed_responses]
        n = len(obs)
        if n < 8 or any(not math.isfinite(x) for x in obs):
            return {"live": False, "best_correlation": 0.0, "best_lag": None, "reason": "insufficient_samples"}

        obs_norm = math.sqrt(sum(x * x for x in obs))
        if obs_norm <= 1e-12:
            return {"live": False, "best_correlation": 0.0, "best_lag": None, "reason": "zero_sensor_response"}

        best_corr = -1.0
        best_lag: Optional[int] = None
        for lag in range(max(0, int(min_lag_ticks)), max(0, int(max_lag_ticks)) + 1):
            chal = [float(self.probe_sign(start_tick + i - lag)) for i in range(n)]
            chal_norm = math.sqrt(sum(c * c for c in chal))
            corr = sum(c * o for c, o in zip(chal, obs)) / (chal_norm * obs_norm)
            if corr > best_corr:
                best_corr = corr
                best_lag = lag

        live = best_corr >= float(min_correlation)
        return {
            "live": live,
            "best_correlation": round(best_corr, 6),
            "best_lag": best_lag,
            "reason": "ok" if live else "liveness_challenge_failed",
        }
