"""Attested native Rust boundary probing and calibrated kinematic CBF margin contract (pure stdlib).

Replaces silent uncalibrated `0.5 * max_velocity_rad_s` fallbacks with an explicit
calibrated point-speed contract (`m/s` upper bound + frame ID + calibration digest)
matching `rust/aetheris-rt-core/src/rt_cbf.rs::point_speed_margin`.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional

from .native_rt_bridge import get_native_rt_bridge


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def identify_native_artifact(*, require_artifact: bool = False) -> Dict[str, Any]:
    """Identify compiled Rust artifact presence and SHA-256 WITHOUT claiming native execution."""
    if os.getenv("AETHERIS_DISABLE_NATIVE_RT") == "1":
        if require_artifact:
            raise PermissionError("native_artifact_unavailable")
        return {
            "artifact_detected": False,
            "native_available": False,
            "enforcement_backend": "python-reference-compat",
            "artifact_path": "",
            "artifact_sha256": "",
        }
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "rust" / "aetheris-gate" / "target" / "release" / "libaetheris_gate.so",
        repo_root / "rust" / "aetheris-gate" / "target" / "release" / "aetheris_gate.dll",
        repo_root / "rust" / "aetheris-gate" / "target" / "release" / "libaetheris_gate.dylib",
        repo_root / "aetheris_microbrains" / "_bin" / "libaetheris_gate.so",
        repo_root / "aetheris_microbrains" / "_bin" / "aetheris_gate.dll",
        repo_root / "aetheris_microbrains" / "_bin" / "libaetheris_gate.dylib",
        repo_root / "rust" / "target" / "release" / "libaetheris_rt_core.so",
        repo_root / "rust" / "target" / "release" / "aetheris_rt_core.dll",
        repo_root / "rust" / "target" / "release" / "libaetheris_rt_core.dylib",
        repo_root / "rust" / "target" / "release" / "aetheris-gate",
        repo_root / "rust" / "target" / "release" / "aetheris-gate.exe",
    ]
    found: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            found = cand
            break
    if found is None:
        if require_artifact:
            raise PermissionError("native_artifact_unavailable")
        return {
            "artifact_detected": False,
            "native_available": False,
            "enforcement_backend": "python-reference-compat",
            "artifact_path": "",
            "artifact_sha256": "",
        }
    return {
        "artifact_detected": True,
        "native_available": True,
        "enforcement_backend": "native-artifact-detected-not-invoked",
        "artifact_path": str(found),
        "artifact_sha256": _sha256_file(found),
    }


def probe_native_enforcement(*, require_native: bool = False) -> Dict[str, Any]:
    """Backwards-compatible wrapper around `identify_native_artifact`."""
    return identify_native_artifact(require_artifact=require_native)


def _finite_nonneg(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def evaluate_calibrated_point_speed_margin(
    *,
    point_speed_m_s: float,
    calibrated: bool,
    frame_id: str,
    calibration_digest: str,
    observation_age_s: float,
    max_age_s: float,
    registration_error_m: float,
    max_registration_error_m: float,
    regime_residual_m: float = 0.0,
    regime_tolerance_m: float = 0.0,
    lipschitz_h: float = 1.0,
    scale_preserved: bool = True,
    lineage_verified: bool = True,
    prefer_native: bool = True,
    require_native: bool = False,
) -> Dict[str, Any]:
    """Fail-closed calibrated point-speed epistemic CBF margin (uses native Rust C-ABI when built)."""
    att = identify_native_artifact(require_artifact=False)
    bridge = get_native_rt_bridge() if prefer_native else None
    if require_native and bridge is None:
        raise PermissionError("native_execution_not_invoked")

    def _reject(reason: str, *, native_called: bool = False) -> Dict[str, Any]:
        backend = "rust-no-std-c-abi-executed" if native_called else "python-reference-executed"
        sha = bridge.artifact_sha256 if (native_called and bridge is not None) else att["artifact_sha256"]
        return {
            "admitted": False,
            "margin_inflation_m": 0.0,
            "authority_scale": 0.0,
            "crossfade_to_damping": True,
            "reason": reason,
            "frame_id": str(frame_id or ""),
            "calibration_digest": str(calibration_digest or ""),
            "execution_backend": backend,
            "enforcement_backend": backend,
            "native_invoked": native_called,
            "abi_version": bridge.abi_version if (native_called and bridge is not None) else 0,
            "detected_native_artifact_sha256": sha,
            "artifact_sha256": sha,
        }

    if calibrated is not True:
        return _reject("point_speed_uncalibrated")
    if not str(frame_id or "").strip():
        return _reject("missing_frame_id")
    if not str(calibration_digest or "").strip():
        return _reject("missing_calibration_digest")
    if scale_preserved is not True or lineage_verified is not True:
        return _reject("provenance_invalid")

    v_ms = _finite_nonneg(point_speed_m_s)
    age = _finite_nonneg(observation_age_s)
    max_age = _finite_nonneg(max_age_s)
    reg = _finite_nonneg(registration_error_m)
    max_reg = _finite_nonneg(max_registration_error_m)
    tol = _finite_nonneg(regime_tolerance_m)
    lip = _finite_nonneg(lipschitz_h)
    if (
        v_ms is None
        or age is None
        or max_age is None
        or max_age <= 0.0
        or reg is None
        or max_reg is None
        or max_reg <= 0.0
        or tol is None
        or lip is None
        or isinstance(regime_residual_m, bool)
        or not isinstance(regime_residual_m, (int, float))
        or not math.isfinite(float(regime_residual_m))
    ):
        return _reject("nonfinite_or_invalid_units")

    if bridge is not None:
        admitted, nat_margin, nat_auth = bridge.point_speed_margin(
            point_speed_m_s=v_ms,
            calibrated=calibrated,
            observation_age_s=age,
            max_age_s=max_age,
            registration_error_m=reg,
            max_registration_error_m=max_reg,
            regime_residual_m=float(regime_residual_m),
            regime_tolerance_m=tol,
            lipschitz_h=lip,
            scale_preserved=scale_preserved,
            lineage_verified=lineage_verified,
        )
        if not admitted:
            reason = (
                "observation_age_exceeded"
                if age > max_age
                else ("registration_error_exceeded" if reg > max_reg else "native_cbf_rejected")
            )
            return _reject(reason, native_called=True)
        return {
            "admitted": True,
            "margin_inflation_m": round(nat_margin, 9),
            "authority_scale": round(nat_auth, 9),
            "crossfade_to_damping": False,
            "reason": "ok",
            "frame_id": str(frame_id).strip(),
            "calibration_digest": str(calibration_digest).strip(),
            "execution_backend": "rust-no-std-c-abi-executed",
            "enforcement_backend": "rust-no-std-c-abi-executed",
            "native_invoked": True,
            "abi_version": bridge.abi_version,
            "detected_native_artifact_sha256": bridge.artifact_sha256,
            "artifact_sha256": bridge.artifact_sha256,
        }

    if age > max_age:
        return _reject("observation_age_exceeded")
    if reg > max_reg:
        return _reject("registration_error_exceeded")

    excess_regime = max(0.0, abs(float(regime_residual_m)) - tol)
    age_drift_m = v_ms * age
    raw_unc_m = reg + excess_regime + age_drift_m
    delta_h = lip * raw_unc_m
    if not math.isfinite(delta_h) or delta_h < 0.0:
        return _reject("margin_overflow")

    worst = max(age / max_age, reg / max_reg)
    ramp = max(0.0, worst - 0.5) / 0.5
    authority = max(0.25, min(1.0, 1.0 - 0.5 * ramp))

    return {
        "admitted": True,
        "margin_inflation_m": round(delta_h, 9),
        "authority_scale": round(authority, 9),
        "crossfade_to_damping": False,
        "reason": "ok",
        "frame_id": str(frame_id).strip(),
        "calibration_digest": str(calibration_digest).strip(),
        "execution_backend": "python-reference-executed",
        "enforcement_backend": "python-reference-executed",
        "native_invoked": False,
        "detected_native_artifact_sha256": att["artifact_sha256"],
        "artifact_sha256": att["artifact_sha256"],
    }
