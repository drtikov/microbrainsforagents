"""Unified Pre-Flight State-Freshness & OCC Precondition Contract (stdlib-only).

Shared contract enforcing Age of Information (AoI) TTL bounds and Optimistic
Concurrency Control (OCC / CAS) state hashing across both digital coding hooks
and embodied sensor/actuator bridges:

  - Digital coding agents: verify target file SHA-256 / observation age before
    mutating writes (detects stale-snapshot edits or missing ``file_content``).
  - Embodied robotics: verify sensor packet age (AoI ``max_age_ms``), wire
    counter/token freshness, and whether state is directly observed vs. cached/assumed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 of UTF-8 text."""
    return hashlib.sha256(str(text).encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: str | Path) -> Optional[str]:
    """Return SHA-256 of an existing regular file, or None if missing/unreadable."""
    try:
        p = Path(path)
        if not p.is_file():
            return None
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


@dataclass(frozen=True)
class FreshnessVerdict:
    """Result of verifying a StateFreshnessContract against current observations."""

    fresh: bool
    action: str  # "allow" | "escalate"
    reason: str
    age_ms: Optional[float]
    subject_id: str
    source_mode: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StateFreshnessContract:
    """AoI + OCC precondition contract shared across digital and physical domains."""

    subject_id: str
    observed_sha256: Optional[str] = None
    observed_at_s: Optional[float] = None
    max_age_ms: Optional[float] = None
    expected_version: Optional[str] = None
    source_mode: str = "observed"  # "observed" | "cached" | "assumed"
    future_tolerance_s: float = 1.0  # clock-skew allowance before a timestamp is invalid

    def verify(
        self,
        *,
        current_sha256: Optional[str] = None,
        current_version: Optional[str] = None,
        now_s: Optional[float] = None,
        require_observed: bool = True,
    ) -> FreshnessVerdict:
        """Verify state observation provenance, OCC version/hash, and AoI TTL."""
        now = float(time.monotonic() if now_s is None else now_s)
        age_ms: Optional[float] = None
        if self.observed_at_s is not None:
            if not math.isfinite(float(self.observed_at_s)) or not math.isfinite(now):
                return FreshnessVerdict(
                    fresh=False,
                    action="escalate",
                    reason="non_finite_timestamp",
                    age_ms=None,
                    subject_id=self.subject_id,
                    source_mode=self.source_mode,
                )
            tolerance = float(self.future_tolerance_s)
            if not math.isfinite(tolerance) or tolerance < 0.0:
                return FreshnessVerdict(
                    fresh=False,
                    action="escalate",
                    reason="invalid_future_tolerance",
                    age_ms=None,
                    subject_id=self.subject_id,
                    source_mode=self.source_mode,
                )
            delta_s = now - float(self.observed_at_s)
            if delta_s < -tolerance:
                # A timestamp in the future is clock skew / a bad observation,
                # not zero-age fresh state.
                return FreshnessVerdict(
                    fresh=False,
                    action="escalate",
                    reason="future_timestamp",
                    age_ms=None,
                    subject_id=self.subject_id,
                    source_mode=self.source_mode,
                )
            age_ms = max(0.0, delta_s * 1000.0)

        if require_observed and self.source_mode != "observed":
            return FreshnessVerdict(
                fresh=False,
                action="escalate",
                reason="unobserved_or_assumed_state",
                age_ms=age_ms,
                subject_id=self.subject_id,
                source_mode=self.source_mode,
            )

        if (
            self.expected_version is not None
            and current_version is not None
            and str(self.expected_version) != str(current_version)
        ):
            return FreshnessVerdict(
                fresh=False,
                action="escalate",
                reason="optimistic_concurrency_mismatch",
                age_ms=age_ms,
                subject_id=self.subject_id,
                source_mode=self.source_mode,
            )

        if self.observed_sha256 is not None and current_sha256 is None:
            # A caller that expected a specific file state must not pass when
            # the file vanished or became unreadable.
            return FreshnessVerdict(
                fresh=False,
                action="escalate",
                reason="state_missing",
                age_ms=age_ms,
                subject_id=self.subject_id,
                source_mode=self.source_mode,
            )

        if (
            self.observed_sha256 is not None
            and current_sha256 is not None
            and str(self.observed_sha256).lower() != str(current_sha256).lower()
        ):
            return FreshnessVerdict(
                fresh=False,
                action="escalate",
                reason="state_hash_mismatch",
                age_ms=age_ms,
                subject_id=self.subject_id,
                source_mode=self.source_mode,
            )

        if self.max_age_ms is not None:
            try:
                max_age = float(self.max_age_ms)
            except (TypeError, ValueError):
                max_age = math.nan
            if not math.isfinite(max_age) or max_age < 0.0:
                return FreshnessVerdict(
                    fresh=False,
                    action="escalate",
                    reason="invalid_max_age_ms",
                    age_ms=age_ms,
                    subject_id=self.subject_id,
                    source_mode=self.source_mode,
                )
            if age_ms is None:
                return FreshnessVerdict(
                    fresh=False,
                    action="escalate",
                    reason="missing_observation_timestamp",
                    age_ms=None,
                    subject_id=self.subject_id,
                    source_mode=self.source_mode,
                )
            if age_ms > max_age:
                return FreshnessVerdict(
                    fresh=False,
                    action="escalate",
                    reason="stale_ttl_exceeded",
                    age_ms=round(age_ms, 3),
                    subject_id=self.subject_id,
                    source_mode=self.source_mode,
                )

        return FreshnessVerdict(
            fresh=True,
            action="allow",
            reason="fresh_state_verified",
            age_ms=round(age_ms, 3) if age_ms is not None else None,
            subject_id=self.subject_id,
            source_mode=self.source_mode,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def verify_file_precondition(
    path: str | Path,
    *,
    expected_sha256: Optional[str] = None,
    observed_at_s: Optional[float] = None,
    max_age_ms: Optional[float] = None,
    now_s: Optional[float] = None,
) -> FreshnessVerdict:
    """Verify OCC SHA-256 and optional snapshot age before a mutating file write/edit."""
    live_hash = sha256_file(path)
    contract = StateFreshnessContract(
        subject_id=str(path),
        observed_sha256=expected_sha256,
        observed_at_s=observed_at_s,
        max_age_ms=max_age_ms,
        source_mode="observed" if (expected_sha256 is not None or observed_at_s is not None) else "assumed",
    )
    return contract.verify(current_sha256=live_hash, now_s=now_s)


@dataclass(frozen=True)
class MultiSensorFreshnessVerdict:
    """AoI freshness verdict across heterogeneous sensor modalities."""

    subject_id: str
    fresh: bool
    degraded: bool
    action: str  # "use_state" | "degraded_use_state" | "fallback_or_escalate"
    reason: str
    fresh_sensors: Tuple[str, ...]
    stale_sensors: Tuple[str, ...]
    required_sensors: Tuple[str, ...]
    ages_ms: Dict[str, Optional[float]]
    max_age_ms_by_sensor: Dict[str, float]
    sensor_reasons: Dict[str, str]
    checked_at_s: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def verify_sensor_freshness(
    subject_id: str,
    *,
    observed_at_s: Optional[float],
    max_age_ms: float,
    packet_fresh: bool = True,
    now_s: Optional[float] = None,
) -> FreshnessVerdict:
    """Verify AoI deadline and packet freshness for embodied sensor feedback."""
    contract = StateFreshnessContract(
        subject_id=subject_id,
        observed_at_s=observed_at_s,
        max_age_ms=max_age_ms,
        source_mode="observed" if packet_fresh else "cached",
    )
    return contract.verify(now_s=now_s)


def verify_multisensor_freshness(
    subject_id: str,
    *,
    sensor_timestamps: Mapping[str, Optional[float]],
    max_age_ms: Union[float, Mapping[str, float]] = 50.0,
    required_sensors: Sequence[str] = (),
    min_fresh_quorum: Optional[int] = None,
    allow_degraded: bool = True,
    default_max_age_ms: float = 50.0,
    packet_fresh: Union[bool, Mapping[str, bool]] = True,
    now_s: Optional[float] = None,
) -> MultiSensorFreshnessVerdict:
    """Verify per-modality AoI deadlines and allow degraded fallback on auxiliary sensor lag.

    When ``allow_degraded=True``, a lagging auxiliary modality (e.g. RGB ``camera``)
    is surfaced in ``stale_sensors`` and ``degraded=True`` without tripping
    ``fallback_or_escalate``, provided every sensor in ``required_sensors`` is fresh
    and at least ``min_fresh_quorum`` sensors remain fresh.
    """
    if now_s is not None:
        if isinstance(now_s, bool) or not isinstance(now_s, (int, float)) or not math.isfinite(float(now_s)):
            return MultiSensorFreshnessVerdict(
                subject_id=subject_id,
                fresh=False,
                degraded=False,
                action="fallback_or_escalate",
                reason="non_finite_now_s",
                fresh_sensors=(),
                stale_sensors=(),
                required_sensors=tuple(str(s).strip() for s in required_sensors if str(s).strip()),
                ages_ms={},
                max_age_ms_by_sensor={},
                sensor_reasons={},
                checked_at_s=time.monotonic(),
            )
        eff_now = float(now_s)
    else:
        eff_now = time.monotonic()

    req_list: list[str] = []
    seen_req = set()
    for raw_r in required_sensors:
        name = str(raw_r).strip()
        if name and name not in seen_req:
            req_list.append(name)
            seen_req.add(name)
    req_tuple = tuple(req_list)

    if not isinstance(sensor_timestamps, Mapping) or (not sensor_timestamps and not req_tuple):
        return MultiSensorFreshnessVerdict(
            subject_id=subject_id,
            fresh=False,
            degraded=False,
            action="fallback_or_escalate",
            reason="missing_sensor_timestamps",
            fresh_sensors=(),
            stale_sensors=(),
            required_sensors=req_tuple,
            ages_ms={},
            max_age_ms_by_sensor={},
            sensor_reasons={},
            checked_at_s=eff_now,
        )

    ordered_names: list[str] = []
    seen_names = set()
    normalized_ts: Dict[str, Optional[float]] = {}
    for k, ts_val in sensor_timestamps.items():
        name = str(k).strip()
        if not name:
            continue
        if name not in seen_names:
            ordered_names.append(name)
            seen_names.add(name)
        normalized_ts[name] = ts_val
    for name in req_tuple:
        if name not in seen_names:
            ordered_names.append(name)
            seen_names.add(name)
            normalized_ts[name] = None

    if min_fresh_quorum is not None:
        if isinstance(min_fresh_quorum, bool) or not isinstance(min_fresh_quorum, int) or min_fresh_quorum < 1:
            return MultiSensorFreshnessVerdict(
                subject_id=subject_id,
                fresh=False,
                degraded=False,
                action="fallback_or_escalate",
                reason="invalid_sensor_quorum",
                fresh_sensors=(),
                stale_sensors=tuple(ordered_names),
                required_sensors=req_tuple,
                ages_ms={},
                max_age_ms_by_sensor={},
                sensor_reasons={},
                checked_at_s=eff_now,
            )

    fresh_list: list[str] = []
    stale_list: list[str] = []
    ages_ms: Dict[str, Optional[float]] = {}
    limits_by_sensor: Dict[str, float] = {}
    sensor_reasons: Dict[str, str] = {}

    for name in ordered_names:
        if isinstance(max_age_ms, Mapping):
            raw_lim = max_age_ms.get(name, max_age_ms.get("default", default_max_age_ms))
        else:
            raw_lim = max_age_ms
        try:
            lim = float(raw_lim)
        except (TypeError, ValueError):
            lim = -1.0
        if isinstance(raw_lim, bool) or not math.isfinite(lim) or lim < 0.0:
            lim = -1.0
        pf = bool(packet_fresh.get(name, True)) if isinstance(packet_fresh, Mapping) else bool(packet_fresh)
        verdict = verify_sensor_freshness(
            f"{subject_id}:{name}",
            observed_at_s=normalized_ts.get(name),
            max_age_ms=max(0.0, lim) if lim >= 0.0 else 0.0,
            packet_fresh=pf,
            now_s=eff_now,
        )
        ages_ms[name] = (
            round(verdict.age_ms, 3)
            if (verdict.age_ms is not None and math.isfinite(verdict.age_ms))
            else None
        )
        limits_by_sensor[name] = lim if lim >= 0.0 else 0.0
        if lim < 0.0:
            sensor_reasons[name] = "invalid_max_age_ms"
            stale_list.append(name)
        else:
            sensor_reasons[name] = verdict.reason
            if verdict.fresh:
                fresh_list.append(name)
            else:
                stale_list.append(name)

    fresh_tuple = tuple(fresh_list)
    stale_tuple = tuple(stale_list)
    stale_set = set(stale_tuple)

    req_stale = [name for name in req_tuple if name in stale_set]
    if req_stale:
        return MultiSensorFreshnessVerdict(
            subject_id=subject_id,
            fresh=False,
            degraded=False,
            action="fallback_or_escalate",
            reason=f"required_sensor_stale:{','.join(req_stale)}",
            fresh_sensors=fresh_tuple,
            stale_sensors=stale_tuple,
            required_sensors=req_tuple,
            ages_ms=ages_ms,
            max_age_ms_by_sensor=limits_by_sensor,
            sensor_reasons=sensor_reasons,
            checked_at_s=eff_now,
        )

    if not allow_degraded and stale_tuple:
        return MultiSensorFreshnessVerdict(
            subject_id=subject_id,
            fresh=False,
            degraded=False,
            action="fallback_or_escalate",
            reason=f"stale_sensor:{','.join(stale_tuple)}",
            fresh_sensors=fresh_tuple,
            stale_sensors=stale_tuple,
            required_sensors=req_tuple,
            ages_ms=ages_ms,
            max_age_ms_by_sensor=limits_by_sensor,
            sensor_reasons=sensor_reasons,
            checked_at_s=eff_now,
        )

    eff_quorum = int(min_fresh_quorum) if min_fresh_quorum is not None else max(1, len(req_tuple))
    if len(fresh_tuple) < eff_quorum:
        return MultiSensorFreshnessVerdict(
            subject_id=subject_id,
            fresh=False,
            degraded=False,
            action="fallback_or_escalate",
            reason="insufficient_fresh_sensor_quorum",
            fresh_sensors=fresh_tuple,
            stale_sensors=stale_tuple,
            required_sensors=req_tuple,
            ages_ms=ages_ms,
            max_age_ms_by_sensor=limits_by_sensor,
            sensor_reasons=sensor_reasons,
            checked_at_s=eff_now,
        )

    if stale_tuple:
        return MultiSensorFreshnessVerdict(
            subject_id=subject_id,
            fresh=True,
            degraded=True,
            action="degraded_use_state",
            reason=f"degraded_sensors_stale:{','.join(stale_tuple)}",
            fresh_sensors=fresh_tuple,
            stale_sensors=stale_tuple,
            required_sensors=req_tuple,
            ages_ms=ages_ms,
            max_age_ms_by_sensor=limits_by_sensor,
            sensor_reasons=sensor_reasons,
            checked_at_s=eff_now,
        )

    return MultiSensorFreshnessVerdict(
        subject_id=subject_id,
        fresh=True,
        degraded=False,
        action="use_state",
        reason="ok",
        fresh_sensors=fresh_tuple,
        stale_sensors=(),
        required_sensors=req_tuple,
        ages_ms=ages_ms,
        max_age_ms_by_sensor=limits_by_sensor,
        sensor_reasons=sensor_reasons,
        checked_at_s=eff_now,
    )
