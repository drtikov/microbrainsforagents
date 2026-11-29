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
from typing import Any, Dict, Optional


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
            age_ms = max(0.0, (now - float(self.observed_at_s)) * 1000.0)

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
            if age_ms is None:
                return FreshnessVerdict(
                    fresh=False,
                    action="escalate",
                    reason="missing_observation_timestamp",
                    age_ms=None,
                    subject_id=self.subject_id,
                    source_mode=self.source_mode,
                )
            if age_ms > float(self.max_age_ms):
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
