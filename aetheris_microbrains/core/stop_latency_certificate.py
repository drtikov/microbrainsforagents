"""Statistical T0/T1/T2 stop-latency certificates for robot safety claims.

The physical stop guarantee of a robot is a chain of three timestamps:

* ``T0`` - transport/host: last valid command sent by the supervisor,
* ``T1`` - firmware/drive: actuator register switches to damping / zero torque,
* ``T2`` - mechanics: physical cessation of link motion (``qdot ~= 0``).

This module turns measured samples into a machine-checkable certificate with
conservative percentile estimates and deterministic bootstrap confidence
intervals.  It is pure stdlib, and it never claims more than the samples show:
a certificate is ``certified`` only when enough samples exist and the upper
confidence bound of the total stop latency is below the configured threshold.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile for ``q`` in [0, 1] (conservative for small n)."""
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    vals = list(sorted_values)
    rank = max(1, math.ceil(q * len(vals)))
    return float(vals[min(rank, len(vals)) - 1])


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval, deterministic for a given seed."""
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("bootstrap of empty sequence")
    rng = random.Random(seed)
    stats: List[float] = []
    n = len(vals)
    for _ in range(max(1, int(n_boot))):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        stats.append(float(stat(sorted(sample))))
    stats.sort()
    return percentile(stats, alpha / 2.0), percentile(stats, 1.0 - alpha / 2.0)


@dataclass(frozen=True)
class StopSample:
    """One measured stop event, in nanoseconds (monotonic clock)."""

    t0_ns: int
    t1_ns: int
    t2_ns: int
    robot: str = "unknown"
    firmware: str = "unknown"

    def validate(self) -> None:
        if not (self.t0_ns <= self.t1_ns <= self.t2_ns):
            raise ValueError("stop timestamps must satisfy T0 <= T1 <= T2")
        if self.t0_ns < 0:
            raise ValueError("timestamps must be non-negative monotonic values")

    def transport_ms(self) -> float:
        return (self.t1_ns - self.t0_ns) / 1e6

    def mechanics_ms(self) -> float:
        return (self.t2_ns - self.t1_ns) / 1e6

    def total_ms(self) -> float:
        return (self.t2_ns - self.t0_ns) / 1e6


def _canonical_hash(payload: Dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "certificate_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass
class StopLatencyCertificate:
    """Serializable statistical certificate over a set of stop samples."""

    robot: str
    firmware: str
    sample_count: int
    threshold_ms: float
    confidence: float
    status: str
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    failures: List[str] = field(default_factory=list)
    certificate_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-stop-latency-certificate/v1",
            "robot": self.robot,
            "firmware": self.firmware,
            "sample_count": self.sample_count,
            "threshold_ms": self.threshold_ms,
            "confidence": self.confidence,
            "status": self.status,
            "metrics": {k: dict(v) for k, v in self.metrics.items()},
            "failures": list(self.failures),
            "certificate_sha256": self.certificate_sha256,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def seal(self) -> "StopLatencyCertificate":
        self.certificate_sha256 = _canonical_hash(self.to_dict())
        return self

    def verify(self) -> bool:
        return bool(self.certificate_sha256) and self.certificate_sha256 == _canonical_hash(self.to_dict())


def build_certificate(
    samples: Sequence[StopSample],
    *,
    threshold_ms: float = 100.0,
    confidence: float = 0.95,
    min_samples: int = 30,
    n_boot: int = 1000,
    seed: int = 0,
) -> StopLatencyCertificate:
    """Build a sealed certificate from measured stop samples.

    Stages are certified independently: transport (T1-T0), mechanics (T2-T1)
    and total (T2-T0).  A stage fails when the upper bootstrap bound of its p99
    exceeds ``threshold_ms``.
    """
    for s in samples:
        s.validate()
    if not samples:
        cert = StopLatencyCertificate(
            robot="unknown", firmware="unknown", sample_count=0,
            threshold_ms=float(threshold_ms), confidence=float(confidence),
            status="insufficient_samples", failures=["no samples supplied"],
        )
        return cert.seal()

    robots = sorted({s.robot for s in samples})
    firms = sorted({s.firmware for s in samples})
    alpha = 1.0 - float(confidence)
    stages = {
        "transport": sorted(s.transport_ms() for s in samples),
        "mechanics": sorted(s.mechanics_ms() for s in samples),
        "total": sorted(s.total_ms() for s in samples),
    }
    metrics: Dict[str, Dict[str, float]] = {}
    failures: List[str] = []
    for stage, vals in stages.items():
        if len(vals) < min_samples:
            failures.append(f"{stage}: {len(vals)} samples < required {min_samples}")
        p99 = percentile(vals, 0.99)
        lo, hi = bootstrap_ci(vals, lambda v: percentile(v, 0.99), n_boot=n_boot, alpha=alpha, seed=seed)
        metrics[stage] = {
            "p50_ms": round(percentile(vals, 0.50), 4),
            "p95_ms": round(percentile(vals, 0.95), 4),
            "p99_ms": round(p99, 4),
            "p99_ci_low_ms": round(lo, 4),
            "p99_ci_high_ms": round(hi, 4),
            "max_ms": round(vals[-1], 4),
        }
        if hi > float(threshold_ms):
            failures.append(f"{stage}: p99 upper CI {hi:.3f} ms exceeds {threshold_ms:.3f} ms")

    status = "certified" if not failures else ("insufficient_samples" if any("samples <" in f for f in failures) else "exceeds_threshold")
    cert = StopLatencyCertificate(
        robot=",".join(robots), firmware=",".join(firms), sample_count=len(samples),
        threshold_ms=float(threshold_ms), confidence=float(confidence),
        status=status, metrics=metrics, failures=failures,
    )
    return cert.seal()


def verify_certificate_file(path: Any) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Load a JSON certificate and verify its self-hash (corruption detection; the hash is unkeyed)."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, None
    if payload.get("schema") != "aetheris-stop-latency-certificate/v1":
        return False, payload
    ok = bool(payload.get("certificate_sha256")) and payload.get("certificate_sha256") == _canonical_hash(payload)
    return ok, payload
