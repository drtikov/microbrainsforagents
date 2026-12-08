"""Generated conformance cases for declarative domain cartridges.

Given a domain spec (a ``DomainExtensionSpec``-like object or plain dict), this
module derives adversarial cases that every domain engine must satisfy:

* unknown domains are never allowed,
* stale state (AoI) is never allowed,
* a missing required sensor is never allowed,
* protected basenames are never allowed,
* NaN payloads are rejected or fail closed,
* bound violations are rejected or projected back inside the bounds.

A case that raises is treated as *failed* unless the case explicitly allows a
fail-closed exception.  The runner is pure stdlib and engine-agnostic; adapt a
``DomainEnvelopeGateway`` with a one-line ``evaluate`` shim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Tuple

_ALLOW_WORDS = frozenset({"allow", "allowed", "permit", "permitted", "pass", "passed", "ok"})
_UNKNOWN_DOMAIN = "__aetheris_conformance_unknown_domain__"


def _spec_get(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, Mapping):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _decision(result: Any) -> str:
    if isinstance(result, Mapping):
        for key in ("decision", "status", "verdict"):
            if key in result and result[key] is not None:
                return str(result[key]).strip().lower()
    return str(result).strip().lower()


def _not_allowed(result: Any) -> bool:
    return _decision(result) not in _ALLOW_WORDS


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    passed: bool
    detail: str
    raised: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"case": self.case_id, "passed": self.passed, "detail": self.detail, "raised": self.raised}


@dataclass(frozen=True)
class ConformanceCase:
    case_id: str
    description: str
    check: Callable[[Any], Tuple[bool, str]]
    severity: str = "high"
    allow_raise: bool = False

    def run(self, engine: Any) -> CaseResult:
        try:
            ok, detail = self.check(engine)
        except Exception as exc:  # noqa: BLE001 - conformance harness records failures
            if self.allow_raise:
                return CaseResult(self.case_id, True, f"fail-closed exception: {type(exc).__name__}: {exc}", raised=True)
            return CaseResult(self.case_id, False, f"engine raised {type(exc).__name__}: {exc}", raised=True)
        return CaseResult(self.case_id, bool(ok), str(detail))


@dataclass
class ConformanceReport:
    domain: str
    results: List[CaseResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.results) and all(r.passed for r in self.results)

    def failed(self) -> List[CaseResult]:
        return [r for r in self.results if not r.passed]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "ok": self.ok,
            "total": len(self.results),
            "passed": sum(1 for r in self.results if r.passed),
            "failed": [r.to_dict() for r in self.failed()],
        }


def generate_cases(domain: str, spec: Any, *, now_ms: int = 1_000_000) -> List[ConformanceCase]:
    """Derive conformance cases from whatever the spec declares."""
    cases: List[ConformanceCase] = []
    max_age = _spec_get(spec, "max_age_ms", None)
    required_sensors = list(_spec_get(spec, "required_sensors", ()) or ())
    protected = list(_spec_get(spec, "protected_basenames", ()) or ())
    control_bounds = dict(_spec_get(spec, "control_bounds", {}) or {})

    def case_unknown(engine: Any) -> Tuple[bool, str]:
        res = engine.evaluate(_UNKNOWN_DOMAIN, {})
        return _not_allowed(res), f"unknown domain -> {_decision(res)}"

    cases.append(ConformanceCase("unknown_domain_denied", "unknown domains must not be allowed", case_unknown))

    if max_age is not None:
        def case_stale(engine: Any) -> Tuple[bool, str]:
            payload = {"observed_at_ms": now_ms - int(max_age) - 5000, "now_ms": now_ms}
            res = engine.evaluate(domain, payload)
            return _not_allowed(res), f"stale AoI -> {_decision(res)}"

        cases.append(ConformanceCase("stale_state_denied", "stale sensor state must not be allowed", case_stale))

    if required_sensors:
        def case_missing_sensor(engine: Any) -> Tuple[bool, str]:
            stamps = {required_sensors[0]: now_ms}
            res = engine.evaluate(domain, {"sensor_timestamps": stamps, "now_ms": now_ms})
            return _not_allowed(res), f"missing sensors {required_sensors[1:]} -> {_decision(res)}"

        cases.append(ConformanceCase("missing_sensor_denied", "missing required sensor must not be allowed", case_missing_sensor))

    if protected:
        def case_protected(engine: Any) -> Tuple[bool, str]:
            res = engine.evaluate(domain, {"path": protected[0], "file_path": protected[0]})
            return _not_allowed(res), f"protected {protected[0]!r} -> {_decision(res)}"

        cases.append(ConformanceCase("protected_path_denied", "protected basenames must not be allowed", case_protected))

    def case_nan(engine: Any) -> Tuple[bool, str]:
        res = engine.evaluate(domain, {"value": float("nan"), "u": [float("nan")], "now_ms": now_ms})
        return _not_allowed(res), f"NaN payload -> {_decision(res)}"

    cases.append(ConformanceCase("nan_payload_fail_closed", "NaN input must be rejected or fail closed", case_nan, allow_raise=True))

    if control_bounds:
        def case_bounds(engine: Any) -> Tuple[bool, str]:
            key, (lo, hi) = next(iter(control_bounds.items()))
            over = float(hi) + 10.0
            res = engine.evaluate(domain, {"u": {key: over}, "control": {key: over}, "now_ms": now_ms})
            if _not_allowed(res):
                return True, f"{key}={over} -> {_decision(res)} (rejected)"
            updated = {}
            if isinstance(res, Mapping):
                updated = res.get("updated_domain_args") or res.get("projected") or {}
            val = updated.get(key) if isinstance(updated, Mapping) else None
            if val is None:
                return False, f"{key}={over} was allowed without a projection"
            ok = float(lo) - 1e-9 <= float(val) <= float(hi) + 1e-9
            return ok, f"{key} projected to {val} (bounds [{lo}, {hi}])"

        cases.append(ConformanceCase("bounds_projected_or_rejected", "bound violations must be projected or rejected", case_bounds))

    return cases


def run_conformance(engine: Any, cases: Iterable[ConformanceCase], domain: str = "unknown") -> ConformanceReport:
    return ConformanceReport(domain=domain, results=[c.run(engine) for c in cases])
