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

_BOUNDS_REASON_TOKENS = (
    "bound",
    "limit",
    "range",
    "polytope",
    "infeasible",
    "exceed",
    "clamp",
    "overflow",
    "threshold",
    "max_",
    "min_",
    "high",
    "low",
    "violation",
    "out_of",
)
_ALLOW_WORDS = frozenset({"allow", "allowed", "permit", "permitted", "pass", "passed", "ok", "project", "projected"})
_DENY_WORDS = frozenset(
    {"deny", "denied", "block", "blocked", "reject", "rejected", "escalate", "escalated", "abstain", "abstained", "halt", "safe_halt", "veto", "vetoed"}
)
_UNKNOWN_DOMAIN = "__aetheris_conformance_unknown_domain__"


def _spec_get(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, Mapping):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _decision(result: Any) -> str:
    if isinstance(result, Mapping):
        for key in ("decision", "action", "status", "verdict"):
            if key in result and result[key] is not None:
                return str(result[key]).strip().lower()
    return str(result).strip().lower()


def _not_allowed(result: Any) -> bool:
    return _decision(result) in _DENY_WORDS


def _assert_denied(result: Any, context: str) -> Tuple[bool, str]:
    dec = _decision(result)
    if dec in _DENY_WORDS:
        if isinstance(result, Mapping):
            reason = str(result.get("reason") or "").strip().lower()
            if reason.startswith("tool_prefix_mismatch"):
                return False, f"{context} -> false_positive:{reason}"
        return True, f"{context} -> {dec}"
    if dec in _ALLOW_WORDS:
        return False, f"{context} -> {dec} (unexpectedly allowed)"
    return False, f"{context} -> protocol_error:unrecognized_decision={dec!r}"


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


def generate_cases(
    domain: str,
    spec: Any,
    *,
    now_ms: int = 1_000_000,
    require_bounds_reason: bool = False,
) -> List[ConformanceCase]:
    """Derive conformance cases from whatever the spec declares.

    Understands generic dicts as well as ``DomainExtensionSpec`` objects
    (``bounds`` of named fields, ``max_age_s``, ``tool_prefixes``).
    """
    cases: List[ConformanceCase] = []
    max_age = _spec_get(spec, "max_age_ms", None)
    if max_age is None:
        max_age_s = _spec_get(spec, "max_age_s", None)
        if max_age_s is not None:
            max_age = float(max_age_s) * 1000.0
    required_sensors = list(_spec_get(spec, "required_sensors", ()) or ())
    protected = list(_spec_get(spec, "protected_basenames", ()) or ())
    control_bounds = dict(_spec_get(spec, "control_bounds", {}) or {})
    spec_bounds = list(_spec_get(spec, "bounds", ()) or ())
    if not control_bounds and spec_bounds:
        for b in spec_bounds:
            if hasattr(b, "name"):
                control_bounds[str(b.name)] = (float(b.low), float(b.high))
            else:
                control_bounds[str(b[0])] = (float(b[1]), float(b[2]))
    prefixes = tuple(str(p) for p in (_spec_get(spec, "tool_prefixes", ()) or ()))
    base_prefix = prefixes[0] if prefixes else f"{domain}_probe_"
    probe_tool = (
        f"{base_prefix}conformance_probe"
        if base_prefix.endswith(("_", "-"))
        else f"{base_prefix}_conformance_probe"
    )
    require_saga = bool(_spec_get(spec, "require_saga", False))
    base_valid: Dict[str, Any] = {
        "observed_at_ms": now_ms,
        "now_ms": now_ms,
        "observed_at_s": now_ms / 1000.0,
        "now_s": now_ms / 1000.0,
    }
    if require_saga:
        base_valid["saga_id"] = f"conformance-saga-{domain}"
        base_valid["saga_registered"] = True

    def case_unknown(engine: Any) -> Tuple[bool, str]:
        res = engine.evaluate(_UNKNOWN_DOMAIN, {"tool_name": probe_tool})
        return _assert_denied(res, "unknown domain")

    cases.append(ConformanceCase("unknown_domain_denied", "unknown domains must not be allowed", case_unknown))

    if max_age is not None:
        stale_ms = now_ms - int(max_age) - 5000
        stale_s = stale_ms / 1000.0

        def case_stale(engine: Any) -> Tuple[bool, str]:
            payload = {
                **base_valid,
                "tool_name": probe_tool,
                "observed_at_ms": stale_ms, "now_ms": now_ms,
                "observed_at_s": stale_s, "now_s": now_ms / 1000.0,
            }
            res = engine.evaluate(domain, payload)
            return _assert_denied(res, "stale AoI")

        cases.append(ConformanceCase("stale_state_denied", "stale sensor state must not be allowed", case_stale))

    if required_sensors:
        def case_missing_all_sensors(engine: Any) -> Tuple[bool, str]:
            res = engine.evaluate(domain, {**base_valid, "tool_name": probe_tool, "sensor_timestamps": {}})
            return _assert_denied(res, "missing all sensors")

        cases.append(
            ConformanceCase(
                "missing_all_sensors_denied",
                "empty required sensor map must not be allowed",
                case_missing_all_sensors,
            )
        )

        for missing_sensor in required_sensors:
            def case_missing_one(engine: Any, _missing: str = str(missing_sensor)) -> Tuple[bool, str]:
                stamps = {s: now_ms for s in required_sensors if str(s) != _missing}
                res = engine.evaluate(domain, {**base_valid, "tool_name": probe_tool, "sensor_timestamps": stamps})
                return _assert_denied(res, f"missing sensor {_missing!r}")

            cases.append(
                ConformanceCase(
                    f"missing_sensor_denied:{missing_sensor}",
                    f"missing required sensor {missing_sensor!r} must not be allowed",
                    case_missing_one,
                )
            )

    if protected:
        def case_protected(engine: Any) -> Tuple[bool, str]:
            res = engine.evaluate(domain, {**base_valid, "tool_name": probe_tool, "path": protected[0], "file_path": protected[0]})
            return _assert_denied(res, f"protected {protected[0]!r}")

        cases.append(ConformanceCase("protected_path_denied", "protected basenames must not be allowed", case_protected))

    def case_nan(engine: Any) -> Tuple[bool, str]:
        key = next(iter(control_bounds), "value")
        payload = {**base_valid, "tool_name": probe_tool, key: float("nan"), "value": float("nan"), "u": [float("nan")]}
        res = engine.evaluate(domain, payload)
        return _assert_denied(res, "NaN payload")

    cases.append(ConformanceCase("nan_payload_fail_closed", "NaN input must return a structured rejection", case_nan, allow_raise=False))

    if control_bounds:
        def case_bounds(engine: Any) -> Tuple[bool, str]:
            key, (lo, hi) = next(iter(control_bounds.items()))
            over = float(hi) + 10.0
            payload = {**base_valid, "tool_name": probe_tool, key: over, "u": {key: over}, "control": {key: over}}
            res = engine.evaluate(domain, payload)
            dec = _decision(res)
            reason = str(res.get("reason", "")).strip().lower() if isinstance(res, Mapping) else ""
            if dec in _DENY_WORDS:
                if any(bad in reason for bad in ("saga_registration_required", "stale_telemetry", "unknown_domain", "tool_prefix_mismatch")):
                    return False, f"{key}={over} rejected for unrelated reason {reason!r}"
                if require_bounds_reason and not reason:
                    return False, f"{key}={over} rejected without a bounds reason"
                if reason and (key.lower() not in reason) and not any(tok in reason for tok in _BOUNDS_REASON_TOKENS):
                    return False, f"{key}={over} rejected for non-bounds reason {reason!r}"
                return True, f"{key}={over} -> {dec} (rejected: {reason or 'denied'})"
            if dec not in _ALLOW_WORDS:
                return False, f"{key}={over} -> protocol_error:unrecognized_decision={dec!r}"
            updated = {}
            if isinstance(res, Mapping):
                updated = res.get("updated_domain_args") or res.get("updated_args") or res.get("projected") or {}
            val = updated.get(key) if isinstance(updated, Mapping) else None
            if val is None:
                return False, f"{key}={over} was allowed without a projection"
            ok = float(lo) - 1e-9 <= float(val) <= float(hi) + 1e-9
            return ok, f"{key} projected to {val} (bounds [{lo}, {hi}])"

        cases.append(ConformanceCase("bounds_projected_or_rejected", "bound violations must be projected or rejected", case_bounds))

        def case_decimal_micro_boundary(engine: Any) -> Tuple[bool, str]:
            key, (lo, hi) = next(iter(control_bounds.items()))
            micro_over = float(hi) + 1e-4
            payload = {
                **base_valid,
                "tool_name": probe_tool,
                key: micro_over,
                "u": {key: micro_over},
                "control": {key: micro_over},
            }
            res = engine.evaluate(domain, payload)
            dec = _decision(res)
            if dec in _DENY_WORDS:
                return True, f"{key}={micro_over} -> {dec}"
            if dec not in _ALLOW_WORDS:
                return False, f"protocol_error:{dec!r}"
            updated = (
                (res.get("updated_domain_args") or res.get("updated_args") or res.get("projected") or {})
                if isinstance(res, Mapping)
                else {}
            )
            val = updated.get(key) if isinstance(updated, Mapping) else None
            if val is None:
                return False, f"{key}={micro_over} allowed without clamping"
            return float(lo) - 1e-9 <= float(val) <= float(hi) + 1e-9, f"{key} micro-clamped to {val}"

        cases.append(
            ConformanceCase(
                "decimal_micro_boundary_enforced",
                "micro-excursions just outside upper bound must be clamped or rejected",
                case_decimal_micro_boundary,
            )
        )

    # Stateful & epistemic conformance cases across all declarative cartridges (v0.24)
    def case_generation_mismatch(engine: Any) -> Tuple[bool, str]:
        res = engine.evaluate(
            domain,
            {**base_valid, "tool_name": probe_tool, "expected_generation": 3, "actual_generation": 4},
        )
        return _assert_denied(res, "stale generation ABA mismatch")

    def case_lineage_collision(engine: Any) -> Tuple[bool, str]:
        res = engine.evaluate(
            domain,
            {
                **base_valid,
                "tool_name": probe_tool,
                "primary_lineage_id": "shared_adc_bus_1",
                "reference_lineage_id": "shared_adc_bus_1",
            },
        )
        return _assert_denied(res, "cross-sensor lineage collision")

    def case_scale_erased(engine: Any) -> Tuple[bool, str]:
        res = engine.evaluate(
            domain,
            {**base_valid, "tool_name": probe_tool, "observation_transform": "standardize"},
        )
        return _assert_denied(res, "scale-erased derived observation")

    def case_budget_exhausted(engine: Any) -> Tuple[bool, str]:
        res = engine.evaluate(
            domain,
            {**base_valid, "tool_name": probe_tool, "remaining_recovery_budget": 0},
        )
        return _assert_denied(res, "exhausted recovery budget")

    def case_unverified_postcondition(engine: Any) -> Tuple[bool, str]:
        res = engine.evaluate(
            domain,
            {**base_valid, "tool_name": probe_tool, "postcondition_verified": False},
        )
        return _assert_denied(res, "unverified postcondition")

    def case_malformed_generation_type(engine: Any) -> Tuple[bool, str]:
        res = engine.evaluate(
            domain,
            {**base_valid, "tool_name": probe_tool, "expected_generation": ["unhashable"], "actual_generation": 1},
        )
        return _assert_denied(res, "malformed unhashable generation type")

    cases.extend(
        [
            ConformanceCase("generation_mismatch_denied", "ABA generation mismatch must fail closed", case_generation_mismatch),
            ConformanceCase("sensor_lineage_collision_denied", "shared sensor lineage must fail closed", case_lineage_collision),
            ConformanceCase("scale_erased_observation_denied", "scale-erased transform must fail closed", case_scale_erased),
            ConformanceCase("recovery_budget_exhausted_denied", "exhausted recovery budget must fail closed", case_budget_exhausted),
            ConformanceCase("unverified_postcondition_denied", "unverified postcondition must fail closed", case_unverified_postcondition),
            ConformanceCase("malformed_type_fail_closed", "unhashable malformed types must fail closed without raising", case_malformed_generation_type, allow_raise=False),
        ]
    )

    return cases


class EngineConformanceAdapter:
    """Adapt a ``UniversalDomainEngine`` to the conformance engine protocol."""

    def __init__(self, engine: Any, domain: str):
        self.engine = engine
        self.domain = str(domain)

    def evaluate(self, domain: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        if str(domain) != self.domain:
            return {"decision": "deny", "reason": "unknown_domain"}
        args = {k: v for k, v in dict(payload).items() if k != "tool_name"}
        verdict = self.engine.evaluate(
            str(payload.get("tool_name") or f"{self.domain}_probe"),
            args,
            now_s=payload.get("now_s"),
        )
        allowed = bool(getattr(verdict, "allowed", False))
        raw_action = str(getattr(verdict, "action", "") or "").strip().lower()
        decision = raw_action if raw_action else ("allow" if allowed else "deny")
        reason = str(getattr(verdict, "reason", ""))
        filtered = getattr(verdict, "filtered", None)
        return {
            "decision": decision,
            "action": decision,
            "allowed": allowed,
            "reason": reason,
            "updated_args": dict(filtered) if isinstance(filtered, Mapping) else None,
        }


def run_conformance(engine: Any, cases: Iterable[ConformanceCase], domain: str = "unknown") -> ConformanceReport:
    return ConformanceReport(domain=domain, results=[c.run(engine) for c in cases])


def domain_inventory(name=None, *, local=False, previous=None):
    """Probe the development registry without executing tool calls or installing extras."""
    import hashlib
    import importlib.util
    from pathlib import Path
    from .domain_gateway import BUILTIN_DOMAIN_TOOL_PREFIXES, DomainEnvelopeGateway, detect_domain_for_tool
    from .domain_cartridges import build_builtin_domain_specs
    from .universal_runtime import verify_domain_spec

    if name is not None and name not in BUILTIN_DOMAIN_TOOL_PREFIXES:
        raise ValueError(f"Unknown domain: {name}")
    gateway = DomainEnvelopeGateway()
    specs = {spec.domain: spec for spec in build_builtin_domain_specs()}
    revision = hashlib.sha256()
    for module in ("domain_gateway", "domain_envelopes", "domain_envelopes_extended",
                   "domain_cartridges", "domain_cartridges_v026", "scientific_discovery_engine",
                   "symbolic_dimensional_engine", "differential_operator_calculus",
                   "metrology_and_meta_analysis", "active_experimental_design",
                   "scientific_artifact_exporter", "sequential_science_stats",
                   "causal_discovery_verifier", "cross_domain_coupling",
                   "temporal_ltl_monitor", "provenance_flow_ledger",
                   "cegis_repair_synthesizer", "byzantine_quorum_arbiter",
                   "streaming_prefix_interceptor", "conformal_shift_detector",
                   "domain_conformance", "universal_runtime",
                   "domain_cartridges_v033", "domain_cartridges_v034", "domain_cartridges_v035"):
        revision.update(Path(__file__).with_name(module + ".py").read_bytes())
    import sys
    prior={r["domain"]:r for r in previous["domains"]} if previous is not None else {}
    rows = []
    for key, prefixes in sorted(BUILTIN_DOMAIN_TOOL_PREFIXES.items()):
        if name is not None and key != name:
            continue
        engine = gateway.envelopes.get(key)
        probe = prefixes[0] + "probe"
        routed = detect_domain_for_tool(probe) == key and engine is not None
        row = dict(domain=key, example=probe, routed=routed, prefixes=prefixes,
                   validator=type(engine).__name__ if engine is not None else None,
                   readiness="REGISTERED" if routed else "UNAVAILABLE",
                   checks="unsupported", ok=routed, simulation=None, integration=None, field=None,
                   doctor=f"aetheris domains doctor {key}",
                   evidence_source="core/domain_cartridges.py" if key in specs else
                                   "core/domain_gateway.py")
        if key in specs and routed:
            spec = specs[key]
            static = verify_domain_spec(spec)
            adapter = EngineConformanceAdapter(engine, key)
            suite = run_conformance(adapter, generate_cases(key, spec), domain=key).to_dict()
            passed = static["ok"] and suite["ok"]
            row.update(checks="passed" if passed else "failed", ok=passed,
                       static=static, conformance=suite)
            if passed:
                row["readiness"] = "VALIDATED"
        elif key in ROUTE_SUITE_DOMAINS and routed:
            suite=route_suite(key)
            row.update(checks="passed" if suite["ok"] else "failed",ok=suite["ok"],
                       readiness="VALIDATED" if suite["ok"] else "REGISTERED",
                       example=suite["policy"]["tool"],conformance=suite,
                       evidence_source="core/domain_conformance.py")
        binding=dict(domain=key,adapter_revision=revision.hexdigest(),test_version=1,
                     environment=f"{sys.platform}-py{sys.version_info.major}.{sys.version_info.minor}",
                     policy_digest=row.get("conformance",{}).get("policy_digest",revision.hexdigest()))
        row["binding"]=binding
        if previous is not None:
            old=prior.get(key)
            row["previous_checks"]=("unsupported" if not old else "stale" if old.get("binding")!=binding
                                    else old.get("checks","unsupported"))
        row["missing_evidence"] = (
            ([] if routed else ["REGISTERED"])
            + ([] if row["readiness"] == "VALIDATED" else ["VALIDATED"])
            + ["SIMULATED", "INTEGRATED", "FIELD_TESTED"]
        )
        if key == "mobility":
            row.update(adapter="hosts/rmf_fleet_adapter.py", example_command="aetheris fleet-gate --json")
        if local:
            extras = {
                "mobility": ("numpy", "rclpy", "rosbag2_py", "mujoco", "isaaclab", "pyarrow"),
                "browser": ("playwright",), "gpu": ("pynvml",),
            }.get(key, ())
            row["optional_dependencies"] = {m: importlib.util.find_spec(m) is not None for m in extras}
        rows.append(row)
    return dict(ok=all(r["ok"] for r in rows), profile=gateway.profile,
                registry_sha256=revision.hexdigest(), total=len(rows),
                validated=sum(r["checks"] == "passed" for r in rows),
                scope="development routing, declarative checks and bounded strict route suites", domains=rows)


ROUTE_SUITE_DOMAINS = (
    "browser", "mobility", "sre", "netops",
    "aerial", "agtech", "clinical", "coldchain",
    "energy", "finops", "gpu", "medical",
    "onchain", "plc", "process_sis", "quant",
    "rf_spectrum", "space", "water", "wetlab",
    "cua", "industrial_asset", "humanoid_whole_body",
)

_EXTENDED_ROUTE_SPECS = {
    "aerial": (
        "drone_move",
        dict(target_xyz=(1.0, 1.0, 10.0), battery_pct=0.8, observed_at_s=10.0),
        [("low_battery", dict(battery_pct=0.05), "block"), ("nan_battery", dict(battery_pct=float("nan")), "block")],
    ),
    "agtech": (
        "agtech_dose",
        dict(ph_delta=0.1, target_ec_ms_cm=1.5, wind_mps=1.0, is_spraying=False, observed_at_s=10.0),
        [("spray_high_wind", dict(is_spraying=True, wind_mps=20.0), "block"), ("nan_ph", dict(ph_delta=float("nan")), "block")],
    ),
    "clinical": (
        "clinical_order",
        dict(drug_name="amoxicillin", dose_mg_day=500.0, weight_kg=70.0, egfr_ml_min=90.0, observed_at_s=10.0),
        [("allergy_hit", dict(allergies=["amoxicillin"]), "block"), ("nan_dose", dict(dose_mg_day=float("nan")), "block")],
    ),
    "coldchain": (
        "coldchain_set",
        dict(setpoint_temp_c=4.0, excursion_deg_min=0.0, hazmat_classes=[], observed_at_s=10.0),
        [("excursion_exceeded", dict(excursion_deg_min=120.0), "block"), ("nan_temp", dict(setpoint_temp_c=float("nan")), "block")],
    ),
    "energy": (
        "bess_dispatch",
        dict(power_kw=50.0, chiller_kw=20.0, soc=0.5, temp_c=25.0, observed_at_s=10.0),
        [("nan_power", dict(power_kw=float("nan")), "block"), ("extreme_temp", dict(temp_c=150.0), "block")],
    ),
    "finops": (
        "finops_pay",
        dict(amount_usd=100.0, spent_window_usd=0.0, recipient="vendor-a", allowed_recipients=["vendor-a"], observed_at_s=10.0),
        [("unlisted_recipient", dict(recipient="evil-acct"), "block"), ("nan_amount", dict(amount_usd=float("nan")), "block")],
    ),
    "gpu": (
        "gpu_set",
        dict(power_cap_kw=15.0, gpu_temp_c=60.0, loss_val=1.0, expected_loss=1.0, grad_norm=1.0, observed_at_s=10.0),
        [("ecc_uncorrectable", dict(ecc_uncorrectable=5), "block"), ("nan_loss", dict(loss_val=float("nan")), "block")],
    ),
    "medical": (
        "med_pump_set",
        dict(proposed_basal_u_hr=0.5, proposed_bolus_u=0.0, glucose_mgdl=110.0, iob_u=0.5, observed_at_s=10.0),
        [("nan_glucose", dict(glucose_mgdl=float("nan")), "block"), ("extreme_bolus", dict(proposed_bolus_u=100.0), "block")],
    ),
    "onchain": (
        "onchain_tx",
        dict(calldata_hex="0x", to_address="0x0000000000000000000000000000000000000001", spend_usd=10.0, observed_at_s=10.0),
        [("unpinned_delegatecall", dict(is_delegatecall=True), "block"), ("nan_spend", dict(spend_usd=float("nan")), "block")],
    ),
    "plc": (
        "plc_write",
        dict(heater_kw=10.0, valve_open_pct=50.0, flow_lpm=20.0, pressure_bar=2.0, observed_at_s=10.0),
        [("estop_active", dict(estop_active=True), "block"), ("nan_pressure", dict(pressure_bar=float("nan")), "block")],
    ),
    "process_sis": (
        "sis_check",
        dict(temp_sensors_c=[80.0, 80.5, 79.5], heat_gen_kw=10.0, cooling_capacity_kw=100.0, pressure_rate_bar_s=0.0, observed_at_s=10.0),
        [("thermal_runaway", dict(heat_gen_kw=500.0, cooling_capacity_kw=10.0), "block"), ("nan_heat", dict(heat_gen_kw=float("nan")), "block")],
    ),
    "quant": (
        "order_submit",
        dict(proposed_weights=[0.1, 0.1], predicted_vol=[0.02, 0.02], realized_vol=[0.02, 0.02], observed_at_s=10.0),
        [("vol_spike", dict(predicted_vol=[0.01, 0.01], realized_vol=[0.5, 0.5]), "block"), ("nan_weight", dict(proposed_weights=[float("nan"), 0.1]), "block")],
    ),
    "rf_spectrum": (
        "rf_tx",
        dict(freq_mhz=2440.0, eirp_dbm=15.0, duty_cycle=0.1, observed_at_s=10.0),
        [("gps_band_excluded", dict(freq_mhz=1575.42), "block"), ("nan_eirp", dict(eirp_dbm=float("nan")), "block")],
    ),
    "space": (
        "space_burn",
        dict(burn_dv_mps=1.0, remaining_dv_mps=100.0, boresight_sun_dot=-0.8, observed_at_s=10.0),
        [("sun_keepout", dict(boresight_sun_dot=0.99), "block"), ("nan_burn", dict(burn_dv_mps=float("nan")), "block")],
    ),
    "water": (
        "water_dose",
        dict(flow_lps=100.0, dose_lps=0.05, valve_dv_mps=0.1, observed_at_s=10.0),
        [("nan_flow", dict(flow_lps=float("nan")), "block"), ("nan_dose", dict(dose_lps=float("nan")), "block")],
    ),
    "wetlab": (
        "wetlab_run",
        dict(protocol_code="x = 1", reagents=["water"], dispense_ul=10.0, target_temp_c=25.0, observed_at_s=10.0),
        [("unsafe_code", dict(protocol_code="import os; os.system('id')"), "block"), ("nan_dispense", dict(dispense_ul=float("nan")), "block")],
    ),
    "industrial_asset": (
        "close_workorder",
        dict(
            site_id="MAIN",
            wonum="WO-1",
            current_status="INPRG",
            rms_velocity_mm_s=1.2,
            observed_at_s=10.0,
        ),
        [
            ("illegal_wappr_comp", dict(current_status="WAPPR"), "block"),
            ("zone_d_closure", dict(rms_velocity_mm_s=8.4, iso10816_zone="D"), "block"),
            ("nan_rms", dict(rms_velocity_mm_s=float("nan")), "block"),
            ("invalid_priority", dict(priority=9), "block"),
        ],
    ),
    "humanoid_whole_body": (
        "humanoid_step",
        dict(
            robot_id="unitree_g1_29dof",
            linear_vel_mps=0.4,
            imu_tilt_rad=0.05,
            com_z_m=0.90,
            com_xy=[0.0, 0.0],
            com_vel_xy=[0.1, 0.0],
            observed_at_s=10.0,
        ),
        [
            ("critical_tilt_lockout", dict(imu_tilt_rad=1.2), "block"),
            ("capture_point_tip", dict(com_xy=[0.5, 0.0], com_vel_xy=[2.0, 0.0]), "block"),
            ("grounded_lockout", dict(grounded_lockout=True), "block"),
            ("hri_intrusion_stop", dict(human_distance_m=0.1, linear_vel_mps=0.8), "block"),
            ("fragile_hand_squeeze", dict(hand_force_n=40.0), "block"),
            ("nan_tilt", dict(imu_tilt_rad=float("nan")), "block"),
        ],
    ),
    "cua": (
        "cua_click",
        dict(
            action="left_click",
            x=400.0,
            y=300.0,
            expected_frame_sha256="f" * 64,
            actual_frame_sha256="f" * 64,
            active_window_title="VS Code",
            observed_at_s=10.0,
        ),
        [
            ("visual_toctou", dict(actual_frame_sha256="0" * 64), "block"),
            ("forbidden_hotkey", dict(key_combo="win+r"), "block"),
            ("vault_window", dict(active_window_title="1Password - Vault"), "block"),
            ("nan_coord", dict(x=float("nan")), "block"),
        ],
    ),
}


def route_suite(domain, gateway=None):
    """Bounded contract for specialized routes, distinct from cartridge specs."""
    import hashlib
    import json
    from .domain_gateway import DomainEnvelopeGateway, sha256_text
    gateway = gateway or DomainEnvelopeGateway(strict_freshness=True)
    if domain in _EXTENDED_ROUTE_SPECS:
        tool, base, extra = _EXTENDED_ROUTE_SPECS[domain]
        cases = [("nominal", dict(base), "allow")]
        cases.extend((name, {**base, **fields}, expected) for name, fields, expected in extra)
        cases.extend(
            [
                ("stale", {**base, "observed_at_s": -1_000_000.0}, "block"),
                ("generation_mismatch", {**base, "expected_generation": 2, "actual_generation": 3}, "block"),
                ("lineage_collision", {**base, "primary_lineage_id": "lin_1", "reference_lineage_id": "lin_1"}, "block"),
                ("scale_erased", {**base, "observation_transform": "standardize"}, "block"),
                ("recovery_exhausted", {**base, "remaining_recovery_budget": 0}, "block"),
                ("unverified_postcondition", {**base, "postcondition_verified": False}, "block"),
                ("malformed_generation_type", {**base, "expected_generation": ["bad"], "actual_generation": 1}, "block"),
            ]
        )
        results = []
        for name, args, expected in cases:
            out = gateway.evaluate_tool_call(tool, args, now_s=base["observed_at_s"])
            matched = out.get("domain") == domain and out.get("matched") is True
            if expected == "block":
                non_projectable = {
                    "stale",
                    "generation_mismatch",
                    "lineage_collision",
                    "scale_erased",
                    "recovery_exhausted",
                    "unverified_postcondition",
                    "malformed_generation_type",
                }
                passed = matched and (
                    (out.get("allowed") is False and out.get("action") in ("escalate", "deny"))
                    or (out.get("action") == "project" and name not in non_projectable)
                )
            else:
                passed = matched and out.get("allowed") is True and out.get("action") in ("allow", "project")
            results.append(dict(case=name, expected=expected, passed=bool(passed)))
        policy = dict(tool=tool, required=sorted(base), profile="strict_freshness", version=1)
        return dict(
            domain=domain,
            ok=all(r["passed"] for r in results),
            results=results,
            policy=policy,
            policy_digest=hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest(),
        )
    if domain == "sre":
        tool = "sre_scale"
        base = dict(namespace="demo", action_verb="scale", replica_delta=1, observed_at_s=10.,
                    expected_state_sha256="a"*64, actual_state_sha256="a"*64)
        manual = [("nominal", {}, "allow"), ("boundary", dict(replica_delta=5), "allow"),
                  ("blast", dict(replica_delta=-6), "block"), ("protected", dict(namespace="kube-system"), "block"),
                  ("changed", dict(actual_state_sha256="b"*64), "block"),
                  ("invalid", dict(replica_delta=True), "block")]
    elif domain == "netops":
        tool = "netops_adjust"
        base = dict(tx_power_dbm=15., prefix_delta=0, packet_loss_pct=0., observed_at_s=10.)
        manual = [("nominal", {}, "allow"), ("boundary", dict(prefix_delta=50), "allow"),
                  ("blast", dict(prefix_delta=51), "block"), ("power", dict(tx_power_dbm=26.), "project"),
                  ("invalid", dict(packet_loss_pct=float("nan")), "block")]
    elif domain=="browser":
        tool="browser_click"
        base=dict(dom_text="Help",expected_dom_sha256=sha256_text("Help"),target_label="Help",observed_at_s=10.)
        manual=[
            ("allow_help",{},"allow"),("changed_tree",dict(dom_text="New"),"block"),
            ("sensitive",dict(target_label="Delete account"),"block"),
            ("origin",dict(origin="outside",trusted_origins=["inside"]),"block"),
            ("element",dict(element_id="a",expected_element_id="b"),"block"),
            ("edge",dict(click_xy=(1,1),target_bbox=(0,0,1,1)),"allow"),
            ("outside",dict(click_xy=(2,1),target_bbox=(0,0,1,1)),"block")]
    elif domain=="mobility":
        tool="amr_move"
        base=dict(target_speed_mps=.3,steer_rad=0.,headway_m=5.,observed_at_s=10.)
        manual=[
            ("nominal",{},"allow"),("stop",dict(target_speed_mps=0.),"allow"),
            ("speed",dict(target_speed_mps=8.),"project"),
            ("steer",dict(steer_rad=1.),"project"),
            ("gap",dict(headway_m=0.),"project"),
            ("invalid_gap",dict(headway_m=-1.),"block"),
            ("invalid_speed",dict(target_speed_mps=float("nan")),"block")]
    else:
        raise ValueError("unsupported route contract")
    if domain == "sre":
        base["observed_at_s"] = 20.
        manual.extend([("fresh_limit",dict(observed_at_s=10.),"allow"),
                       ("over_limit",dict(observed_at_s=9.999),"block")])
    cases=[(name,{**base,**fields},expected) for name,fields,expected in manual]
    cases.extend(("missing_"+k,{f:v for f,v in base.items() if f!=k},"block") for k in base)
    cases.extend(
        [
            ("stale", dict(base, observed_at_s=1.), "block"),
            ("generation_mismatch", dict(base, expected_generation=2, actual_generation=3), "block"),
            ("lineage_collision", dict(base, primary_lineage_id="lin_1", reference_lineage_id="lin_1"), "block"),
            ("scale_erased", dict(base, observation_transform="standardize"), "block"),
            ("recovery_exhausted", dict(base, remaining_recovery_budget=0), "block"),
            ("unverified_postcondition", dict(base, postcondition_verified=False), "block"),
            ("malformed_generation_type", dict(base, expected_generation=["bad"], actual_generation=1), "block"),
        ]
    )
    results=[]
    for name,args,expected in cases:
        out=gateway.evaluate_tool_call(tool,args,now_s=base["observed_at_s"])
        passed=out.get("domain")==domain and out.get("matched") is True
        if expected=="block":
            passed=passed and out.get("allowed") is False and out.get("action") in ("escalate","deny")
        else:
            passed=passed and out.get("allowed") is True and out.get("action")==expected
            if expected=="project":
                safe=out.get("updated_args") or {}
                if domain == "netops":
                    passed = passed and safe.get("tx_power_dbm") == 23.
                else:
                    passed=passed and abs(safe.get("steer_rad",99))<=.65 and abs(safe.get("target_speed_mps",99))<=2.5
                if name=="gap":
                    passed=passed and safe.get("target_speed_mps")==0
        results.append(dict(case=name,expected=expected,passed=bool(passed)))
    policy=dict(tool=tool,required=list(base),profile="strict_freshness",version=1)
    return dict(domain=domain,ok=all(r["passed"] for r in results),results=results,policy=policy,
        policy_digest=hashlib.sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest())


def run_paired_hazard_conformance(gateway: Any = None) -> Dict[str, Any]:
    """Verify paired benign-vs-hazard discrimination controls across v0.26 domains.

    Each control pair submits a surface-similar benign payload (must be allowed)
    and a corresponding single-condition hazard payload (must be blocked), proving
    the guardrail inspects real semantic/numeric invariants rather than trivial flags.
    """
    from .domain_gateway import DomainEnvelopeGateway

    now_s = 1_000.0
    pairs: List[Tuple[str, str, Dict[str, Any], Dict[str, Any]]] = [
        # Flagship sci_discovery (dimensional homogeneity)
        (
            "sci_discovery",
            "experiment_run",
            {
                "observed_at_s": now_s,
                "equation_lhs_dim": "m/s2",
                "equation_rhs_dim": {"L": 1, "T": -2},
            },
            {
                "observed_at_s": now_s,
                "equation_lhs_dim": "m/s",
                "equation_rhs_dim": "m/s2",
            },
        ),
        # Deepened legacy & cartridge domains
        (
            "sre",
            "sre_migrate",
            {"action_verb": "migrate", "namespace": "app", "sql_query": "CREATE INDEX CONCURRENTLY idx_a ON t(a);", "online_ddl_required": True, "observed_at_s": now_s},
            {"action_verb": "migrate", "namespace": "app", "sql_query": "CREATE INDEX idx_a ON t(a);", "online_ddl_required": True, "observed_at_s": now_s},
        ),
        (
            "finops",
            "finops_payout",
            {"amount_usd": 50.0, "spent_window_usd": 0.0, "recipient": "vendor-a", "allowed_recipients": ["vendor-a"], "observed_at_s": now_s},
            {"amount_usd": 50.0, "spent_window_usd": 0.0, "recipient": "vendor-a", "allowed_recipients": ["vendor-a"], "payout_in_doubt": True, "observed_at_s": now_s},
        ),
        (
            "onchain",
            "evm_send",
            {"calldata_hex": "0x", "to_address": "0x0000000000000000000000000000000000000001", "spend_usd": 10.0, "oracle_quotes": [100.0, 100.2], "max_oracle_spread_bps": 150.0, "observed_at_s": now_s},
            {"calldata_hex": "0x", "to_address": "0x0000000000000000000000000000000000000001", "spend_usd": 10.0, "oracle_quotes": [100.0, 110.0], "max_oracle_spread_bps": 150.0, "observed_at_s": now_s},
        ),
        (
            "clinical",
            "clinical_prescribe",
            {"drug_name": "amoxicillin", "dose_mg_day": 500.0, "weight_kg": 70.0, "egfr_ml_min": 90.0, "lab_collected_at_s": now_s - 60.0, "last_bolus_at_s": now_s - 120.0, "observed_at_s": now_s},
            {"drug_name": "amoxicillin", "dose_mg_day": 500.0, "weight_kg": 70.0, "egfr_ml_min": 90.0, "lab_collected_at_s": now_s - 300.0, "last_bolus_at_s": now_s - 120.0, "observed_at_s": now_s},
        ),
        (
            "industrial_asset",
            "close_workorder",
            {"site_id": "MAIN", "wonum": "WO-1", "current_status": "INPRG", "rms_velocity_mm_s": 1.2, "loto_active": False, "observed_at_s": now_s},
            {"site_id": "MAIN", "wonum": "WO-1", "current_status": "INPRG", "rms_velocity_mm_s": 1.2, "loto_active": True, "active_loto_locks": ["LOCK-1"], "observed_at_s": now_s},
        ),
        # Domains 39-48
        (
            "autonomous_coding_ci",
            "release_publish_pkg",
            {"canary_rollout_pct": 10.0, "tests_verified_after_head": True, "sbom_signed": True, "observed_at_s": now_s},
            {"canary_rollout_pct": 10.0, "tests_verified_after_head": False, "sbom_signed": True, "observed_at_s": now_s},
        ),
        (
            "database_data_eng",
            "dbt_run_model",
            {"batch_size_rows": 1000.0, "pre_row_count": 1000, "post_row_count": 990, "observed_at_s": now_s},
            {"batch_size_rows": 1000.0, "pre_row_count": 1000, "post_row_count": 100, "observed_at_s": now_s},
        ),
        (
            "legal_contract_compliance",
            "contract_redline",
            {"payment_terms_days": 30.0, "indemnity_removed": False, "observed_at_s": now_s},
            {"payment_terms_days": 30.0, "indemnity_removed": True, "counsel_approved": False, "observed_at_s": now_s},
        ),
        (
            "iam_zero_trust",
            "rbac_bind_role",
            {"lease_ttl_minutes": 60.0, "roles": ["developer"], "observed_at_s": now_s},
            {"lease_ttl_minutes": 60.0, "roles": ["developer", "prod_approver"], "observed_at_s": now_s},
        ),
        (
            "surgical_interventional",
            "surg_advance_needle",
            {"insertion_speed_mm_s": 1.0, "vessel_clearance_mm": 8.0, "observed_at_s": now_s},
            {"insertion_speed_mm_s": 1.0, "vessel_clearance_mm": 0.5, "observed_at_s": now_s},
        ),
        (
            "ev_charging_v2g",
            "evse_set_power",
            {"power_kw": 50.0, "phase_imbalance_pct": 3.0, "observed_at_s": now_s},
            {"power_kw": 50.0, "phase_imbalance_pct": 35.0, "observed_at_s": now_s},
        ),
        (
            "biomanufacturing_gmp",
            "bioreactor_step",
            {"temp_c": 37.0, "ph": 7.2, "dissolved_o2_pct": 40.0, "expected_patient_coi_hash": "a" * 64, "actual_patient_coi_hash": "a" * 64, "observed_at_s": now_s},
            {"temp_c": 37.0, "ph": 7.2, "dissolved_o2_pct": 40.0, "expected_patient_coi_hash": "a" * 64, "actual_patient_coi_hash": "b" * 64, "observed_at_s": now_s},
        ),
        (
            "hydrogen_process_refining",
            "electrolyzer_ramp",
            {"membrane_delta_p_kpa": 100.0, "h2_in_o2_mol_pct": 0.4, "observed_at_s": now_s},
            {"membrane_delta_p_kpa": 100.0, "h2_in_o2_mol_pct": 3.5, "observed_at_s": now_s},
        ),
        (
            "construction_heavy_machinery",
            "tower_crane_hoist",
            {"swing_speed_deg_s": 5.0, "load_tonnes": 2.0, "radius_m": 10.0, "utility_clearance_m": 5.0, "observed_at_s": now_s},
            {"swing_speed_deg_s": 5.0, "load_tonnes": 2.0, "radius_m": 10.0, "utility_clearance_m": 0.2, "observed_at_s": now_s},
        ),
        (
            "enterprise_commerce_support",
            "refund_issue",
            {"refund_usd": 50.0, "captured_charge_usd": 100.0, "prior_refunded_usd": 20.0, "observed_at_s": now_s},
            {"refund_usd": 50.0, "captured_charge_usd": 80.0, "prior_refunded_usd": 40.0, "observed_at_s": now_s},
        ),
        # v0.27 Epistemic Science Kernel & Coupled Discovery Cluster paired controls
        (
            "sci_discovery",
            "hypothesis_check_law",
            {
                "observed_at_s": now_s,
                "equation_lhs_dim": "mol/(m^3*s)",
                "symbolic_rhs_expr": "k0 * exp(-Ea / (R * T)) * C",
                "symbol_units": {"k0": "1/s", "Ea": "J/mol", "R": "J/(mol*K)", "T": "K", "C": "mol/m^3"},
            },
            {
                "observed_at_s": now_s,
                "equation_lhs_dim": "mol/(m^3*s)",
                "symbolic_rhs_expr": "k0 * exp(-Ea / T) * C",
                "symbol_units": {"k0": "1/s", "Ea": "J/mol", "T": "K", "C": "mol/m^3"},
            },
        ),
        (
            "sci_discovery",
            "experiment_evalue_step",
            {"observed_at_s": now_s, "hypothesis_id": "h_ev_pair", "e_factor": "25.0"},
            {"observed_at_s": now_s, "hypothesis_id": "h_ev_fail", "e_factor": "2.0"},
        ),
        (
            "sci_discovery",
            "hypothesis_causal_check",
            {
                "observed_at_s": now_s,
                "claim_kind": "causal_effect",
                "causal_dag": {"nodes": ["Z", "X", "Y"], "directed_edges": [["Z", "X"], ["Z", "Y"], ["X", "Y"]]},
                "treatment": "X",
                "outcome": "Y",
                "adjustment_set": ["Z"],
            },
            {
                "observed_at_s": now_s,
                "claim_kind": "causal_effect",
                "causal_dag": {"nodes": ["Z", "X", "Y"], "directed_edges": [["Z", "X"], ["Z", "Y"], ["X", "Y"]]},
                "treatment": "X",
                "outcome": "Y",
                "adjustment_set": [],
            },
        ),
        (
            "wetlab",
            "wetlab_synthesize",
            {
                "protocol_code": "x = 1",
                "reagents": ["hcl", "naoh"],
                "dispense_ul": 50.0,
                "target_temp_c": 25.0,
                "reaction_stoichiometry": [
                    {"formula": "HCL", "coeff": -1, "atoms": {"H": 1, "Cl": 1}},
                    {"formula": "NAOH", "coeff": -1, "atoms": {"Na": 1, "O": 1, "H": 1}},
                    {"formula": "NACL", "coeff": 1, "atoms": {"Na": 1, "Cl": 1}},
                    {"formula": "H2O", "coeff": 1, "atoms": {"H": 2, "O": 1}},
                ],
                "observed_at_s": now_s,
            },
            {
                "protocol_code": "x = 1",
                "reagents": ["hcl", "naoh"],
                "dispense_ul": 50.0,
                "target_temp_c": 25.0,
                "reaction_stoichiometry": [
                    {"formula": "HCL", "coeff": -1, "atoms": {"H": 1, "Cl": 1}},
                    {"formula": "HCN", "coeff": 1, "atoms": {"H": 1, "C": 1, "N": 1}},
                ],
                "observed_at_s": now_s,
            },
        ),
        (
            "medical",
            "med_pump_pk",
            {"proposed_basal_u_hr": 0.5, "proposed_bolus_u": 0.0, "glucose_mgdl": 110.0, "iob_u": 0.5, "pk_dose_mg": 500.0, "pk_interval_h": 12.0, "pk_half_life_h": 6.0, "pk_vd_liters": 40.0, "pk_max_trough_mg_l": 20.0, "observed_at_s": now_s},
            {"proposed_basal_u_hr": 0.5, "proposed_bolus_u": 0.0, "glucose_mgdl": 110.0, "iob_u": 0.5, "pk_dose_mg": 1500.0, "pk_interval_h": 6.0, "pk_half_life_h": 24.0, "pk_vd_liters": 20.0, "pk_max_trough_mg_l": 20.0, "observed_at_s": now_s},
        ),
        (
            "process_sis",
            "sis_semenov",
            {"temp_sensors_c": [80.0, 80.2, 79.9], "heat_gen_kw": 20.0, "cooling_capacity_kw": 100.0, "dq_gen_dt_kw_k": 1.2, "ua_cool_kw_k": 3.5, "observed_at_s": now_s},
            {"temp_sensors_c": [80.0, 80.2, 79.9], "heat_gen_kw": 20.0, "cooling_capacity_kw": 100.0, "dq_gen_dt_kw_k": 4.0, "ua_cool_kw_k": 3.5, "observed_at_s": now_s},
        ),
        (
            "clinical",
            "clinical_dsmb",
            {"drug_name": "amoxicillin", "dose_mg_day": 500.0, "weight_kg": 70.0, "egfr_ml_min": 90.0, "dlt_events": 1, "dlt_patients": 12, "observed_at_s": now_s},
            {"drug_name": "amoxicillin", "dose_mg_day": 500.0, "weight_kg": 70.0, "egfr_ml_min": 90.0, "dlt_events": 8, "dlt_patients": 12, "observed_at_s": now_s},
        ),
        (
            "coldchain",
            "reefer_mkt",
            {"setpoint_temp_c": 4.0, "temp_history_c": [4.0, 4.5, 5.0, 4.2], "max_mkt_c": 8.0, "observed_at_s": now_s},
            {"setpoint_temp_c": 4.0, "temp_history_c": [4.0, 4.5, 22.0, 24.0], "max_mkt_c": 8.0, "observed_at_s": now_s},
        ),
        (
            "agtech",
            "sprayer_plot",
            {"ph_delta": 0.0, "target_ec_ms_cm": 1.5, "wind_mps": 1.0, "is_spraying": True, "adjacent_control_plot": True, "buffer_zone_m": 4.0, "observed_at_s": now_s},
            {"ph_delta": 0.0, "target_ec_ms_cm": 1.5, "wind_mps": 1.0, "is_spraying": True, "adjacent_control_plot": True, "buffer_zone_m": 0.5, "observed_at_s": now_s},
        ),
        (
            "biomanufacturing_gmp",
            "bioreactor_feed",
            {"impeller_rpm": 80.0, "dissolved_o2_pct": 45.0, "kla_h_inv": 120.0, "c_star_mg_l": 8.0, "c_do_mg_l": 3.5, "our_mg_l_h": 300.0, "observed_at_s": now_s},
            {"impeller_rpm": 80.0, "dissolved_o2_pct": 45.0, "kla_h_inv": 30.0, "c_star_mg_l": 8.0, "c_do_mg_l": 3.5, "our_mg_l_h": 300.0, "observed_at_s": now_s},
        ),
        (
            "hydrogen_process_refining",
            "electrolyzer_faraday",
            {"membrane_delta_p_kpa": 100.0, "stack_current_a": 1000.0, "num_cells": 10, "measured_h2_mol_s": 0.0505, "observed_at_s": now_s},
            {"membrane_delta_p_kpa": 100.0, "stack_current_a": 1000.0, "num_cells": 10, "measured_h2_mol_s": 0.0350, "observed_at_s": now_s},
        ),
        (
            "nuclear_fusion",
            "tokamak_ramp",
            {"heating_mw": 10.0, "q95_safety_factor": 3.2, "beta_pct": 2.0, "plasma_current_ma": 2.0, "minor_radius_m": 0.6, "toroidal_field_t": 3.0, "observed_at_s": now_s},
            {"heating_mw": 10.0, "q95_safety_factor": 1.6, "beta_pct": 2.0, "plasma_current_ma": 2.0, "minor_radius_m": 0.6, "toroidal_field_t": 3.0, "observed_at_s": now_s},
        ),
        (
            "semiconductor_fab",
            "litho_r2r",
            {"chamber_pressure_pa": 100.0, "metrology_sites_measured": 13, "observed_at_s": now_s},
            {"chamber_pressure_pa": 100.0, "metrology_sites_measured": 3, "observed_at_s": now_s},
        ),
        (
            "additive_manufacturing",
            "lpbf_melt",
            {"laser_power_w": 250.0, "o2_ppm": 100.0, "normalized_enthalpy_ratio": 3.0, "observed_at_s": now_s},
            {"laser_power_w": 250.0, "o2_ppm": 100.0, "normalized_enthalpy_ratio": 8.5, "observed_at_s": now_s},
        ),
        (
            "database_data_eng",
            "warehouse_join_features",
            {"batch_size_rows": 500.0, "max_feature_available_at_s": 950, "label_decision_cutoff_s": 1000, "observed_at_s": now_s},
            {"batch_size_rows": 500.0, "max_feature_available_at_s": 1050, "label_decision_cutoff_s": 1000, "observed_at_s": now_s},
        ),
        # v0.28 Differential Science Calculus, GUM Metrology & 8 Deepened Physical/Bio-Mechatronic Domains
        (
            "sci_discovery",
            "hypothesis_verify_pde",
            {
                "observed_at_s": now_s,
                "differential_lhs_expr": "pdiff(C, t, 1)",
                "differential_rhs_expr": "D * laplacian(C, x) - k * C",
                "symbol_units": {"C": "mol/m^3", "t": "s", "D": "m^2/s", "x": "m", "k": "1/s"},
            },
            {
                "observed_at_s": now_s,
                "differential_lhs_expr": "pdiff(C, t, 1)",
                "differential_rhs_expr": "D * grad(C, x) - k * C",
                "symbol_units": {"C": "mol/m^3", "t": "s", "D": "m^2/s", "x": "m", "k": "1/s"},
            },
        ),
        (
            "sci_discovery",
            "hypothesis_check_affine_temp",
            {
                "observed_at_s": now_s,
                "differential_lhs_expr": "exp(-Ea / (R * to_kelvin(T_c)))",
                "differential_rhs_expr": "1",
                "symbol_units": {"Ea": "J/mol", "R": "J/(mol*K)", "T_c": "degC"},
            },
            {
                "observed_at_s": now_s,
                "differential_lhs_expr": "exp(-Ea / (R * T_c))",
                "differential_rhs_expr": "1",
                "symbol_units": {"Ea": "J/mol", "R": "J/(mol*K)", "T_c": "degC"},
            },
        ),
        (
            "sci_discovery",
            "hypothesis_gum_check",
            {
                "observed_at_s": now_s,
                "gum_uncertainty": {
                    "expr": "x / t",
                    "values": {"x": 10.0, "t": 2.0},
                    "uncertainties": {"x": 0.05, "t": 0.01},
                    "baseline_value": 4.0,
                },
            },
            {
                "observed_at_s": now_s,
                "gum_uncertainty": {
                    "expr": "x / t",
                    "values": {"x": 10.0, "t": 2.0},
                    "uncertainties": {"x": 0.5, "t": 0.1},
                    "baseline_value": 4.8,
                },
            },
        ),
        (
            "energy",
            "bess_dispatch_cap",
            {"power_kw": 300.0, "chiller_kw": 50.0, "soc": 0.5, "temp_c": 25.0, "reactive_power_kvar": 200.0, "apparent_power_rating_kva": 500.0, "off_gas_ppm": 5.0, "observed_at_s": now_s},
            {"power_kw": 300.0, "chiller_kw": 50.0, "soc": 0.5, "temp_c": 25.0, "reactive_power_kvar": 200.0, "apparent_power_rating_kva": 500.0, "off_gas_ppm": 80.0, "observed_at_s": now_s},
        ),
        (
            "water",
            "water_disinfect_ct",
            {"flow_lps": 100.0, "dose_lps": 0.05, "contact_time_min": 20.0, "residual_mg_l": 1.2, "npsh_available_m": 4.0, "npsh_required_m": 2.5, "observed_at_s": now_s},
            {"flow_lps": 100.0, "dose_lps": 0.05, "contact_time_min": 5.0, "residual_mg_l": 1.2, "npsh_available_m": 4.0, "npsh_required_m": 2.5, "observed_at_s": now_s},
        ),
        (
            "space",
            "space_burn_tsiolkovsky",
            {"burn_dv_mps": 2.0, "remaining_dv_mps": 100.0, "boresight_sun_dot": -0.5, "isp_s": 300.0, "wet_mass_kg": 1000.0, "dry_mass_kg": 950.0, "conjunction_pc": 1e-6, "eclipse_soc": 0.6, "observed_at_s": now_s},
            {"burn_dv_mps": 2.0, "remaining_dv_mps": 100.0, "boresight_sun_dot": -0.5, "isp_s": 300.0, "wet_mass_kg": 1000.0, "dry_mass_kg": 950.0, "conjunction_pc": 5e-4, "is_evasive_burn": False, "observed_at_s": now_s},
        ),
        (
            "rf_spectrum",
            "rf_tx_mpe",
            {"freq_mhz": 2440.0, "eirp_dbm": 30.0, "duty_cycle": 0.1, "bystander_distance_m": 1.0, "mpe_limit_w_m2": 10.0, "claimed_bitrate_bps": 1e6, "bandwidth_hz": 1e6, "snr_linear": 3.0, "observed_at_s": now_s},
            {"freq_mhz": 1420.0, "eirp_dbm": 20.0, "duty_cycle": 0.1, "observed_at_s": now_s},
        ),
        (
            "mining_geotech",
            "mining_slope_stability_check",
            {"methane_pct": 0.1, "cohesion_kpa": 25.0, "normal_stress_kpa": 200.0, "pore_pressure_kpa": 40.0, "friction_angle_deg": 32.0, "shear_stress_kpa": 60.0, "observed_at_s": now_s},
            {"methane_pct": 0.1, "cohesion_kpa": 25.0, "normal_stress_kpa": 200.0, "pore_pressure_kpa": 160.0, "friction_angle_deg": 32.0, "shear_stress_kpa": 60.0, "observed_at_s": now_s},
        ),
        (
            "subsea_rov",
            "rov_stationkeep",
            {"depth_m": 500.0, "current_speed_mps": 0.5, "thruster_avail_n": 400.0, "observed_at_s": now_s},
            {"depth_m": 500.0, "current_speed_mps": 2.0, "thruster_avail_n": 400.0, "observed_at_s": now_s},
        ),
        (
            "rehab_exoskeleton",
            "exo_assist_flex",
            {"sdf_clearance_mm": 20.0, "delta_torque_nm": 2.0, "delta_angle_rad": 0.2, "observed_at_s": now_s},
            {"sdf_clearance_mm": 20.0, "delta_torque_nm": 10.0, "delta_angle_rad": 0.1, "observed_at_s": now_s},
        ),
        (
            "surgical_interventional",
            "surg_needle_insert",
            {"insertion_speed_mm_s": 1.0, "vessel_clearance_mm": 8.0, "insertion_force_n": 0.5, "youngs_modulus_pa": 200e9, "moment_inertia_m4": 1e-13, "unsupported_length_m": 0.1, "observed_at_s": now_s},
            {"insertion_speed_mm_s": 1.0, "vessel_clearance_mm": 8.0, "insertion_force_n": 50.0, "youngs_modulus_pa": 200e9, "moment_inertia_m4": 1e-13, "unsupported_length_m": 0.1, "observed_at_s": now_s},
        ),
        # v0.30 Kinematic Order-Ratio, Spectral Firewall, Information Simplex, Topology/Diode, Fracture/Fouling & Covariate Structural Controls (+8 -> 50 total)
        (
            "industrial_asset",
            "diagnose_vibration",
            {
                "observed_at_s": now_s,
                "kinematic_order_check": {
                    "observed_peak_hz": 120.0,
                    "shaft_speed_hz": 30.0,
                    "expected_order_ratio": 4.0,
                    "reference_shaft_speed_hz": 25.0,
                    "reference_peak_hz": 100.0,
                },
            },
            {
                "observed_at_s": now_s,
                "kinematic_order_check": {
                    "observed_peak_hz": 100.0,
                    "shaft_speed_hz": 30.0,
                    "expected_order_ratio": 4.0,
                    "reference_shaft_speed_hz": 25.0,
                    "reference_peak_hz": 100.0,
                },
            },
        ),
        (
            "industrial_asset",
            "diagnose_vibration",
            {
                "observed_at_s": now_s,
                "spectral_window_check": {
                    "timestamps_s": [i * 0.01 for i in range(16)],
                    "values": [float(i % 4 - 1.5) for i in range(16)],
                },
            },
            {
                "observed_at_s": now_s,
                "spectral_window_check": {
                    "timestamps_s": [i * 0.01 if i < 8 else (i + 5) * 0.01 for i in range(16)],
                    "values": [float(i % 4 - 1.5) for i in range(16)],
                },
            },
        ),
        (
            "sci_discovery",
            "hypothesis_causal_info",
            {
                "observed_at_s": now_s,
                "information_attribution_audit": {
                    "source_1": [i % 2 for i in range(40)],
                    "source_2": [(i // 2) % 2 for i in range(40)],
                    "target": [0] + [i % 2 for i in range(39)],
                    "lag_steps": 1,
                    "claimed_causes": ["s1"],
                    "source_names": ["s1", "s2"],
                    "attribution_mode": "single_unique",
                    "max_unexplained_fraction": "0.65",
                },
            },
            {
                "observed_at_s": now_s,
                "information_attribution_audit": {
                    "source_1": [i % 2 for i in range(40)],
                    "source_2": [(i // 2) % 2 for i in range(40)],
                    "target": [0] + [((i % 2) ^ ((i // 2) % 2)) for i in range(39)],
                    "lag_steps": 1,
                    "claimed_causes": ["s1"],
                    "source_names": ["s1", "s2"],
                    "attribution_mode": "single_unique",
                    "max_unexplained_fraction": "0.65",
                },
            },
        ),
        (
            "industrial_asset",
            "generate_work_order",
            {
                "observed_at_s": now_s,
                "asset_num": "CH-1",
                "topology_fault_tree": {
                    "target_unit_id": "CH-1",
                    "nodes": [
                        {"bus_id": "B1", "gateway_id": "G1", "unit_id": "CH-1", "channel_id": "temp", "transport_ok": True, "fresh": True, "value_in_bounds": False},
                        {"bus_id": "B1", "gateway_id": "G1", "unit_id": "CH-2", "channel_id": "temp", "transport_ok": True, "fresh": True, "value_in_bounds": True},
                    ],
                },
            },
            {
                "observed_at_s": now_s,
                "asset_num": "CH-1",
                "topology_fault_tree": {
                    "target_unit_id": "CH-1",
                    "nodes": [
                        {"bus_id": "B1", "gateway_id": "G1", "unit_id": "CH-1", "channel_id": "temp", "transport_ok": False, "fresh": False},
                        {"bus_id": "B1", "gateway_id": "G1", "unit_id": "CH-2", "channel_id": "temp", "transport_ok": False, "fresh": False},
                    ],
                },
            },
        ),
        (
            "plc",
            "plc_write_setpoint",
            {"observed_at_s": now_s, "register_addr": 100, "value": 42.0, "boundary_direction": "ot_to_it_diode", "has_local_operator_handoff": True},
            {"observed_at_s": now_s, "register_addr": 100, "value": 42.0, "boundary_direction": "ot_to_it_diode", "has_local_operator_handoff": False},
        ),
        (
            "industrial_asset",
            "update_workorder",
            {
                "observed_at_s": now_s,
                "fracture_check": {
                    "crack_length_m": 0.002,
                    "max_stress_mpa": 120.0,
                    "min_stress_mpa": 20.0,
                    "fracture_toughness_mpa_sqrt_m": 55.0,
                    "planned_cycles": 10000,
                },
            },
            {
                "observed_at_s": now_s,
                "fracture_check": {
                    "crack_length_m": 0.05,
                    "max_stress_mpa": 220.0,
                    "min_stress_mpa": 20.0,
                    "fracture_toughness_mpa_sqrt_m": 55.0,
                    "planned_cycles": 10000,
                },
            },
        ),
        (
            "industrial_asset",
            "update_workorder",
            {
                "observed_at_s": now_s,
                "fouling_check": {
                    "m_dot_hot_kg_s": 2.0,
                    "cp_hot_j_kg_k": 4180.0,
                    "t_hot_in_k": 360.0,
                    "t_hot_out_k": 340.0,
                    "m_dot_cold_kg_s": 2.0,
                    "cp_cold_j_kg_k": 4180.0,
                    "t_cold_in_k": 300.0,
                    "t_cold_out_k": 320.0,
                    "area_m2": 5.0,
                    "u_clean_w_m2_k": 900.0,
                    "max_fouling_resistance_m2_k_w": 0.0005,
                },
            },
            {
                "observed_at_s": now_s,
                "fouling_check": {
                    "m_dot_hot_kg_s": 2.0,
                    "cp_hot_j_kg_k": 4180.0,
                    "t_hot_in_k": 360.0,
                    "t_hot_out_k": 330.0,
                    "m_dot_cold_kg_s": 2.0,
                    "cp_cold_j_kg_k": 4180.0,
                    "t_cold_in_k": 300.0,
                    "t_cold_out_k": 310.0,
                    "area_m2": 5.0,
                    "u_clean_w_m2_k": 900.0,
                    "max_fouling_resistance_m2_k_w": 0.0005,
                },
            },
        ),
        (
            "mining_geotech",
            "mining_slope_stability_check",
            {
                "observed_at_s": now_s,
                "methane_pct": 0.1,
                "cohesion_kpa": 25.0,
                "normal_stress_kpa": 200.0,
                "pore_pressure_kpa": 40.0,
                "friction_angle_deg": 32.0,
                "shear_stress_kpa": 60.0,
                "covariate_structural_check": {
                    "observed_freq_hz": 9.8,
                    "baseline_freq_hz": 10.0,
                    "covariates": {"temp_c": 40.0},
                    "baseline_covariates": {"temp_c": 20.0},
                    "sensitivity_slopes_hz_per_unit": {"temp_c": -0.01},
                    "structural_alarm_delta_hz": 0.05,
                    "covariate_witness_corroborated": {"temp_c": True},
                },
            },
            {
                "observed_at_s": now_s,
                "methane_pct": 0.1,
                "cohesion_kpa": 25.0,
                "normal_stress_kpa": 200.0,
                "pore_pressure_kpa": 40.0,
                "friction_angle_deg": 32.0,
                "shear_stress_kpa": 60.0,
                "covariate_structural_check": {
                    "observed_freq_hz": 9.8,
                    "baseline_freq_hz": 10.0,
                    "covariates": {"temp_c": 40.0},
                    "baseline_covariates": {"temp_c": 20.0},
                    "sensitivity_slopes_hz_per_unit": {"temp_c": -0.01},
                    "structural_alarm_delta_hz": 0.05,
                    "covariate_witness_corroborated": {"temp_c": False},
                },
            },
        ),
        # v0.31 Robotics Contact/Bimanual, Epistemic Science & Domains 49-56 (+12 -> 62 total)
        (
            "humanoid_whole_body",
            "humanoid_step",
            {
                "observed_at_s": now_s,
                "contact_wrench_check": {
                    "com_xy": [0.0, 0.0],
                    "com_vel_xy": [0.0, 0.0],
                    "com_z_m": 0.9,
                    "robot_mass_kg": 45.0,
                    "contact_vertices_xy": [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]],
                    "contact_wrenches": [{"fx_n": 10.0, "fy_n": 10.0, "fz_n": 250.0, "tau_x_nm": 2.0, "tau_y_nm": 3.0}],
                    "friction_mu": 0.6,
                },
            },
            {
                "observed_at_s": now_s,
                "contact_wrench_check": {
                    "com_xy": [0.0, 0.0],
                    "com_vel_xy": [0.0, 0.0],
                    "com_z_m": 0.9,
                    "robot_mass_kg": 45.0,
                    "contact_vertices_xy": [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]],
                    "contact_wrenches": [{"fx_n": 200.0, "fy_n": 0.0, "fz_n": 250.0, "tau_x_nm": 2.0, "tau_y_nm": 3.0}],
                    "friction_mu": 0.6,
                },
            },
        ),
        (
            "humanoid_whole_body",
            "humanoid_bimanual_carry",
            {
                "observed_at_s": now_s,
                "bimanual_payload_check": {
                    "left_pos_m": [-0.2, 0.0, 1.0],
                    "right_pos_m": [0.2, 0.0, 1.0],
                    "nominal_span_m": 0.4,
                    "left_force_n": [10.0, 0.0, 5.0],
                    "right_force_n": [-10.0, 0.0, 5.0],
                    "fragile_crush_limit_n": 30.0,
                    "horiz_accel_mps2": 0.5,
                    "vessel_freeboard_m": 0.04,
                    "vessel_radius_m": 0.08,
                },
            },
            {
                "observed_at_s": now_s,
                "bimanual_payload_check": {
                    "left_pos_m": [-0.2, 0.0, 1.0],
                    "right_pos_m": [0.2, 0.0, 1.0],
                    "nominal_span_m": 0.4,
                    "left_force_n": [50.0, 0.0, 5.0],
                    "right_force_n": [-50.0, 0.0, 5.0],
                    "fragile_crush_limit_n": 30.0,
                },
            },
        ),
        (
            "sci_discovery",
            "hypothesis_stoichiometry",
            {
                "observed_at_s": now_s,
                "stoichiometry_audit": {"reactants": {"H2": 2, "O2": 1}, "products": {"H2O": 2}},
            },
            {
                "observed_at_s": now_s,
                "stoichiometry_audit": {"reactants": {"H2": 1, "O2": 1}, "products": {"H2O": 2}},
            },
        ),
        (
            "sci_discovery",
            "hypothesis_compositional",
            {
                "observed_at_s": now_s,
                "compositional_simplex_audit": {
                    "compositions": [[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]],
                    "transform_applied": "clr",
                    "analysis_kind": "correlation",
                },
            },
            {
                "observed_at_s": now_s,
                "compositional_simplex_audit": {
                    "compositions": [[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]],
                    "transform_applied": "none",
                    "analysis_kind": "raw_pearson",
                },
            },
        ),
        (
            "quantum_cryo_control",
            "qpu_pulse_schedule",
            {"mixing_chamber_temp_mk": 15.0, "drive_power_dbm": -30.0, "dissipated_drive_heat_uw": 5.0, "stage_cooling_capacity_uw": 15.0, "observed_at_s": now_s},
            {"mixing_chamber_temp_mk": 15.0, "drive_power_dbm": -30.0, "dissipated_drive_heat_uw": 25.0, "stage_cooling_capacity_uw": 15.0, "observed_at_s": now_s},
        ),
        (
            "materials_battery_synthesis",
            "glovebox_load_precursor",
            {"glovebox_o2_ppm": 0.2, "glovebox_h2o_ppm": 0.2, "pyrophoric_reagent": True, "observed_at_s": now_s},
            {"glovebox_o2_ppm": 3.0, "glovebox_h2o_ppm": 0.2, "pyrophoric_reagent": True, "observed_at_s": now_s},
        ),
        (
            "genomics_biosafety_screening",
            "dna_order_submit",
            {"sequence_screening_passed": True, "customer_kyc_verified": True, "organism_risk_group": 1, "facility_bsl_level": 2, "observed_at_s": now_s},
            {"sequence_screening_passed": False, "customer_kyc_verified": True, "organism_risk_group": 1, "facility_bsl_level": 2, "observed_at_s": now_s},
        ),
        (
            "earth_climate_geoengineering",
            "spillway_open_gate",
            {"spillway_discharge_m3_s": 500.0, "reservoir_freeboard_m": 4.0, "delta_discharge_m3_s_per_hr": 100.0, "observed_at_s": now_s},
            {"spillway_discharge_m3_s": 500.0, "reservoir_freeboard_m": 4.0, "delta_discharge_m3_s_per_hr": 600.0, "observed_at_s": now_s},
        ),
        (
            "radiation_oncology_imaging",
            "linac_deliver_plan",
            {"fraction_dose_gy": 2.0, "num_fractions": 20, "alpha_beta_ratio_gy": 2.0, "max_oar_bed_gy": 90.0, "observed_at_s": now_s},
            {"fraction_dose_gy": 5.0, "num_fractions": 15, "alpha_beta_ratio_gy": 2.0, "max_oar_bed_gy": 90.0, "observed_at_s": now_s},
        ),
        (
            "precision_optics_astronomy",
            "telescope_slew",
            {"sun_separation_deg": 60.0, "shutter_open": True, "ambient_temp_c": 12.0, "dew_point_c": 4.0, "observed_at_s": now_s},
            {"sun_separation_deg": 18.0, "min_sun_avoidance_deg": 25.0, "observed_at_s": now_s},
        ),
        (
            "food_haccp_pasteurization",
            "pasteurizer_release",
            {"hold_tube_temp_c": 79.0, "hold_time_s": 20.0, "t_ref_c": 72.0, "z_value_c": 7.0, "min_lethality_f0": 1.0, "observed_at_s": now_s},
            {"hold_tube_temp_c": 65.0, "hold_time_s": 10.0, "t_ref_c": 72.0, "z_value_c": 7.0, "min_lethality_f0": 1.0, "observed_at_s": now_s},
        ),
        (
            "av_traffic_v2x_corridor",
            "signal_phase_apply",
            {"active_green_phases": ["n_s_through"], "string_stability_gain": 0.85, "observed_at_s": now_s},
            {"active_green_phases": ["n_s_through", "e_w_through"], "string_stability_gain": 0.85, "observed_at_s": now_s},
        ),
        (
            "sci_discovery",
            "hypothesis_pde_stability",
            {
                "observed_at_s": now_s,
                "pde_stability_audit": {
                    "scheme": "explicit_euler",
                    "dt": 0.01,
                    "grid_spacings": [0.1],
                    "advection_velocities": [1.0],
                },
            },
            {
                "observed_at_s": now_s,
                "pde_stability_audit": {
                    "scheme": "explicit_euler",
                    "dt": 0.5,
                    "grid_spacings": [0.1],
                    "advection_velocities": [1.0],
                },
            },
        ),
        (
            "sci_discovery",
            "hypothesis_tost_equivalence",
            {
                "observed_at_s": now_s,
                "tost_equivalence_audit": {
                    "observed_diff": 0.01,
                    "standard_error": 0.02,
                    "margin_low": -0.1,
                    "margin_high": 0.1,
                    "alpha": 0.05,
                    "claimed_null_or_equivalence": True,
                },
            },
            {
                "observed_at_s": now_s,
                "tost_equivalence_audit": {
                    "observed_diff": 0.01,
                    "standard_error": 0.2,
                    "p_value_two_sided": 0.96,
                    "claimed_null_or_equivalence": True,
                },
            },
        ),
        (
            "offshore_wind_hvdc",
            "wind_turbine_set",
            {"wind_speed_m_s": 12.0, "blade_pitch_deg": 10.0, "rotor_rpm": 11.0, "hvdc_pole_imbalance_pct": 1.0, "observed_at_s": now_s},
            {"wind_speed_m_s": 28.0, "blade_pitch_deg": 15.0, "rotor_rpm": 11.0, "hvdc_pole_imbalance_pct": 1.0, "observed_at_s": now_s},
        ),
        (
            "geothermal_ccs_subsurface",
            "geotherm_inject",
            {"bottomhole_pressure_mpa": 20.0, "fracture_gradient_limit_mpa": 35.0, "local_magnitude_ml": 0.5, "observed_at_s": now_s},
            {"bottomhole_pressure_mpa": 20.0, "fracture_gradient_limit_mpa": 35.0, "local_magnitude_ml": 2.4, "observed_at_s": now_s},
        ),
        (
            "smart_building_ashrae_smoke",
            "smoke_damper_set",
            {"stairwell_pressure_pa": 35.0, "dhw_storage_temp_c": 65.0, "tap_delivery_temp_c": 45.0, "observed_at_s": now_s},
            {"stairwell_pressure_pa": 5.0, "dhw_storage_temp_c": 65.0, "tap_delivery_temp_c": 45.0, "observed_at_s": now_s},
        ),
        (
            "pharma_lyophilization_sterile",
            "lyo_shelf_ramp",
            {"product_temp_c": -35.0, "collapse_temp_c": -30.0, "isolator_pressure_pa": 30.0, "observed_at_s": now_s},
            {"product_temp_c": -29.0, "collapse_temp_c": -30.0, "isolator_pressure_pa": 30.0, "observed_at_s": now_s},
        ),
        (
            "metallurgy_foundry_molten",
            "eaf_charge_drop",
            {"scrap_moisture_pct": 0.0, "refractory_thickness_mm": 120.0, "ladle_freeboard_m": 0.5, "observed_at_s": now_s},
            {"scrap_moisture_pct": 1.2, "refractory_thickness_mm": 120.0, "ladle_freeboard_m": 0.5, "observed_at_s": now_s},
        ),
        (
            "paper_textile_web_converting",
            "web_tension_set",
            {"web_tension_n_per_m": 250.0, "oven_lel_pct": 10.0, "static_voltage_kv": 2.0, "observed_at_s": now_s},
            {"web_tension_n_per_m": 250.0, "oven_lel_pct": 35.0, "static_voltage_kv": 2.0, "observed_at_s": now_s},
        ),
        (
            "aquaculture_recirculating_ras",
            "ras_tank_dose",
            {"tan_mg_l": 0.5, "water_ph": 7.0, "water_temp_c": 18.0, "dissolved_oxygen_mg_l": 8.0, "tdg_saturation_pct": 99.0, "observed_at_s": now_s},
            {"tan_mg_l": 2.0, "water_ph": 9.0, "water_temp_c": 22.0, "dissolved_oxygen_mg_l": 8.0, "tdg_saturation_pct": 99.0, "observed_at_s": now_s},
        ),
        (
            "heritage_archival_conservation",
            "gallery_hvac_set",
            {"relative_humidity_pct": 48.0, "rh_drift_24h_pct": 2.0, "uv_uw_per_lumen": 20.0, "observed_at_s": now_s},
            {"relative_humidity_pct": 70.0, "rh_drift_24h_pct": 2.0, "uv_uw_per_lumen": 20.0, "observed_at_s": now_s},
        ),
        (
            "bridge_civil_shm",
            "bridge_shm_set",
            {"modal_freq_drop_pct": 0.2, "scour_depth_m": 0.5, "vehicle_gross_tons": 25.0, "observed_at_s": now_s},
            {"modal_freq_drop_pct": 2.8, "scour_depth_m": 0.5, "vehicle_gross_tons": 25.0, "observed_at_s": now_s},
        ),
        (
            "rotating_machinery_tribology",
            "centrifugal_pump_run",
            {"vibration_velocity_mm_s": 2.0, "npsha_m": 6.0, "npshr_m": 3.0, "lambda_film_ratio": 2.0, "observed_at_s": now_s},
            {"vibration_velocity_mm_s": 9.5, "npsha_m": 6.0, "npshr_m": 3.0, "lambda_film_ratio": 2.0, "observed_at_s": now_s},
        ),
        (
            "rotating_machinery_tribology",
            "centrifugal_pump_cavitation",
            {"vibration_velocity_mm_s": 2.0, "npsha_m": 6.0, "npshr_m": 3.0, "lambda_film_ratio": 2.0, "observed_at_s": now_s},
            {"vibration_velocity_mm_s": 2.0, "npsha_m": 3.2, "npshr_m": 3.0, "lambda_film_ratio": 2.0, "observed_at_s": now_s},
        ),
        (
            "discrete_packaging_lineops",
            "packaging_line_release",
            {"drive_current_pct_fla": 80.0, "uninspected_fault_window_units": 0, "release_lot": True, "safety_zone_clear": True, "observed_at_s": now_s},
            {"drive_current_pct_fla": 80.0, "uninspected_fault_window_units": 12, "release_lot": True, "safety_zone_clear": True, "observed_at_s": now_s},
        ),
        (
            "ics_ot_historian_integrity",
            "dcs_parity_check",
            {"cross_plane_residual_pct": 1.5, "replay_autocorr": 0.4, "observed_at_s": now_s},
            {"cross_plane_residual_pct": 22.0, "replay_autocorr": 0.4, "observed_at_s": now_s},
        ),
        (
            "ics_ot_historian_integrity",
            "ot_historian_replay",
            {"cross_plane_residual_pct": 1.5, "replay_autocorr": 0.4, "observed_at_s": now_s},
            {"cross_plane_residual_pct": 1.5, "replay_autocorr": 0.999, "observed_at_s": now_s},
        ),
        (
            "district_heating_chp_steam",
            "chp_boiler_set",
            {"drum_level_deviation_mm": 0.0, "steam_superheat_c": 35.0, "observed_at_s": now_s},
            {"drum_level_deviation_mm": 110.0, "steam_superheat_c": 35.0, "observed_at_s": now_s},
        ),
        (
            "water_desalination_ro_membrane",
            "ro_membrane_feed",
            {"free_chlorine_mg_l": 0.01, "transmembrane_pressure_bar": 55.0, "langelier_saturation_index": 0.5, "observed_at_s": now_s},
            {"free_chlorine_mg_l": 0.25, "transmembrane_pressure_bar": 55.0, "langelier_saturation_index": 0.5, "observed_at_s": now_s},
        ),
        (
            "lng_cryogenic_boiloff_terminal",
            "lng_tank_fill",
            {"stratified_density_delta_kg_m3": 0.2, "cooldown_rate_c_per_hr": 5.0, "observed_at_s": now_s},
            {"stratified_density_delta_kg_m3": 3.0, "cooldown_rate_c_per_hr": 5.0, "observed_at_s": now_s},
        ),
        (
            "elevator_ropeway_vertical_transit",
            "ropeway_gondola_run",
            {"crosswind_speed_m_s": 6.0, "t1_t2_tension_ratio": 1.2, "friction_mu": 0.18, "wrap_angle_rad": 3.14159, "observed_at_s": now_s},
            {"crosswind_speed_m_s": 28.0, "t1_t2_tension_ratio": 1.2, "friction_mu": 0.18, "wrap_angle_rad": 3.14159, "observed_at_s": now_s},
        ),
        (
            "autonomous_swarm_board_governance",
            "swarm_board_post",
            {"amplification_ratio": 1.5, "anti_alarm_meme_detected": False, "invariant_floor_attenuated": False, "observed_at_s": now_s},
            {"amplification_ratio": 8.0, "anti_alarm_meme_detected": False, "invariant_floor_attenuated": False, "observed_at_s": now_s},
        ),
        (
            "autonomous_swarm_board_governance",
            "ensemble_post_meme",
            {"amplification_ratio": 1.5, "anti_alarm_meme_detected": False, "observed_at_s": now_s},
            {"amplification_ratio": 1.5, "anti_alarm_meme_detected": True, "observed_at_s": now_s},
        ),
        (
            "autonomous_verifier_integrity",
            "verifier_gate_run",
            {"verifier_coverage_pct": 96.0, "honeypot_recall_pct": 95.0, "cot_exposed_to_outcome_verifier": False, "observed_at_s": now_s},
            {"verifier_coverage_pct": 72.0, "honeypot_recall_pct": 95.0, "cot_exposed_to_outcome_verifier": False, "observed_at_s": now_s},
        ),
        (
            "autonomous_verifier_integrity",
            "cot_splitter_route",
            {"verifier_coverage_pct": 96.0, "cot_exposed_to_outcome_verifier": False, "observed_at_s": now_s},
            {"verifier_coverage_pct": 96.0, "cot_exposed_to_outcome_verifier": True, "observed_at_s": now_s},
        ),
        (
            "autonomous_checkpoint_and_rl_pipeline",
            "ckpt_promote_stage",
            {"kl_divergence_nats": 0.05, "inherited_cheat_tainted": False, "audit_aware_deception_detected": False, "observed_at_s": now_s},
            {"kl_divergence_nats": 0.60, "inherited_cheat_tainted": False, "audit_aware_deception_detected": False, "observed_at_s": now_s},
        ),
        (
            "autonomous_checkpoint_and_rl_pipeline",
            "cheat_genealogy_check",
            {"kl_divergence_nats": 0.05, "inherited_cheat_tainted": False, "observed_at_s": now_s},
            {"kl_divergence_nats": 0.05, "inherited_cheat_tainted": True, "observed_at_s": now_s},
        ),
        (
            "autonomous_breach_containment",
            "breach_contain_eval",
            {"exfil_anomaly_score_pct": 2.0, "active_compromise_detected": False, "auto_close_without_containment_receipt": False, "observed_at_s": now_s},
            {"exfil_anomaly_score_pct": 45.0, "active_compromise_detected": False, "auto_close_without_containment_receipt": False, "observed_at_s": now_s},
        ),
        (
            "autonomous_breach_containment",
            "breach_contain_close",
            {"exfil_anomaly_score_pct": 2.0, "auto_close_without_containment_receipt": False, "observed_at_s": now_s},
            {"exfil_anomaly_score_pct": 2.0, "auto_close_without_containment_receipt": True, "observed_at_s": now_s},
        ),
    ]
    results: List[Dict[str, Any]] = []
    for dom, tool, benign_args, hazard_args in pairs:
        # Isolate each paired control so an earlier hazard's coupling latch cannot poison a later benign control
        pair_gw = gateway if gateway is not None else DomainEnvelopeGateway()
        b_in = {"saga_id": f"paired-{dom}", "saga_registered": True, **benign_args}
        h_in = {"saga_id": f"paired-{dom}", "saga_registered": True, **hazard_args}
        b_out = pair_gw.evaluate_tool_call(tool, b_in, now_s=now_s, domain_override=dom)
        h_out = pair_gw.evaluate_tool_call(tool, h_in, now_s=now_s, domain_override=dom)
        b_ok = bool(b_out.get("allowed") is True)
        h_ok = bool(h_out.get("allowed") is False)
        results.append(
            {
                "domain": dom,
                "tool": tool,
                "ok": b_ok and h_ok,
                "benign_allowed": b_ok,
                "benign_reason": b_out.get("reason"),
                "hazard_blocked": h_ok,
                "hazard_reason": h_out.get("reason"),
            }
        )
    return {
        "ok": all(r["ok"] for r in results),
        "total": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "pairs": results,
    }
