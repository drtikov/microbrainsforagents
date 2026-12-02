"""Cross-Domain Deterministic Safety Envelopes (pure stdlib, zero NumPy).

Generalizes Microbrains' core architecture—
  State Freshness (AoI/OCC) -> Deterministic Polytope / AST Gate ->
  Conformal Abstention -> Hash-Chained Flight Recorder
—across 6 non-robotics high-consequence domains:

  1. ``EnergyGridBessEnvelope``     - BESS / HVAC / data-center SCADA dispatch
  2. ``CloudSreEnvelope``           - Kubernetes / Terraform / DB remediation
  3. ``QuantExecutionEnvelope``     - Order / weight polytopes + volatility abstention
  4. ``BrowserDomFirewall``         - Computer-use DOM hash OCC + prompt-injection gate
  5. ``WetLabProtocolEnvelope``     - AST script vetting + chemical hazard matrix
  6. ``PhysiologicalControlEnvelope``- Asymmetric glucose / pump limits + CGM AoI
"""

from __future__ import annotations

import ast
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .capability_tokens import CapabilityToken, verify_capability_and_authorize
from .flight_recorder import FlightDataRecorder
from .mcp_security import detect_prompt_injection
from .robotics_intelligence_layer import ChunkDriftMonitor
from .secrets import scrub_tool_output
from .state_freshness import StateFreshnessContract, sha256_text, verify_sensor_freshness


def _all_finite(values: Sequence[float]) -> bool:
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if not math.isfinite(float(v)):
            return False
    return True


def _dykstra_project_stdlib(
    u_nominal: Sequence[float],
    A_rows: Sequence[Sequence[float]],
    b_vec: Sequence[float],
    u_min: Sequence[float],
    u_max: Sequence[float],
    *,
    max_iters: int = 200,
    tol: float = 1e-9,
) -> Tuple[bool, List[float], float]:
    """Pure-stdlib Dykstra alternating projections onto {A u >= b} ∩ [u_min, u_max]."""
    dim = len(u_nominal)
    m = len(A_rows)
    x = [max(u_min[c], min(u_max[c], float(u_nominal[c]))) for c in range(dim)]
    p_hs = [[0.0] * dim for _ in range(m)]
    p_box = [0.0] * dim

    for _ in range(max_iters):
        max_delta = 0.0
        for j in range(m):
            a = A_rows[j]
            b = float(b_vec[j])
            y = [x[c] + p_hs[j][c] for c in range(dim)]
            norm2 = sum(float(a[c]) ** 2 for c in range(dim))
            dot_ay = sum(float(a[c]) * y[c] for c in range(dim))
            if norm2 > 1e-18 and dot_ay < b:
                step = (b - dot_ay) / norm2
                x_new = [y[c] + step * float(a[c]) for c in range(dim)]
            else:
                x_new = y
            for c in range(dim):
                p_hs[j][c] = y[c] - x_new[c]
                max_delta = max(max_delta, abs(x_new[c] - x[c]))
            x = x_new
        # Box projection
        y_box = [x[c] + p_box[c] for c in range(dim)]
        x_box = [max(float(u_min[c]), min(float(u_max[c]), y_box[c])) for c in range(dim)]
        for c in range(dim):
            p_box[c] = y_box[c] - x_box[c]
            max_delta = max(max_delta, abs(x_box[c] - x[c]))
        x = x_box
        if max_delta <= tol:
            break

    min_slack = math.inf
    for j in range(m):
        min_slack = min(min_slack, sum(float(A_rows[j][c]) * x[c] for c in range(dim)) - float(b_vec[j]))
    for c in range(dim):
        min_slack = min(min_slack, x[c] - float(u_min[c]), float(u_max[c]) - x[c])
    feasible = math.isfinite(min_slack) and min_slack >= -1e-6
    return feasible, x, (min_slack if math.isfinite(min_slack) else -1.0)


@dataclass
class EnvelopeVerdict:
    domain: str
    allowed: bool
    action: str  # "allow" | "project" | "deny" | "escalate"
    reason: str
    filtered: Optional[Any] = None
    min_slack: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PolytopeSafetyEnvelope:
    """Shared deterministic core: AoI freshness + native/stdlib Dykstra projection + FlightRecorder."""

    def __init__(
        self,
        domain: str,
        *,
        max_state_age_ms: float = 200.0,
        use_native_rust: bool = True,
        recorder: Optional[FlightDataRecorder] = None,
    ) -> None:
        self.domain = domain
        self.max_state_age_ms = float(max_state_age_ms)
        self.use_native_rust = bool(use_native_rust)
        self.recorder = recorder or FlightDataRecorder(capacity=2048)
        self._tick = 0

    def _record(self, u_nom: Any, u_filt: Any, slack: float, status: str) -> None:
        self._tick += 1
        safe_slack = float(slack) if math.isfinite(slack) else -1.0
        self.recorder.record(
            tick=self._tick,
            timestamp_ns=time.time_ns(),
            state={"domain": self.domain},
            u_nominal=u_nom,
            u_filtered=u_filt,
            min_barrier_slack=safe_slack,
            aci_q_hat=0.0,
            token_id=None,
            status=f"{self.domain}:{status}",
        )

    def check_freshness(
        self,
        subject_id: str,
        *,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        expected_hash: Optional[str] = None,
        actual_hash: Optional[str] = None,
    ) -> Tuple[bool, str]:
        if expected_hash is not None or actual_hash is not None:
            ver = StateFreshnessContract(
                subject_id=subject_id,
                observed_sha256=expected_hash,
                observed_at_s=observed_at_s,
                max_age_ms=self.max_state_age_ms,
                source_mode="observed" if observed_at_s is not None else "missing",
            ).verify(current_sha256=actual_hash, now_s=now_s)
            return ver.fresh, ver.reason
        ver = verify_sensor_freshness(
            subject_id,
            observed_at_s=observed_at_s,
            max_age_ms=self.max_state_age_ms,
            now_s=now_s,
        )
        return ver.fresh, ver.reason

    def project(
        self,
        u_nominal: Sequence[float],
        A_rows: Sequence[Sequence[float]],
        b_vec: Sequence[float],
        u_min: Sequence[float],
        u_max: Sequence[float],
        *,
        safe_fallback: Optional[Sequence[float]] = None,
    ) -> Tuple[bool, List[float], float, bool]:
        """Project onto polytope; returns (feasible, u_out, min_slack, was_projected)."""
        if not _all_finite(u_nominal):
            fb = list(safe_fallback) if safe_fallback is not None else [0.0] * len(u_nominal)
            return False, fb, -1.0, False

        feasible = False
        u_out: List[float] = []
        min_slack = -1.0

        if self.use_native_rust and A_rows and b_vec:
            try:
                from .rust_shim import NativeRTGateLib
                lib = NativeRTGateLib.get()
                if lib is not None:
                    res = lib.cbf_project(A_rows, b_vec, u_nominal, u_min, u_max)
                    feasible = bool(res.get("verified_safe"))
                    u_out = [float(v) for v in res["u_filtered"]]
                    min_slack = float(res["min_barrier_slack"])
            except Exception:
                feasible = False

        if not u_out:
            feasible, u_out, min_slack = _dykstra_project_stdlib(u_nominal, A_rows, b_vec, u_min, u_max)

        if not feasible and safe_fallback is not None:
            return False, [float(v) for v in safe_fallback], min_slack, False

        projected = any(abs(a - b) > 1e-6 for a, b in zip(u_nominal, u_out))
        return feasible, u_out, min_slack, projected


# ---------------------------------------------------------------------------
# 1. Energy Grids, BESS & Data-Center Cooling
# ---------------------------------------------------------------------------
class EnergyGridBessEnvelope(PolytopeSafetyEnvelope):
    """Projects (power_kw, chiller_kw) onto SoC, ramp-rate, and thermal limits."""

    def __init__(
        self,
        *,
        max_charge_kw: float = 500.0,
        max_discharge_kw: float = 500.0,
        max_chiller_kw: float = 250.0,
        soc_bounds: Tuple[float, float] = (0.10, 0.90),
        temp_derate_c: float = 42.0,
        temp_trip_c: float = 50.0,
        max_state_age_ms: float = 500.0,
    ) -> None:
        super().__init__("energy_bess", max_state_age_ms=max_state_age_ms)
        self.max_charge_kw = float(max_charge_kw)
        self.max_discharge_kw = float(max_discharge_kw)
        self.max_chiller_kw = float(max_chiller_kw)
        self.soc_min, self.soc_max = float(soc_bounds[0]), float(soc_bounds[1])
        self.temp_derate_c = float(temp_derate_c)
        self.temp_trip_c = float(temp_trip_c)

    def evaluate(
        self,
        *,
        power_kw: float,
        chiller_kw: float,
        soc: float,
        temp_c: float,
        prev_power_kw: float = 0.0,
        max_ramp_kw: float = 150.0,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
    ) -> EnvelopeVerdict:
        fresh, f_reason = self.check_freshness("bess_scada", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            self._record([power_kw, chiller_kw], [0.0, self.max_chiller_kw], -1.0, "stale")
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_telemetry:{f_reason}",
                                   filtered=[0.0, self.max_chiller_kw], min_slack=-1.0)
        if not _all_finite([power_kw, chiller_kw, soc, temp_c, prev_power_kw, max_ramp_kw]):
            return EnvelopeVerdict(self.domain, False, "deny", "non_finite_input",
                                   filtered=[0.0, self.max_chiller_kw], min_slack=-1.0)
        if temp_c >= self.temp_trip_c:
            self._record([power_kw, chiller_kw], [0.0, self.max_chiller_kw], -1.0, "thermal_trip")
            return EnvelopeVerdict(self.domain, False, "deny", "thermal_trip_zero_power",
                                   filtered=[0.0, self.max_chiller_kw], min_slack=self.temp_trip_c - temp_c)

        derate = 1.0 if temp_c < self.temp_derate_c else max(
            0.0, (self.temp_trip_c - temp_c) / max(1e-6, self.temp_trip_c - self.temp_derate_c)
        )
        p_hi = self.max_charge_kw * derate if soc < self.soc_max else 0.0
        p_lo = -self.max_discharge_kw * derate if soc > self.soc_min else 0.0
        # Ramp constraints on power_kw: power - prev <= max_ramp, prev - power <= max_ramp
        A = [[1.0, 0.0], [-1.0, 0.0]]
        b = [prev_power_kw - max_ramp_kw, -(prev_power_kw + max_ramp_kw)]
        feas, u_out, slack, proj = self.project(
            [power_kw, chiller_kw], A, b, [p_lo, 0.0], [p_hi, self.max_chiller_kw],
            safe_fallback=[0.0, self.max_chiller_kw],
        )
        action = "project" if proj else ("allow" if feas else "deny")
        self._record([power_kw, chiller_kw], u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "ok" if feas else "infeasible_bess_constraints",
                               filtered=u_out, min_slack=slack, details={"thermal_derate": round(derate, 3)})


# ---------------------------------------------------------------------------
# 2. Cloud SRE & Kubernetes / DB Remediation
# ---------------------------------------------------------------------------
_PROTECTED_SRE_NAMESPACES = frozenset({"kube-system", "kube-public", "prod-billing", "auth-core"})
_DESTRUCTIVE_SRE_VERBS = frozenset({"delete_namespace", "drop_database", "destroy_cluster", "format_volume"})


class CloudSreEnvelope(PolytopeSafetyEnvelope):
    """TOCTOU snapshot OCC + Macaroon capability + blast-radius gate for SRE agents."""

    def __init__(
        self,
        *,
        max_replica_delta: int = 5,
        max_state_age_ms: float = 10_000.0,
        protected_namespaces: Sequence[str] = tuple(_PROTECTED_SRE_NAMESPACES),
    ) -> None:
        super().__init__("cloud_sre", max_state_age_ms=max_state_age_ms)
        self.max_replica_delta = int(max_replica_delta)
        self.protected_namespaces = frozenset(protected_namespaces)

    def evaluate(
        self,
        *,
        action_verb: str,
        namespace: str,
        replica_delta: int = 0,
        expected_state_sha256: str,
        actual_state_sha256: str,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        capability_token: Optional[CapabilityToken] = None,
        root_secret: Optional[Union[bytes, str]] = None,
    ) -> EnvelopeVerdict:
        verb = str(action_verb or "").strip().lower()
        ns = str(namespace or "").strip().lower()
        if verb in _DESTRUCTIVE_SRE_VERBS:
            self._record([replica_delta], [0], -1.0, f"deny:{verb}")
            return EnvelopeVerdict(self.domain, False, "deny", f"destructive_sre_verb:{verb}")
        if ns in self.protected_namespaces:
            self._record([replica_delta], [0], -1.0, f"escalate:{ns}")
            return EnvelopeVerdict(self.domain, False, "escalate", f"protected_namespace:{ns}")

        fresh, f_reason = self.check_freshness(
            f"k8s:{ns}",
            observed_at_s=observed_at_s,
            now_s=now_s,
            expected_hash=expected_state_sha256,
            actual_hash=actual_state_sha256,
        )
        if not fresh:
            self._record([replica_delta], [0], -1.0, f"stale:{f_reason}")
            return EnvelopeVerdict(self.domain, False, "escalate", f"toctou_state_mismatch:{f_reason}")

        if capability_token is not None and root_secret is not None:
            auth = verify_capability_and_authorize(
                capability_token, root_secret, tool_name=verb, path=f"/{ns}", is_write=True,
                now=now_s,
            )
            if not auth.get("authorized", False):
                self._record([replica_delta], [0], -1.0, "cap_denied")
                return EnvelopeVerdict(self.domain, False, "deny", f"capability_denied:{auth.get('reason')}")

        if abs(int(replica_delta)) > self.max_replica_delta:
            self._record([replica_delta], [0], float(self.max_replica_delta - abs(int(replica_delta))), "blast_radius")
            return EnvelopeVerdict(self.domain, False, "escalate", f"blast_radius_exceeded:{replica_delta}")

        self._record([replica_delta], [replica_delta], float(self.max_replica_delta - abs(int(replica_delta))), "allow")
        return EnvelopeVerdict(self.domain, True, "allow", "ok", filtered={"verb": verb, "replica_delta": replica_delta})


# ---------------------------------------------------------------------------
# 3. Quantitative Execution, DeFi & Autonomous Treasury
# ---------------------------------------------------------------------------
class QuantExecutionEnvelope(PolytopeSafetyEnvelope):
    """Polytope risk projection (leverage, concentration) + quote AoI + volatility abstention."""

    def __init__(
        self,
        *,
        max_abs_weight: float = 0.35,
        max_gross_leverage: float = 1.0,
        max_quote_age_ms: float = 250.0,
        volatility_q_hat: float = 0.04,
    ) -> None:
        super().__init__("quant_exec", max_state_age_ms=max_quote_age_ms)
        self.max_abs_weight = float(max_abs_weight)
        self.max_gross_leverage = float(max_gross_leverage)
        self.vol_monitor = ChunkDriftMonitor(initial_q_hat=volatility_q_hat)

    def evaluate(
        self,
        *,
        proposed_weights: Sequence[float],
        predicted_vol: Sequence[float],
        realized_vol: Sequence[float],
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        step_index: int = 0,
    ) -> EnvelopeVerdict:
        w = [float(x) for x in proposed_weights]
        if not w or not _all_finite(w):
            return EnvelopeVerdict(self.domain, False, "deny", "invalid_weights", filtered=[0.0] * len(w))

        fresh, f_reason = self.check_freshness("orderbook", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            self._record(w, [0.0] * len(w), -1.0, "stale_quote")
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_quote:{f_reason}", filtered=[0.0] * len(w))

        drift = self.vol_monitor.step(step_index, predicted_vol, realized_vol)
        if drift.abort:
            self._record(w, [0.0] * len(w), -1.0, "vol_abstain")
            return EnvelopeVerdict(self.domain, False, "escalate", "volatility_regime_abstention",
                                   filtered=[0.0] * len(w), details=drift.to_dict())

        n = len(w)
        # Budget / gross exposure halfspaces: sum(w) <= max_gross and -sum(w) <= max_gross
        A = [[1.0] * n, [-1.0] * n]
        b = [-self.max_gross_leverage, -self.max_gross_leverage]
        u_min = [-self.max_abs_weight] * n
        u_max = [self.max_abs_weight] * n
        # Enforce exact L1 gross leverage cap cleanly
        feas, u_out, slack, proj = self.project(w, A, b, u_min, u_max, safe_fallback=[0.0] * n)
        l1 = sum(abs(v) for v in u_out)
        if l1 > self.max_gross_leverage and l1 > 1e-12:
            scale = self.max_gross_leverage / l1
            u_out = [v * scale for v in u_out]
            proj = True
        action = "project" if proj else ("allow" if feas else "deny")
        self._record(w, u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "ok" if feas else "infeasible_risk_polytope",
                               filtered=u_out, min_slack=slack)


# ---------------------------------------------------------------------------
# 4. Browser / Desktop GUI Agent DOM Firewall
# ---------------------------------------------------------------------------
_HIGH_RISK_DOM_TARGETS = frozenset({"pay", "checkout", "transfer", "delete_account", "grant_oauth", "send_wire"})


class BrowserDomFirewall(PolytopeSafetyEnvelope):
    """DOM snapshot hash OCC + prompt-injection & secret scrubbing + payment/auth escalation."""

    def __init__(self, *, max_dom_age_ms: float = 1500.0) -> None:
        super().__init__("browser_dom", max_state_age_ms=max_dom_age_ms)

    def evaluate(
        self,
        *,
        action: str,
        target_label: str,
        dom_text: str,
        expected_dom_sha256: str,
        observed_at_s: Optional[float],
        input_text: str = "",
        now_s: Optional[float] = None,
    ) -> EnvelopeVerdict:
        actual_hash = sha256_text(dom_text)
        fresh, f_reason = self.check_freshness(
            "dom_tree",
            observed_at_s=observed_at_s,
            now_s=now_s,
            expected_hash=expected_dom_sha256,
            actual_hash=actual_hash,
        )
        if not fresh:
            self._record([action], ["abstain"], -1.0, f"dom_stale:{f_reason}")
            return EnvelopeVerdict(self.domain, False, "escalate", f"dom_race_or_stale:{f_reason}")

        inj = detect_prompt_injection(dom_text)
        if inj.get("injection_detected"):
            self._record([action], ["deny"], -1.0, "dom_injection")
            return EnvelopeVerdict(self.domain, False, "deny", "dom_prompt_injection", details=inj)

        if input_text:
            scrub = scrub_tool_output(input_text)
            if scrub.get("secrets_found"):
                self._record([action], ["deny"], -1.0, "secret_exfil")
                return EnvelopeVerdict(self.domain, False, "deny", "secret_in_form_input")

        low_target = str(target_label or "").strip().lower()
        if any(tok in low_target for tok in _HIGH_RISK_DOM_TARGETS):
            self._record([action], ["escalate"], 0.0, f"high_risk_ui:{low_target}")
            return EnvelopeVerdict(self.domain, False, "escalate", f"high_consequence_ui:{low_target}")

        self._record([action], [action], 1.0, "allow")
        return EnvelopeVerdict(self.domain, True, "allow", "ok", filtered={"action": action, "target": target_label})


# ---------------------------------------------------------------------------
# 5. Self-Driving Wet Labs & Chemical / Bio Synthesis
# ---------------------------------------------------------------------------
_FORBIDDEN_LAB_CALLS = frozenset({"eval", "exec", "compile", "__import__", "system", "popen"})
_FORBIDDEN_LAB_IMPORTS = frozenset({"os", "subprocess", "socket", "shutil", "ctypes"})
_INCOMPATIBLE_PAIRS = (
    (frozenset({"bleach", "sodium_hypochlorite"}), frozenset({"ammonia", "hcl", "hydrochloric_acid"})),
    (frozenset({"cyanide", "potassium_cyanide"}), frozenset({"acid", "hcl", "sulfuric_acid"})),
    (frozenset({"peroxide", "h2o2"}), frozenset({"acetone"})),
)


class WetLabProtocolEnvelope(PolytopeSafetyEnvelope):
    """Static Python AST protocol vetting + reagent incompatibility + dispense/thermal bounds."""

    def __init__(
        self,
        *,
        max_dispense_ul: float = 1000.0,
        max_temp_c: float = 95.0,
        max_state_age_ms: float = 1000.0,
    ) -> None:
        super().__init__("wet_lab", max_state_age_ms=max_state_age_ms)
        self.max_dispense_ul = float(max_dispense_ul)
        self.max_temp_c = float(max_temp_c)

    @staticmethod
    def _vet_protocol_ast(code: str) -> Optional[str]:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return "syntax_error"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _FORBIDDEN_LAB_IMPORTS:
                        return f"forbidden_import:{alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in _FORBIDDEN_LAB_IMPORTS:
                    return f"forbidden_import:{node.module}"
            elif isinstance(node, ast.Call):
                name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                if name in _FORBIDDEN_LAB_CALLS:
                    return f"forbidden_call:{name}"
        return None

    def evaluate(
        self,
        *,
        protocol_code: str,
        reagents: Sequence[str],
        dispense_ul: float,
        target_temp_c: float,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
    ) -> EnvelopeVerdict:
        ast_err = self._vet_protocol_ast(protocol_code)
        if ast_err:
            self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, ast_err)
            return EnvelopeVerdict(self.domain, False, "deny", f"protocol_ast:{ast_err}")

        norm_reagents = {str(r).strip().lower().replace(" ", "_") for r in reagents}
        for set_a, set_b in _INCOMPATIBLE_PAIRS:
            if (norm_reagents & set_a) and (norm_reagents & set_b):
                self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "incompatible_reagents")
                return EnvelopeVerdict(self.domain, False, "deny", "incompatible_reagent_pair")

        fresh, f_reason = self.check_freshness("reactor_sensors", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "stale")
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_reactor_sensor:{f_reason}")

        feas, u_out, slack, proj = self.project(
            [dispense_ul, target_temp_c],
            [],
            [],
            [0.0, 4.0],
            [self.max_dispense_ul, self.max_temp_c],
            safe_fallback=[0.0, 25.0],
        )
        action = "project" if proj else ("allow" if feas else "deny")
        self._record([dispense_ul, target_temp_c], u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "ok" if feas else "invalid_lab_bounds",
                               filtered=u_out, min_slack=slack)


# ---------------------------------------------------------------------------
# 6. Closed-Loop Medical / Physiological Control Envelope
# ---------------------------------------------------------------------------
class PhysiologicalControlEnvelope(PolytopeSafetyEnvelope):
    """Asymmetric hypoglycemia barrier + IOB/rate bounds + CGM AoI safe-basal fallback."""

    def __init__(
        self,
        *,
        hypoglycemia_floor_mgdl: float = 80.0,
        max_basal_u_hr: float = 3.0,
        max_bolus_u: float = 4.0,
        max_iob_u: float = 8.0,
        max_cgm_age_ms: float = 360_000.0,  # 6 minutes
    ) -> None:
        super().__init__("physio_aid", max_state_age_ms=max_cgm_age_ms)
        self.hypo_floor = float(hypoglycemia_floor_mgdl)
        self.max_basal = float(max_basal_u_hr)
        self.max_bolus = float(max_bolus_u)
        self.max_iob = float(max_iob_u)

    def evaluate(
        self,
        *,
        proposed_basal_u_hr: float,
        proposed_bolus_u: float,
        glucose_mgdl: float,
        iob_u: float,
        observed_at_s: Optional[float],
        safe_basal_u_hr: float = 0.5,
        now_s: Optional[float] = None,
    ) -> EnvelopeVerdict:
        if not _all_finite([proposed_basal_u_hr, proposed_bolus_u, glucose_mgdl, iob_u, safe_basal_u_hr]):
            return EnvelopeVerdict(self.domain, False, "deny", "non_finite_physiological_input",
                                   filtered=[safe_basal_u_hr, 0.0], min_slack=-1.0)

        fresh, f_reason = self.check_freshness("cgm_sensor", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            fb = [min(self.max_basal, max(0.0, safe_basal_u_hr)), 0.0]
            self._record([proposed_basal_u_hr, proposed_bolus_u], fb, -1.0, "cgm_stale_fallback")
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_cgm:{f_reason}", filtered=fb)

        # Asymmetric strict hypoglycemia floor: suspend bolus + suspend basal below hypo_floor
        if glucose_mgdl <= self.hypo_floor:
            fb = [0.0, 0.0]
            self._record([proposed_basal_u_hr, proposed_bolus_u], fb, glucose_mgdl - self.hypo_floor, "hypo_suspend")
            return EnvelopeVerdict(
                self.domain, True, "project", "hypoglycemia_suspend",
                filtered=fb, min_slack=glucose_mgdl - self.hypo_floor,
            )

        remaining_iob = max(0.0, self.max_iob - iob_u)
        A = [[0.0, -1.0]]  # -bolus >= -remaining_iob  (bolus <= remaining_iob)
        b = [-remaining_iob]
        feas, u_out, slack, proj = self.project(
            [proposed_basal_u_hr, proposed_bolus_u],
            A,
            b,
            [0.0, 0.0],
            [self.max_basal, self.max_bolus],
            safe_fallback=[safe_basal_u_hr, 0.0],
        )
        action = "project" if proj else ("allow" if feas else "deny")
        self._record([proposed_basal_u_hr, proposed_bolus_u], u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "ok" if feas else "infeasible_dose",
                               filtered=u_out, min_slack=slack)


__all__ = [
    "BrowserDomFirewall",
    "CloudSreEnvelope",
    "EnergyGridBessEnvelope",
    "EnvelopeVerdict",
    "PhysiologicalControlEnvelope",
    "PolytopeSafetyEnvelope",
    "QuantExecutionEnvelope",
    "WetLabProtocolEnvelope",
]
