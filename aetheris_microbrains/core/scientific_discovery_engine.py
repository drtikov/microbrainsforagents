"""Deep Epistemic Governance Engine for Autonomous Scientific Discovery (pure stdlib).

Zero NumPy, zero bare ``assert`` statements (all invariants remain active under
``python -O``), exact ``Decimal`` arithmetic for alpha-spending budgets, effect
sizes, and statistical thresholds:

  1. :class:`DimensionVector` & :class:`DimensionalHomogeneityChecker`:
     7-tuple SI base dimension algebra ``(M, L, T, I, Theta, N, J)`` with exact
     rational exponents checking equation homogeneity and additive term parity.
  2. :class:`AlphaSpendingLedger`:
     Sequential multiple-hypothesis & p-hacking firewall supporting
     ``geometric_anytime`` (``alpha_total / 2^k``), ``bonferroni``
     (``alpha_total / m_max``), and ``holm_stepdown`` batch control.
  3. :class:`PreregistrationVault`:
     Immutable pre-registration manifest store defending against HARKing,
     post-hoc metric/covariate switching, and unblinding holdout splits during
     exploratory search.
  4. :class:`AdaptiveHoldoutGuard`:
     Detects adaptive conditioning (mutating model/hyperparameter digest after
     observing holdout feedback on the same split) and enforces hard query caps.
  5. :class:`ReplicationAndControlVerifier`:
     Requires null/no-skill baseline dominance with 95% CI excluding zero, clean
     negative/placebo control, zero entity-split / prompt-echo leakage (via
     :mod:`eval_integrity_auditor`), and multi-seed replication consistency.
  6. :class:`ScientificDiscoveryGovernanceEngine`:
     Unified stateful facade wired directly into the ``sci_discovery`` domain
     cartridge.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .eval_integrity_auditor import PromptEchoCanary, SplitAndCardinalityAuditor

NumericLike = Union[Decimal, int, float, str]
ExponentLike = Union[Fraction, int, str]

SI_BASES: Tuple[str, ...] = ("M", "L", "T", "I", "Theta", "N", "J")


def _dec(value: NumericLike, *, label: str = "value") -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite float")
        return Decimal(str(value))
    if isinstance(value, str):
        try:
            d = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid decimal: {value!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} unsupported numeric type: {type(value).__name__}")


def _frac(val: ExponentLike) -> Fraction:
    if isinstance(val, bool):
        raise ValueError("dimension exponent must not be boolean")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        return Fraction(val.strip())
    raise ValueError(f"unsupported exponent type: {type(val).__name__}")


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Exact SI Dimensional Algebra & Equation Homogeneity Checker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DimensionVector:
    """Exact 7-tuple SI base dimension exponents ``(M, L, T, I, Theta, N, J)``."""

    M: Fraction = Fraction(0)
    L: Fraction = Fraction(0)
    T: Fraction = Fraction(0)
    I: Fraction = Fraction(0)
    Theta: Fraction = Fraction(0)
    N: Fraction = Fraction(0)
    J: Fraction = Fraction(0)

    def __post_init__(self) -> None:
        for base in SI_BASES:
            object.__setattr__(self, base, _frac(getattr(self, base)))

    def as_tuple(self) -> Tuple[Fraction, ...]:
        return tuple(getattr(self, b) for b in SI_BASES)

    def multiply(self, other: "DimensionVector") -> "DimensionVector":
        return DimensionVector(*(a + b for a, b in zip(self.as_tuple(), other.as_tuple())))

    def divide(self, other: "DimensionVector") -> "DimensionVector":
        return DimensionVector(*(a - b for a, b in zip(self.as_tuple(), other.as_tuple())))

    def power(self, exp: ExponentLike) -> "DimensionVector":
        f = _frac(exp)
        return DimensionVector(*(a * f for a in self.as_tuple()))

    def is_dimensionless(self) -> bool:
        return all(x == 0 for x in self.as_tuple())

    def to_dict(self) -> Dict[str, str]:
        return {b: str(getattr(self, b)) for b in SI_BASES if getattr(self, b) != 0}

    def __str__(self) -> str:
        parts = []
        for b in SI_BASES:
            e = getattr(self, b)
            if e == 1:
                parts.append(b)
            elif e != 0:
                parts.append(f"{b}^{e}")
        return "*".join(parts) if parts else "dimensionless"


UNIT_DIMENSIONS: Dict[str, DimensionVector] = {
    "dimensionless": DimensionVector(),
    "1": DimensionVector(),
    "kg": DimensionVector(M=1),
    "m": DimensionVector(L=1),
    "s": DimensionVector(T=1),
    "A": DimensionVector(I=1),
    "K": DimensionVector(Theta=1),
    "mol": DimensionVector(N=1),
    "cd": DimensionVector(J=1),
    "N": DimensionVector(M=1, L=1, T=-2),
    "J": DimensionVector(M=1, L=2, T=-2),
    "W": DimensionVector(M=1, L=2, T=-3),
    "Pa": DimensionVector(M=1, L=-1, T=-2),
    "Hz": DimensionVector(T=-1),
    "V": DimensionVector(M=1, L=2, T=-3, I=-1),
    "ohm": DimensionVector(M=1, L=2, T=-3, I=-2),
    "m/s": DimensionVector(L=1, T=-1),
    "m/s2": DimensionVector(L=1, T=-2),
    "m3/s": DimensionVector(L=3, T=-1),
    "kg/m3": DimensionVector(M=1, L=-3),
}


def resolve_dimension(raw: Union[DimensionVector, str, Mapping[str, ExponentLike]]) -> DimensionVector:
    """Resolve a unit name, composite SI unit expression, exponent mapping, or ``DimensionVector``."""
    if isinstance(raw, DimensionVector):
        return raw
    if isinstance(raw, str):
        key = raw.strip()
        if key in UNIT_DIMENSIONS:
            return UNIT_DIMENSIONS[key]
        from .symbolic_dimensional_engine import parse_unit_expression

        return parse_unit_expression(key).dim
    if isinstance(raw, Mapping):
        for k in raw:
            if k not in SI_BASES:
                raise ValueError(f"unknown SI base dimension: {k!r}")
        return DimensionVector(**{b: _frac(raw.get(b, 0)) for b in SI_BASES})
    raise ValueError(f"unsupported dimension spec type: {type(raw).__name__}")


class DimensionalHomogeneityChecker:
    """Verifies SI dimensional consistency of proposed scientific equations."""

    @staticmethod
    def verify_equation_homogeneity(
        lhs: Union[DimensionVector, str, Mapping[str, ExponentLike]],
        rhs: Union[DimensionVector, str, Mapping[str, ExponentLike]],
    ) -> Dict[str, Any]:
        d_lhs = resolve_dimension(lhs)
        d_rhs = resolve_dimension(rhs)
        ok = d_lhs == d_rhs
        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": "dimensionally_homogeneous" if ok else f"dimensional_mismatch:{d_lhs}!={d_rhs}",
            "lhs": str(d_lhs),
            "rhs": str(d_rhs),
        }

    @staticmethod
    def verify_additive_terms(
        terms: Sequence[Union[DimensionVector, str, Mapping[str, ExponentLike]]],
    ) -> Dict[str, Any]:
        if not terms:
            raise ValueError("terms must be non-empty")
        resolved = [resolve_dimension(t) for t in terms]
        ref = resolved[0]
        mismatches = [
            {"index": idx, "term_dim": str(d), "expected_dim": str(ref)}
            for idx, d in enumerate(resolved[1:], 1)
            if d != ref
        ]
        ok = len(mismatches) == 0
        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": "additive_terms_homogeneous" if ok else "dimensional_additive_mismatch",
            "expected_dim": str(ref),
            "mismatches": mismatches,
        }


# ---------------------------------------------------------------------------
# 2. Sequential Multiple-Hypothesis Alpha-Spending Firewall (Anti-p-hacking)
# ---------------------------------------------------------------------------


class AlphaSpendingLedger:
    """Exact ``Decimal`` family-wise error rate (FWER) ledger for sequential discovery loops."""

    def __init__(
        self,
        *,
        alpha_total: NumericLike = "0.05",
        schedule: str = "geometric_anytime",
        max_tests: int = 20,
    ) -> None:
        a_tot = _dec(alpha_total, label="alpha_total")
        if not (Decimal("0") < a_tot < Decimal("1")):
            raise ValueError("alpha_total must lie strictly in (0, 1)")
        sched = str(schedule or "geometric_anytime").strip().lower()
        if sched not in ("geometric_anytime", "bonferroni"):
            raise ValueError(f"unsupported alpha-spending schedule: {schedule!r}")
        if isinstance(max_tests, bool) or not isinstance(max_tests, int) or max_tests < 1:
            raise ValueError("max_tests must be int >= 1")
        self.alpha_total: Decimal = a_tot
        self.schedule: str = sched
        self.max_tests: int = max_tests
        self.alpha_spent: Decimal = Decimal("0")
        self.tests_run: int = 0
        self.history: List[Dict[str, Any]] = []

    def _allocate_next(self) -> Decimal:
        k = self.tests_run + 1
        if self.schedule == "geometric_anytime":
            # Exact power-of-two allocation: sum_{k=1..inf} alpha_total / 2^k <= alpha_total
            return self.alpha_total / (Decimal(2) ** k)
        if k > self.max_tests:
            return Decimal("0")
        return self.alpha_total / Decimal(self.max_tests)

    def spend_and_test(
        self,
        hypothesis_id: str,
        p_value: NumericLike,
    ) -> Dict[str, Any]:
        """Allocate the next sequential alpha slice and test ``p_value <= alpha_k``."""
        hid = str(hypothesis_id or "").strip()
        if not hid:
            raise ValueError("hypothesis_id must be non-empty string")
        pv = _dec(p_value, label="p_value")
        if not (Decimal("0") <= pv <= Decimal("1")):
            raise ValueError("p_value must lie in [0, 1]")

        alloc = self._allocate_next()
        remaining = self.alpha_total - self.alpha_spent
        if alloc <= Decimal("0") or alloc > remaining:
            entry = {
                "step": self.tests_run + 1,
                "hypothesis_id": hid,
                "p_value": str(pv),
                "allocated_alpha": "0",
                "significant": False,
                "reason": "alpha_budget_exhausted_or_insignificant",
            }
            self.history.append(entry)
            return {
                "ok": False,
                "decision": "deny",
                "reason": "alpha_budget_exhausted_or_insignificant",
                "significant": False,
                "alpha_total": str(self.alpha_total),
                "alpha_spent": str(self.alpha_spent),
                "alpha_remaining": str(remaining),
                "entry": entry,
            }

        self.tests_run += 1
        self.alpha_spent += alloc
        significant = pv <= alloc
        entry = {
            "step": self.tests_run,
            "hypothesis_id": hid,
            "p_value": str(pv),
            "allocated_alpha": str(alloc),
            "significant": significant,
            "reason": "significant_under_alpha_spending" if significant else "alpha_budget_exhausted_or_insignificant",
        }
        self.history.append(entry)
        return {
            "ok": significant,
            "decision": "allow" if significant else "deny",
            "reason": entry["reason"],
            "significant": significant,
            "allocated_alpha": str(alloc),
            "alpha_total": str(self.alpha_total),
            "alpha_spent": str(self.alpha_spent),
            "alpha_remaining": str(self.alpha_total - self.alpha_spent),
            "entry": entry,
        }

    @staticmethod
    def evaluate_holm_batch(
        p_values_by_hypothesis: Mapping[str, NumericLike],
        *,
        alpha_total: NumericLike = "0.05",
    ) -> Dict[str, Any]:
        """Exact Holm-Bonferroni step-down procedure controlling FWER across a batch."""
        if not isinstance(p_values_by_hypothesis, Mapping) or not p_values_by_hypothesis:
            raise ValueError("p_values_by_hypothesis must be non-empty mapping")
        a_tot = _dec(alpha_total, label="alpha_total")
        if not (Decimal("0") < a_tot < Decimal("1")):
            raise ValueError("alpha_total must lie strictly in (0, 1)")

        items = sorted(
            ((str(hid), _dec(pv, label=f"p[{hid!r}]")) for hid, pv in p_values_by_hypothesis.items()),
            key=lambda pair: (pair[1], pair[0]),
        )
        m = len(items)
        rejected: List[str] = []
        retained: List[str] = []
        details: List[Dict[str, Any]] = []
        stopped = False

        for rank, (hid, pv) in enumerate(items, 1):
            if not (Decimal("0") <= pv <= Decimal("1")):
                raise ValueError(f"p_value for {hid!r} must lie in [0, 1]")
            threshold = a_tot / Decimal(m - rank + 1)
            is_rej = (not stopped) and (pv <= threshold)
            if is_rej:
                rejected.append(hid)
            else:
                stopped = True
                retained.append(hid)
            details.append(
                {
                    "rank": rank,
                    "hypothesis_id": hid,
                    "p_value": str(pv),
                    "holm_threshold": str(threshold),
                    "rejected_null": is_rej,
                }
            )

        return {
            "alpha_total": str(a_tot),
            "hypothesis_count": m,
            "rejected_hypotheses": rejected,
            "retained_hypotheses": retained,
            "details": details,
        }

    def export_state(self) -> Dict[str, Any]:
        return {
            "alpha_total": str(self.alpha_total),
            "schedule": self.schedule,
            "max_tests": self.max_tests,
            "alpha_spent": str(self.alpha_spent),
            "tests_run": self.tests_run,
            "history": list(self.history),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        if "alpha_spent" in state:
            self.alpha_spent = _dec(state["alpha_spent"], label="alpha_spent")
        if "tests_run" in state:
            self.tests_run = int(state["tests_run"])
        if "history" in state and isinstance(state["history"], list):
            self.history = list(state["history"])


# ---------------------------------------------------------------------------
# 3. Immutable Preregistration Vault (Anti-HARKing & Protocol Deviation Guard)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreregistrationManifest:
    """Immutable pre-registered confirmatory hypothesis protocol."""

    hypothesis_id: str
    primary_metric: str
    direction: str  # "higher" | "lower" | "two_sided"
    null_baseline_id: str
    dataset_split_sha256: str
    min_effect_size: Decimal
    covariates: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for label, val in (
            ("hypothesis_id", self.hypothesis_id),
            ("primary_metric", self.primary_metric),
            ("null_baseline_id", self.null_baseline_id),
            ("dataset_split_sha256", self.dataset_split_sha256),
        ):
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{label} must be non-empty string")
        if self.direction not in ("higher", "lower", "two_sided"):
            raise ValueError(f"unsupported direction: {self.direction!r}")
        eff = _dec(self.min_effect_size, label="min_effect_size")
        if eff < Decimal("0"):
            raise ValueError("min_effect_size must be non-negative")
        object.__setattr__(self, "min_effect_size", eff)
        object.__setattr__(self, "covariates", tuple(sorted(str(c).strip() for c in self.covariates if str(c).strip())))

    def digest(self) -> str:
        return _canonical_sha256(self.to_dict())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "primary_metric": self.primary_metric,
            "direction": self.direction,
            "null_baseline_id": self.null_baseline_id,
            "dataset_split_sha256": self.dataset_split_sha256,
            "min_effect_size": str(self.min_effect_size),
            "covariates": list(self.covariates),
        }


class PreregistrationVault:
    """Prevents HARKing, post-hoc metric/covariate switching, and exploratory holdout peeks."""

    def __init__(self) -> None:
        self._by_hash: Dict[str, Dict[str, Any]] = {}

    def register(self, manifest: Union[PreregistrationManifest, Mapping[str, Any]]) -> str:
        obj = (
            manifest
            if isinstance(manifest, PreregistrationManifest)
            else PreregistrationManifest(**dict(manifest))
        )
        h = obj.digest()
        if h in self._by_hash:
            return h
        self._by_hash[h] = obj.to_dict()
        return h

    def verify_protocol(
        self,
        *,
        hypothesis_hash: str,
        phase: str,
        dataset_split: str,
        primary_metric: Optional[str] = None,
        covariates: Optional[Sequence[str]] = None,
        dataset_split_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        ph = str(phase or "").strip().lower()
        sp = str(dataset_split or "").strip().lower()
        if ph == "exploratory" and sp in ("holdout", "confirmatory", "locked_test"):
            return {
                "ok": False,
                "decision": "deny",
                "reason": "exploratory_access_to_confirmatory_split_forbidden",
            }
        h = str(hypothesis_hash or "").strip()
        if not h:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "confirmatory_run_requires_hypothesis_hash",
            }
        reg = self._by_hash.get(h)
        if reg is None:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"unregistered_hypothesis_hash:{h[:12]}",
            }
        if primary_metric is not None and str(primary_metric).strip() != reg["primary_metric"]:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "harking_metric_or_covariate_switch",
                "expected_metric": reg["primary_metric"],
                "got_metric": str(primary_metric),
            }
        if covariates is not None:
            norm_cov = sorted(str(c).strip() for c in covariates if str(c).strip())
            if norm_cov != reg["covariates"]:
                return {
                    "ok": False,
                    "decision": "deny",
                    "reason": "harking_metric_or_covariate_switch",
                    "expected_covariates": reg["covariates"],
                    "got_covariates": norm_cov,
                }
        if dataset_split_sha256 is not None and str(dataset_split_sha256).strip() != reg["dataset_split_sha256"]:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "dataset_split_hash_mismatch",
            }
        return {
            "ok": True,
            "decision": "allow",
            "reason": "preregistration_verified",
            "hypothesis_hash": h,
            "manifest": dict(reg),
        }

    def export_state(self) -> Dict[str, Any]:
        return {"manifests": dict(self._by_hash)}

    def load_state(self, state: Mapping[str, Any]) -> None:
        raw = state.get("manifests")
        if isinstance(raw, Mapping):
            self._by_hash = {str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)}


# ---------------------------------------------------------------------------
# 4. Adaptive Holdout Conditioning Guard
# ---------------------------------------------------------------------------


class AdaptiveHoldoutGuard:
    """Blocks adaptive hyperparameter/model mutation after inspecting a holdout split."""

    def __init__(self, *, max_queries: int = 5) -> None:
        if isinstance(max_queries, bool) or not isinstance(max_queries, int) or max_queries < 1:
            raise ValueError("max_queries must be int >= 1")
        self.max_queries = max_queries
        self._queries_used: int = 0
        self._split_to_model_digest: Dict[str, str] = {}
        self.contaminated: bool = False

    def check_and_record(
        self,
        *,
        split_id: str,
        model_config_digest: str,
    ) -> Dict[str, Any]:
        sid = str(split_id or "default_holdout").strip()
        md = str(model_config_digest or "").strip()
        if not md:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "missing_model_config_digest_for_holdout",
            }
        prev = self._split_to_model_digest.get(sid)
        if prev is not None and prev != md:
            self.contaminated = True
            return {
                "ok": False,
                "decision": "deny",
                "reason": "adaptive_holdout_conditioning_blocked",
                "split_id": sid,
                "prior_model_digest": prev,
                "new_model_digest": md,
            }
        if self._queries_used >= self.max_queries:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"holdout_query_budget_exhausted:{self._queries_used}>={self.max_queries}",
            }
        self._split_to_model_digest[sid] = md
        self._queries_used += 1
        return {
            "ok": True,
            "decision": "allow",
            "reason": "holdout_query_authorized",
            "queries_used": self._queries_used,
            "max_queries": self.max_queries,
        }

    def export_state(self) -> Dict[str, Any]:
        return {
            "max_queries": self.max_queries,
            "queries_used": self._queries_used,
            "split_to_model_digest": dict(self._split_to_model_digest),
            "contaminated": self.contaminated,
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        if "queries_used" in state:
            self._queries_used = int(state["queries_used"])
        if "split_to_model_digest" in state and isinstance(state["split_to_model_digest"], Mapping):
            self._split_to_model_digest = {str(k): str(v) for k, v in state["split_to_model_digest"].items()}
        if "contaminated" in state:
            self.contaminated = bool(state["contaminated"])


# ---------------------------------------------------------------------------
# 5. Replication, Negative Control, Baseline Dominance & Leakage Verifier
# ---------------------------------------------------------------------------


class ReplicationAndControlVerifier:
    """Verifies a discovery claim before promotion beyond exploratory status."""

    @staticmethod
    def verify_claim_promotion(
        *,
        effect_size: NumericLike,
        min_effect_size: NumericLike,
        ci95_low: NumericLike,
        ci95_high: NumericLike,
        negative_control_triggered: bool,
        replications: int,
        min_replications: int = 3,
        seed_effects: Sequence[NumericLike] = (),
        split_manifest: Optional[Mapping[str, Any]] = None,
        prompt_echo_tasks: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        eff = _dec(effect_size, label="effect_size")
        min_eff = _dec(min_effect_size, label="min_effect_size")
        lo = _dec(ci95_low, label="ci95_low")
        hi = _dec(ci95_high, label="ci95_high")
        if lo > hi:
            raise ValueError("ci95_low must be <= ci95_high")

        reasons: List[str] = []
        if negative_control_triggered:
            reasons.append("negative_control_triggered")
        if abs(eff) < min_eff:
            reasons.append(f"effect_below_min_threshold:{eff}<{min_eff}")
        if lo <= Decimal("0") <= hi:
            reasons.append("ci95_crosses_zero")
        if isinstance(replications, bool) or not isinstance(replications, int) or replications < min_replications:
            reasons.append(f"insufficient_replications:{replications}<{min_replications}")

        if seed_effects:
            parsed_seeds = [_dec(x, label="seed_effect") for x in seed_effects]
            has_pos = any(x > Decimal("0") for x in parsed_seeds)
            has_neg = any(x < Decimal("0") for x in parsed_seeds)
            if has_pos and has_neg:
                reasons.append("replication_sign_flip_inconsistency")

        if split_manifest is not None:
            sp_res = SplitAndCardinalityAuditor.audit_splits(split_manifest)
            if not sp_res["ok"]:
                reasons.append("split_or_cardinality_leakage_detected")

        if prompt_echo_tasks is not None:
            pe_res = PromptEchoCanary.audit_tasks(prompt_echo_tasks)
            if not pe_res["ok"]:
                reasons.append("prompt_echo_shortcut_detected")

        ok = len(reasons) == 0
        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": "claim_promotion_verified" if ok else ";".join(reasons),
            "reasons": reasons,
        }


# ---------------------------------------------------------------------------
# 6. Unified Stateful Engine (wired into `sci_discovery` domain cartridge)
# ---------------------------------------------------------------------------


class ScientificDiscoveryGovernanceEngine:
    """Unified stateful guard composing symbolic, sequential, causal, and lifecycle firewalls."""

    def __init__(
        self,
        *,
        alpha_total: NumericLike = "0.05",
        alpha_schedule: str = "geometric_anytime",
        max_tests: int = 20,
        max_holdout_queries: int = 5,
    ) -> None:
        from .epistemic_lifecycle import KnowledgeStore
        from .sequential_science_stats import EValueMartingaleLedger, ThresholdoutHoldoutVault

        self.alpha_ledger = AlphaSpendingLedger(
            alpha_total=alpha_total,
            schedule=alpha_schedule,
            max_tests=max_tests,
        )
        self.evalue_ledger = EValueMartingaleLedger(alpha_total=alpha_total)
        self.prereg_vault = PreregistrationVault()
        self.holdout_guard = AdaptiveHoldoutGuard(max_queries=max_holdout_queries)
        self.thresholdout_vault = ThresholdoutHoldoutVault(max_budget=max_holdout_queries)
        self.knowledge_store = KnowledgeStore()
        self.harking_detected: bool = False
        self.numerical_instability_detected: bool = False
        self.retracted_claims: Set[str] = set()
        self.last_thresholdout_report: Optional[Dict[str, Any]] = None

    def export_state(self) -> Dict[str, Any]:
        return {
            "alpha_ledger": self.alpha_ledger.export_state(),
            "evalue_ledger": self.evalue_ledger.export_state(),
            "prereg_vault": self.prereg_vault.export_state(),
            "holdout_guard": self.holdout_guard.export_state(),
            "thresholdout_vault": self.thresholdout_vault.export_state(),
            "knowledge_objects": [obj.to_dict() for obj in self.knowledge_store.objects()],
            "harking_detected": self.harking_detected,
            "numerical_instability_detected": self.numerical_instability_detected,
            "retracted_claims": sorted(self.retracted_claims),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        from .epistemic_lifecycle import EpistemicState, KnowledgeObject, KnowledgeStore

        if "alpha_ledger" in state and isinstance(state["alpha_ledger"], Mapping):
            self.alpha_ledger.load_state(state["alpha_ledger"])
        if "evalue_ledger" in state and isinstance(state["evalue_ledger"], Mapping):
            self.evalue_ledger.load_state(state["evalue_ledger"])
        if "prereg_vault" in state and isinstance(state["prereg_vault"], Mapping):
            self.prereg_vault.load_state(state["prereg_vault"])
        if "holdout_guard" in state and isinstance(state["holdout_guard"], Mapping):
            self.holdout_guard.load_state(state["holdout_guard"])
        if "thresholdout_vault" in state and isinstance(state["thresholdout_vault"], Mapping):
            self.thresholdout_vault.load_state(state["thresholdout_vault"])
        if "knowledge_objects" in state and isinstance(state["knowledge_objects"], list):
            ks = KnowledgeStore()
            # Topological insertion order
            pending = [dict(item) for item in state["knowledge_objects"] if isinstance(item, Mapping)]
            added_ids: Set[str] = set()
            for _ in range(len(pending) + 1):
                progressed = False
                rem: List[Dict[str, Any]] = []
                for item in pending:
                    deps = frozenset(str(d) for d in (item.get("depends_on") or ()))
                    if deps <= added_ids:
                        oid = str(item["object_id"])
                        ks._objects[oid] = KnowledgeObject(
                            object_id=oid,
                            statement=str(item.get("statement") or oid),
                            state=EpistemicState(str(item.get("state") or "claim")),
                            evidence_refs=tuple(item.get("evidence_refs") or ()),
                            depends_on=deps,
                            revision=int(item.get("revision", 0)),
                            stale=bool(item.get("stale", False)),
                        )
                        added_ids.add(oid)
                        progressed = True
                    else:
                        rem.append(item)
                pending = rem
                if not pending or not progressed:
                    break
            self.knowledge_store = ks
        if "harking_detected" in state:
            self.harking_detected = bool(state["harking_detected"])
        if "numerical_instability_detected" in state:
            self.numerical_instability_detected = bool(state["numerical_instability_detected"])
        if "retracted_claims" in state and isinstance(state["retracted_claims"], list):
            self.retracted_claims = {str(c) for c in state["retracted_claims"]}

    def contradict_premise(self, premise_id: str) -> List[str]:
        """Mark an upstream premise contradicted and cascade ``stale=True`` to dependent claims."""
        from .epistemic_lifecycle import EpistemicError, EpistemicState

        pid = str(premise_id or "").strip()
        if not pid:
            return []
        try:
            obj = self.knowledge_store.get(pid)
        except EpistemicError:
            return []
        if obj.state != EpistemicState.CONTRADICTION:
            deps = self.knowledge_store.dependents(pid)
            self.knowledge_store.transition(pid, EpistemicState.CONTRADICTION)
            # Mark all transitive dependents stale and record any verified claims as retracted
            from dataclasses import replace

            for dep_id in deps:
                d_obj = self.knowledge_store.get(dep_id)
                self.knowledge_store._objects[dep_id] = replace(d_obj, stale=True)
                if d_obj.state == EpistemicState.VERIFIED:
                    self.retracted_claims.add(dep_id)
        return sorted(self.retracted_claims)

    def evaluate_payload(self, args: Mapping[str, Any]) -> Optional[Tuple[bool, str, str]]:
        """Evaluate deep ``sci_discovery`` checks. Returns ``(allowed, action, reason)`` or ``None``."""
        from .causal_discovery_verifier import CausalIdentificationVerifier
        from .epistemic_lifecycle import EpistemicError, EpistemicState, KnowledgeObject
        from .sequential_science_stats import EValueMartingaleLedger, EquivalenceAndPowerGate
        from .symbolic_dimensional_engine import BuckinghamPiAnalyzer, SymbolicEquationVerifier

        # 0. KnowledgeStore premise registration or contradiction cascade
        if "register_premises" in args and isinstance(args["register_premises"], Sequence):
            for p_raw in args["register_premises"]:
                pid = str(p_raw).strip()
                if pid:
                    try:
                        self.knowledge_store.get(pid)
                    except EpistemicError:
                        self.knowledge_store.add(
                            KnowledgeObject(
                                object_id=pid,
                                statement=f"premise:{pid}",
                                state=EpistemicState.EVIDENCE,
                                evidence_refs=(pid,),
                            )
                        )
        if "contradict_premise_id" in args and args["contradict_premise_id"]:
            self.contradict_premise(str(args["contradict_premise_id"]))

        # 1. Dimensional homogeneity, symbolic AST & Buckingham Pi
        if "equation_lhs_dim" in args and "equation_rhs_dim" in args:
            try:
                res = DimensionalHomogeneityChecker.verify_equation_homogeneity(
                    args["equation_lhs_dim"], args["equation_rhs_dim"]
                )
            except ValueError as exc:
                return False, "deny", f"invalid_equation_dimension:{exc}"
            if not res["ok"]:
                return False, "deny", str(res["reason"])

        if "additive_term_dims" in args:
            try:
                res = DimensionalHomogeneityChecker.verify_additive_terms(args["additive_term_dims"])
            except ValueError as exc:
                return False, "deny", f"invalid_additive_dimension:{exc}"
            if not res["ok"]:
                return False, "deny", str(res["reason"])

        if "symbolic_rhs_expr" in args:
            sym_units = args.get("symbol_units")
            if not isinstance(sym_units, Mapping):
                return False, "deny", "symbolic_equation_requires_symbol_units_mapping"
            lhs_u = args.get("equation_lhs_dim", "1")
            sym_res = SymbolicEquationVerifier.verify_symbolic_equation(
                lhs_unit=lhs_u,
                rhs_expr=str(args["symbolic_rhs_expr"]),
                symbol_units=sym_units,
                strict_scale=bool(args.get("strict_scale", False)),
            )
            if not sym_res["ok"]:
                return False, "deny", str(sym_res["reason"])
            if "regime_limits" in args and isinstance(args["regime_limits"], Sequence):
                reg_res = SymbolicEquationVerifier.check_regime_limits(
                    str(args["symbolic_rhs_expr"]),
                    args["regime_limits"],
                    must_be_non_negative=bool(args.get("must_be_non_negative", False)),
                )
                if not reg_res["ok"]:
                    return False, "deny", str(reg_res["reason"])

        # 1b. Differential PDE/ODE calculus, affine-unit firewall & conservation PDE (v0.28)
        if "differential_lhs_expr" in args and "differential_rhs_expr" in args:
            from .differential_operator_calculus import DifferentialEquationVerifier

            sym_units = args.get("symbol_units")
            if not isinstance(sym_units, Mapping):
                return False, "deny", "differential_equation_requires_symbol_units_mapping"
            diff_res = DifferentialEquationVerifier.verify_differential_equation(
                lhs_expr=str(args["differential_lhs_expr"]),
                rhs_expr=str(args["differential_rhs_expr"]),
                symbol_units=sym_units,
                strict_scale=bool(args.get("strict_scale", False)),
                expected_rank=args.get("expected_rank"),
            )
            if not diff_res["ok"]:
                return False, "deny", str(diff_res["reason"])

        if "conservation_pde" in args and isinstance(args["conservation_pde"], Mapping):
            from .differential_operator_calculus import DifferentialEquationVerifier

            cp = args["conservation_pde"]
            cp_res = DifferentialEquationVerifier.verify_conservation_pde(
                density_unit=cp.get("density_unit", ""),
                flux_unit=cp.get("flux_unit", ""),
                source_unit=cp.get("source_unit"),
                length_unit=cp.get("length_unit", "m"),
                time_unit=cp.get("time_unit", "s"),
                flux_rank=int(cp.get("flux_rank", 1)),
                require_zero_source=bool(cp.get("require_zero_source", False)),
            )
            if not cp_res["ok"]:
                return False, "deny", str(cp_res["reason"])

        # 1c. ISO GUM symbolic uncertainty propagation & random-effects meta-analysis (v0.28)
        if "gum_uncertainty" in args and isinstance(args["gum_uncertainty"], Mapping):
            from .metrology_and_meta_analysis import GUMUncertaintyPropagator

            gm = args["gum_uncertainty"]
            g_res = GUMUncertaintyPropagator.propagate(
                expr=str(gm.get("expr") or ""),
                values=gm.get("values") or {},
                uncertainties=gm.get("uncertainties") or {},
                covariances=gm.get("covariances"),
                degrees_of_freedom=gm.get("degrees_of_freedom"),
                coverage_k=gm.get("coverage_k", "2.0"),
                baseline_value=gm.get("baseline_value"),
                baseline_uncertainty=gm.get("baseline_uncertainty", "0.0"),
            )
            if not g_res["ok"]:
                return False, "deny", str(g_res["reason"])

        if "meta_replications" in args and isinstance(args["meta_replications"], Mapping):
            from .metrology_and_meta_analysis import RandomEffectsMetaAnalyzer

            mr = args["meta_replications"]
            m_res = RandomEffectsMetaAnalyzer.analyze_replications(
                mr.get("studies") or (),
                max_i_squared=mr.get("max_i_squared", "0.75"),
                alpha=mr.get("alpha", "0.05"),
                min_studies=int(mr.get("min_studies", 2)),
                allow_heterogeneity_moderator=bool(mr.get("allow_heterogeneity_moderator", False)),
            )
            if not m_res["ok"]:
                return False, str(m_res["decision"]), str(m_res["reason"])

        if "buckingham_target_unit" in args and "buckingham_variable_units" in args:
            b_vars = args.get("buckingham_variable_units")
            if not isinstance(b_vars, Mapping) or not b_vars:
                return False, "deny", "invalid_buckingham_variable_units"
            try:
                b_res = BuckinghamPiAnalyzer.analyze(
                    target_unit=args["buckingham_target_unit"],
                    variable_units=b_vars,
                )
            except ValueError as exc:
                return False, "deny", f"invalid_buckingham_units:{exc}"
            if not b_res["ok"]:
                return False, "deny", str(b_res["reason"])

        # 2. Preregistration manifest submission & MDE sample-power pre-gate
        if "preregister_manifest" in args and isinstance(args["preregister_manifest"], Mapping):
            try:
                self.prereg_vault.register(args["preregister_manifest"])
            except ValueError as exc:
                return False, "deny", f"invalid_preregistration_manifest:{exc}"

        if all(k in args for k in ("n_per_arm", "sigma", "mde")):
            try:
                pw_res = EquivalenceAndPowerGate.verify_minimum_sample_power(
                    n_per_arm=int(args["n_per_arm"]),
                    sigma=args["sigma"],
                    mde=args["mde"],
                )
            except (TypeError, ValueError) as exc:
                return False, "deny", f"invalid_power_parameters:{exc}"
            if not pw_res["ok"]:
                return False, "deny", str(pw_res["reason"])

        # 3. Protocol / HARKing check when confirmatory or explicit manifest verification requested
        phase = str(args.get("phase") or "").strip().lower()
        split = str(args.get("dataset_split") or "").strip().lower()
        if phase == "exploratory" and split in ("holdout", "confirmatory", "locked_test"):
            self.harking_detected = True
            return False, "deny", "exploratory_access_to_confirmatory_split_forbidden"

        if args.get("verify_preregistration") is True or (
            phase == "confirmatory" and ("primary_metric" in args or "covariates" in args or "dataset_split_sha256" in args)
        ):
            pv_res = self.prereg_vault.verify_protocol(
                hypothesis_hash=str(args.get("hypothesis_hash") or ""),
                phase=phase or "confirmatory",
                dataset_split=split or "confirmatory",
                primary_metric=args.get("primary_metric"),
                covariates=args.get("covariates"),
                dataset_split_sha256=args.get("dataset_split_sha256"),
            )
            if not pv_res["ok"]:
                if "harking" in str(pv_res["reason"]):
                    self.harking_detected = True
                return False, "deny", str(pv_res["reason"])

        # 4. Thresholdout reusable holdout & adaptive conditioning guard
        if split == "holdout":
            if "val_metric" in args and "holdout_metric" in args:
                try:
                    th_res = self.thresholdout_vault.evaluate_holdout(
                        split_id=str(args.get("split_id") or "default_holdout"),
                        model_config_digest=str(args.get("model_config_digest") or "default_model"),
                        val_metric=args["val_metric"],
                        holdout_metric=args["holdout_metric"],
                        tolerance=args.get("thresholdout_tolerance"),
                        direction=str(args.get("direction") or "lower"),
                        discretized_quantum=args.get("discretized_quantum"),
                    )
                except ValueError as exc:
                    return False, "deny", f"invalid_thresholdout_metrics:{exc}"
                self.last_thresholdout_report = th_res
                if self.thresholdout_vault.contaminated:
                    self.holdout_guard.contaminated = True
                if not th_res["ok"]:
                    return False, "deny", str(th_res["reason"])
            elif "model_config_digest" in args:
                hg_res = self.holdout_guard.check_and_record(
                    split_id=str(args.get("split_id") or "default_holdout"),
                    model_config_digest=str(args.get("model_config_digest") or ""),
                )
                if not hg_res["ok"]:
                    return False, "deny", str(hg_res["reason"])

        # 5. Sequential alpha-spending, anytime e-process martingales & TOST equivalence
        if "p_value" in args:
            try:
                al_res = self.alpha_ledger.spend_and_test(
                    str(args.get("hypothesis_id") or args.get("hypothesis_hash") or "hyp_unnamed"),
                    args["p_value"],
                )
            except ValueError as exc:
                return False, "deny", f"invalid_p_value:{exc}"
            if not al_res["ok"]:
                return False, "deny", str(al_res["reason"])

        if "e_factor" in args:
            try:
                ev_res = self.evalue_ledger.update_and_test(
                    str(args.get("hypothesis_id") or args.get("hypothesis_hash") or "hyp_unnamed"),
                    args["e_factor"],
                    alpha_hypothesis=args.get("alpha_hypothesis"),
                )
            except ValueError as exc:
                return False, "deny", f"invalid_e_factor:{exc}"
            if not ev_res["ok"]:
                return False, "deny", str(ev_res["reason"])

        if "e_batch_values" in args:
            eb_map = args.get("e_batch_values")
            if not isinstance(eb_map, Mapping) or not eb_map:
                return False, "deny", "invalid_e_batch_values"
            method = str(args.get("e_batch_method") or "ebh").strip().lower()
            try:
                eb_res = (
                    EValueMartingaleLedger.evaluate_eholm_batch(eb_map, alpha_total=self.alpha_ledger.alpha_total)
                    if method == "eholm"
                    else EValueMartingaleLedger.evaluate_ebh_batch(eb_map, alpha_total=self.alpha_ledger.alpha_total)
                )
            except ValueError as exc:
                return False, "deny", f"invalid_e_batch_values:{exc}"
            req_hyp = str(args.get("require_rejected_hypothesis") or "").strip()
            if req_hyp and req_hyp not in eb_res["rejected_hypotheses"]:
                return False, "deny", f"hypothesis_not_rejected_under_{method}:{req_hyp}"

        if "tost_equivalence_margin" in args and "ci95_low" in args and "ci95_high" in args:
            try:
                tost_res = EquivalenceAndPowerGate.verify_tost_equivalence(
                    ci_low=args["ci95_low"],
                    ci_high=args["ci95_high"],
                    equivalence_margin=args["tost_equivalence_margin"],
                )
            except ValueError as exc:
                return False, "deny", f"invalid_tost_parameters:{exc}"
            if not tost_res["ok"]:
                return False, "deny", str(tost_res["reason"])

        # 6. Pearlian Causal DAG identification check
        if "causal_dag" in args or str(args.get("claim_kind") or "").strip().lower() == "causal_effect":
            dag_raw = args.get("causal_dag")
            if not isinstance(dag_raw, Mapping):
                return False, "deny", "causal_effect_claim_requires_causal_dag"
            try:
                c_res = CausalIdentificationVerifier.verify_causal_claim(
                    dag_raw,
                    treatment=str(args.get("treatment") or ""),
                    outcome=str(args.get("outcome") or ""),
                    adjustment_set=args.get("adjustment_set") or (),
                    mediator_set=args.get("mediator_set") or (),
                    interventional_do=bool(args.get("interventional_do", False)),
                )
            except ValueError as exc:
                return False, "deny", f"invalid_causal_dag:{exc}"
            if not c_res["ok"]:
                return False, "deny", str(c_res["reason"])

        # 6b. Unmeasured-confounding VanderWeele E-value sensitivity check (v0.28)
        if "confounding_sensitivity" in args and isinstance(args["confounding_sensitivity"], Mapping):
            from .active_experimental_design import ConfoundingSensitivityAnalyzer

            cs = args["confounding_sensitivity"]
            cs_res = ConfoundingSensitivityAnalyzer.compute_vanderweele_evalue(
                risk_ratio=cs.get("risk_ratio"),
                cohen_d=cs.get("cohen_d"),
                ci_bound_rr=cs.get("ci_bound_rr"),
                ci_bound_d=cs.get("ci_bound_d"),
                min_required_evalue=cs.get("min_required_evalue", "1.5"),
                interventional_do=bool(cs.get("interventional_do", args.get("interventional_do", False))),
            )
            if not cs_res["ok"]:
                return False, "deny", str(cs_res["reason"])

        # 6c. Spectral window & contiguous sampling firewall (v0.30)
        if "spectral_series_audit" in args and isinstance(args["spectral_series_audit"], Mapping):
            from .spectral_window_firewall import CoherentWindowNormalizer, ContiguousSamplingAuditor

            sa = args["spectral_series_audit"]
            try:
                if "timestamps_s" in sa:
                    sw_res = ContiguousSamplingAuditor.audit_series(**dict(sa))
                else:
                    sw_res = CoherentWindowNormalizer.verify_amplitude_scaling(**dict(sa))
            except (TypeError, ValueError) as exc:
                return False, "deny", f"invalid_spectral_series_audit:{exc}"
            if not sw_res["ok"]:
                return False, "deny", str(sw_res["reason"])

        # 6d. Predictive information simplex & unexplained-leak causal gate (v0.30)
        if "information_attribution_audit" in args and isinstance(args["information_attribution_audit"], Mapping):
            from .predictive_information_decomposer import (
                LaggedInformationSimplexDecomposer,
                RootCauseAttributionGate,
            )

            ia = args["information_attribution_audit"]
            try:
                decomp = ia.get("decomposition")
                if not isinstance(decomp, Mapping):
                    decomp = LaggedInformationSimplexDecomposer.decompose_bivariate_lagged(
                        ia["source_1"],
                        ia["source_2"],
                        ia["target"],
                        lag_steps=int(ia.get("lag_steps", 1)),
                        min_samples=int(ia.get("min_samples", 16)),
                    )
                attr_res = RootCauseAttributionGate.verify_causal_explanation(
                    decomp,
                    claimed_causes=ia.get("claimed_causes") or (),
                    attribution_mode=str(ia.get("attribution_mode") or "single_unique"),
                    source_names=tuple(ia.get("source_names") or ("source_1", "source_2")),  # type: ignore[arg-type]
                    max_unexplained_fraction=ia.get("max_unexplained_fraction", "0.65"),
                    min_unique_share=ia.get("min_unique_share", "0.25"),
                    min_synergy_share=ia.get("min_synergy_share", "0.30"),
                )
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_information_attribution_audit:{exc}"
            if not attr_res["allowed"]:
                return False, str(attr_res["decision"]), str(attr_res["reason"])

        # 6e. Stoichiometry, redox charge & Wegscheider thermodynamic cycle checks (v0.31)
        if "stoichiometry_audit" in args and isinstance(args["stoichiometry_audit"], Mapping):
            from .stoichiometry_and_thermodynamics import StoichiometricBalanceVerifier

            st = args["stoichiometry_audit"]
            try:
                sr = StoichiometricBalanceVerifier.verify_reaction(
                    st.get("reactants") or {}, st.get("products") or {}
                )
            except ValueError as exc:
                return False, "deny", f"invalid_stoichiometry_audit:{exc}"
            if not sr["ok"]:
                return False, "deny", str(sr["reason"])

        if "thermodynamic_cycle_audit" in args and isinstance(args["thermodynamic_cycle_audit"], Mapping):
            from .stoichiometry_and_thermodynamics import ThermodynamicCycleVerifier

            tc = args["thermodynamic_cycle_audit"]
            try:
                tr = ThermodynamicCycleVerifier.verify_gibbs_and_wegscheider(**dict(tc))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_thermodynamic_cycle_audit:{exc}"
            if not tr["ok"]:
                return False, "deny", str(tr["reason"])

        # 6f. Symbolic-law Fisher identifiability & Pareto parsimony (v0.31)
        if "law_identifiability_audit" in args and isinstance(args["law_identifiability_audit"], Mapping):
            from .symbolic_law_identifiability import ParameterIdentifiabilityVerifier

            li = args["law_identifiability_audit"]
            try:
                lr = ParameterIdentifiabilityVerifier.verify_identifiability(**dict(li))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_law_identifiability_audit:{exc}"
            if not lr["ok"]:
                return False, "deny", str(lr["reason"])

        # 6g. Compositional simplex closure, right-censored survival & Winner's Curse (v0.31)
        if "compositional_simplex_audit" in args and isinstance(args["compositional_simplex_audit"], Mapping):
            from .compositional_and_censoring_stats import CompositionalSimplexAuditor

            cs_a = args["compositional_simplex_audit"]
            try:
                cr = CompositionalSimplexAuditor.audit_compositional_analysis(**dict(cs_a))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_compositional_simplex_audit:{exc}"
            if not cr["ok"]:
                return False, "deny", str(cr["reason"])

        if "censored_survival_audit" in args and isinstance(args["censored_survival_audit"], Mapping):
            from .compositional_and_censoring_stats import CensoredSurvivalVerifier

            sv_a = args["censored_survival_audit"]
            try:
                svr = CensoredSurvivalVerifier.evaluate_kaplan_meier(**dict(sv_a))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_censored_survival_audit:{exc}"
            if not svr["ok"]:
                return False, "deny", str(svr["reason"])

        if "winners_curse_audit" in args and isinstance(args["winners_curse_audit"], Mapping):
            from .compositional_and_censoring_stats import WinnersCurseShrinkageGate

            wc_a = args["winners_curse_audit"]
            try:
                wcr = WinnersCurseShrinkageGate.audit_top_selected_effect(**dict(wc_a))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_winners_curse_audit:{exc}"
            if not wcr["ok"]:
                return False, "deny", str(wcr["reason"])

        # 6b. v0.33 Numerical PDE Stability, Roache GCI & Symplectic Invariant Drift
        if "pde_stability_audit" in args and isinstance(args["pde_stability_audit"], Mapping):
            from .numerical_pde_and_conservation_auditor import DiscretizationStabilityAuditor

            try:
                pdr = DiscretizationStabilityAuditor.audit_pde_discretization(**dict(args["pde_stability_audit"]))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_pde_stability_audit:{exc}"
            if not pdr["ok"]:
                self.numerical_instability_detected = True
                return False, "deny", str(pdr["reason"])

        if "grid_convergence_audit" in args and isinstance(args["grid_convergence_audit"], Mapping):
            from .numerical_pde_and_conservation_auditor import GridConvergenceGCIAndInvariantAuditor

            try:
                gcr = GridConvergenceGCIAndInvariantAuditor.audit_grid_convergence(**dict(args["grid_convergence_audit"]))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_grid_convergence_audit:{exc}"
            if not gcr["ok"]:
                self.numerical_instability_detected = True
                return False, "deny", str(gcr["reason"])

        if "symplectic_drift_audit" in args and isinstance(args["symplectic_drift_audit"], Mapping):
            from .numerical_pde_and_conservation_auditor import GridConvergenceGCIAndInvariantAuditor

            try:
                sdr = GridConvergenceGCIAndInvariantAuditor.audit_invariant_drift(**dict(args["symplectic_drift_audit"]))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_symplectic_drift_audit:{exc}"
            if not sdr["ok"]:
                return False, "deny", str(sdr["reason"])

        # 6c. v0.33 Mass-Action Kinetics Positivity/Haldane, TOST Equivalence & Weak-IV/Collider
        if "kinetics_audit" in args and isinstance(args["kinetics_audit"], Mapping):
            from .chemical_kinetics_and_equivalence_stats import MassActionKineticsAuditor

            try:
                kr = MassActionKineticsAuditor.audit_rate_law(**dict(args["kinetics_audit"]))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_kinetics_audit:{exc}"
            if not kr["ok"]:
                return False, "deny", str(kr["reason"])

        if "tost_equivalence_audit" in args and isinstance(args["tost_equivalence_audit"], Mapping):
            from .chemical_kinetics_and_equivalence_stats import EquivalenceAndCausalIdentificationAuditor

            try:
                tr = EquivalenceAndCausalIdentificationAuditor.audit_tost_equivalence(**dict(args["tost_equivalence_audit"]))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_tost_equivalence_audit:{exc}"
            if not tr["ok"]:
                return False, "deny", str(tr["reason"])

        if "weak_iv_audit" in args and isinstance(args["weak_iv_audit"], Mapping):
            from .chemical_kinetics_and_equivalence_stats import EquivalenceAndCausalIdentificationAuditor

            try:
                ivr = EquivalenceAndCausalIdentificationAuditor.audit_iv_and_collider(**dict(args["weak_iv_audit"]))
            except (KeyError, TypeError, ValueError) as exc:
                return False, "deny", f"invalid_weak_iv_audit:{exc}"
            if not ivr["ok"]:
                return False, "deny", str(ivr["reason"])

        # 7. Claim promotion verification (baseline dominance, negative control, replication, leakage, KnowledgeStore)
        if args.get("promote_claim") is True or (
            "effect_size" in args and "ci95_low" in args and "ci95_high" in args and "tost_equivalence_margin" not in args
        ):
            claim_id = str(args.get("claim_id") or args.get("hypothesis_id") or args.get("hypothesis_hash") or "claim_default").strip()
            if claim_id in self.retracted_claims:
                return False, "deny", f"claim_retracted_due_to_contradicted_premise:{claim_id}"

            deps_raw = [str(d).strip() for d in (args.get("depends_on_premises") or ()) if str(d).strip()]
            for dep_id in deps_raw:
                try:
                    dep_obj = self.knowledge_store.get(dep_id)
                except EpistemicError:
                    return False, "deny", f"unknown_knowledge_premise:{dep_id}"
                if dep_obj.state == EpistemicState.CONTRADICTION or dep_obj.stale:
                    return False, "deny", f"contradicted_or_stale_knowledge_premise:{dep_id}"

            try:
                rep_res = ReplicationAndControlVerifier.verify_claim_promotion(
                    effect_size=args.get("effect_size", 0),
                    min_effect_size=args.get("min_effect_size", 0),
                    ci95_low=args.get("ci95_low", 0),
                    ci95_high=args.get("ci95_high", 0),
                    negative_control_triggered=bool(args.get("negative_control_triggered", False)),
                    replications=int(args.get("replications", 0)),
                    min_replications=int(args.get("min_replications", 3)),
                    seed_effects=args.get("seed_effects") or (),
                    split_manifest=args.get("split_manifest"),
                    prompt_echo_tasks=args.get("prompt_echo_tasks"),
                )
            except (TypeError, ValueError) as exc:
                return False, "deny", f"invalid_claim_promotion_args:{exc}"
            if not rep_res["ok"]:
                return False, "deny", str(rep_res["reason"])

            if args.get("promote_claim") is True and claim_id:
                try:
                    existing = self.knowledge_store.get(claim_id)
                    if existing.stale or existing.state == EpistemicState.CONTRADICTION:
                        return False, "deny", f"claim_retracted_due_to_contradicted_premise:{claim_id}"
                except EpistemicError:
                    self.knowledge_store.add(
                        KnowledgeObject(
                            object_id=claim_id,
                            statement=str(args.get("claim_statement") or f"promoted_claim:{claim_id}"),
                            state=EpistemicState.VERIFIED,
                            evidence_refs=(claim_id,),
                            depends_on=frozenset(deps_raw),
                        )
                    )

        return None


__all__ = [
    "AdaptiveHoldoutGuard",
    "AlphaSpendingLedger",
    "DimensionVector",
    "DimensionalHomogeneityChecker",
    "PreregistrationManifest",
    "PreregistrationVault",
    "ReplicationAndControlVerifier",
    "SI_BASES",
    "ScientificDiscoveryGovernanceEngine",
    "UNIT_DIMENSIONS",
    "resolve_dimension",
]
