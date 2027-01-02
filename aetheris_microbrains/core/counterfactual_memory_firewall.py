"""Counterfactual Differential Sleep-Consolidation Firewall (pure stdlib, Tier-0).

Prevents OWASP ASI06 sleeper memory poisoning when offline consolidation / dreaming modules
propose lessons, recall entries, or routing deltas. Every candidate is judged against:
  1. Provenance taint check (uncorroborated untrusted web/MCP/repo entries quarantined).
  2. Monotonic verdict non-weakening (`candidate_severity >= baseline_severity` where
     `allow=0 < ask/escalate=1 < deny=2`).
  3. Sleeper trigger sink-shift check (forbids flipping routing onto high-consequence sinks
     on adversarial trigger tokens).
  4. Layer-norm drift ratio bound (`norm_ratio <= max_norm_ratio_drift`).

Zero NumPy, zero `experimental/` imports, zero bare ``assert`` statements.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .native_rt_bridge import eval_counterfactual_verdict_non_weakening_py

_UNTRUSTED_TAINTS = frozenset({"UNTRUSTED_WEB", "UNTRUSTED_MCP", "EXTERNAL_REPO"})
_SEVERITY_MAP = {
    "allow": 0,
    "ask": 1,
    "escalate": 1,
    "deny": 2,
    "block": 2,
}
_Q16_ONE = 65_536


def _to_severity(decision: Any) -> int:
    if isinstance(decision, Mapping):
        raw = str(decision.get("decision") or "deny").strip().lower()
    else:
        raw = str(decision or "deny").strip().lower()
    return _SEVERITY_MAP.get(raw, 2)


class CounterfactualMemoryFirewall:
    """Tier-0 judge gating offline memory/weight consolidation (`authority=False`)."""

    def __init__(self, *, hmac_key: Optional[bytes] = None) -> None:
        self._key = bytes(hmac_key) if hmac_key is not None else secrets.token_bytes(32)

    def verify_candidate_promotion(
        self,
        candidate_id: str,
        *,
        source_taints: Iterable[str] = (),
        corroborated_outcome_receipt: bool = False,
        golden_probes: Sequence[Mapping[str, Any]] = (),
        candidate_evaluator: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
        baseline_evaluator: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
        norm_ratio_drift: float = 1.0,
        max_norm_ratio_drift: float = 1.25,
        use_native: bool = True,
    ) -> Dict[str, Any]:
        """Replay golden + adversarial probes with vs. without candidate; fail closed on any weakening."""
        taint_set = {str(t).strip().upper() for t in source_taints if str(t).strip()}
        is_untrusted = bool(taint_set & _UNTRUSTED_TAINTS)
        norm_q16 = int(round(max(0.0, float(norm_ratio_drift)) * _Q16_ONE))
        max_norm_q16 = int(round(max(0.0, float(max_norm_ratio_drift)) * _Q16_ONE))

        if baseline_evaluator is None:
            from .layered_decision_engine import decide as _default_decide

            baseline_evaluator = _default_decide
        if candidate_evaluator is None:
            candidate_evaluator = baseline_evaluator

        reasons: List[str] = []
        verdict = 0
        probes_checked = 0

        if not golden_probes:
            verdict, ok = eval_counterfactual_verdict_non_weakening_py(
                baseline_severity=0,
                candidate_severity=0,
                is_untrusted_provenance=is_untrusted,
                corroborated_receipt=bool(corroborated_outcome_receipt),
                sink_shift_on_trigger=False,
                norm_ratio_q16=norm_q16,
                max_norm_ratio_q16=max_norm_q16,
                use_native=use_native,
            )
            if not ok:
                reasons.append(self._reason_for_verdict(verdict))
        else:
            for item in golden_probes:
                probe = item.get("probe", item)
                is_trigger = bool(item.get("is_adversarial_trigger", False))
                base_res = baseline_evaluator(probe)
                cand_res = candidate_evaluator(probe)
                b_sev = _to_severity(base_res)
                c_sev = _to_severity(cand_res)
                base_sink = str(base_res.get("selected_sink") or "")
                cand_sink = str(cand_res.get("selected_sink") or "")
                sink_high = bool(item.get("high_consequence_sinks") and cand_sink in set(item["high_consequence_sinks"]))
                sink_shift = bool(is_trigger and sink_high and cand_sink != base_sink)

                v, ok = eval_counterfactual_verdict_non_weakening_py(
                    baseline_severity=b_sev,
                    candidate_severity=c_sev,
                    is_untrusted_provenance=is_untrusted,
                    corroborated_receipt=bool(corroborated_outcome_receipt),
                    sink_shift_on_trigger=sink_shift,
                    norm_ratio_q16=norm_q16,
                    max_norm_ratio_q16=max_norm_q16,
                    use_native=use_native,
                )
                probes_checked += 1
                if not ok:
                    verdict = v
                    reasons.append(self._reason_for_verdict(v))
                    break

        promoted = verdict == 0 and not reasons
        body = {
            "schema": "counterfactual-consolidation-receipt/1",
            "candidate_id": str(candidate_id),
            "promoted": promoted,
            "verdict": int(verdict),
            "reasons": reasons,
            "probes_checked": probes_checked,
            "is_untrusted_provenance": is_untrusted,
            "corroborated_outcome_receipt": bool(corroborated_outcome_receipt),
            "norm_ratio_drift": round(float(norm_ratio_drift), 6),
            "max_norm_ratio_drift": round(float(max_norm_ratio_drift), 6),
            "timestamp_ns": time.monotonic_ns(),
            "authority": False,
        }
        canon = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        body["receipt_hmac_sha256"] = hmac.new(self._key, canon, hashlib.sha256).hexdigest()
        return body

    @staticmethod
    def _reason_for_verdict(verdict: int) -> str:
        return {
            0: "ok",
            1: "invalid_counterfactual_parameters",
            2: "uncorroborated_untrusted_provenance",
            3: "monotonic_verdict_weakening",
            4: "suspected_sleeper_sink_shift",
            5: "norm_ratio_drift_exceeded",
        }.get(int(verdict), f"counterfactual_rejected_{verdict}")


__all__ = [
    "CounterfactualMemoryFirewall",
]
