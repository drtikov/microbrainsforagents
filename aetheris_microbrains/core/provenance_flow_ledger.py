"""Fine-Grained Provenance-DAG IFC & Quantitative Rényi/(ε, δ) Privacy Ledger (pure stdlib).

Zero external dependencies, zero bare ``assert`` statements (all invariants remain
active under ``python -O``). Refines coarse session-wide taint sets with:

  1. :class:`ProvenanceNode` & :class:`ProvenanceFlowGraph`:
     Tracks artifact-level taint lineage. Explicit clean ``input_node_ids`` bypass
     unrelated session taint ("eliminating taint explosion"), while omitted/ambiguous
     lineage fails closed to ``uncheckpointed_taints``.
  2. :class:`PrivacyLeakageLedger`:
     Additive Rényi Differential Privacy (RDP) composition across standard orders
     ``(2, 4, 8, 16, 32, 64)`` converted to tight ``(epsilon, delta)`` bounds,
     atomically blocking queries before exceeding ``max_epsilon``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple
import uuid

from .ifc_journal import (
    SENSITIVE_DATA_TAINTS,
    TAINT_HOLDOUT_RAW,
    TAINT_PII_READ,
    TAINT_SECRET_READ,
    UNTRUSTED_INPUT_TAINTS,
    VALID_TAINT_LABELS,
)

RDP_ORDERS: Tuple[float, ...] = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProvenanceNode:
    """Immutable artifact node in the fine-grained information-flow DAG."""

    node_id: str
    source_kind: str
    taint_labels: FrozenSet[str]
    parent_ids: Tuple[str, ...]
    content_sha256: str
    created_at_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "source_kind": self.source_kind,
            "taint_labels": sorted(self.taint_labels),
            "parent_ids": list(self.parent_ids),
            "content_sha256": self.content_sha256,
            "created_at_s": self.created_at_s,
        }


class ProvenanceFlowGraph:
    """Artifact-level IFC DAG eliminating unrelated-branch taint explosion while failing closed."""

    def __init__(self) -> None:
        self._nodes: Dict[str, ProvenanceNode] = {}
        self.uncheckpointed_taints: Set[str] = set()

    def mint_node(
        self,
        source_kind: str,
        *,
        taint_labels: Sequence[str] = (),
        parent_ids: Sequence[str] = (),
        content: str = "",
        node_id: Optional[str] = None,
        now_s: Optional[float] = None,
    ) -> ProvenanceNode:
        nid = str(node_id or f"prov-{uuid.uuid4().hex[:12]}").strip()
        if not nid:
            raise ValueError("node_id must be non-empty")
        labels: Set[str] = set()
        for raw in taint_labels:
            lbl = str(raw or "").strip().upper()
            if not lbl:
                continue
            if lbl not in VALID_TAINT_LABELS:
                raise ValueError(f"unknown taint label: {lbl!r}")
            labels.add(lbl)
        parents: List[str] = []
        for pid in parent_ids:
            p_str = str(pid or "").strip()
            if p_str not in self._nodes:
                raise ValueError(f"unknown parent provenance node: {p_str!r}")
            parents.append(p_str)
            labels.update(self._nodes[p_str].taint_labels)

        node = ProvenanceNode(
            node_id=nid,
            source_kind=str(source_kind or "unknown").strip(),
            taint_labels=frozenset(labels),
            parent_ids=tuple(dict.fromkeys(parents)),
            content_sha256=_sha256_text(content),
            created_at_s=float(time.time() if now_s is None else now_s),
        )
        self._nodes[nid] = node
        self.uncheckpointed_taints.update(labels)
        return node

    def effective_taints(self, node_ids: Sequence[str]) -> FrozenSet[str]:
        """Compute exact transitive taint union across explicit ``node_ids``."""
        visited: Set[str] = set()
        stack: List[str] = []
        for raw_id in node_ids:
            nid = str(raw_id or "").strip()
            if nid not in self._nodes:
                raise KeyError(f"unknown_provenance_node:{nid}")
            stack.append(nid)
        out: Set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            nd = self._nodes[cur]
            out.update(nd.taint_labels)
            stack.extend(nd.parent_ids)
        return frozenset(out)

    def mark_clean_checkpoint(self) -> None:
        """Reset ambient uncheckpointed fallback taint after an explicit verified reset boundary."""
        self.uncheckpointed_taints.clear()

    def evaluate_sink_egress(
        self,
        *,
        sink_name: str,
        input_node_ids: Optional[Sequence[str]] = None,
        trusted_sink: bool = False,
        thresholdout_sanitized: bool = False,
    ) -> Dict[str, Any]:
        """Check whether an outbound sink call is permitted under provenance-DAG IFC."""
        if input_node_ids is not None and len(input_node_ids) > 0:
            mode = "explicit_dag_lineage"
            try:
                eff = self.effective_taints(input_node_ids)
            except KeyError as exc:
                return {
                    "allowed": False,
                    "decision": "deny",
                    "mode": mode,
                    "reason": f"provenance_unknown_node_fail_closed:{exc.args[0]}",
                    "effective_taints": [],
                }
        else:
            mode = "ambient_uncheckpointed_fallback"
            eff = frozenset(self.uncheckpointed_taints)

        if TAINT_HOLDOUT_RAW in eff and not thresholdout_sanitized:
            return {
                "allowed": False,
                "decision": "deny",
                "mode": mode,
                "sink_name": str(sink_name),
                "reason": "provenance_holdout_raw_egress_blocked",
                "effective_taints": sorted(eff),
            }

        lethal = bool(eff & UNTRUSTED_INPUT_TAINTS) and bool(eff & SENSITIVE_DATA_TAINTS)
        if lethal and not trusted_sink:
            return {
                "allowed": False,
                "decision": "deny",
                "mode": mode,
                "sink_name": str(sink_name),
                "reason": "provenance_lethal_trifecta_egress_blocked",
                "effective_taints": sorted(eff),
            }

        if not trusted_sink and (TAINT_SECRET_READ in eff or TAINT_PII_READ in eff):
            return {
                "allowed": False,
                "decision": "deny",
                "mode": mode,
                "sink_name": str(sink_name),
                "reason": "provenance_sensitive_data_egress_blocked",
                "effective_taints": sorted(eff),
            }

        return {
            "allowed": True,
            "decision": "allow",
            "mode": mode,
            "sink_name": str(sink_name),
            "reason": "provenance_egress_clean",
            "effective_taints": sorted(eff),
        }


class PrivacyLeakageLedger:
    """Additive Rényi Differential Privacy (RDP) -> (epsilon, delta) budget accountant."""

    def __init__(self, orders: Sequence[float] = RDP_ORDERS) -> None:
        clean = tuple(float(a) for a in orders if float(a) > 1.0)
        if not clean:
            raise ValueError("orders must contain values strictly > 1.0")
        self.orders: Tuple[float, ...] = clean
        # cohort_id -> list of cumulative RDP epsilons aligned with self.orders
        self._cumulative_rdp: Dict[str, List[float]] = {}
        self.query_count: Dict[str, int] = {}

    def _rdp_to_eps_delta(self, rdp_vec: Sequence[float], target_delta: float) -> Tuple[float, float]:
        if not (0.0 < target_delta < 1.0):
            raise ValueError("target_delta must lie strictly in (0, 1)")
        log_inv_d = math.log(1.0 / target_delta)
        best_eps = math.inf
        best_alpha = self.orders[0]
        for alpha, eps_r in zip(self.orders, rdp_vec):
            cand = eps_r + (log_inv_d / (alpha - 1.0))
            if cand < best_eps:
                best_eps = cand
                best_alpha = alpha
        return best_eps, best_alpha

    def _query_rdp_vec(
        self,
        *,
        l2_sensitivity: Optional[float] = None,
        gaussian_sigma: Optional[float] = None,
        pure_epsilon: Optional[float] = None,
        rdp_epsilons: Optional[Mapping[float, float]] = None,
    ) -> List[float]:
        if rdp_epsilons is not None:
            return [max(0.0, float(rdp_epsilons[a])) for a in self.orders]
        if l2_sensitivity is not None and gaussian_sigma is not None:
            sens = float(l2_sensitivity)
            sig = float(gaussian_sigma)
            if not (math.isfinite(sens) and math.isfinite(sig)) or sens < 0.0 or sig <= 0.0:
                raise ValueError("invalid Gaussian mechanism sensitivity/sigma")
            ratio_sq = (sens * sens) / (2.0 * sig * sig)
            return [alpha * ratio_sq for alpha in self.orders]
        if pure_epsilon is not None:
            e0 = float(pure_epsilon)
            if not math.isfinite(e0) or e0 < 0.0:
                raise ValueError("invalid pure_epsilon")
            return [e0 for _ in self.orders]
        raise ValueError("specify (l2_sensitivity, gaussian_sigma), pure_epsilon, or rdp_epsilons")

    def charge_query(
        self,
        cohort_id: str,
        *,
        max_epsilon: float,
        target_delta: float = 1e-6,
        l2_sensitivity: Optional[float] = None,
        gaussian_sigma: Optional[float] = None,
        pure_epsilon: Optional[float] = None,
        rdp_epsilons: Optional[Mapping[float, float]] = None,
    ) -> Dict[str, Any]:
        cid = str(cohort_id or "default").strip() or "default"
        max_e = float(max_epsilon)
        delta = float(target_delta)
        if not math.isfinite(max_e) or max_e <= 0.0:
            return {"allowed": False, "decision": "deny", "reason": "invalid_max_epsilon"}
        try:
            q_vec = self._query_rdp_vec(
                l2_sensitivity=l2_sensitivity,
                gaussian_sigma=gaussian_sigma,
                pure_epsilon=pure_epsilon,
                rdp_epsilons=rdp_epsilons,
            )
            cur = self._cumulative_rdp.get(cid, [0.0 for _ in self.orders])
            projected = [c + q for c, q in zip(cur, q_vec)]
            proj_eps, best_alpha = self._rdp_to_eps_delta(projected, delta)
        except (KeyError, ValueError) as exc:
            return {"allowed": False, "decision": "deny", "reason": f"invalid_privacy_query:{exc}"}

        if proj_eps > max_e:
            cur_eps, _ = self._rdp_to_eps_delta(cur, delta) if any(x > 0.0 for x in cur) else (0.0, self.orders[0])
            return {
                "allowed": False,
                "decision": "deny",
                "reason": f"privacy_leakage_budget_exhausted:{proj_eps:.4f}>{max_e:.4f}",
                "cohort_id": cid,
                "current_epsilon": cur_eps,
                "projected_epsilon": proj_eps,
                "max_epsilon": max_e,
                "delta": delta,
                "optimal_alpha": best_alpha,
            }

        self._cumulative_rdp[cid] = projected
        self.query_count[cid] = self.query_count.get(cid, 0) + 1
        return {
            "allowed": True,
            "decision": "allow",
            "reason": "privacy_query_authorized",
            "cohort_id": cid,
            "epsilon_spent": proj_eps,
            "max_epsilon": max_e,
            "delta": delta,
            "optimal_alpha": best_alpha,
            "queries_charged": self.query_count[cid],
        }


__all__ = [
    "PrivacyLeakageLedger",
    "ProvenanceFlowGraph",
    "ProvenanceNode",
    "RDP_ORDERS",
]
