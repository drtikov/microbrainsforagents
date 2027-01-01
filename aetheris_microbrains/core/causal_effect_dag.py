"""Proof-Carrying Multi-Slot Causal Effect DAGs & Non-Compensating Freeze (`v0.58.0`).

Pure Python standard library (zero NumPy, zero bare `assert` statements; safe under `python -O -I -S`).
Enforces:
  - Bounded 16-node acyclic topology (Kahn topological sort, zero self-loops)
  - Canonical lexicographic multi-resource lock rank ordering (deadlock freedom)
  - Cryptographic predecessor `effect-bundle/3` artifact digest pinning
  - Non-compensating blast-radius freeze (`SAFE_HOLD_INTERLOCK`): any `IN_DOUBT_FENCED`,
    `PARKED_AMBIGUOUS`, or `ISOLATED_VIOLATION` node freezes downstream and `RELEASE_INTERLOCK` nodes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .causal_effect_kernel import canonical_digest, canonical_encode
from .effect_bundle import BundleOutcome, KleeneVerdict, aggregate_kleene_checks, verify_effect_bundle_v3
from .native_rt_bridge import (
    verify_canonical_lock_rank_order_py,
    verify_causal_dag_predecessor_and_freeze_gate_py,
)

MAX_CAUSAL_DAG_NODES = 16


class DagNodeRole:
    NORMAL_EFFECT = "NORMAL_EFFECT"
    RELEASE_INTERLOCK = "RELEASE_INTERLOCK"


def canonicalize_multi_resource_locks(lock_keys: Sequence[str]) -> Tuple[List[Tuple[str, bytes]], int]:
    """Return lock keys sorted by strict ascending SHA-256 rank digest and verify via TCB."""
    unique_items = sorted({str(k) for k in lock_keys if str(k)})
    if not unique_items or len(unique_items) > MAX_CAUSAL_DAG_NODES:
        return [], 1
    ranked = [(k, hashlib.sha256(k.encode("utf-8")).digest()) for k in unique_items]
    ranked.sort(key=lambda pair: pair[1])
    rc = verify_canonical_lock_rank_order_py([r for _, r in ranked])
    return ranked, int(rc)


@dataclass(frozen=True)
class DagNodeSpec:
    node_key: str
    logical_step: str
    route_id: str
    target_resource: str
    payload: Dict[str, Any]
    expected_revision: int = 0
    parents: Tuple[str, ...] = ()
    node_role: str = DagNodeRole.NORMAL_EFFECT
    precommitted_na: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_key": str(self.node_key),
            "logical_step": str(self.logical_step),
            "route_id": str(self.route_id),
            "target_resource": str(self.target_resource),
            "payload": dict(self.payload),
            "expected_revision": int(self.expected_revision),
            "parents": list(self.parents),
            "node_role": str(self.node_role),
            "precommitted_na": list(self.precommitted_na),
        }


class CausalEffectDAGSpec:
    """Validated bounded (<=16 node) acyclic causal effect DAG specification."""

    def __init__(self, *, tenant: str, site: str, workflow_request_id: str, nodes: Sequence[DagNodeSpec]) -> None:
        node_list = list(nodes)
        if not node_list or len(node_list) > MAX_CAUSAL_DAG_NODES:
            raise ValueError(f"CausalEffectDAG requires 1..{MAX_CAUSAL_DAG_NODES} nodes, got {len(node_list)}")
        keys = [str(n.node_key).strip() for n in node_list]
        if any(not k for k in keys) or len(set(keys)) != len(keys):
            raise ValueError("CausalEffectDAG node_key entries must be non-empty and unique")
        key_to_idx = {k: i for i, k in enumerate(keys)}
        for n in node_list:
            if n.node_role not in (DagNodeRole.NORMAL_EFFECT, DagNodeRole.RELEASE_INTERLOCK):
                raise ValueError(f"unsupported node_role: {n.node_role!r}")
            for p in n.parents:
                if p not in key_to_idx:
                    raise ValueError(f"unknown parent node {p!r} referenced by {n.node_key!r}")
                if p == n.node_key:
                    raise ValueError(f"self-loop detected on node {n.node_key!r}")

        # Kahn topological sort (cycle detection)
        indeg = {k: len(set(n.parents)) for k, n in zip(keys, node_list)}
        children: Dict[str, List[str]] = {k: [] for k in keys}
        for n in node_list:
            for p in set(n.parents):
                children[p].append(n.node_key)
        queue = sorted(k for k, d in indeg.items() if d == 0)
        order: List[str] = []
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for ch in sorted(children[cur]):
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    queue.append(ch)
        if len(order) != len(keys):
            raise ValueError("cycle_detected_in_causal_dag")

        self.tenant = str(tenant)
        self.site = str(site)
        self.workflow_request_id = str(workflow_request_id)
        self.nodes: Tuple[DagNodeSpec, ...] = tuple(node_list)
        self.key_to_idx: Dict[str, int] = key_to_idx
        self.topo_order: Tuple[str, ...] = tuple(order)
        self.parent_masks: Dict[str, int] = {
            n.node_key: sum(1 << key_to_idx[p] for p in set(n.parents)) for n in node_list
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "causal-effect-dag-spec/1",
            "tenant": self.tenant,
            "site": self.site,
            "workflow_request_id": self.workflow_request_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "topo_order": list(self.topo_order),
        }

    def spec_digest(self) -> str:
        return canonical_digest(self.to_dict())

    def dag_id(self) -> str:
        return canonical_digest(["causal-dag/1", self.tenant, self.site, self.workflow_request_id, self.spec_digest()])


_DAG_VERDICT_REASONS: Dict[int, str] = {
    0: "allow_node_dispatch",
    1: "invalid_dag_topology",
    2: "frozen_by_violation",
    3: "frozen_by_ambiguity",
    4: "release_interlock_awaiting_finality",
    5: "blocked_upstream_aborted",
    6: "awaiting_parent_commit",
    7: "missing_verified_parent_bundle_pin",
}


def evaluate_dag_node_gate(
    *,
    node_count: int,
    target_node: int,
    is_release_interlock: bool,
    parent_mask: int,
    coupled_group_mask: int,
    committed_verified_mask: int,
    bundle_pin_verified_mask: int,
    ambiguous_in_doubt_mask: int,
    violation_mask: int,
    aborted_closed_mask: int,
    use_native: bool = True,
) -> Dict[str, Any]:
    """Evaluate a DAG node dispatch gate via `#![no_std]` Rust/Python TCB parity."""
    verdict, allowed, frozen, flags = verify_causal_dag_predecessor_and_freeze_gate_py(
        node_count=node_count,
        target_node=target_node,
        is_release_interlock=is_release_interlock,
        parent_mask=parent_mask,
        coupled_group_mask=coupled_group_mask,
        committed_verified_mask=committed_verified_mask,
        bundle_pin_verified_mask=bundle_pin_verified_mask,
        ambiguous_in_doubt_mask=ambiguous_in_doubt_mask,
        violation_mask=violation_mask,
        aborted_closed_mask=aborted_closed_mask,
        use_native=use_native,
    )
    return {
        "verdict_code": int(verdict),
        "reason_code": _DAG_VERDICT_REASONS.get(int(verdict), "unknown_dag_verdict"),
        "dispatch_allowed": bool(allowed),
        "dag_frozen": bool(frozen),
        "flags": int(flags),
    }


def build_effect_dag_bundle_v1(
    *,
    spec: CausalEffectDAGSpec,
    node_entries: Mapping[str, Mapping[str, Any]],
    profile_pins: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a canonical `effect-dag-bundle/1` chaining individual `effect-bundle/3` proofs."""
    entries_copy: Dict[str, Any] = {}
    for n in spec.nodes:
        raw_entry = node_entries.get(n.node_key)
        if raw_entry is not None:
            entries_copy[n.node_key] = {
                "bundle": dict(raw_entry["bundle"]) if raw_entry.get("bundle") is not None else None,
                "pin": str(raw_entry.get("pin") or ""),
                "parent_bundle_pins": dict(raw_entry.get("parent_bundle_pins") or {}),
                "node_state": str(raw_entry.get("node_state") or "PLANNED"),
            }
    body: Dict[str, Any] = {
        "schema": "effect-dag-bundle/1",
        "dag_id": spec.dag_id(),
        "spec": spec.to_dict(),
        "spec_digest": spec.spec_digest(),
        "nodes": entries_copy,
        "profile_pins": dict(profile_pins or {}),
    }
    res = verify_effect_dag_bundle_v1(body, canonical_digest(body))
    body["result"] = {
        "outcome": res["outcome"],
        "reasons": res["reasons"],
        "node_outcomes": res["node_outcomes"],
    }
    return body


def verify_effect_dag_bundle_v1(bundle: Mapping[str, Any], pin: str) -> Dict[str, Any]:
    """Independently verify an `effect-dag-bundle/1` including parent digest linkage."""
    if not isinstance(bundle, Mapping) or bundle.get("schema") != "effect-dag-bundle/1":
        return {"ok": False, "outcome": BundleOutcome.INVALID_BUNDLE, "reasons": ["invalid_dag_schema"], "node_outcomes": {}}

    # Support verifying either pre-result canonical body or full bundle containing `result`
    unsigned = dict(bundle)
    if canonical_digest(unsigned) != str(pin):
        without_res = {k: v for k, v in unsigned.items() if k != "result"}
        if canonical_digest(without_res) != str(pin):
            return {"ok": False, "outcome": BundleOutcome.INVALID_BUNDLE, "reasons": ["dag_pin_mismatch"], "node_outcomes": {}}

    raw_spec = bundle.get("spec")
    if not isinstance(raw_spec, Mapping):
        return {"ok": False, "outcome": BundleOutcome.INVALID_BUNDLE, "reasons": ["missing_dag_spec"], "node_outcomes": {}}

    try:
        nodes_spec = [
            DagNodeSpec(
                node_key=str(item["node_key"]),
                logical_step=str(item["logical_step"]),
                route_id=str(item["route_id"]),
                target_resource=str(item["target_resource"]),
                payload=dict(item.get("payload") or {}),
                expected_revision=int(item.get("expected_revision") or 0),
                parents=tuple(str(p) for p in (item.get("parents") or ())),
                node_role=str(item.get("node_role") or DagNodeRole.NORMAL_EFFECT),
                precommitted_na=tuple(str(x) for x in (item.get("precommitted_na") or ())),
            )
            for item in (raw_spec.get("nodes") or ())
        ]
        spec = CausalEffectDAGSpec(
            tenant=str(raw_spec["tenant"]),
            site=str(raw_spec["site"]),
            workflow_request_id=str(raw_spec["workflow_request_id"]),
            nodes=nodes_spec,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return {"ok": False, "outcome": BundleOutcome.INVALID_BUNDLE, "reasons": [f"invalid_dag_spec:{exc}"], "node_outcomes": {}}

    if str(bundle.get("spec_digest") or "") != spec.spec_digest():
        return {"ok": False, "outcome": BundleOutcome.INVALID_BUNDLE, "reasons": ["dag_spec_digest_mismatch"], "node_outcomes": {}}

    entries = bundle.get("nodes") if isinstance(bundle.get("nodes"), Mapping) else {}
    pins_map = bundle.get("profile_pins") if isinstance(bundle.get("profile_pins"), Mapping) else {}
    node_outcomes: Dict[str, str] = {}
    node_verdicts: Dict[str, str] = {}
    verified_digests: Dict[str, str] = {}
    reasons: List[str] = []

    for nk in spec.topo_order:
        nspec = next(x for x in spec.nodes if x.node_key == nk)
        entry = entries.get(nk)
        if not isinstance(entry, Mapping):
            node_outcomes[nk] = BundleOutcome.UNRESOLVED_EVIDENCE
            node_verdicts[nk] = KleeneVerdict.UNKNOWN
            reasons.append(f"missing_node_entry:{nk}")
            continue
        nb = entry.get("bundle")
        npin = str(entry.get("pin") or "")
        parent_pins = entry.get("parent_bundle_pins") if isinstance(entry.get("parent_bundle_pins"), Mapping) else {}
        if nb is None:
            st = str(entry.get("node_state") or "")
            if st == "ISOLATED_VIOLATION":
                node_outcomes[nk] = BundleOutcome.ISOLATED_VIOLATION
                node_verdicts[nk] = KleeneVerdict.FAIL
                reasons.append(f"node_violation:{nk}")
            else:
                node_outcomes[nk] = BundleOutcome.UNRESOLVED_EVIDENCE
                node_verdicts[nk] = KleeneVerdict.UNKNOWN
                reasons.append(f"node_unbundled:{nk}:{st or 'PLANNED'}")
            continue

        # Verify parent bundle digest linkage
        link_ok = True
        for p in nspec.parents:
            expected_p_pin = verified_digests.get(p)
            if not expected_p_pin or str(parent_pins.get(p) or "") != expected_p_pin:
                link_ok = False
                reasons.append(f"parent_bundle_pin_mismatch:{nk}<-{p}")
        rep = verify_effect_bundle_v3(
            nb,
            npin,
            profile_pin=pins_map.get(nk) if isinstance(pins_map.get(nk), Mapping) else None,
            strict=bool(isinstance(pins_map.get(nk), Mapping)),
        )
        if not link_ok:
            node_outcomes[nk] = BundleOutcome.ISOLATED_VIOLATION
            node_verdicts[nk] = KleeneVerdict.FAIL
        else:
            node_outcomes[nk] = str(rep["outcome"])
            if rep["outcome"] == BundleOutcome.VERIFIED:
                node_verdicts[nk] = KleeneVerdict.PASS
                verified_digests[nk] = npin
            elif rep["outcome"] == BundleOutcome.ISOLATED_VIOLATION:
                node_verdicts[nk] = KleeneVerdict.FAIL
                reasons.extend(f"{nk}:{r}" for r in rep.get("reasons", ()))
            else:
                node_verdicts[nk] = KleeneVerdict.UNKNOWN
                reasons.extend(f"{nk}:{r}" for r in rep.get("reasons", ()))

    agg_outcome, agg_reasons = aggregate_kleene_checks(node_verdicts)
    for r in agg_reasons:
        if r not in reasons:
            reasons.append(r)

    return {
        "ok": agg_outcome == BundleOutcome.VERIFIED,
        "outcome": agg_outcome,
        "dag_id": spec.dag_id(),
        "node_outcomes": node_outcomes,
        "reasons": reasons,
    }


__all__ = [
    "CausalEffectDAGSpec",
    "DagNodeRole",
    "DagNodeSpec",
    "MAX_CAUSAL_DAG_NODES",
    "build_effect_dag_bundle_v1",
    "canonical_encode",
    "canonicalize_multi_resource_locks",
    "evaluate_dag_node_gate",
    "verify_effect_dag_bundle_v1",
]
