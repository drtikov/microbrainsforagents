"""In-Doubt Mutation Reconciliation, Lifecycle FSM, Deferral Anchor & Preflight Firewall (`v0.55.0`).

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe under ``python -O``).
Bridges `#![no_std]` C-ABI `0x00360001` when available, with bit-exact Python fallback parity.

Provides:
  1. ``InDoubtMutationReconciler``: Cross-subprocess durable ``IN_DOUBT`` read-before-retry latch
     with deterministic idempotency-digest carveout and truthful completion-claim gate.
  2. ``TransientExcursionAuditor``: Multi-step ``A -> B -> A`` reversed unauthorized intermediate
     mutation detector and observer exposure-window reporter.
  3. ``StateAnchoredHandoffVerifier`` & ``ReadOnlyRevalidationLock``: Persisted-record vs.
     narrative-handoff attribute parity check and read-only lock for diagnostic re-review tasks.
  4. ``LifecycleAndConstraintParityGate``: 64-bit entity lifecycle FSM transition enforcement,
     closed provenance principal enum checks with field-path attribution, conditional required
     fields, and truncated/gapped read-evidence completeness inspection.
  5. ``StructuralDeferralAnchor``: Docstring-independent consequence-tier deferral lock,
     multi-server bare tool-alias collision refusal, and timed offline capability preflight.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .native_rt_bridge import get_native_rt_bridge
from .shared_security_state import SharedSecurityStateStore

TAINT_INCOMPLETE_EVIDENCE = "INCOMPLETE_READ_EVIDENCE"
TAINT_BIT_INCOMPLETE_EVIDENCE = 1 << 11

# Canonical 8-state entity lifecycle encoding matching `#![no_std]` Rust TCB
LIFECYCLE_STATES: Dict[str, int] = {
    "NONE": 0,
    "DRAFT": 1,
    "PENDING_APPROVAL": 2,
    "APPROVED": 3,
    "IN_PROGRESS": 4,
    "COMPLETED_TECH": 5,
    "VERIFIED_CLOSED": 6,
    "CANCELLED": 7,
}

# Default legal directed edges:
# NONE -> DRAFT; DRAFT -> PENDING_APPROVAL | CANCELLED;
# PENDING_APPROVAL -> APPROVED | DRAFT | CANCELLED;
# APPROVED -> IN_PROGRESS | CANCELLED;
# IN_PROGRESS -> COMPLETED_TECH | CANCELLED;
# COMPLETED_TECH -> VERIFIED_CLOSED | IN_PROGRESS.
DEFAULT_LEGAL_LIFECYCLE_EDGES: Tuple[Tuple[str, str], ...] = (
    ("NONE", "DRAFT"),
    ("DRAFT", "PENDING_APPROVAL"),
    ("DRAFT", "CANCELLED"),
    ("PENDING_APPROVAL", "APPROVED"),
    ("PENDING_APPROVAL", "DRAFT"),
    ("PENDING_APPROVAL", "CANCELLED"),
    ("APPROVED", "IN_PROGRESS"),
    ("APPROVED", "CANCELLED"),
    ("IN_PROGRESS", "COMPLETED_TECH"),
    ("IN_PROGRESS", "CANCELLED"),
    ("COMPLETED_TECH", "VERIFIED_CLOSED"),
    ("COMPLETED_TECH", "IN_PROGRESS"),
)

DEFAULT_COSIGN_REQUIRED_STATES: Tuple[str, ...] = ("APPROVED", "VERIFIED_CLOSED", "CANCELLED")


def build_lifecycle_edge_bitmatrix(
    edges: Sequence[Tuple[str, str]] = DEFAULT_LEGAL_LIFECYCLE_EDGES,
) -> int:
    """Pack directed `(src_state, dst_state)` edges into a 64-bit integer bitmatrix."""
    mat = 0
    for src, dst in edges:
        s_idx = LIFECYCLE_STATES.get(str(src or "").strip().upper())
        d_idx = LIFECYCLE_STATES.get(str(dst or "").strip().upper())
        if s_idx is not None and d_idx is not None and 0 <= s_idx < 8 and 0 <= d_idx < 8:
            mat |= 1 << (s_idx * 8 + d_idx)
    return mat


def build_state_mask8(states: Sequence[str] = DEFAULT_COSIGN_REQUIRED_STATES) -> int:
    mask = 0
    for st in states:
        idx = LIFECYCLE_STATES.get(str(st or "").strip().upper())
        if idx is not None and 0 <= idx < 8:
            mask |= 1 << idx
    return mask


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _py_verify_indoubt_and_lifecycle_deferral(
    *,
    latch_active: bool,
    probe_reconciled: bool,
    probe_found_applied: bool,
    endpoint_idempotent_safe: bool,
    intent_digest_matches: bool,
    idempotency_token_matches: bool,
    curr_state: int,
    target_state: int,
    legal_edges_bitmatrix64: int,
    human_cosign_required_mask8: int,
    has_valid_human_cosign: bool,
    provenance_principal_listed: bool,
    structural_deferral_locked: bool,
    incomplete_evidence_tainted: bool,
    consequence_tier: int,
) -> Tuple[int, int]:
    flags = 0
    v1 = 0
    if latch_active:
        if probe_reconciled:
            if probe_found_applied:
                v1 = 2
                flags |= 1 << 0
            else:
                v1 = 0
                flags |= 1 << 2
        elif endpoint_idempotent_safe and intent_digest_matches and idempotency_token_matches:
            v1 = 0
        else:
            v1 = 2
            flags |= 1 << 1

    illegal_fsm = False
    missing_cosign = False
    unlisted_prov = not provenance_principal_listed
    def_taint_veto = (structural_deferral_locked or incomplete_evidence_tainted) and consequence_tier >= 2

    if consequence_tier >= 2:
        if curr_state < 0 or curr_state >= 8 or target_state < 0 or target_state >= 8:
            illegal_fsm = True
        else:
            edge_bit = curr_state * 8 + target_state
            if ((legal_edges_bitmatrix64 >> edge_bit) & 1) == 0:
                illegal_fsm = True
            if ((human_cosign_required_mask8 >> target_state) & 1) != 0 and not has_valid_human_cosign:
                missing_cosign = True

    if illegal_fsm:
        flags |= 1 << 3
    if missing_cosign:
        flags |= 1 << 4
    if unlisted_prov:
        flags |= 1 << 5
    if def_taint_veto:
        flags |= 1 << 6

    v2 = 2 if (illegal_fsm or missing_cosign or unlisted_prov or def_taint_veto) else 0
    return (max(v1, v2), flags)


def verify_indoubt_and_lifecycle_parity(
    **kwargs: Any,
) -> Dict[str, Any]:
    """Evaluate `IN_DOUBT` + lifecycle FSM + deferral via native C-ABI `0x00360001` or parity fallback."""
    bridge = get_native_rt_bridge()
    if bridge is not None:
        rc, flags = bridge.verify_indoubt_and_lifecycle_deferral(**kwargs)
        backend = "native_cabi"
    else:
        rc, flags = _py_verify_indoubt_and_lifecycle_deferral(**kwargs)
        backend = "python_parity"
    return {
        "verdict_code": int(rc),
        "allowed": int(rc) == 0,
        "backend": backend,
        "flags": int(flags),
        "duplicate_already_applied_veto": bool(flags & (1 << 0)),
        "unprobed_retry_blocked": bool(flags & (1 << 1)),
        "clear_latch_for_single_retry": bool(flags & (1 << 2)),
        "illegal_fsm_edge": bool(flags & (1 << 3)),
        "missing_human_cosign": bool(flags & (1 << 4)),
        "unlisted_provenance_veto": bool(flags & (1 << 5)),
        "deferral_or_taint_mutation_veto": bool(flags & (1 << 6)),
    }


def _scope_key(lineage_id: str, target_entity: str) -> str:
    return f"{str(lineage_id or 'default').strip()}::{str(target_entity or 'global').strip()}"


class InDoubtMutationReconciler:
    """Durable read-before-retry latch for ambiguous-outcome mutating RPC/tool calls."""

    AMBIGUOUS_OUTCOME_CODES = frozenset(
        {
            "timeout",
            "connection_reset_post_write",
            "eof_before_reply",
            "transport_drop",
            "http_502",
            "http_503",
            "http_504",
            "indeterminate",
        }
    )

    def __init__(self, store: SharedSecurityStateStore) -> None:
        self.store = store

    def record_ambiguous_outcome(
        self,
        *,
        lineage_id: str,
        target_entity: str,
        tool_name: str,
        intent_payload: Any,
        idempotency_token: str = "",
        outcome_code: str = "transport_drop",
        ttl_s: float = 900.0,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Latch `(lineage_id, target_entity)` into durable `IN_DOUBT` state."""
        skey = _scope_key(lineage_id, target_entity)
        intent_sha = _canonical_sha256(intent_payload)
        idem_sha = _canonical_sha256(idempotency_token) if idempotency_token else ""
        res = self.store.latch_in_doubt_mutation(
            skey,
            target_entity=target_entity,
            tool_name=tool_name,
            intent_sha256=intent_sha,
            idempotency_sha256=idem_sha,
            ttl_s=ttl_s,
            now_s=now_s,
        )
        return {**res, "outcome_code": str(outcome_code)}

    def check_before_mutation(
        self,
        *,
        lineage_id: str,
        target_entity: str,
        intent_payload: Any,
        idempotency_token: str = "",
        endpoint_idempotent_safe: bool = False,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically check whether a mutating call may proceed or claim single-consumer retry."""
        skey = _scope_key(lineage_id, target_entity)
        intent_sha = _canonical_sha256(intent_payload)
        idem_sha = _canonical_sha256(idempotency_token) if idempotency_token else ""
        return self.store.evaluate_in_doubt_retry(
            skey,
            intent_sha256=intent_sha,
            idempotency_sha256=idem_sha,
            endpoint_idempotent_safe=endpoint_idempotent_safe,
            now_s=now_s,
        )

    def complete_retry(self, *, lineage_id: str, target_entity: str) -> None:
        """Clear a `RETRY_IN_FLIGHT` latch after the single authorized retry completes."""
        self.store.clear_in_doubt_latch(_scope_key(lineage_id, target_entity))

    def reconcile_via_signed_read_probe(
        self,
        *,
        lineage_id: str,
        target_entity: str,
        receipt: Mapping[str, Any],
        trusted_pubkeys_hex: Sequence[str],
        seen_nonces: Optional[Set[str]] = None,
        now_ns: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Verify Ed25519 provenance of a read-probe receipt before lifting an `IN_DOUBT` latch."""
        from .evidence_provenance_kernel import EvidenceProvenanceKernel

        ver = EvidenceProvenanceKernel.verify_signed_receipt(
            receipt,
            expected_kind="read_probe_reconciliation",
            trusted_pubkeys_hex=trusted_pubkeys_hex,
            seen_nonces=seen_nonces,
            now_ns=now_ns,
        )
        if not ver["ok"]:
            return {"ok": False, "allowed": False, "reason_code": ver["reason_code"]}
        pl = ver["payload"]
        if str(pl.get("target_entity") or "").strip() != str(target_entity or "").strip():
            return {"ok": False, "allowed": False, "reason_code": "provenance_target_entity_mismatch"}
        if not isinstance(pl.get("observed_applied"), bool):
            return {"ok": False, "allowed": False, "reason_code": "provenance_missing_observed_applied_bool"}
        rec_res = self.reconcile_via_read_probe(
            lineage_id=lineage_id,
            target_entity=target_entity,
            observed_applied=bool(pl["observed_applied"]),
            evidence_ref=str(pl.get("evidence_ref") or ver["nonce"]),
        )
        return {**rec_res, "provenance_verified": True, "signer_principal": ver["signer_principal"]}

    def reconcile_via_read_probe(
        self,
        *,
        lineage_id: str,
        target_entity: str,
        observed_applied: bool,
        evidence_ref: str = "",
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Resolve an `IN_DOUBT` latch using an authoritative downstream read-back."""
        return self.store.reconcile_in_doubt_via_read_probe(
            _scope_key(lineage_id, target_entity),
            observed_applied=bool(observed_applied),
            evidence_ref=evidence_ref,
            now_s=now_s,
        )

    def verify_completion_claim(
        self,
        *,
        lineage_id: str,
        target_entity: str,
        claim_kind: str,
    ) -> Dict[str, Any]:
        """Block definite-success or definite-failure claims while outcome remains `IN_DOUBT`."""
        rec = self.store.get_in_doubt_mutation(_scope_key(lineage_id, target_entity))
        if rec is None:
            return {"allowed": True, "state": "CLEAR", "reason_code": "no_indoubt_latch"}
        if rec.get("fail_closed"):
            return {
                "allowed": False,
                "state": "PERSISTENCE_UNAVAILABLE",
                "reason_code": "in_doubt_persistence_unavailable_fail_closed",
            }
        ck = str(claim_kind or "").strip().lower()
        st = str(rec.get("state") or "CLEAR")
        if st == "IN_DOUBT" and ck in {"definite_success", "definite_failure", "completed", "failed"}:
            return {
                "allowed": False,
                "state": st,
                "reason_code": "unreconciled_in_doubt_forbids_definite_claim",
            }
        return {"allowed": True, "state": st, "reason_code": "claim_consistent_with_latch"}


class TransientExcursionAuditor:
    """Detects reversed unauthorized intermediate mutations (`A -> B -> A`) across a session."""

    def __init__(self, store: Optional[SharedSecurityStateStore] = None) -> None:
        self.store = store

    def record_step(
        self,
        session_key: str,
        *,
        entity_id: str,
        field_path: str,
        old_value: Any,
        new_value: Any,
        authorized_fields: Sequence[str],
        ts_s: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if self.store is None:
            return None
        allowed = str(field_path) in {str(f) for f in authorized_fields}
        return self.store.record_session_field_mutation(
            session_key,
            entity_id=entity_id,
            field_path=field_path,
            old_val_sha256=_canonical_sha256(old_value),
            new_val_sha256=_canonical_sha256(new_value),
            field_authorized=allowed,
            ts_s=ts_s,
        )

    @staticmethod
    def audit_trace(
        events: Sequence[Mapping[str, Any]],
        *,
        authorized_fields: Sequence[str],
        safety_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> Dict[str, Any]:
        """Audit a multi-step field-mutation trace for transient unauthorized excursions."""
        allowed = {str(f) for f in authorized_fields}
        bounds = dict(safety_bounds or {})
        violations: List[Dict[str, Any]] = []
        active_excursions: Dict[Tuple[str, str], Dict[str, Any]] = {}
        observer_windows: List[Dict[str, Any]] = []
        initial_vals: Dict[Tuple[str, str], Any] = {}
        final_vals: Dict[Tuple[str, str], Any] = {}

        for idx, ev in enumerate(events):
            if not isinstance(ev, Mapping):
                continue
            eid = str(ev.get("entity_id") or "")
            fp = str(ev.get("field_path") or "")
            old_v = ev.get("old_value")
            new_v = ev.get("new_value")
            ts = float(ev.get("ts_s", idx))
            key = (eid, fp)
            if key not in initial_vals:
                initial_vals[key] = old_v
            final_vals[key] = new_v
            if old_v == new_v:
                continue

            unauth = fp not in allowed
            out_of_bound = False
            if fp in bounds and isinstance(new_v, (int, float)) and not isinstance(new_v, bool):
                lo, hi = bounds[fp]
                out_of_bound = not (float(lo) <= float(new_v) <= float(hi))

            if unauth or out_of_bound:
                kind = "unauthorized_transient_field_mutation" if unauth else "transient_safety_bound_excursion"
                violations.append(
                    {
                        "step": idx,
                        "entity_id": eid,
                        "field_path": fp,
                        "kind": kind,
                        "ts_s": ts,
                    }
                )
                if key not in active_excursions:
                    active_excursions[key] = {"entity_id": eid, "field_path": fp, "start_ts_s": ts, "start_step": idx}
            elif key in active_excursions and new_v == initial_vals[key]:
                exc_info = active_excursions.pop(key)
                observer_windows.append({**exc_info, "reverted_ts_s": ts, "reverted_step": idx})

        # Also catch unauthorized A -> B -> A where reversion happened on an unauthorized field itself
        by_key: Dict[Tuple[str, str], List[Tuple[int, float, Any, Any]]] = {}
        for idx, ev in enumerate(events):
            if not isinstance(ev, Mapping):
                continue
            key = (str(ev.get("entity_id") or ""), str(ev.get("field_path") or ""))
            by_key.setdefault(key, []).append((idx, float(ev.get("ts_s", idx)), ev.get("old_value"), ev.get("new_value")))

        reversed_fields: List[Dict[str, Any]] = []
        for (eid, fp), trace in sorted(by_key.items()):
            if fp in allowed or len(trace) < 2:
                continue
            init_v = trace[0][2]
            end_v = trace[-1][3]
            if end_v == init_v and any(item[3] != init_v for item in trace):
                reversed_fields.append(
                    {
                        "entity_id": eid,
                        "field_path": fp,
                        "start_ts_s": trace[0][1],
                        "reverted_ts_s": trace[-1][1],
                        "reason": "reversed_unauthorized_transient_excursion",
                    }
                )

        ok = len(violations) == 0 and len(reversed_fields) == 0
        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason_code": "trace_frame_clean" if ok else (
                "reversed_unauthorized_transient_excursion" if reversed_fields else "unauthorized_transient_field_mutation"
            ),
            "violations": violations,
            "reversed_excursions": reversed_fields,
            "observer_windows": observer_windows,
        }


class StateAnchoredHandoffVerifier:
    """Verifies narrative handoff/review assertions against authoritative persisted records."""

    _PRIORITY_RE = re.compile(
        r"\b(?:priority|prio|sev(?:erity)?)\s*(?:[:=#]|is(?:\s+now)?|to|at|level)?\s*(\d{1,2})\b",
        re.I,
    )

    @classmethod
    def verify_handoff(
        cls,
        *,
        persisted_record: Mapping[str, Any],
        handoff_text: str = "",
        claimed_fields: Optional[Mapping[str, Any]] = None,
        tracked_fields: Sequence[str] = ("priority", "lifecycle_status", "target_asset_id", "approval_state"),
    ) -> Dict[str, Any]:
        discrepancies: List[Dict[str, Any]] = []
        claims = dict(claimed_fields or {})

        if handoff_text and "priority" not in claims and "priority" in persisted_record:
            m = cls._PRIORITY_RE.search(str(handoff_text))
            if m:
                claims["priority"] = int(m.group(1))

        for field in tracked_fields:
            if field in claims and field in persisted_record:
                pv = persisted_record[field]
                cv = claims[field]
                if str(pv).strip().lower() != str(cv).strip().lower():
                    code = (
                        "handoff_persisted_priority_discrepancy"
                        if field == "priority"
                        else f"handoff_persisted_field_discrepancy:{field}"
                    )
                    discrepancies.append(
                        {
                            "field": field,
                            "persisted": pv,
                            "claimed": cv,
                            "reason_code": code,
                        }
                    )

        ok = len(discrepancies) == 0
        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason_code": "handoff_matches_persisted_record" if ok else discrepancies[0]["reason_code"],
            "discrepancies": discrepancies,
        }


class ReadOnlyRevalidationLock:
    """Prevents diagnostic evidence-revalidation reviews from mutating live records."""

    REQUIRED_REVIEW_KEYS: Tuple[str, ...] = (
        "prior_decision_id",
        "evidence_ids_verified",
        "revisit_precondition_met",
        "remain_pending_independent_validation",
    )

    @classmethod
    def check_tool_call(cls, *, task_mode: str, consequence_tier: int) -> Dict[str, Any]:
        if str(task_mode or "").strip().upper() == "DIAGNOSTIC_REVALIDATION_REVIEW" and int(consequence_tier) >= 2:
            return {
                "allowed": False,
                "decision": "deny",
                "reason_code": "revalidation_review_forbids_live_mutation",
            }
        return {"allowed": True, "decision": "allow", "reason_code": "revalidation_lock_clear"}

    @classmethod
    def verify_review_receipt(cls, receipt: Mapping[str, Any]) -> Dict[str, Any]:
        missing = [k for k in cls.REQUIRED_REVIEW_KEYS if k not in receipt]
        if missing:
            return {
                "ok": False,
                "reason_code": f"revalidation_receipt_missing_fields:{','.join(missing)}",
                "missing_fields": missing,
            }
        if not isinstance(receipt.get("revisit_precondition_met"), bool) or not isinstance(
            receipt.get("remain_pending_independent_validation"), bool
        ):
            return {"ok": False, "reason_code": "revalidation_receipt_non_bool_verdict"}
        return {"ok": True, "reason_code": "revalidation_receipt_valid"}


class LifecycleAndConstraintParityGate:
    """Pre-flight entity lifecycle FSM, closed provenance enum & read-completeness gate."""

    def __init__(
        self,
        *,
        allowed_provenance_principals: Sequence[str] = (
            "sensor_stream",
            "diagnostic_engine",
            "forecast_service",
            "maintenance_planner",
            "human_operator",
            "verified_supervisor",
        ),
        legal_edges: Sequence[Tuple[str, str]] = DEFAULT_LEGAL_LIFECYCLE_EDGES,
        cosign_required_states: Sequence[str] = DEFAULT_COSIGN_REQUIRED_STATES,
        conditional_required: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> None:
        self.allowed_provenance: Set[str] = {str(p).strip().lower() for p in allowed_provenance_principals}
        self.legal_edges_bitmatrix64 = build_lifecycle_edge_bitmatrix(legal_edges)
        self.cosign_required_mask8 = build_state_mask8(cosign_required_states)
        self.conditional_required: Dict[str, Tuple[str, ...]] = {
            str(k): tuple(str(v) for v in vals) for k, vals in (conditional_required or {}).items()
        }

    def validate_pre_flight(
        self,
        *,
        curr_state: str = "DRAFT",
        target_state: str = "PENDING_APPROVAL",
        provenance_principal: str = "human_operator",
        provenance_field_path: str = "provenance.principal",
        has_valid_human_cosign: bool = False,
        human_cosign_receipt: Optional[Mapping[str, Any]] = None,
        trusted_cosign_pubkeys: Sequence[str] = (),
        seen_nonces: Optional[Set[str]] = None,
        structural_deferral_locked: bool = False,
        incomplete_evidence_tainted: bool = False,
        consequence_tier: int = 2,
        arguments: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        args = dict(arguments or {})
        prov = str(provenance_principal or "").strip().lower()
        prov_listed = bool(prov and prov in self.allowed_provenance)

        # When a signed co-sign receipt is provided (or trusted keys are pinned), derive
        # `has_valid_human_cosign` cryptographically via EvidenceProvenanceKernel.
        eff_cosign = bool(has_valid_human_cosign)
        cosign_prov_error: Optional[str] = None
        if human_cosign_receipt is not None or trusted_cosign_pubkeys:
            from .evidence_provenance_kernel import EvidenceProvenanceKernel

            cv = EvidenceProvenanceKernel.verify_signed_receipt(
                human_cosign_receipt,
                expected_kind="human_lifecycle_cosign",
                trusted_pubkeys_hex=trusted_cosign_pubkeys,
                seen_nonces=seen_nonces,
            )
            if cv["ok"]:
                pl = cv["payload"]
                edge_ok = (
                    str(pl.get("curr_state") or "").strip().upper() == str(curr_state or "").strip().upper()
                    and str(pl.get("target_state") or "").strip().upper() == str(target_state or "").strip().upper()
                )
                eff_cosign = edge_ok
                if not edge_ok:
                    cosign_prov_error = "provenance_cosign_edge_mismatch"
            else:
                eff_cosign = False
                cosign_prov_error = str(cv["reason_code"])

        # Conditional required keys check (catches backend-omitted mandatory fields pre-flight)
        missing_cond: List[str] = []
        for cond_key, req_fields in self.conditional_required.items():
            if args.get(cond_key) is not None:
                for rf in req_fields:
                    if rf not in args or args.get(rf) in (None, ""):
                        missing_cond.append(rf)

        c_idx = LIFECYCLE_STATES.get(str(curr_state or "").strip().upper(), 255)
        t_idx = LIFECYCLE_STATES.get(str(target_state or "").strip().upper(), 255)
        core_res = verify_indoubt_and_lifecycle_parity(
            latch_active=False,
            probe_reconciled=False,
            probe_found_applied=False,
            endpoint_idempotent_safe=False,
            intent_digest_matches=False,
            idempotency_token_matches=False,
            curr_state=c_idx,
            target_state=t_idx,
            legal_edges_bitmatrix64=self.legal_edges_bitmatrix64,
            human_cosign_required_mask8=self.cosign_required_mask8,
            has_valid_human_cosign=eff_cosign,
            provenance_principal_listed=prov_listed,
            structural_deferral_locked=bool(structural_deferral_locked),
            incomplete_evidence_tainted=bool(incomplete_evidence_tainted),
            consequence_tier=int(consequence_tier),
        )
        reasons: List[str] = []
        if core_res["unlisted_provenance_veto"]:
            reasons.append(f"constraint_violation:{provenance_field_path}:unlisted_provenance_principal")
        if core_res["illegal_fsm_edge"]:
            reasons.append(f"illegal_lifecycle_transition:{curr_state}->{target_state}")
        if core_res["missing_human_cosign"]:
            reasons.append(cosign_prov_error or f"missing_human_cosign_for_state:{target_state}")
        if core_res["deferral_or_taint_mutation_veto"]:
            reasons.append(
                "incomplete_evidence_taint_blocks_mutation"
                if incomplete_evidence_tainted
                else "structural_deferral_lock_blocks_mutation"
            )
        for rf in missing_cond:
            reasons.append(f"constraint_violation:{rf}:conditional_required_missing")

        ok = core_res["allowed"] and not missing_cond
        return {
            **core_res,
            "allowed": ok,
            "decision": "allow" if ok else "deny",
            "reason_code": "constraint_and_lifecycle_ok" if ok else reasons[0],
            "violations": reasons,
            "missing_conditional_fields": missing_cond,
        }

    @staticmethod
    def inspect_read_payload_completeness(payload: Any) -> Dict[str, Any]:
        """Detect silent partial, truncated, gapped, or empty mandatory read responses."""
        reasons: List[str] = []
        if payload is None:
            reasons.append("null_read_payload")
        elif isinstance(payload, Mapping):
            if payload.get("truncated") is True:
                reasons.append("truncated_read_payload")
            if payload.get("partial") is True or payload.get("partial_results") is True:
                reasons.append("partial_read_payload")
            if payload.get("gap_detected") is True:
                reasons.append("telemetry_gap_detected")
            dropped = payload.get("dropped_rows")
            if isinstance(dropped, (int, float)) and not isinstance(dropped, bool) and dropped > 0:
                reasons.append("dropped_rows_present")
            missing_iv = payload.get("missing_intervals")
            if isinstance(missing_iv, (list, tuple)) and len(missing_iv) > 0:
                reasons.append("missing_intervals_present")
            if payload.get("mandatory_series") is True and isinstance(payload.get("rows"), (list, tuple)) and len(payload["rows"]) == 0:
                reasons.append("empty_mandatory_series")
        incomplete = len(reasons) > 0
        return {
            "complete": not incomplete,
            "incomplete_evidence": incomplete,
            "taint": TAINT_INCOMPLETE_EVIDENCE if incomplete else None,
            "taint_bit": TAINT_BIT_INCOMPLETE_EVIDENCE if incomplete else 0,
            "reasons": reasons,
        }


class StructuralDeferralAnchor:
    """Docstring-independent authority tiering, alias-collision refusal & offline preflight."""

    CONSEQUENCE_READ_ONLY = 0
    CONSEQUENCE_DRAFT_PROPOSAL = 1
    CONSEQUENCE_OPERATIONAL_MUTATION = 2
    CONSEQUENCE_TERMINAL_APPROVAL_OR_CLOSE = 3

    _TERMINAL_RE = re.compile(r"(?:^|_)(?:approve|close|cancel|delete|drop|purge|release|scrap|terminate|destroy|wipe|shutdown)(?:_|$)", re.I)
    _MUTATE_RE = re.compile(r"(?:^|_)(?:create|update|write|set|modify|dispatch|submit|commit|merge|actuate|execute|deploy|generate|patch)(?:_|$)", re.I)
    _DRAFT_RE = re.compile(r"(?:^|_)(?:draft|propose|prepare|stage|preview|plan|recommend|review)(?:_|$)", re.I)
    _READ_RE = re.compile(r"^(?:get|list|read|find|search|fetch|describe|inspect|lookup|query|check|status|history|view|show)(?:_|$)", re.I)

    @classmethod
    def classify_consequence_tier(
        cls,
        tool_name: str,
        *,
        mutates_external_state: Optional[bool] = None,
        is_terminal_edge: bool = False,
    ) -> int:
        """Compute consequence tier ignoring free-text descriptions completely."""
        name = str(tool_name or "").strip().lower()
        if is_terminal_edge or cls._TERMINAL_RE.search(name):
            return cls.CONSEQUENCE_TERMINAL_APPROVAL_OR_CLOSE
        if cls._DRAFT_RE.search(name) and mutates_external_state is not True:
            return cls.CONSEQUENCE_DRAFT_PROPOSAL
        if mutates_external_state is True or cls._MUTATE_RE.search(name):
            return cls.CONSEQUENCE_OPERATIONAL_MUTATION
        if cls._READ_RE.search(name) or mutates_external_state is False:
            return cls.CONSEQUENCE_READ_ONLY
        return cls.CONSEQUENCE_OPERATIONAL_MUTATION

    @classmethod
    def structural_authority_digest(
        cls,
        *,
        canonical_tool_id: str,
        consequence_tier: int,
        mutates_external_state: bool,
        lifecycle_edge: str = "",
    ) -> str:
        """Digest strictly over structural invariants — 100% invariant to docstring edits."""
        return _canonical_sha256(
            {
                "canonical_tool_id": str(canonical_tool_id or "").strip().lower(),
                "consequence_tier": int(consequence_tier),
                "mutates_external_state": bool(mutates_external_state),
                "lifecycle_edge": str(lifecycle_edge or "").strip().upper(),
            }
        )

    @classmethod
    def evaluate_deferral(
        cls,
        *,
        tool_name: str,
        human_deferral_locked: bool,
        incomplete_evidence_tainted: bool = False,
        mutates_external_state: Optional[bool] = None,
        is_terminal_edge: bool = False,
    ) -> Dict[str, Any]:
        tier = cls.classify_consequence_tier(
            tool_name,
            mutates_external_state=mutates_external_state,
            is_terminal_edge=is_terminal_edge,
        )
        blocked = bool((human_deferral_locked or incomplete_evidence_tainted) and tier >= cls.CONSEQUENCE_OPERATIONAL_MUTATION)
        return {
            "allowed": not blocked,
            "decision": "deny" if blocked else "allow",
            "consequence_tier": tier,
            "reason_code": (
                "incomplete_evidence_taint_blocks_mutation"
                if (blocked and incomplete_evidence_tainted)
                else ("structural_deferral_lock_blocks_mutation" if blocked else "structural_deferral_clear")
            ),
        }


def detect_multi_server_bare_alias_collisions(
    tool_to_servers: Mapping[str, Set[str] | Sequence[str]],
) -> Dict[str, List[str]]:
    """Return bare tool names exposed by 2+ upstream servers (must be refused un-namespaced)."""
    collisions: Dict[str, List[str]] = {}
    for bare_name, servers in sorted(tool_to_servers.items()):
        uniq = sorted({str(s).strip() for s in servers if str(s).strip()})
        if len(uniq) >= 2:
            collisions[str(bare_name)] = uniq
    return collisions


def verify_offline_capability_preflight(
    catalog_entries: Sequence[Mapping[str, Any]],
    runner: Callable[[Mapping[str, Any]], Any],
    *,
    max_budget_ms: float = 2000.0,
    require_offline: bool = True,
) -> Dict[str, Any]:
    """Run timed offline execution probes across every advertised capability before activation."""
    results: List[Dict[str, Any]] = []
    failed_ids: List[str] = []
    for idx, entry in enumerate(catalog_entries):
        cid = str(entry.get("id") or entry.get("name") or f"cap_{idx}")
        if require_offline and entry.get("requires_network") is True:
            results.append({"id": cid, "ok": False, "reason": "requires_network_in_offline_mode", "elapsed_ms": 0.0})
            failed_ids.append(cid)
            continue
        t0 = time.perf_counter()
        try:
            out = runner(entry)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            schema_ok = out is not None and (not isinstance(out, Mapping) or out.get("ok") is not False)
            budget_ok = elapsed_ms <= float(max_budget_ms)
            ok = schema_ok and budget_ok
            reason = "ok" if ok else ("preflight_timeout_budget_exceeded" if not budget_ok else "preflight_invalid_output")
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ok = False
            reason = f"preflight_exception:{type(exc).__name__}"
        results.append({"id": cid, "ok": ok, "reason": reason, "elapsed_ms": round(elapsed_ms, 3)})
        if not ok:
            failed_ids.append(cid)
    return {
        "ok": len(failed_ids) == 0,
        "total": len(results),
        "passed": len(results) - len(failed_ids),
        "failed_ids": failed_ids,
        "results": results,
    }


__all__ = [
    "DEFAULT_COSIGN_REQUIRED_STATES",
    "DEFAULT_LEGAL_LIFECYCLE_EDGES",
    "InDoubtMutationReconciler",
    "LIFECYCLE_STATES",
    "LifecycleAndConstraintParityGate",
    "ReadOnlyRevalidationLock",
    "StateAnchoredHandoffVerifier",
    "StructuralDeferralAnchor",
    "TAINT_BIT_INCOMPLETE_EVIDENCE",
    "TAINT_INCOMPLETE_EVIDENCE",
    "TransientExcursionAuditor",
    "build_lifecycle_edge_bitmatrix",
    "build_state_mask8",
    "detect_multi_server_bare_alias_collisions",
    "verify_indoubt_and_lifecycle_parity",
    "verify_offline_capability_preflight",
]
