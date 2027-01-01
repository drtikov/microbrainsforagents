"""Autonomous Lease-Based Recovery Worker for enrolled effects (v0.56.0 / v0.57.0).

Strictly separates worker lease expiry from resource lock release:
  - Enforces `next_probe_at <= now` and route concurrency limits inside the claim TX.
  - Persists `(owner_incarnation, claim_seq, pending_probe_generation)` BEFORE probing receiver.
  - Consumes signed Ed25519 observation nonce + settles/aborts/closes/updates lock in ONE TX.
  - Provides `recover_pre_dispatch_reservation` for proven-unsent `RESERVED_AND_BURNED` slots.
  - Enforces irreversible retry closure via `EffectCoordinator.prepare_retry_in_tx`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, Optional, Sequence

from ..core.causal_effect_kernel import CausalEffectTx, EffectOutcome
from ..core.evidence_provenance_kernel import EvidenceProvenanceKernel
from .effect_coordinator import EffectCoordinator, make_resource_lock_key

RAPID_PROBE_DELAYS_S: tuple[float, ...] = (1.0, 5.0, 30.0)


class EffectRecoveryWorker:
    """Restartable lease-based recovery worker reconciling in-doubt slots via signed barrier probes."""

    def __init__(
        self,
        coordinator: EffectCoordinator,
        *,
        worker_id: str = "recovery-worker",
        owner_incarnation: Optional[str] = None,
        lease_ttl_s: float = 30.0,
    ) -> None:
        self.coordinator = coordinator
        self.worker_id = str(worker_id)
        self.owner_incarnation = str(owner_incarnation or f"{worker_id}:{os.getpid()}:{time.monotonic_ns()}")
        self.lease_ttl_s = float(lease_ttl_s)

    def acquire_recovery_lease_and_bump_fence(
        self,
        *,
        slot_id: str,
        now: Optional[float] = None,
        respect_next_probe_at: bool = True,
        concurrency_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        ts = float(time.time() if now is None else now)
        conc_cap = int(concurrency_limit or self.coordinator.route.concurrency_limit)
        with self.coordinator.host.registry.transaction(True) as db:
            rec = db.execute("SELECT * FROM effect_recovery WHERE slot_id=?", (slot_id,)).fetchone()
            eff = CausalEffectTx.get_effect_in_tx(db, slot_id)
            bind = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
            if rec is None or eff is None or bind is None:
                return {"ok": False, "reason": "unknown_slot"}
            if bind["final_disposition"] is not None:
                return {
                    "ok": False,
                    "action": "closed",
                    "state": str(eff["state"]),
                    "final_disposition": str(bind["final_disposition"]),
                    "reason": str(bind["final_disposition"]),
                }
            state = str(eff["state"])
            if state == EffectOutcome.COMMITTED:
                return {
                    "ok": True,
                    "action": "already_committed",
                    "state": state,
                    "receipt": eff["receipt"],
                    "originating_execution_id": str(eff["originating_execution_id"]),
                }
            if state == EffectOutcome.ISOLATED_VIOLATION:
                return {"ok": False, "action": "isolated", "state": state, "reason": "isolated_violation"}
            if int(rec["probes_used"]) >= int(rec["max_probes"]):
                rkey = make_resource_lock_key(
                    bind["tenant"], bind["site"], bind["receiver_namespace"], bind["target_resource"]
                )
                db.execute(
                    "UPDATE effect_recovery SET parked=1, last_cause='probe_cap_exhausted', "
                    "wait_reason='parked_probe_cap', owner_lease=NULL, owner_incarnation=NULL, "
                    "lease_expires_at=0, updated_at=? WHERE slot_id=?",
                    (ts, slot_id),
                )
                db.execute(
                    "UPDATE effect_locks SET lock_state='PARKED_AMBIGUOUS' WHERE resource_key=? AND slot_id=?",
                    (rkey, slot_id),
                )
                return {"ok": False, "action": "parked", "reason": "probe_cap_exhausted", "lock_retained": True}

            cur_owner = rec["owner_lease"]
            cur_exp = float(rec["lease_expires_at"] or 0.0)
            if cur_owner and str(cur_owner) != self.worker_id and cur_exp > ts:
                return {"ok": False, "action": "busy", "reason": "recovery_lease_held"}

            if respect_next_probe_at and float(rec["next_probe_at"] or 0.0) > ts:
                return {
                    "ok": False,
                    "action": "not_due",
                    "reason": "next_probe_at_not_reached",
                    "next_probe_at": float(rec["next_probe_at"]),
                }

            active_route_leases = int(
                db.execute(
                    "SELECT COUNT(*) FROM effect_recovery r "
                    "JOIN effect_bindings b ON b.slot_id = r.slot_id "
                    "WHERE b.route_id=? AND r.slot_id!=? AND r.owner_incarnation IS NOT NULL "
                    "AND r.lease_expires_at > ?",
                    (str(bind["route_id"]), slot_id, ts),
                ).fetchone()[0]
            )
            if active_route_leases >= conc_cap:
                return {"ok": False, "action": "capacity", "reason": "route_concurrency_limit"}

            next_probe_gen = max(int(eff["fence_generation"]), int(rec["pending_probe_generation"])) + 1
            step = int(rec["rapid_step"])
            delay = RAPID_PROBE_DELAYS_S[step] if step < len(RAPID_PROBE_DELAYS_S) else 60.0
            new_claim_seq = int(rec["claim_seq"]) + 1
            cur = db.execute(
                "UPDATE effect_recovery SET owner_lease=?, owner_incarnation=?, claim_seq=?, "
                "lease_expires_at=?, pending_probe_generation=?, probes_used=probes_used+1, rapid_step=?, "
                "next_probe_at=?, wait_reason='probing', updated_at=? "
                "WHERE slot_id=? AND claim_seq=?",
                (
                    self.worker_id,
                    self.owner_incarnation,
                    new_claim_seq,
                    ts + self.lease_ttl_s,
                    next_probe_gen,
                    step + 1,
                    ts + delay,
                    ts,
                    slot_id,
                    int(rec["claim_seq"]),
                ),
            )
            if cur.rowcount != 1:
                return {"ok": False, "action": "busy", "reason": "claim_seq_conflict"}
            return {
                "ok": True,
                "action": "probe",
                "slot_id": slot_id,
                "state": state,
                "claim_seq": new_claim_seq,
                "prior_fence_generation": int(eff["fence_generation"]),
                "pending_probe_generation": next_probe_gen,
                "receiver_namespace": str(bind["receiver_namespace"]),
                "receiver_epoch": str(bind["receiver_epoch"]),
                "target_resource": str(bind["target_resource"]),
                "originating_execution_id": str(eff["originating_execution_id"]),
                "sends_used": int(rec["sends_used"]),
                "max_sends": int(rec["max_sends"]),
            }

    def recover_pre_dispatch_reservation(
        self,
        *,
        slot_id: str,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Cancel a stale `RESERVED_AND_BURNED` slot when registry proves ZERO dispatch claims occurred."""
        ts = float(time.time() if now is None else now)
        with self.coordinator.host.registry.transaction(True) as db:
            rec = db.execute("SELECT * FROM effect_recovery WHERE slot_id=?", (slot_id,)).fetchone()
            eff = CausalEffectTx.get_effect_in_tx(db, slot_id)
            bind = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
            if rec is None or eff is None or bind is None:
                return {"ok": False, "reason": "unknown_slot"}
            if bind["final_disposition"] is not None:
                return {
                    "ok": False,
                    "action": "closed",
                    "final_disposition": str(bind["final_disposition"]),
                }
            if str(eff["state"]) != EffectOutcome.RESERVED_AND_BURNED:
                return {"ok": False, "reason": "not_reserved_state", "state": str(eff["state"])}
            if float(rec["lease_expires_at"] or 0.0) > ts and rec["owner_lease"]:
                return {"ok": False, "action": "busy", "reason": "initial_reservation_lease_active"}
            attempt_cnt = int(
                db.execute("SELECT COUNT(*) FROM effect_attempts WHERE slot_id=?", (slot_id,)).fetchone()[0]
            )
            has_dispatched_ev = (
                db.execute(
                    "SELECT 1 FROM cek_events WHERE slot_id=? AND kind='dispatched' LIMIT 1",
                    (slot_id,),
                ).fetchone()
                is not None
            )
            if attempt_cnt > 0 or int(rec["sends_used"]) > 0 or has_dispatched_ev:
                return {"ok": False, "reason": "dispatch_claim_exists_requires_probe"}

            CausalEffectTx.transition_post_io_in_tx(
                db,
                slot_id=slot_id,
                execution_id=str(eff["originating_execution_id"]),
                new_state=EffectOutcome.ABORTED_PROVEN,
                receipt=None,
                reason="cancelled_pre_dispatch_proven_unsent",
                expected_fence_generation=int(eff["fence_generation"]),
                allowed_prev_states=(EffectOutcome.RESERVED_AND_BURNED,),
                now=ts,
            )
            rkey = make_resource_lock_key(
                bind["tenant"], bind["site"], bind["receiver_namespace"], bind["target_resource"]
            )
            lrow = db.execute("SELECT fence_generation FROM effect_locks WHERE resource_key=?", (rkey,)).fetchone()
            lock_gen = int(lrow[0]) if lrow is not None else int(eff["fence_generation"])
            self.coordinator._release_lock_in_tx(
                db,
                resource_lock_key=rkey,
                slot_id=slot_id,
                fence_generation=lock_gen,
                final_disposition="CANCELLED_PRE_DISPATCH",
            )
            db.execute(
                "UPDATE effect_recovery SET owner_lease=NULL, owner_incarnation=NULL, "
                "claim_seq=claim_seq+1, lease_expires_at=0, wait_reason='cancelled_pre_dispatch', "
                "updated_at=? WHERE slot_id=?",
                (ts, slot_id),
            )
            return {
                "ok": True,
                "action": "cancelled_pre_dispatch",
                "state": EffectOutcome.ABORTED_PROVEN,
                "final_disposition": "CANCELLED_PRE_DISPATCH",
                "slot_id": slot_id,
                "lock_retained": False,
                "earned_new_completion": False,
            }

    def reconcile_slot(
        self,
        *,
        slot_id: str,
        reconciling_execution_id: str,
        receiver: Any,
        trusted_receiver_pubkeys_hex: Sequence[str],
        now: Optional[float] = None,
        retry_apply_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        has_valid_authority_for_retry: bool = False,
        force_close_retries: bool = False,
        respect_next_probe_at: bool = True,
        concurrency_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        ts = float(time.time() if now is None else now)
        lease = self.acquire_recovery_lease_and_bump_fence(
            slot_id=slot_id,
            now=ts,
            respect_next_probe_at=respect_next_probe_at,
            concurrency_limit=concurrency_limit,
        )
        if not lease.get("ok"):
            return lease
        if lease.get("action") == "already_committed":
            return {
                "ok": True,
                "state": EffectOutcome.COMMITTED,
                "reason": "already_committed",
                "slot_id": slot_id,
                "originating_execution_id": lease["originating_execution_id"],
                "prior_execution": lease["originating_execution_id"] != reconciling_execution_id,
                "earned_new_completion": False,
                "receipt": lease["receipt"],
            }

        probe_gen = int(lease["pending_probe_generation"])
        prior_gen = int(lease["prior_fence_generation"])
        claim_seq = int(lease["claim_seq"])
        probe_resp = receiver.fence_and_probe(
            namespace=lease["receiver_namespace"],
            resource_key=lease["target_resource"],
            slot_id=slot_id,
            expected_epoch=lease["receiver_epoch"],
            new_generation=probe_gen,
        )

        if not probe_resp.get("ok"):
            cause = str(probe_resp.get("outcome") or "probe_failed")
            with self.coordinator.host.registry.transaction(True) as db:
                db.execute(
                    "UPDATE effect_recovery SET last_cause=?, wait_reason=?, owner_lease=NULL, "
                    "owner_incarnation=NULL, lease_expires_at=0, updated_at=? "
                    "WHERE slot_id=? AND claim_seq=?",
                    (cause, cause, ts, slot_id, claim_seq),
                )
            return {
                "ok": False,
                "state": EffectOutcome.IN_DOUBT_FENCED,
                "reason": cause,
                "slot_id": slot_id,
                "lock_retained": True,
                "earned_new_completion": False,
            }

        signed = probe_resp.get("signed_provenance_receipt")
        ver = EvidenceProvenanceKernel.verify_receiver_fence_probe_receipt(
            signed,
            trusted_pubkeys_hex=trusted_receiver_pubkeys_hex,
            expected_namespace=lease["receiver_namespace"],
            expected_receiver_epoch=lease["receiver_epoch"],
            expected_resource_key=lease["target_resource"],
            expected_slot_id=slot_id,
            min_fence_generation=probe_gen,
        )
        if not ver.get("ok"):
            with self.coordinator.host.registry.transaction(True) as db:
                db.execute(
                    "UPDATE effect_recovery SET owner_lease=NULL, owner_incarnation=NULL, "
                    "lease_expires_at=0, updated_at=? WHERE slot_id=? AND claim_seq=?",
                    (ts, slot_id, claim_seq),
                )
            return {
                "ok": False,
                "state": EffectOutcome.IN_DOUBT_FENCED,
                "reason": str(ver.get("reason_code") or "probe_signature_invalid"),
                "slot_id": slot_id,
                "lock_retained": True,
                "earned_new_completion": False,
            }

        # Single atomic transaction: verify CAS + consume nonce + settle/abort/close + lock update + export pin!
        ready_for_retry = False
        with self.coordinator.host.registry.transaction(True) as db:
            rec_now = db.execute("SELECT * FROM effect_recovery WHERE slot_id=?", (slot_id,)).fetchone()
            if (
                rec_now is None
                or int(rec_now["claim_seq"]) != claim_seq
                or str(rec_now["owner_incarnation"] or "") != self.owner_incarnation
            ):
                return {
                    "ok": False,
                    "state": EffectOutcome.IN_DOUBT_FENCED,
                    "reason": "recovery_lease_lost_before_ingest",
                    "slot_id": slot_id,
                    "lock_retained": True,
                    "earned_new_completion": False,
                }
            dup = db.execute(
                "SELECT 1 FROM effect_observations WHERE issuer=? AND nonce=?",
                (ver["pubkey_hex"], ver["nonce"]),
            ).fetchone()
            if dup is not None:
                return {
                    "ok": False,
                    "state": EffectOutcome.IN_DOUBT_FENCED,
                    "reason": "probe_nonce_replayed",
                    "slot_id": slot_id,
                    "lock_retained": True,
                    "earned_new_completion": False,
                }
            db.execute(
                "INSERT INTO effect_observations("
                "issuer, nonce, slot_id, probe_generation, receiver_epoch, barrier_cursor, "
                "retention_floor_cursor, probe_outcome, evidence_digest, recorded_at, "
                "claim_seq, signed_receipt_json"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    ver["pubkey_hex"],
                    ver["nonce"],
                    slot_id,
                    probe_gen,
                    str(probe_resp["receiver_epoch"]),
                    int(probe_resp["barrier_cursor"]),
                    int(probe_resp["retention_floor_cursor"]),
                    str(probe_resp["outcome"]),
                    str(ver["payload"].get("receipt_digest") or ""),
                    ts,
                    claim_seq,
                    json.dumps(signed, sort_keys=True, separators=(",", ":")),
                ),
            )
            receipt = probe_resp.get("receipt")
            if probe_resp["outcome"] == "applied" and receipt is not None:
                settled = self.coordinator.settle_from_receipt_in_tx(
                    db,
                    slot_id=slot_id,
                    execution_id=reconciling_execution_id,
                    expected_fence_generation=prior_gen,
                    receipt=receipt,
                    reason="reconciled_committed_from_receiver",
                    allowed_prev_states=(
                        EffectOutcome.RESERVED_AND_BURNED,
                        EffectOutcome.DISPATCHED,
                        EffectOutcome.IN_DOUBT_FENCED,
                    ),
                    new_fence_generation=probe_gen,
                    now=ts,
                )
                settled["earned_new_completion"] = False
                return settled

            bind = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
            CausalEffectTx.transition_post_io_in_tx(
                db,
                slot_id=slot_id,
                execution_id=reconciling_execution_id,
                new_state=EffectOutcome.ABORTED_PROVEN,
                receipt=None,
                reason="fenced_non_arrival_proven",
                expected_fence_generation=prior_gen,
                allowed_prev_states=(
                    EffectOutcome.RESERVED_AND_BURNED,
                    EffectOutcome.DISPATCHED,
                    EffectOutcome.IN_DOUBT_FENCED,
                ),
                new_fence_generation=probe_gen,
                now=ts,
            )
            if (
                force_close_retries
                or not has_valid_authority_for_retry
                or int(lease["sends_used"]) >= int(lease["max_sends"])
            ):
                rkey = make_resource_lock_key(
                    bind["tenant"], bind["site"], bind["receiver_namespace"], bind["target_resource"]
                )
                lrow = db.execute(
                    "SELECT fence_generation FROM effect_locks WHERE resource_key=?", (rkey,)
                ).fetchone()
                lock_gen = int(lrow[0]) if lrow is not None else probe_gen
                self.coordinator._release_lock_in_tx(
                    db,
                    resource_lock_key=rkey,
                    slot_id=slot_id,
                    fence_generation=lock_gen,
                    final_disposition="ABORTED_RETRIES_CLOSED",
                )
                db.execute(
                    "UPDATE effect_recovery SET owner_lease=NULL, owner_incarnation=NULL, "
                    "lease_expires_at=0, wait_reason='aborted_retries_closed', updated_at=? WHERE slot_id=?",
                    (ts, slot_id),
                )
                return {
                    "ok": False,
                    "state": EffectOutcome.ABORTED_PROVEN,
                    "final_disposition": "ABORTED_RETRIES_CLOSED",
                    "reason": "fenced_non_arrival_retries_closed",
                    "slot_id": slot_id,
                    "lock_retained": False,
                    "earned_new_completion": False,
                }
            # Bump lock to probe_gen so prepare_retry_in_tx matches exact (resource_key, slot_id, probe_gen)
            rkey = make_resource_lock_key(
                bind["tenant"], bind["site"], bind["receiver_namespace"], bind["target_resource"]
            )
            db.execute(
                "UPDATE effect_locks SET fence_generation=? WHERE resource_key=? AND slot_id=?",
                (probe_gen, rkey, slot_id),
            )
            db.execute(
                "UPDATE effect_recovery SET owner_lease=NULL, owner_incarnation=NULL, "
                "lease_expires_at=0, wait_reason='retry_ready', updated_at=? WHERE slot_id=?",
                (ts, slot_id),
            )
            ready_for_retry = True

        if not ready_for_retry:
            return {"ok": False, "state": EffectOutcome.ABORTED_PROVEN, "slot_id": slot_id}

        if retry_apply_fn is None:
            return {
                "ok": False,
                "state": EffectOutcome.ABORTED_PROVEN,
                "reason": "fenced_non_arrival_proven_ready_for_retry",
                "slot_id": slot_id,
                "next_generation": probe_gen + 1,
                "earned_new_completion": False,
            }

        retry_gen = probe_gen + 1
        with self.coordinator.host.registry.transaction(True) as db:
            prep = self.coordinator.prepare_retry_in_tx(
                db,
                slot_id=slot_id,
                expected_probe_generation=probe_gen,
                new_generation=retry_gen,
                now=ts,
            )
            if not prep.get("ok"):
                return {
                    "ok": False,
                    "state": EffectOutcome.ABORTED_PROVEN,
                    "reason": str(prep.get("reason") or "retry_denied"),
                    "slot_id": slot_id,
                    "earned_new_completion": False,
                }
        return self.coordinator.execute_and_settle(
            slot_id=slot_id,
            execution_id=reconciling_execution_id,
            attempt_seq=int(lease["sends_used"]) + 1,
            expected_fence_generation=retry_gen,
            worker_owner=self.worker_id,
            owner_incarnation=self.owner_incarnation,
            policy_epoch="retry",
            authorization_digest="retry_authorized",
            apply_fn=retry_apply_fn,
        )


__all__ = ["EffectRecoveryWorker", "RAPID_PROBE_DELAYS_S"]
