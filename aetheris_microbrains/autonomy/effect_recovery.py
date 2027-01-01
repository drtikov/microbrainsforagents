"""Autonomous Lease-Based Recovery Worker for enrolled effects (v0.56.0).

Strictly separates worker lease expiry from resource lock release:
  - Worker leases allow another process to take over probing after a crash.
  - `effect_locks` remain held under uncertainty (`in_doubt_fenced`, `epoch_mismatch`,
    `parked=1`, `isolated_violation`) so unrelated resources continue safely.
  - Persists `pending_probe_generation` BEFORE calling `receiver.fence_and_probe(...)`.
  - Enforces rapid probe schedule (+1s, +5s, +30s), lifetime probe cap (12),
    and total send cap (2).
"""

from __future__ import annotations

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
        lease_ttl_s: float = 30.0,
    ) -> None:
        self.coordinator = coordinator
        self.worker_id = str(worker_id)
        self.lease_ttl_s = float(lease_ttl_s)

    def acquire_recovery_lease_and_bump_fence(
        self,
        *,
        slot_id: str,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Claim a recovery lease and persist `pending_probe_generation` BEFORE probing the receiver."""
        ts = float(time.time() if now is None else now)
        with self.coordinator.host.registry.transaction(True) as db:
            rec = db.execute("SELECT * FROM effect_recovery WHERE slot_id=?", (slot_id,)).fetchone()
            eff = CausalEffectTx.get_effect_in_tx(db, slot_id)
            bind = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
            if rec is None or eff is None or bind is None:
                return {"ok": False, "reason": "unknown_slot"}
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
                    "UPDATE effect_recovery SET parked=1, last_cause='probe_cap_exhausted', updated_at=? WHERE slot_id=?",
                    (ts, slot_id),
                )
                db.execute(
                    "UPDATE effect_locks SET lock_state='PARKED_AMBIGUOUS' WHERE resource_key=? AND slot_id=?",
                    (rkey, slot_id),
                )
                return {"ok": False, "action": "parked", "reason": "probe_cap_exhausted", "lock_retained": True}
            cur_owner = rec["owner_lease"]
            cur_exp = float(rec["lease_expires_at"] or 0.0)
            if (
                cur_owner
                and str(cur_owner) != self.worker_id
                and cur_exp > ts
                and state != EffectOutcome.DISPATCHED
            ):
                return {"ok": False, "action": "busy", "reason": "recovery_lease_held"}

            next_probe_gen = max(int(eff["fence_generation"]), int(rec["pending_probe_generation"])) + 1
            step = int(rec["rapid_step"])
            delay = RAPID_PROBE_DELAYS_S[step] if step < len(RAPID_PROBE_DELAYS_S) else 60.0
            db.execute(
                "UPDATE effect_recovery SET owner_lease=?, lease_expires_at=?, "
                "pending_probe_generation=?, probes_used=probes_used+1, rapid_step=?, "
                "next_probe_at=?, updated_at=? WHERE slot_id=?",
                (self.worker_id, ts + self.lease_ttl_s, next_probe_gen, step + 1, ts + delay, ts, slot_id),
            )
            return {
                "ok": True,
                "action": "probe",
                "slot_id": slot_id,
                "state": state,
                "prior_fence_generation": int(eff["fence_generation"]),
                "pending_probe_generation": next_probe_gen,
                "receiver_namespace": str(bind["receiver_namespace"]),
                "receiver_epoch": str(bind["receiver_epoch"]),
                "target_resource": str(bind["target_resource"]),
                "originating_execution_id": str(eff["originating_execution_id"]),
                "sends_used": int(rec["sends_used"]),
                "max_sends": int(rec["max_sends"]),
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
    ) -> Dict[str, Any]:
        """Fence receiver, verify Ed25519 probe receipt, settle/abort/park, never dropping uncertain locks."""
        ts = float(time.time() if now is None else now)
        lease = self.acquire_recovery_lease_and_bump_fence(slot_id=slot_id, now=ts)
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
        probe_resp = receiver.fence_and_probe(
            namespace=lease["receiver_namespace"],
            resource_key=lease["target_resource"],
            slot_id=slot_id,
            expected_epoch=lease["receiver_epoch"],
            new_generation=probe_gen,
        )

        # Epoch mismatch or receiver failure keeps lock held (never falsely conclude absence)
        if not probe_resp.get("ok"):
            cause = str(probe_resp.get("outcome") or "probe_failed")
            with self.coordinator.host.registry.transaction(True) as db:
                db.execute(
                    "UPDATE effect_recovery SET last_cause=?, updated_at=? WHERE slot_id=?",
                    (cause, ts, slot_id),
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
            return {
                "ok": False,
                "state": EffectOutcome.IN_DOUBT_FENCED,
                "reason": str(ver.get("reason_code") or "probe_signature_invalid"),
                "slot_id": slot_id,
                "lock_retained": True,
                "earned_new_completion": False,
            }

        # Atomically consume nonce in effect_observations (replay defense)
        with self.coordinator.host.registry.transaction(True) as db:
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
                "retention_floor_cursor, probe_outcome, evidence_digest, recorded_at"
                ") VALUES(?,?,?,?,?,?,?,?,?,?)",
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
                ),
            )

        receipt = probe_resp.get("receipt")
        if probe_resp["outcome"] == "applied" and receipt is not None:
            settled = self.coordinator.settle_from_receipt(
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

        # Proven absent through barrier cursor
        with self.coordinator.host.registry.transaction(True) as db:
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
            if force_close_retries or not has_valid_authority_for_retry or int(lease["sends_used"]) >= int(lease["max_sends"]):
                rkey = make_resource_lock_key(
                    bind["tenant"], bind["site"], bind["receiver_namespace"], bind["target_resource"]
                )
                self.coordinator._release_lock_in_tx(
                    db,
                    resource_lock_key=rkey,
                    slot_id=slot_id,
                    fence_generation=int(db.execute("SELECT fence_generation FROM effect_locks WHERE resource_key=?", (rkey,)).fetchone()[0]),
                    final_disposition="ABORTED_RETRIES_CLOSED",
                )
                return {
                    "ok": False,
                    "state": EffectOutcome.ABORTED_PROVEN,
                    "reason": "fenced_non_arrival_retries_closed",
                    "slot_id": slot_id,
                    "lock_retained": False,
                    "earned_new_completion": False,
                }

        # Bounded retry (attempt_seq=2) with generation strictly above probe fence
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
            db.execute(
                "UPDATE cek_effects SET state=?, fence_generation=?, updated_at=? WHERE slot_id=? AND state=?",
                (EffectOutcome.RESERVED_AND_BURNED, retry_gen, ts, slot_id, EffectOutcome.ABORTED_PROVEN),
            )
            db.execute(
                "UPDATE effect_locks SET fence_generation=? WHERE slot_id=?",
                (retry_gen, slot_id),
            )
        return self.coordinator.execute_and_settle(
            slot_id=slot_id,
            execution_id=reconciling_execution_id,
            attempt_seq=int(lease["sends_used"]) + 1,
            expected_fence_generation=retry_gen,
            worker_owner=self.worker_id,
            policy_epoch="retry",
            authorization_digest="retry_authorized",
            apply_fn=retry_apply_fn,
        )


__all__ = ["EffectRecoveryWorker", "RAPID_PROBE_DELAYS_S"]
