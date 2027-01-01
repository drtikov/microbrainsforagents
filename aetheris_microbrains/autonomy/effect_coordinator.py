"""Unified EffectCoordinator for enrolled `close_order` mutations (v0.56.0).

Single writer per fact inside `host.registry` (`delivery.sqlite` WAL):
  - Normalizes requests `(tenant, site, upstream_request_id, logical_step)` -> immutable IntentSpec + EffectSlot
  - Rejects conflicting payloads/targets under the same request binding
  - Co-commits `cek_*`, `effect_bindings`, `effect_locks`, `effect_attempts`, `effect_recovery`,
    `effect_exports`, and `v8_effects` compatibility projection in ONE `BEGIN IMMEDIATE` transaction
  - Releases `effect_locks` ONLY on final disposition (`COMMITTED_VERIFIED`, `CANCELLED_PRE_DISPATCH`,
    or `ABORTED_RETRIES_CLOSED`) — never on worker lease expiry
  - Supports deterministic opt-in child-process crash barriers via `AETHERIS_EFFECT_FAULT_POINT`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from ..core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityToken
from ..core.causal_effect_kernel import (
    AttemptFence,
    CausalEffectTx,
    DeploymentDescriptor,
    EffectOutcome,
    EffectSlot,
    ExecutionContext,
    IntentSpec,
    canonical_digest,
    canonical_encode,
)
from .effect_store import Effects
from .verification import digest

SCHEMA_VERSION_V056 = 1

FINAL_LOCK_RELEASE_DISPOSITIONS = frozenset(
    {"COMMITTED_VERIFIED", "CANCELLED_PRE_DISPATCH", "ABORTED_RETRIES_CLOSED"}
)

EFFECT_SCHEMA_SQL: Tuple[str, ...] = (
    (
        "CREATE TABLE IF NOT EXISTS effect_schema_migrations("
        "version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS effect_bindings("
        "binding_key TEXT PRIMARY KEY, "
        "slot_id TEXT NOT NULL UNIQUE, "
        "intent_id TEXT NOT NULL, "
        "tenant TEXT NOT NULL, "
        "site TEXT NOT NULL, "
        "upstream_request_id TEXT NOT NULL, "
        "logical_step TEXT NOT NULL, "
        "receiver_namespace TEXT NOT NULL, "
        "target_resource TEXT NOT NULL, "
        "expected_revision INTEGER NOT NULL, "
        "payload_sha256 TEXT NOT NULL, "
        "evidence_refs_json TEXT NOT NULL, "
        "legacy_operation TEXT UNIQUE, "
        "route_id TEXT NOT NULL, "
        "route_version INTEGER NOT NULL, "
        "profile_digest TEXT NOT NULL, "
        "originating_execution_id TEXT NOT NULL, "
        "receiver_id TEXT NOT NULL, "
        "receiver_epoch TEXT NOT NULL, "
        "baseline_cursor INTEGER NOT NULL, "
        "protected_scope_json TEXT NOT NULL, "
        "final_disposition TEXT, "
        "created_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS effect_locks("
        "resource_key TEXT PRIMARY KEY, "
        "slot_id TEXT NOT NULL, "
        "fence_generation INTEGER NOT NULL, "
        "acquired_at REAL NOT NULL, "
        "lock_state TEXT NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS effect_attempts("
        "slot_id TEXT NOT NULL, "
        "attempt_seq INTEGER NOT NULL, "
        "attempt_id TEXT NOT NULL UNIQUE, "
        "fence_generation INTEGER NOT NULL, "
        "execution_id TEXT NOT NULL, "
        "worker_owner TEXT NOT NULL, "
        "policy_epoch TEXT NOT NULL, "
        "authorization_digest TEXT NOT NULL, "
        "dispatched_at REAL NOT NULL, "
        "ack_state TEXT NOT NULL, "
        "PRIMARY KEY(slot_id, attempt_seq))"
    ),
    (
        "CREATE TABLE IF NOT EXISTS effect_recovery("
        "slot_id TEXT PRIMARY KEY, "
        "owner_lease TEXT, "
        "lease_expires_at REAL NOT NULL DEFAULT 0, "
        "pending_probe_generation INTEGER NOT NULL, "
        "next_probe_at REAL NOT NULL, "
        "sends_used INTEGER NOT NULL DEFAULT 0, "
        "max_sends INTEGER NOT NULL DEFAULT 2, "
        "probes_used INTEGER NOT NULL DEFAULT 0, "
        "max_probes INTEGER NOT NULL DEFAULT 12, "
        "rapid_step INTEGER NOT NULL DEFAULT 0, "
        "parked INTEGER NOT NULL DEFAULT 0, "
        "last_cause TEXT NOT NULL DEFAULT '', "
        "updated_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS effect_observations("
        "issuer TEXT NOT NULL, "
        "nonce TEXT NOT NULL, "
        "slot_id TEXT NOT NULL, "
        "probe_generation INTEGER NOT NULL, "
        "receiver_epoch TEXT NOT NULL, "
        "barrier_cursor INTEGER NOT NULL, "
        "retention_floor_cursor INTEGER NOT NULL, "
        "probe_outcome TEXT NOT NULL, "
        "evidence_digest TEXT NOT NULL, "
        "recorded_at REAL NOT NULL, "
        "PRIMARY KEY(issuer, nonce))"
    ),
    (
        "CREATE TABLE IF NOT EXISTS effect_exports("
        "slot_id TEXT PRIMARY KEY, "
        "evidence_revision INTEGER NOT NULL, "
        "outbox_event_head TEXT NOT NULL, "
        "outbox_max_seq INTEGER NOT NULL, "
        "receiver_barrier_cursor INTEGER NOT NULL, "
        "artifact_path TEXT NOT NULL, "
        "artifact_digest TEXT, "
        "publication_state TEXT NOT NULL, "
        "updated_at REAL NOT NULL)"
    ),
)


def maybe_trigger_fault_barrier(point: str) -> None:
    """Opt-in deterministic crash-injection barrier controlled by `AETHERIS_EFFECT_FAULT_POINT`."""
    target = os.environ.get("AETHERIS_EFFECT_FAULT_POINT", "").strip()
    if not target or target != point:
        return
    print(f"BARRIER_HIT:{point}", flush=True)
    # Wait for parent TerminateProcess/SIGKILL; exit if stdin closes cleanly.
    try:
        sys.stdin.read(1)
    except OSError:
        pass
    os._exit(99)


def make_binding_key(tenant: str, site: str, upstream_request_id: str, logical_step: str = "close_order") -> str:
    return canonical_digest(["request-binding/1", str(tenant), str(site), str(upstream_request_id), str(logical_step)])


def make_resource_lock_key(tenant: str, site: str, receiver_namespace: str, target_resource: str) -> str:
    return canonical_digest(["resource-lock/1", str(tenant), str(site), str(receiver_namespace), str(target_resource)])


@dataclass(frozen=True)
class EffectRouteConfig:
    route_id: str = "close_order_v1"
    route_version: int = 1
    receiver_namespace: str = "orders_v1"
    logical_step: str = "close_order"
    tool_name: str = "close"
    policy_version: str = "v9/1"
    profile_digest: str = ""
    max_sends: int = 2
    max_probes: int = 12
    concurrency_limit: int = 8
    audience: str = ENROLLED_EFFECT_AUDIENCE


class EffectCoordinator:
    """Single-authority coordinator unifying host registry, outbox, locks, and Orders v2 receiver."""

    def __init__(self, host: Any, route: Optional[EffectRouteConfig] = None) -> None:
        self.host = host
        self.route = route or EffectRouteConfig()
        self.effects = Effects(host)
        if not getattr(host, "readonly", False):
            self.migrate()

    def migrate(self) -> None:
        with self.host.registry.transaction(True) as db:
            CausalEffectTx.ensure_schema(db)
            for stmt in EFFECT_SCHEMA_SQL:
                db.execute(stmt)
            row = db.execute("SELECT MAX(version) FROM effect_schema_migrations").fetchone()
            cur_v = int(row[0] or 0) if row is not None else 0
            if cur_v < SCHEMA_VERSION_V056:
                db.execute(
                    "INSERT OR IGNORE INTO effect_schema_migrations(version, applied_at) VALUES(?,?)",
                    (SCHEMA_VERSION_V056, time.time()),
                )

    def normalize_request(
        self,
        *,
        tenant: str,
        site: str,
        upstream_request_id: str,
        target_resource: str,
        expected_revision: int,
        payload: Mapping[str, Any],
        deployment: DeploymentDescriptor,
        execution_arm: str = "default",
        policy_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        pv = str(policy_version or self.route.policy_version)
        intent = IntentSpec(
            tenant=str(tenant),
            site=str(site),
            upstream_request_id=str(upstream_request_id),
            target_resource=str(target_resource),
            expected_revision=int(expected_revision),
            transition_spec={
                "operation": self.route.logical_step,
                "to_status": "closed",
                "to_version": int(expected_revision) + 1,
            },
        )
        slot = EffectSlot(intent.intent_id(), self.route.receiver_namespace, self.route.logical_step)
        execution = ExecutionContext(intent.intent_id(), deployment.deployment_id(), execution_arm, pv)
        norm_payload = json.loads(canonical_encode(dict(payload)))
        payload_sha = canonical_digest(norm_payload)
        binding_key = make_binding_key(tenant, site, upstream_request_id, self.route.logical_step)
        resource_key = make_resource_lock_key(tenant, site, self.route.receiver_namespace, target_resource)
        return {
            "intent": intent,
            "slot": slot,
            "execution": execution,
            "payload": norm_payload,
            "payload_sha256": payload_sha,
            "binding_key": binding_key,
            "resource_lock_key": resource_key,
        }

    def is_resource_locked(self, *, tenant: str, site: str, target_resource: str) -> Optional[Dict[str, Any]]:
        """Read-only lock projection used by MCP proxy and unenrolled routes."""
        rkey = make_resource_lock_key(tenant, site, self.route.receiver_namespace, target_resource)
        with self.host.registry.transaction(False) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_locks'").fetchone():
                return None
            row = db.execute("SELECT * FROM effect_locks WHERE resource_key=?", (rkey,)).fetchone()
            return dict(row) if row is not None else None

    def get_binding(self, binding_key: str) -> Optional[Dict[str, Any]]:
        with self.host.registry.transaction(False) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_bindings'").fetchone():
                return None
            row = db.execute("SELECT * FROM effect_bindings WHERE binding_key=?", (binding_key,)).fetchone()
            return dict(row) if row is not None else None

    def get_binding_by_slot(self, slot_id: str) -> Optional[Dict[str, Any]]:
        with self.host.registry.transaction(False) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_bindings'").fetchone():
                return None
            row = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_binding_by_legacy_mission(self, legacy_mission: str) -> Optional[Dict[str, Any]]:
        legacy_op = digest([legacy_mission, "result"])
        with self.host.registry.transaction(False) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_bindings'").fetchone():
                return None
            row = db.execute("SELECT * FROM effect_bindings WHERE legacy_operation=?", (legacy_op,)).fetchone()
            return dict(row) if row is not None else None

    def _release_lock_in_tx(
        self,
        db: Any,
        *,
        resource_lock_key: str,
        slot_id: str,
        fence_generation: int,
        final_disposition: str,
    ) -> bool:
        if final_disposition not in FINAL_LOCK_RELEASE_DISPOSITIONS:
            raise ValueError(f"cannot release lock for non-final disposition: {final_disposition}")
        db.execute(
            "UPDATE effect_bindings SET final_disposition=? WHERE slot_id=?",
            (final_disposition, slot_id),
        )
        cur = db.execute(
            "DELETE FROM effect_locks WHERE resource_key=? AND slot_id=? AND fence_generation=?",
            (resource_lock_key, slot_id, int(fence_generation)),
        )
        return cur.rowcount == 1

    def reserve(
        self,
        *,
        tenant: str,
        site: str,
        upstream_request_id: str,
        target_resource: str,
        expected_revision: int,
        payload: Mapping[str, Any],
        evidence_refs: Sequence[str],
        deployment: DeploymentDescriptor,
        token: CapabilityToken,
        root_secret: bytes,
        receiver_observation: Mapping[str, Any],
        protected_scope: Sequence[str] = (),
        legacy_mission: Optional[str] = None,
        legacy_grant_id: Optional[str] = None,
        legacy_request: Optional[Mapping[str, Any]] = None,
        worker_owner: str = "primary",
        generation: int = 1,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically validate request binding, acquire lock, debit grant, burn token, and reserve slot."""
        ts = float(time.time() if now is None else now)
        norm = self.normalize_request(
            tenant=tenant,
            site=site,
            upstream_request_id=upstream_request_id,
            target_resource=target_resource,
            expected_revision=expected_revision,
            payload=payload,
            deployment=deployment,
        )
        intent: IntentSpec = norm["intent"]
        slot: EffectSlot = norm["slot"]
        execution: ExecutionContext = norm["execution"]
        slot_id = slot.slot_id()
        binding_key = norm["binding_key"]
        rkey = norm["resource_lock_key"]
        payload_sha = norm["payload_sha256"]
        legacy_op = digest([legacy_mission, "result"]) if legacy_mission is not None else None
        attempt = AttemptFence(execution.execution_id(), lease_generation=max(1, int(generation)), attempt_seq=1)

        with self.host.registry.transaction(True) as db:
            # 1. Check binding conflict under same (tenant, site, upstream_request_id, logical_step)
            existing_bind = db.execute(
                "SELECT * FROM effect_bindings WHERE binding_key=?", (binding_key,)
            ).fetchone()
            if existing_bind is not None:
                if (
                    str(existing_bind["target_resource"]) != str(target_resource)
                    or int(existing_bind["expected_revision"]) != int(expected_revision)
                    or str(existing_bind["payload_sha256"]) != payload_sha
                ):
                    return {
                        "ok": False,
                        "action": "deny",
                        "reason": "request_binding_conflict",
                        "slot_id": str(existing_bind["slot_id"]),
                    }
                eff = CausalEffectTx.get_effect_in_tx(db, str(existing_bind["slot_id"]))
                if eff is not None:
                    st = str(eff["state"])
                    orig_exe = str(eff["originating_execution_id"])
                    if st == EffectOutcome.COMMITTED:
                        return {
                            "ok": True,
                            "action": "already_committed",
                            "state": st,
                            "slot_id": str(existing_bind["slot_id"]),
                            "originating_execution_id": orig_exe,
                            "prior_execution": orig_exe != execution.execution_id(),
                            "earned_new_completion": False,
                            "receipt": eff["receipt"],
                        }
                    if st == EffectOutcome.ISOLATED_VIOLATION:
                        return {
                            "ok": False,
                            "action": "deny",
                            "reason": "effect_slot_latched_isolated",
                            "state": st,
                            "slot_id": str(existing_bind["slot_id"]),
                        }
                    return {
                        "ok": False,
                        "action": "reconcile_required",
                        "reason": "effect_in_doubt_fenced",
                        "state": st,
                        "slot_id": str(existing_bind["slot_id"]),
                        "originating_execution_id": orig_exe,
                        "fence_generation": int(eff["fence_generation"]),
                    }

            # 2. Check resource lock contention across distinct request IDs
            lock_row = db.execute("SELECT * FROM effect_locks WHERE resource_key=?", (rkey,)).fetchone()
            if lock_row is not None and str(lock_row["slot_id"]) != slot_id:
                return {
                    "ok": False,
                    "action": "deny",
                    "reason": "resource_locked_by_unresolved_slot",
                    "holding_slot_id": str(lock_row["slot_id"]),
                    "lock_state": str(lock_row["lock_state"]),
                }

            # 3. Validate and debit legacy v8_grants chain inside the SAME transaction (if supplied)
            chain = []
            if legacy_mission is not None and legacy_grant_id is not None and legacy_request is not None:
                try:
                    chain = list(self.effects.chain(db, legacy_grant_id, legacy_mission))
                except PermissionError as exc:
                    self.effects.log(
                        db, legacy_mission, "denied", reason=str(exc), operation=legacy_op, request=digest(legacy_request)
                    )
                    return {"ok": False, "action": "deny", "reason": str(exc), "slot_id": slot_id}
                req_size = int(legacy_request.get("size", 0))
                if any(r["uses"] < 1 or r["bytes"] < req_size for r, _ in chain):
                    self.effects.log(
                        db,
                        legacy_mission,
                        "denied",
                        reason="budget_exhausted",
                        operation=legacy_op,
                        request=digest(legacy_request),
                    )
                    return {"ok": False, "action": "deny", "reason": "budget_exhausted", "slot_id": slot_id}

            # 4. Reserve slot + burn enrolled audience token atomically in cek_*
            res = CausalEffectTx.reserve_and_burn_in_tx(
                db,
                intent=intent,
                deployment=deployment,
                execution=execution,
                attempt=attempt,
                slot=slot,
                token=token,
                root_secret=root_secret,
                tool_name=self.route.tool_name,
                payload=norm["payload"],
                payee=str(target_resource),
                now=ts,
            )
            if not res.get("ok"):
                if legacy_mission is not None and legacy_op is not None and legacy_request is not None:
                    self.effects.log(
                        db,
                        legacy_mission,
                        "denied",
                        reason=str(res.get("reason") or "denied"),
                        operation=legacy_op,
                        request=digest(legacy_request),
                    )
                return res

            # 5. Debit legacy grants + project v8_effects in the SAME transaction
            if chain and legacy_mission is not None and legacy_grant_id is not None and legacy_request is not None:
                req_size = int(legacy_request.get("size", 0))
                for row, _ in chain:
                    db.execute(
                        "UPDATE v8_grants SET uses=uses-1,bytes=bytes-? WHERE id=?",
                        (req_size, row["id"]),
                    )
                self.effects.project_enrolled_reserve_in_tx(
                    db, legacy_mission, legacy_grant_id, legacy_op, dict(legacy_request)
                )

            # 6. Insert durable binding, resource lock, recovery row, and pending export marker
            if existing_bind is None:
                db.execute(
                    "INSERT INTO effect_bindings("
                    "binding_key, slot_id, intent_id, tenant, site, upstream_request_id, logical_step, "
                    "receiver_namespace, target_resource, expected_revision, payload_sha256, evidence_refs_json, "
                    "legacy_operation, route_id, route_version, profile_digest, originating_execution_id, "
                    "receiver_id, receiver_epoch, baseline_cursor, protected_scope_json, final_disposition, created_at"
                    ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,?)",
                    (
                        binding_key, slot_id, intent.intent_id(), str(tenant), str(site),
                        str(upstream_request_id), self.route.logical_step, self.route.receiver_namespace,
                        str(target_resource), int(expected_revision), payload_sha,
                        canonical_encode(list(evidence_refs)), legacy_op,
                        self.route.route_id, self.route.route_version,
                        self.route.profile_digest or canonical_digest([self.route.route_id, self.route.route_version]),
                        execution.execution_id(),
                        str(receiver_observation.get("receiver_id") or ""),
                        str(receiver_observation.get("receiver_epoch") or ""),
                        int(receiver_observation.get("baseline_cursor") or 0),
                        canonical_encode(sorted({str(target_resource), *(str(x) for x in protected_scope)})),
                        ts,
                    ),
                )
            db.execute(
                "INSERT INTO effect_locks(resource_key, slot_id, fence_generation, acquired_at, lock_state) "
                "VALUES(?,?,?,?, 'ACTIVE') ON CONFLICT(resource_key) DO UPDATE SET "
                "fence_generation=excluded.fence_generation, lock_state='ACTIVE' WHERE slot_id=excluded.slot_id",
                (rkey, slot_id, int(attempt.lease_generation), ts),
            )
            db.execute(
                "INSERT OR IGNORE INTO effect_recovery("
                "slot_id, owner_lease, lease_expires_at, pending_probe_generation, next_probe_at, "
                "sends_used, max_sends, probes_used, max_probes, rapid_step, parked, last_cause, updated_at"
                ") VALUES(?,NULL,0,?,?,0,?,0,?,0,0,'',?)",
                (
                    slot_id, int(attempt.lease_generation),
                    ts + 1.0, self.route.max_sends, self.route.max_probes, ts,
                ),
            )
            db.execute(
                "INSERT OR IGNORE INTO effect_exports("
                "slot_id, evidence_revision, outbox_event_head, outbox_max_seq, receiver_barrier_cursor, "
                "artifact_path, artifact_digest, publication_state, updated_at"
                ") VALUES(?,1,?,0,?,?,NULL,'PENDING',?)",
                (
                    slot_id, str(res.get("event_hash") or ""),
                    int(receiver_observation.get("baseline_cursor") or 0),
                    str(self.host.root / f"effect_bundle_v3_{slot_id[:16]}.json"),
                    ts,
                ),
            )
            maybe_trigger_fault_barrier("before_reserve_commit")

        maybe_trigger_fault_barrier("after_reserve_before_claim")
        return {
            "ok": True,
            "action": "reserved",
            "state": EffectOutcome.RESERVED_AND_BURNED,
            "slot_id": slot_id,
            "binding_key": binding_key,
            "resource_lock_key": rkey,
            "attempt_id": attempt.attempt_id(),
            "fence_generation": int(attempt.lease_generation),
            "execution_id": execution.execution_id(),
            "payload": norm["payload"],
            "payload_sha256": payload_sha,
            "legacy_operation": legacy_op,
        }

    def claim_attempt(
        self,
        *,
        slot_id: str,
        execution_id: str,
        attempt_seq: int,
        expected_fence_generation: int,
        worker_owner: str,
        policy_epoch: str,
        authorization_digest: str,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically commit `dispatched` + `effect_attempts` BEFORE invoking receiver transport."""
        ts = float(time.time() if now is None else now)
        att_id = AttemptFence(execution_id, expected_fence_generation, attempt_seq).attempt_id()
        with self.host.registry.transaction(True) as db:
            rec = db.execute("SELECT * FROM effect_recovery WHERE slot_id=?", (slot_id,)).fetchone()
            bind = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
            if rec is None or bind is None:
                return {"ok": False, "reason": "unknown_slot"}
            if int(rec["sends_used"]) >= int(rec["max_sends"]):
                return {"ok": False, "reason": "send_budget_exhausted"}
            claim_res = CausalEffectTx.claim_dispatch_in_tx(
                db,
                slot_id=slot_id,
                execution_id=execution_id,
                attempt_id=att_id,
                expected_fence_generation=expected_fence_generation,
                now=ts,
            )
            if not claim_res.get("ok"):
                return claim_res
            db.execute(
                "INSERT INTO effect_attempts("
                "slot_id, attempt_seq, attempt_id, fence_generation, execution_id, worker_owner, "
                "policy_epoch, authorization_digest, dispatched_at, ack_state"
                ") VALUES(?,?,?,?,?,?,?,?,?,'IN_FLIGHT')",
                (
                    slot_id, int(attempt_seq), att_id, int(expected_fence_generation),
                    execution_id, str(worker_owner), str(policy_epoch),
                    str(authorization_digest), ts,
                ),
            )
            db.execute(
                "UPDATE effect_recovery SET sends_used=sends_used+1, owner_lease=?, lease_expires_at=?, "
                "next_probe_at=?, updated_at=? WHERE slot_id=?",
                (str(worker_owner), ts + 60.0, ts + 1.0, ts, slot_id),
            )
            if bind["legacy_operation"]:
                self.effects.project_enrolled_transition_in_tx(db, bind["legacy_operation"], "dispatched")
        maybe_trigger_fault_barrier("after_claim_before_transport")
        claim_res["attempt_seq"] = int(attempt_seq)
        return claim_res

    def settle_from_receipt(
        self,
        *,
        slot_id: str,
        execution_id: str,
        expected_fence_generation: int,
        receipt: Mapping[str, Any],
        reason: str = "verified_commit",
        allowed_prev_states: Tuple[str, ...] = (EffectOutcome.DISPATCHED, EffectOutcome.IN_DOUBT_FENCED),
        new_fence_generation: Optional[int] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Verify receipt matches binding, CAS to COMMITTED, project v8_effects, and release lock."""
        ts = float(time.time() if now is None else now)
        with self.host.registry.transaction(True) as db:
            bind = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
            if bind is None:
                raise KeyError(f"unknown slot_id: {slot_id}")
            rkey = make_resource_lock_key(
                bind["tenant"], bind["site"], bind["receiver_namespace"], bind["target_resource"]
            )
            matches = (
                str(receipt.get("slot_id") or "") == slot_id
                and str(receipt.get("resource_key") or "") == str(bind["target_resource"])
                and str(receipt.get("payload_sha256") or "") == str(bind["payload_sha256"])
                and int(receipt.get("expected_revision", -1)) == int(bind["expected_revision"])
                and int(receipt.get("applied_revision", -1)) == int(bind["expected_revision"]) + 1
            )
            target_state = EffectOutcome.COMMITTED if matches else EffectOutcome.ISOLATED_VIOLATION
            eff_reason = reason if matches else "receipt_mismatch"
            res = CausalEffectTx.transition_post_io_in_tx(
                db,
                slot_id=slot_id,
                execution_id=execution_id,
                new_state=target_state,
                receipt=dict(receipt),
                reason=eff_reason,
                expected_fence_generation=expected_fence_generation,
                allowed_prev_states=allowed_prev_states,
                new_fence_generation=new_fence_generation,
                now=ts,
            )
            if not res.get("fenced_noop"):
                eff_gen = int(expected_fence_generation if new_fence_generation is None else new_fence_generation)
                db.execute(
                    "UPDATE effect_attempts SET ack_state='RECONCILED' WHERE slot_id=? AND attempt_id=?",
                    (slot_id, str(receipt.get("attempt_id") or "")),
                )
                if target_state == EffectOutcome.COMMITTED:
                    self._release_lock_in_tx(
                        db,
                        resource_lock_key=rkey,
                        slot_id=slot_id,
                        fence_generation=int(db.execute("SELECT fence_generation FROM effect_locks WHERE resource_key=?", (rkey,)).fetchone()[0])
                        if db.execute("SELECT fence_generation FROM effect_locks WHERE resource_key=?", (rkey,)).fetchone()
                        else eff_gen,
                        final_disposition="COMMITTED_VERIFIED",
                    )
                    if bind["legacy_operation"]:
                        leg_ev = digest(
                            dict(
                                operation=bind["legacy_operation"],
                                payload=bind["payload_sha256"],
                                target=bind["target_resource"],
                            )
                        )
                        self.effects.project_enrolled_transition_in_tx(
                            db,
                            bind["legacy_operation"],
                            "settled",
                            {"evidence": leg_ev},
                        )
                    # Record pinned outbox head & receiver barrier cursor for idempotent export
                    ev_row = db.execute(
                        "SELECT seq, event_hash FROM cek_events WHERE slot_id=? ORDER BY seq DESC LIMIT 1",
                        (slot_id,),
                    ).fetchone()
                    if ev_row is not None:
                        db.execute(
                            "UPDATE effect_exports SET outbox_event_head=?, outbox_max_seq=?, "
                            "receiver_barrier_cursor=MAX(receiver_barrier_cursor, ?), updated_at=? WHERE slot_id=?",
                            (
                                str(ev_row["event_hash"]),
                                int(ev_row["seq"]),
                                int(receipt.get("applied_cursor") or 0),
                                ts,
                                slot_id,
                            ),
                        )
                else:
                    db.execute(
                        "UPDATE effect_locks SET lock_state='ISOLATED_HOLD' WHERE resource_key=? AND slot_id=?",
                        (rkey, slot_id),
                    )
                    if bind["legacy_operation"]:
                        self.effects.project_enrolled_transition_in_tx(
                            db, bind["legacy_operation"], "isolated", {"evidence": digest(dict(receipt))}
                        )
        if target_state == EffectOutcome.COMMITTED:
            maybe_trigger_fault_barrier("after_settle_before_export")
        return res

    def mark_in_doubt(
        self,
        *,
        slot_id: str,
        execution_id: str,
        expected_fence_generation: int,
        reason: str,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Transition DISPATCHED -> IN_DOUBT_FENCED while keeping effect_locks held."""
        ts = float(time.time() if now is None else now)
        with self.host.registry.transaction(True) as db:
            bind = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
            res = CausalEffectTx.transition_post_io_in_tx(
                db,
                slot_id=slot_id,
                execution_id=execution_id,
                new_state=EffectOutcome.IN_DOUBT_FENCED,
                receipt=None,
                reason=reason,
                expected_fence_generation=expected_fence_generation,
                allowed_prev_states=(EffectOutcome.DISPATCHED, EffectOutcome.IN_DOUBT_FENCED),
                now=ts,
            )
            if not res.get("fenced_noop") and bind is not None:
                db.execute(
                    "UPDATE effect_recovery SET owner_lease=NULL, lease_expires_at=0, last_cause=?, updated_at=? WHERE slot_id=?",
                    (str(reason), ts, slot_id),
                )
                if bind["legacy_operation"]:
                    self.effects.project_enrolled_transition_in_tx(db, bind["legacy_operation"], "unknown")
        return res

    def execute_and_settle(
        self,
        *,
        slot_id: str,
        execution_id: str,
        attempt_seq: int,
        expected_fence_generation: int,
        worker_owner: str,
        policy_epoch: str,
        authorization_digest: str,
        apply_fn: Callable[[Dict[str, Any]], Mapping[str, Any]],
        after_apply_hook: Optional[Callable[[Mapping[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Claim attempt durably, execute receiver outside host TX, and settle or latch IN_DOUBT."""
        claim = self.claim_attempt(
            slot_id=slot_id,
            execution_id=execution_id,
            attempt_seq=attempt_seq,
            expected_fence_generation=expected_fence_generation,
            worker_owner=worker_owner,
            policy_epoch=policy_epoch,
            authorization_digest=authorization_digest,
        )
        if not claim.get("ok"):
            return claim
        try:
            receipt = dict(apply_fn(claim))
        except (TimeoutError, ConnectionError, OSError) as exc:
            return self.mark_in_doubt(
                slot_id=slot_id,
                execution_id=execution_id,
                expected_fence_generation=expected_fence_generation,
                reason=f"transport_ambiguous:{type(exc).__name__}",
            )
        except PermissionError as exc:
            return self.mark_in_doubt(
                slot_id=slot_id,
                execution_id=execution_id,
                expected_fence_generation=expected_fence_generation,
                reason=f"receiver_rejected:{exc}",
            )
        if after_apply_hook is not None:
            after_apply_hook(receipt)
            maybe_trigger_fault_barrier("after_receiver_commit_before_reply")
        return self.settle_from_receipt(
            slot_id=slot_id,
            execution_id=execution_id,
            expected_fence_generation=expected_fence_generation,
            receipt=receipt,
            reason="verified_commit",
            allowed_prev_states=(EffectOutcome.DISPATCHED,),
        )


__all__ = [
    "EFFECT_SCHEMA_SQL",
    "EffectCoordinator",
    "EffectRouteConfig",
    "FINAL_LOCK_RELEASE_DISPOSITIONS",
    "SCHEMA_VERSION_V056",
    "make_binding_key",
    "make_resource_lock_key",
    "maybe_trigger_fault_barrier",
]
