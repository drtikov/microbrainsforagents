"""Unified EffectCoordinator for enrolled `close_order` mutations (v0.56.0 / v0.57.0).

Single writer per fact inside `host.registry` (`delivery.sqlite` WAL):
  - Normalizes requests `(tenant, site, upstream_request_id, logical_step)` -> immutable IntentSpec + EffectSlot
  - Rejects conflicting payloads/targets under the same request binding
  - Co-commits `cek_*`, `effect_bindings`, `effect_locks`, `effect_attempts`, `effect_recovery`,
    `effect_exports`, `effect_assignments`, and `v8_effects` compatibility projection in ONE `BEGIN IMMEDIATE` tx
  - Releases `effect_locks` ONLY on final disposition (`COMMITTED_VERIFIED`, `CANCELLED_PRE_DISPATCH`,
    or `ABORTED_RETRIES_CLOSED`) — never on worker lease expiry
  - Enforces irreversible retry closure in `prepare_retry_in_tx`
  - Provides read-only `inspect_effect_backlog` telemetry for `effect-status --offline`
  - Supports deterministic opt-in child-process crash barriers via `AETHERIS_EFFECT_FAULT_POINT`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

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
SCHEMA_VERSION_V057 = 2
SCHEMA_VERSION_V058 = 3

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

EFFECT_V057_TABLES_SQL: Tuple[str, ...] = (
    (
        "CREATE TABLE IF NOT EXISTS effect_assignments("
        "assignment_id TEXT PRIMARY KEY, "
        "slot_id TEXT NOT NULL, "
        "campaign_id TEXT, "
        "mission_stream_key TEXT, "
        "originating_execution_id TEXT NOT NULL, "
        "route_id TEXT NOT NULL, "
        "profile_pin_json TEXT NOT NULL, "
        "profile_pin_digest TEXT NOT NULL, "
        "required_claims_json TEXT NOT NULL, "
        "deadline_at REAL NOT NULL, "
        "disposition TEXT NOT NULL, "
        "terminal_reason TEXT NOT NULL DEFAULT '', "
        "created_at REAL NOT NULL, "
        "finalized_at REAL)"
    ),
    "CREATE INDEX IF NOT EXISTS idx_effect_assignments_open ON effect_assignments(disposition, slot_id, deadline_at)",
    (
        "CREATE TABLE IF NOT EXISTS effect_credits("
        "slot_id TEXT PRIMARY KEY, "
        "assignment_id TEXT NOT NULL UNIQUE, "
        "originating_execution_id TEXT NOT NULL, "
        "evidence_revision INTEGER NOT NULL, "
        "artifact_digest TEXT NOT NULL, "
        "awarded_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS effect_routes_config("
        "route_id TEXT NOT NULL, "
        "route_version INTEGER NOT NULL, "
        "adapter_kind TEXT NOT NULL, "
        "receiver_namespace TEXT NOT NULL, "
        "receiver_relpath TEXT NOT NULL, "
        "trusted_pubkey_hex TEXT NOT NULL, "
        "profile_pin_json TEXT NOT NULL, "
        "profile_pin_digest TEXT NOT NULL, "
        "allow_auto_retry INTEGER NOT NULL DEFAULT 0, "
        "max_sends INTEGER NOT NULL DEFAULT 2, "
        "max_probes INTEGER NOT NULL DEFAULT 12, "
        "concurrency_limit INTEGER NOT NULL DEFAULT 8, "
        "route_suspended INTEGER NOT NULL DEFAULT 0, "
        "updated_at REAL NOT NULL, "
        "PRIMARY KEY(route_id, route_version))"
    ),
)


_ALLOWED_MIGRATION_TABLES: frozenset[str] = frozenset({
    "effect_recovery",
    "effect_exports",
    "effect_observations",
    "effect_routes_config",
    "effect_bindings",
})
_ALLOWED_MIGRATION_COLUMNS: frozenset[str] = frozenset({
    "owner_incarnation",
    "claim_seq",
    "dispatch_deadline_at",
    "wait_reason",
    "export_ready",
    "pub_owner_incarnation",
    "pub_claim_seq",
    "pub_lease_expires_at",
    "next_attempt_at",
    "attempt_count",
    "frozen_input_digest",
    "verdict_outcome",
    "last_error",
    "signed_receipt_json",
    "receiver_grade",
    "actuation_class",
    "endpoint_url",
    "expected_rev_token",
    "payload_json",
})


def _ensure_column(db: Any, table: str, column: str, definition: str) -> None:
    from .supervisor import validate_sqlite_identifier

    t_safe = validate_sqlite_identifier(table, allowed=_ALLOWED_MIGRATION_TABLES)
    c_safe = validate_sqlite_identifier(column, allowed=_ALLOWED_MIGRATION_COLUMNS)
    defn = str(definition or "")
    if ";" in defn or "--" in defn or "/*" in defn:
        raise ValueError(f"unsafe_sqlite_column_definition:{defn!r}")
    cols = {str(r[1]) for r in db.execute(f"PRAGMA table_info({t_safe})").fetchall()}
    if c_safe not in cols:
        db.execute(f"ALTER TABLE {t_safe} ADD COLUMN {c_safe} {defn}")


def _apply_v057_migration(db: Any) -> None:
    for stmt in EFFECT_V057_TABLES_SQL:
        db.execute(stmt)
    _ensure_column(db, "effect_recovery", "owner_incarnation", "TEXT")
    _ensure_column(db, "effect_recovery", "claim_seq", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(db, "effect_recovery", "dispatch_deadline_at", "REAL NOT NULL DEFAULT 0")
    _ensure_column(db, "effect_recovery", "wait_reason", "TEXT NOT NULL DEFAULT ''")
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_effect_recovery_due ON effect_recovery(parked, next_probe_at, slot_id)"
    )

    _ensure_column(db, "effect_exports", "export_ready", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(db, "effect_exports", "pub_owner_incarnation", "TEXT")
    _ensure_column(db, "effect_exports", "pub_claim_seq", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(db, "effect_exports", "pub_lease_expires_at", "REAL NOT NULL DEFAULT 0")
    _ensure_column(db, "effect_exports", "next_attempt_at", "REAL NOT NULL DEFAULT 0")
    _ensure_column(db, "effect_exports", "attempt_count", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(db, "effect_exports", "frozen_input_digest", "TEXT")
    _ensure_column(db, "effect_exports", "verdict_outcome", "TEXT")
    _ensure_column(db, "effect_exports", "last_error", "TEXT NOT NULL DEFAULT ''")
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_effect_exports_due "
        "ON effect_exports(export_ready, publication_state, next_attempt_at, slot_id)"
    )

    _ensure_column(db, "effect_observations", "claim_seq", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(db, "effect_observations", "signed_receipt_json", "TEXT")


EFFECT_V058_TABLES_SQL: Tuple[str, ...] = (
    (
        "CREATE TABLE IF NOT EXISTS effect_remote_windows("
        "slot_id TEXT PRIMARY KEY, "
        "receiver_id TEXT NOT NULL, "
        "receiver_epoch TEXT NOT NULL, "
        "capability_grade TEXT NOT NULL, "
        "baseline_cursor INTEGER NOT NULL, "
        "barrier_cursor INTEGER NOT NULL, "
        "retention_floor_cursor INTEGER NOT NULL, "
        "complete_coverage INTEGER NOT NULL, "
        "receipt_json TEXT, "
        "changes_json TEXT NOT NULL, "
        "signed_window_receipt_json TEXT, "
        "trusted_pubkey_hex TEXT NOT NULL, "
        "recorded_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS effect_dags("
        "dag_id TEXT PRIMARY KEY, "
        "tenant TEXT NOT NULL, "
        "site TEXT NOT NULL, "
        "workflow_request_id TEXT NOT NULL, "
        "spec_json TEXT NOT NULL, "
        "spec_digest TEXT NOT NULL, "
        "dag_state TEXT NOT NULL, "
        "freeze_reason TEXT NOT NULL DEFAULT '', "
        "created_at REAL NOT NULL, "
        "updated_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS effect_dag_nodes("
        "dag_id TEXT NOT NULL, "
        "node_idx INTEGER NOT NULL, "
        "node_key TEXT NOT NULL, "
        "slot_id TEXT UNIQUE, "
        "node_role TEXT NOT NULL, "
        "parent_mask INTEGER NOT NULL, "
        "parent_bundle_pins_json TEXT NOT NULL DEFAULT '{}', "
        "node_state TEXT NOT NULL, "
        "PRIMARY KEY(dag_id, node_idx))"
    ),
    (
        "CREATE TABLE IF NOT EXISTS effect_physical_witnesses("
        "slot_id TEXT PRIMARY KEY, "
        "attempt_id TEXT NOT NULL, "
        "witness_json TEXT NOT NULL, "
        "witness_digest TEXT NOT NULL, "
        "mcap_summary_digest TEXT NOT NULL, "
        "recorded_at REAL NOT NULL)"
    ),
)


def _apply_v058_migration(db: Any) -> None:
    for stmt in EFFECT_V058_TABLES_SQL:
        db.execute(stmt)
    _ensure_column(
        db, "effect_routes_config", "receiver_grade", "TEXT NOT NULL DEFAULT 'R3_COOPERATING_FENCED_FEED'"
    )
    _ensure_column(
        db, "effect_routes_config", "actuation_class", "TEXT NOT NULL DEFAULT 'DIGITAL_TRANSACTIONAL'"
    )
    _ensure_column(db, "effect_routes_config", "endpoint_url", "TEXT NOT NULL DEFAULT ''")

    _ensure_column(
        db, "effect_bindings", "receiver_grade", "TEXT NOT NULL DEFAULT 'R3_COOPERATING_FENCED_FEED'"
    )
    _ensure_column(
        db, "effect_bindings", "actuation_class", "TEXT NOT NULL DEFAULT 'DIGITAL_TRANSACTIONAL'"
    )
    _ensure_column(db, "effect_bindings", "expected_rev_token", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(db, "effect_bindings", "payload_json", "TEXT NOT NULL DEFAULT '{}'")


def maybe_trigger_fault_barrier(point: str) -> None:
    """Opt-in deterministic crash-injection barrier controlled by `AETHERIS_EFFECT_FAULT_POINT`."""
    target = os.environ.get("AETHERIS_EFFECT_FAULT_POINT", "").strip()
    if not target or target != point:
        return
    print(f"BARRIER_HIT:{point}", flush=True)
    try:
        sys.stdin.read(1)
    except OSError:
        pass
    os._exit(99)


def make_binding_key(tenant: str, site: str, upstream_request_id: str, logical_step: str = "close_order") -> str:
    return canonical_digest(["request-binding/1", str(tenant), str(site), str(upstream_request_id), str(logical_step)])


def make_resource_lock_key(tenant: str, site: str, receiver_namespace: str, target_resource: str) -> str:
    return canonical_digest(["resource-lock/1", str(tenant), str(site), str(receiver_namespace), str(target_resource)])


def inspect_effect_backlog(host: Any, *, now: Optional[float] = None) -> Dict[str, Any]:
    """Read-only backlog classifier distinguishing intentional holds from overdue recoverable work."""
    ts = float(time.time() if now is None else now)
    counts: Dict[str, int] = {
        "pending_dispatch": 0,
        "due_reconcile": 0,
        "awaiting_backoff": 0,
        "stale_lease": 0,
        "parked_ambiguous": 0,
        "isolated_hold": 0,
        "export_due": 0,
        "export_pending_unready": 0,
        "uncredited_assignments": 0,
    }
    slots: List[Dict[str, Any]] = []
    if not host.registry.path.is_file():
        return {"schema": "effect-status/1", "now": ts, "counts": counts, "slots": slots}
    with host.registry.transaction(False) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_bindings'").fetchone():
            return {"schema": "effect-status/1", "now": ts, "counts": counts, "slots": slots}
        exp_cols = {str(r[1]) for r in db.execute("PRAGMA table_info(effect_exports)").fetchall()}
        has_ready = "export_ready" in exp_cols
        has_assign = db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_assignments'").fetchone() is not None
        rows = db.execute(
            "SELECT b.slot_id, b.route_id, b.target_resource, b.final_disposition, "
            "c.state, r.sends_used, r.probes_used, r.parked, r.next_probe_at, r.lease_expires_at, r.owner_lease, "
            "e.publication_state"
            + (", e.export_ready" if has_ready else ", 0 AS export_ready")
            + ", l.lock_state "
            "FROM effect_bindings b "
            "JOIN cek_effects c ON c.slot_id = b.slot_id "
            "JOIN effect_recovery r ON r.slot_id = b.slot_id "
            "JOIN effect_exports e ON e.slot_id = b.slot_id "
            "LEFT JOIN effect_locks l ON l.slot_id = b.slot_id "
            "ORDER BY b.created_at ASC"
        ).fetchall()
        for r in rows:
            st = str(r["state"])
            parked = int(r["parked"] or 0) == 1
            lock_st = str(r["lock_state"] or "")
            pub_st = str(r["publication_state"] or "")
            ready = int(r["export_ready"] or 0) == 1
            lease_exp = float(r["lease_expires_at"] or 0.0)
            next_p = float(r["next_probe_at"] or 0.0)
            has_owner = bool(r["owner_lease"])
            cat = "settled"
            if lock_st == "ISOLATED_HOLD" or st == EffectOutcome.ISOLATED_VIOLATION:
                counts["isolated_hold"] += 1
                cat = "isolated_hold"
            elif parked or lock_st == "PARKED_AMBIGUOUS":
                counts["parked_ambiguous"] += 1
                cat = "parked_ambiguous"
            elif st == EffectOutcome.RESERVED_AND_BURNED and int(r["sends_used"] or 0) == 0:
                if has_owner and lease_exp > ts:
                    counts["pending_dispatch"] += 1
                    cat = "pending_dispatch"
                else:
                    counts["stale_lease"] += 1
                    cat = "stale_lease"
            elif st in (EffectOutcome.DISPATCHED, EffectOutcome.IN_DOUBT_FENCED):
                if has_owner and lease_exp > ts:
                    counts["awaiting_backoff"] += 1
                    cat = "awaiting_lease"
                elif next_p <= ts:
                    counts["due_reconcile"] += 1
                    cat = "due_reconcile"
                else:
                    counts["awaiting_backoff"] += 1
                    cat = "awaiting_backoff"
            elif st == EffectOutcome.COMMITTED and pub_st != "PUBLISHED":
                if ready:
                    counts["export_due"] += 1
                    cat = "export_due"
                else:
                    counts["export_pending_unready"] += 1
                    cat = "export_pending_unready"
            slots.append(
                {
                    "slot_id": str(r["slot_id"]),
                    "route_id": str(r["route_id"]),
                    "target_resource": str(r["target_resource"]),
                    "state": st,
                    "final_disposition": r["final_disposition"],
                    "lock_state": lock_st or None,
                    "publication_state": pub_st,
                    "export_ready": ready,
                    "sends_used": int(r["sends_used"] or 0),
                    "probes_used": int(r["probes_used"] or 0),
                    "category": cat,
                }
            )
        if has_assign:
            counts["uncredited_assignments"] = int(
                db.execute("SELECT COUNT(*) FROM effect_assignments WHERE disposition='OPEN'").fetchone()[0]
            )
    return {"schema": "effect-status/1", "now": ts, "counts": counts, "slots": slots}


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
    receiver_grade: str = "R3_COOPERATING_FENCED_FEED"
    actuation_class: str = "DIGITAL_TRANSACTIONAL"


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
            _apply_v057_migration(db)
            if cur_v < SCHEMA_VERSION_V057:
                db.execute(
                    "INSERT OR IGNORE INTO effect_schema_migrations(version, applied_at) VALUES(?,?)",
                    (SCHEMA_VERSION_V057, time.time()),
                )
            _apply_v058_migration(db)
            if cur_v < SCHEMA_VERSION_V058:
                db.execute(
                    "INSERT OR IGNORE INTO effect_schema_migrations(version, applied_at) VALUES(?,?)",
                    (SCHEMA_VERSION_V058, time.time()),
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

    def record_assignment_in_tx(
        self,
        db: Any,
        *,
        assignment_id: str,
        slot_id: str,
        originating_execution_id: str,
        profile_pin: Mapping[str, Any],
        required_claims: Sequence[str],
        deadline_at: float,
        campaign_id: Optional[str] = None,
        mission_stream_key: Optional[str] = None,
        now: Optional[float] = None,
    ) -> None:
        if not db.in_transaction:
            raise RuntimeError("record_assignment_in_tx requires an active transaction")
        ts = float(time.time() if now is None else now)
        pin_json = canonical_encode(dict(profile_pin))
        pin_digest = canonical_digest(dict(profile_pin))
        db.execute(
            "INSERT OR IGNORE INTO effect_assignments("
            "assignment_id, slot_id, campaign_id, mission_stream_key, originating_execution_id, "
            "route_id, profile_pin_json, profile_pin_digest, required_claims_json, deadline_at, "
            "disposition, terminal_reason, created_at, finalized_at"
            ") VALUES(?,?,?,?,?,?,?,?,?,?,'OPEN','',?,NULL)",
            (
                str(assignment_id),
                str(slot_id),
                campaign_id,
                mission_stream_key,
                str(originating_execution_id),
                self.route.route_id,
                pin_json,
                pin_digest,
                canonical_encode(list(required_claims)),
                float(deadline_at),
                ts,
            ),
        )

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

    def prepare_retry_in_tx(
        self,
        db: Any,
        *,
        slot_id: str,
        expected_probe_generation: int,
        new_generation: int,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically reopen an OPEN, LOCKED, ABORTED_PROVEN slot for Attempt 2.

        Strictly forbids reopening any slot whose `final_disposition` is closed (e.g.
        `ABORTED_RETRIES_CLOSED` or `CANCELLED_PRE_DISPATCH`), even if another slot
        now owns the resource lock.
        """
        if not db.in_transaction:
            raise RuntimeError("prepare_retry_in_tx requires an active transaction")
        bind = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
        if bind is None:
            return {"ok": False, "reason": "unknown_slot", "slot_id": slot_id}
        if bind["final_disposition"] is not None:
            return {
                "ok": False,
                "reason": "retries_permanently_closed",
                "final_disposition": str(bind["final_disposition"]),
                "slot_id": slot_id,
            }
        rec = db.execute("SELECT * FROM effect_recovery WHERE slot_id=?", (slot_id,)).fetchone()
        if rec is None or int(rec["sends_used"]) >= int(rec["max_sends"]):
            return {"ok": False, "reason": "send_budget_exhausted", "slot_id": slot_id}
        if int(new_generation) <= int(expected_probe_generation):
            return {"ok": False, "reason": "retry_requires_higher_generation", "slot_id": slot_id}
        rkey = make_resource_lock_key(
            bind["tenant"], bind["site"], bind["receiver_namespace"], bind["target_resource"]
        )
        ts = float(time.time() if now is None else now)
        lock_cur = db.execute(
            "UPDATE effect_locks SET fence_generation=? WHERE resource_key=? AND slot_id=? AND fence_generation=?",
            (int(new_generation), rkey, slot_id, int(expected_probe_generation)),
        )
        if lock_cur.rowcount != 1:
            return {"ok": False, "reason": "lock_not_held_for_retry", "slot_id": slot_id}
        eff_cur = db.execute(
            "UPDATE cek_effects SET state=?, fence_generation=?, updated_at=? "
            "WHERE slot_id=? AND state=? AND fence_generation=?",
            (
                EffectOutcome.RESERVED_AND_BURNED,
                int(new_generation),
                ts,
                slot_id,
                EffectOutcome.ABORTED_PROVEN,
                int(expected_probe_generation),
            ),
        )
        if eff_cur.rowcount != 1:
            # Roll back lock bump cleanly via exception or caller abort; explicitly revert lock here.
            db.execute(
                "UPDATE effect_locks SET fence_generation=? WHERE resource_key=? AND slot_id=?",
                (int(expected_probe_generation), rkey, slot_id),
            )
            return {"ok": False, "reason": "slot_not_aborted_proven", "slot_id": slot_id}
        return {"ok": True, "slot_id": slot_id, "new_generation": int(new_generation)}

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
        owner_incarnation: Optional[str] = None,
        initial_dispatch_ttl_s: float = 15.0,
        assignment: Optional[Mapping[str, Any]] = None,
        generation: int = 1,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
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
        inc = str(owner_incarnation or f"{worker_owner}:{os.getpid()}")

        with self.host.registry.transaction(True) as db:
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
                if existing_bind["final_disposition"] in ("CANCELLED_PRE_DISPATCH", "ABORTED_RETRIES_CLOSED"):
                    return {
                        "ok": False,
                        "action": "closed",
                        "reason": str(existing_bind["final_disposition"]),
                        "final_disposition": str(existing_bind["final_disposition"]),
                        "slot_id": str(existing_bind["slot_id"]),
                        "earned_new_completion": False,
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

            lock_row = db.execute("SELECT * FROM effect_locks WHERE resource_key=?", (rkey,)).fetchone()
            if lock_row is not None and str(lock_row["slot_id"]) != slot_id:
                return {
                    "ok": False,
                    "action": "deny",
                    "reason": "resource_locked_by_unresolved_slot",
                    "holding_slot_id": str(lock_row["slot_id"]),
                    "lock_state": str(lock_row["lock_state"]),
                }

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
                        db, legacy_mission, "denied", reason="budget_exhausted",
                        operation=legacy_op, request=digest(legacy_request),
                    )
                    return {"ok": False, "action": "deny", "reason": "budget_exhausted", "slot_id": slot_id}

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
                        db, legacy_mission, "denied", reason=str(res.get("reason") or "denied"),
                        operation=legacy_op, request=digest(legacy_request),
                    )
                return res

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

            if existing_bind is None:
                eff_grade = str(receiver_observation.get("capability_grade") or self.route.receiver_grade)
                eff_act = str(self.route.actuation_class)
                eff_rev_tok = str(receiver_observation.get("expected_rev_token") or "")
                db.execute(
                    "INSERT INTO effect_bindings("
                    "binding_key, slot_id, intent_id, tenant, site, upstream_request_id, logical_step, "
                    "receiver_namespace, target_resource, expected_revision, payload_sha256, evidence_refs_json, "
                    "legacy_operation, route_id, route_version, profile_digest, originating_execution_id, "
                    "receiver_id, receiver_epoch, baseline_cursor, protected_scope_json, final_disposition, created_at, "
                    "receiver_grade, actuation_class, expected_rev_token, payload_json"
                    ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,?,?,?,?,?)",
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
                        eff_grade,
                        eff_act,
                        eff_rev_tok,
                        canonical_encode(norm["payload"]),
                    ),
                )
            db.execute(
                "INSERT INTO effect_locks(resource_key, slot_id, fence_generation, acquired_at, lock_state) "
                "VALUES(?,?,?,?, 'ACTIVE') ON CONFLICT(resource_key) DO UPDATE SET "
                "fence_generation=excluded.fence_generation, lock_state='ACTIVE' WHERE slot_id=excluded.slot_id",
                (rkey, slot_id, int(attempt.lease_generation), ts),
            )
            ttl = float(initial_dispatch_ttl_s)
            from ..core.native_rt_bridge import verify_receiver_grade_and_retry_ceiling_py
            _g_map = {
                "R0_OPAQUE_UNVERIFIED": 0,
                "R1_READBACK_NO_FEED": 1,
                "R2_MVCC_CAS_CHANGE_FEED": 2,
                "R3_COOPERATING_FENCED_FEED": 3,
            }
            _eff_grade = str(receiver_observation.get("capability_grade") or self.route.receiver_grade)
            _, eff_max_sends, _, _, _ = verify_receiver_grade_and_retry_ceiling_py(
                grade_code=_g_map.get(_eff_grade, 0),
                is_physical_actuator=(self.route.actuation_class == "PHYSICAL_ACTUATOR"),
                configured_max_sends=int(self.route.max_sends),
                sends_used=0,
                has_signed_native_fence=(_eff_grade == "R3_COOPERATING_FENCED_FEED"),
                has_mvcc_tombstone_cas=(_eff_grade in ("R2_MVCC_CAS_CHANGE_FEED", "R3_COOPERATING_FENCED_FEED")),
                retention_floor_le_baseline=True,
            )
            db.execute(
                "INSERT OR IGNORE INTO effect_recovery("
                "slot_id, owner_lease, lease_expires_at, pending_probe_generation, next_probe_at, "
                "sends_used, max_sends, probes_used, max_probes, rapid_step, parked, last_cause, updated_at, "
                "owner_incarnation, claim_seq, dispatch_deadline_at, wait_reason"
                ") VALUES(?,?,?,?,?,0,?,0,?,0,0,'',?,?,1,?,'awaiting_claim')",
                (
                    slot_id, str(worker_owner), ts + ttl, int(attempt.lease_generation),
                    ts, int(eff_max_sends), self.route.max_probes, ts, inc, ts + ttl,
                ),
            )
            db.execute(
                "INSERT OR IGNORE INTO effect_exports("
                "slot_id, evidence_revision, outbox_event_head, outbox_max_seq, receiver_barrier_cursor, "
                "artifact_path, artifact_digest, publication_state, updated_at, export_ready"
                ") VALUES(?,1,?,0,?,?,NULL,'PENDING',?,0)",
                (
                    slot_id, str(res.get("event_hash") or ""),
                    int(receiver_observation.get("baseline_cursor") or 0),
                    str(self.host.root / f"effect_bundle_v3_{slot_id[:16]}.json"),
                    ts,
                ),
            )
            if assignment is not None:
                self.record_assignment_in_tx(
                    db,
                    assignment_id=str(assignment["assignment_id"]),
                    slot_id=slot_id,
                    originating_execution_id=execution.execution_id(),
                    profile_pin=assignment["profile_pin"],
                    required_claims=assignment.get("required_claims") or ("order_persisted", "inspection_justified"),
                    deadline_at=float(assignment.get("deadline_at", ts + 3600.0)),
                    campaign_id=assignment.get("campaign_id"),
                    mission_stream_key=assignment.get("mission_stream_key") or legacy_mission,
                    now=ts,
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
            "owner_incarnation": inc,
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
        owner_incarnation: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = float(time.time() if now is None else now)
        att_id = AttemptFence(execution_id, expected_fence_generation, attempt_seq).attempt_id()
        with self.host.registry.transaction(True) as db:
            rec = db.execute("SELECT * FROM effect_recovery WHERE slot_id=?", (slot_id,)).fetchone()
            bind = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
            if rec is None or bind is None:
                return {"ok": False, "reason": "unknown_slot"}
            if bind["final_disposition"] is not None:
                return {"ok": False, "reason": "slot_already_closed", "final_disposition": str(bind["final_disposition"])}
            if int(rec["sends_used"]) >= int(rec["max_sends"]):
                return {"ok": False, "reason": "send_budget_exhausted"}
            if (
                owner_incarnation is not None
                and rec["owner_incarnation"]
                and str(rec["owner_incarnation"]) != str(owner_incarnation)
                and float(rec["lease_expires_at"] or 0.0) > ts
            ):
                return {"ok": False, "reason": "claim_owner_incarnation_mismatch"}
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
            inc = str(owner_incarnation or rec["owner_incarnation"] or f"{worker_owner}:{os.getpid()}")
            db.execute(
                "UPDATE effect_recovery SET sends_used=sends_used+1, owner_lease=?, owner_incarnation=?, "
                "claim_seq=claim_seq+1, lease_expires_at=?, dispatch_deadline_at=?, "
                "next_probe_at=?, wait_reason='awaiting_ack', updated_at=? WHERE slot_id=?",
                (str(worker_owner), inc, ts + 60.0, ts + 60.0, ts + 1.0, ts, slot_id),
            )
            if bind["legacy_operation"]:
                self.effects.project_enrolled_transition_in_tx(db, bind["legacy_operation"], "dispatched")
        maybe_trigger_fault_barrier("after_claim_before_transport")
        claim_res["attempt_seq"] = int(attempt_seq)
        return claim_res

    def settle_from_receipt_in_tx(
        self,
        db: Any,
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
        """Connection-taking atomic settlement helper (updates cek_effects, lock, v8_effects, export_ready=1)."""
        if not db.in_transaction:
            raise RuntimeError("settle_from_receipt_in_tx requires an active transaction")
        ts = float(time.time() if now is None else now)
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
                lrow = db.execute(
                    "SELECT fence_generation FROM effect_locks WHERE resource_key=?", (rkey,)
                ).fetchone()
                lock_gen = int(lrow[0]) if lrow is not None else eff_gen
                self._release_lock_in_tx(
                    db,
                    resource_lock_key=rkey,
                    slot_id=slot_id,
                    fence_generation=lock_gen,
                    final_disposition="COMMITTED_VERIFIED",
                )
                db.execute(
                    "UPDATE effect_recovery SET owner_lease=NULL, owner_incarnation=NULL, "
                    "lease_expires_at=0, wait_reason='committed', updated_at=? WHERE slot_id=?",
                    (ts, slot_id),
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
                        db, bind["legacy_operation"], "settled", {"evidence": leg_ev}
                    )
                ev_row = db.execute(
                    "SELECT seq, event_hash FROM cek_events WHERE slot_id=? ORDER BY seq DESC LIMIT 1",
                    (slot_id,),
                ).fetchone()
                if ev_row is not None:
                    barrier_c = int(receipt.get("applied_cursor") or 0)
                    frozen_digest = canonical_digest(
                        [slot_id, str(ev_row["event_hash"]), int(ev_row["seq"]), barrier_c]
                    )
                    db.execute(
                        "UPDATE effect_exports SET outbox_event_head=?, outbox_max_seq=?, "
                        "receiver_barrier_cursor=MAX(receiver_barrier_cursor, ?), "
                        "export_ready=1, frozen_input_digest=?, next_attempt_at=?, updated_at=? "
                        "WHERE slot_id=?",
                        (
                            str(ev_row["event_hash"]),
                            int(ev_row["seq"]),
                            barrier_c,
                            frozen_digest,
                            ts,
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
        return res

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
        with self.host.registry.transaction(True) as db:
            res = self.settle_from_receipt_in_tx(
                db,
                slot_id=slot_id,
                execution_id=execution_id,
                expected_fence_generation=expected_fence_generation,
                receipt=receipt,
                reason=reason,
                allowed_prev_states=allowed_prev_states,
                new_fence_generation=new_fence_generation,
                now=now,
            )
        if res.get("state") == EffectOutcome.COMMITTED and not res.get("fenced_noop"):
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
                    "UPDATE effect_recovery SET owner_lease=NULL, owner_incarnation=NULL, "
                    "lease_expires_at=0, next_probe_at=?, last_cause=?, wait_reason='probe_due', "
                    "updated_at=? WHERE slot_id=?",
                    (ts, str(reason), ts, slot_id),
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
        owner_incarnation: Optional[str] = None,
    ) -> Dict[str, Any]:
        claim = self.claim_attempt(
            slot_id=slot_id,
            execution_id=execution_id,
            attempt_seq=attempt_seq,
            expected_fence_generation=expected_fence_generation,
            worker_owner=worker_owner,
            policy_epoch=policy_epoch,
            authorization_digest=authorization_digest,
            owner_incarnation=owner_incarnation,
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
    "EFFECT_V057_TABLES_SQL",
    "EFFECT_V058_TABLES_SQL",
    "EffectCoordinator",
    "EffectRouteConfig",
    "FINAL_LOCK_RELEASE_DISPOSITIONS",
    "SCHEMA_VERSION_V056",
    "SCHEMA_VERSION_V057",
    "SCHEMA_VERSION_V058",
    "inspect_effect_backlog",
    "make_binding_key",
    "make_resource_lock_key",
    "maybe_trigger_fault_barrier",
]
