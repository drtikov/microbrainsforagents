"""Two-Phase Causal Effect Calculus (2PCEC) & Atomic Macaroon-Outbox Kernel (pure stdlib).

Unifies single-use value-bound Macaroon capabilities (`capability_tokens.py`) with a
crash-consistent SQLite WAL effect outbox, orthogonal 5-tuple identity separation
(`Intent != Deployment != Execution != Attempt != EffectSlot`), receiver generation
fencing against delayed zombie writers, and 3-valued ambiguity reconciliation
(`committed | aborted_proven | in_doubt_fenced`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

from .capability_tokens import (
    CapabilityToken,
    revoke_capability_token,
    verify_capability_and_authorize,
)


def canonical_encode(value: Any) -> str:
    """Deterministic compact JSON encoding for content-addressed digests."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_digest(value: Any) -> str:
    """SHA-256 hex digest over canonical JSON representation."""
    return hashlib.sha256(canonical_encode(value).encode("utf-8")).hexdigest()


class EffectOutcome:
    """Three-valued post-dispatch ambiguity lattice plus lifecycle states."""

    PLANNED = "planned"
    RESERVED_AND_BURNED = "reserved_and_burned"
    DISPATCHED = "dispatched"
    COMMITTED = "committed"
    ABORTED_PROVEN = "aborted_proven"
    IN_DOUBT_FENCED = "in_doubt_fenced"
    ISOLATED_VIOLATION = "isolated_violation"


class StaleFenceError(PermissionError):
    """Raised by a fenced receiver when a zombie writer presents an expired generation."""


@dataclass(frozen=True)
class IntentSpec:
    """Business or physical request identity invariant across crashes and backend upgrades."""

    tenant: str
    site: str
    upstream_request_id: str
    target_resource: str
    expected_revision: int
    transition_spec: Mapping[str, Any]

    def __post_init__(self) -> None:
        for attr in ("tenant", "site", "upstream_request_id", "target_resource"):
            val = str(getattr(self, attr) or "").strip()
            if not val:
                raise ValueError(f"{attr} must be non-empty")
            object.__setattr__(self, attr, val)
        if (
            isinstance(self.expected_revision, bool)
            or not isinstance(self.expected_revision, int)
            or self.expected_revision < 0
        ):
            raise ValueError("expected_revision must be a non-negative integer")
        if not isinstance(self.transition_spec, Mapping):
            raise ValueError("transition_spec must be a mapping")
        object.__setattr__(
            self, "transition_spec", json.loads(canonical_encode(dict(self.transition_spec)))
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "intent/1",
            "tenant": self.tenant,
            "site": self.site,
            "upstream_request_id": self.upstream_request_id,
            "target_resource": self.target_resource,
            "expected_revision": self.expected_revision,
            "transition_spec": dict(self.transition_spec),
        }

    def intent_id(self) -> str:
        return "int-" + canonical_digest(self.to_dict())


@dataclass(frozen=True)
class DeploymentDescriptor:
    """Immutable software/model/calibration identity determining cache & replay validity."""

    provider_id: str
    build_digest: str
    model_id: str
    calibration_digest: str
    controller_contract: str
    policy_version: str
    native_abi_sha256: str = ""

    def __post_init__(self) -> None:
        for attr in (
            "provider_id",
            "build_digest",
            "model_id",
            "calibration_digest",
            "controller_contract",
            "policy_version",
        ):
            val = str(getattr(self, attr) or "").strip()
            if not val:
                raise ValueError(f"{attr} must be non-empty")
            object.__setattr__(self, attr, val)
        object.__setattr__(
            self, "native_abi_sha256", str(self.native_abi_sha256 or "").strip().lower()
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "deployment/1",
            "provider_id": self.provider_id,
            "build_digest": self.build_digest,
            "model_id": self.model_id,
            "calibration_digest": self.calibration_digest,
            "controller_contract": self.controller_contract,
            "policy_version": self.policy_version,
            "native_abi_sha256": self.native_abi_sha256,
        }

    def deployment_id(self) -> str:
        return "dep-" + canonical_digest(self.to_dict())


@dataclass(frozen=True)
class ExecutionContext:
    """Specific run identity binding an IntentSpec to a DeploymentDescriptor and cohort arm."""

    intent_id: str
    deployment_id: str
    cohort_arm: str = "default"
    trial_namespace: str = "prod"
    seed: int = 0

    def __post_init__(self) -> None:
        for attr in ("intent_id", "deployment_id", "cohort_arm", "trial_namespace"):
            val = str(getattr(self, attr) or "").strip()
            if not val:
                raise ValueError(f"{attr} must be non-empty")
            object.__setattr__(self, attr, val)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "execution/1",
            "intent_id": self.intent_id,
            "deployment_id": self.deployment_id,
            "cohort_arm": self.cohort_arm,
            "trial_namespace": self.trial_namespace,
            "seed": self.seed,
        }

    def execution_id(self) -> str:
        return "exe-" + canonical_digest(self.to_dict())


@dataclass(frozen=True)
class AttemptFence:
    """Monotonic lease generation and attempt counter used to fence stale workers."""

    execution_id: str
    lease_generation: int
    attempt_seq: int = 1

    def __post_init__(self) -> None:
        clean_exe = str(self.execution_id or "").strip()
        if not clean_exe:
            raise ValueError("execution_id must be non-empty")
        object.__setattr__(self, "execution_id", clean_exe)
        if (
            isinstance(self.lease_generation, bool)
            or not isinstance(self.lease_generation, int)
            or self.lease_generation < 1
        ):
            raise ValueError("lease_generation must be a positive integer")
        if (
            isinstance(self.attempt_seq, bool)
            or not isinstance(self.attempt_seq, int)
            or self.attempt_seq < 1
        ):
            raise ValueError("attempt_seq must be a positive integer")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "attempt/1",
            "execution_id": self.execution_id,
            "lease_generation": self.lease_generation,
            "attempt_seq": self.attempt_seq,
        }

    def attempt_id(self) -> str:
        return "att-" + canonical_digest(self.to_dict())


@dataclass(frozen=True)
class EffectSlot:
    """Stable idempotency key surviving worker crashes and backend upgrades."""

    intent_id: str
    receiver_namespace: str
    logical_slot: str = "primary"

    def __post_init__(self) -> None:
        for attr in ("intent_id", "receiver_namespace", "logical_slot"):
            val = str(getattr(self, attr) or "").strip()
            if not val:
                raise ValueError(f"{attr} must be non-empty")
            object.__setattr__(self, attr, val)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "effect-slot/1",
            "intent_id": self.intent_id,
            "receiver_namespace": self.receiver_namespace,
            "logical_slot": self.logical_slot,
        }

    def slot_id(self) -> str:
        return "eff-" + canonical_digest(self.to_dict())


class FencedTransactionalReceiver:
    """Reference receiver with atomic generation fencing, deduplication, and full write-history feed."""

    def __init__(self, initial_records: Optional[Mapping[str, Mapping[str, Any]]] = None) -> None:
        self._records: Dict[str, Dict[str, Any]] = {}
        self._revisions: Dict[str, int] = {}
        for key, body in (initial_records or {}).items():
            k = str(key)
            self._records[k] = json.loads(canonical_encode(dict(body)))
            self._revisions[k] = 1
        self._fences: Dict[str, int] = {}
        self._applied_slots: Dict[str, Dict[str, Any]] = {}
        self._watermark: int = 0
        self._commit_feed: List[Dict[str, Any]] = []

    @property
    def watermark(self) -> int:
        return self._watermark

    def advance_fence(self, intent_id: str, generation: int) -> int:
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            raise ValueError("generation must be >= 1")
        cur = self._fences.get(intent_id, 0)
        if generation < cur:
            raise StaleFenceError(f"cannot lower fence generation {cur} -> {generation}")
        self._fences[intent_id] = generation
        self._watermark += 1
        return generation

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        return {
            k: {"revision": self._revisions[k], "body": json.loads(canonical_encode(v))}
            for k, v in sorted(self._records.items())
        }

    def commit_feed(self) -> List[Dict[str, Any]]:
        return json.loads(canonical_encode(self._commit_feed))

    def lookup_slot(self, slot_id: str) -> Dict[str, Any]:
        receipt = self._applied_slots.get(slot_id)
        return {
            "watermark": self._watermark,
            "committed": receipt is not None,
            "receipt": json.loads(canonical_encode(receipt)) if receipt is not None else None,
        }

    def apply_fenced(
        self,
        *,
        intent_id: str,
        slot_id: str,
        fence_generation: int,
        target_resource: str,
        expected_revision: int,
        payload: Mapping[str, Any],
        deduplicate: bool = True,
    ) -> Dict[str, Any]:
        active_fence = self._fences.get(intent_id, 0)
        if fence_generation < active_fence:
            self._watermark += 1
            self._commit_feed.append(
                {
                    "seq": len(self._commit_feed) + 1,
                    "watermark": self._watermark,
                    "kind": "fenced_reject",
                    "intent_id": intent_id,
                    "slot_id": slot_id,
                    "fence_generation": fence_generation,
                    "active_fence": active_fence,
                    "target": target_resource,
                }
            )
            raise StaleFenceError(f"stale_writer_fenced:{fence_generation}<{active_fence}")

        self._fences[intent_id] = fence_generation
        payload_copy = json.loads(canonical_encode(dict(payload)))
        payload_hash = canonical_digest(payload_copy)

        if deduplicate and slot_id in self._applied_slots:
            existing = self._applied_slots[slot_id]
            self._watermark += 1
            if existing["payload_sha256"] != payload_hash or existing["target"] != target_resource:
                self._commit_feed.append(
                    {
                        "seq": len(self._commit_feed) + 1,
                        "watermark": self._watermark,
                        "kind": "conflicting_replay_rejected",
                        "intent_id": intent_id,
                        "slot_id": slot_id,
                        "target": target_resource,
                        "payload_sha256": payload_hash,
                    }
                )
                raise ValueError("idempotency_key_payload_conflict")
            self._commit_feed.append(
                {
                    "seq": len(self._commit_feed) + 1,
                    "watermark": self._watermark,
                    "kind": "deduplicated_noop",
                    "intent_id": intent_id,
                    "slot_id": slot_id,
                    "target": target_resource,
                    "payload_sha256": payload_hash,
                }
            )
            return json.loads(canonical_encode(existing))

        cur_rev = self._revisions.get(target_resource, 0)
        if cur_rev != expected_revision:
            self._watermark += 1
            self._commit_feed.append(
                {
                    "seq": len(self._commit_feed) + 1,
                    "watermark": self._watermark,
                    "kind": "revision_conflict",
                    "intent_id": intent_id,
                    "slot_id": slot_id,
                    "target": target_resource,
                    "expected_revision": expected_revision,
                    "actual_revision": cur_rev,
                }
            )
            raise ValueError(f"revision_conflict:{cur_rev}!={expected_revision}")

        new_rev = cur_rev + 1
        self._records[target_resource] = payload_copy
        self._revisions[target_resource] = new_rev
        self._watermark += 1
        receipt = {
            "slot_id": slot_id,
            "intent_id": intent_id,
            "target": target_resource,
            "before_revision": cur_rev,
            "after_revision": new_rev,
            "payload_sha256": payload_hash,
            "fence_generation": fence_generation,
            "committed_watermark": self._watermark,
        }
        self._applied_slots[slot_id] = receipt
        self._commit_feed.append(
            {
                "seq": len(self._commit_feed) + 1,
                "watermark": self._watermark,
                "kind": "committed_write",
                "intent_id": intent_id,
                "slot_id": slot_id,
                "target": target_resource,
                "before_revision": cur_rev,
                "after_revision": new_rev,
                "payload_sha256": payload_hash,
                "fence_generation": fence_generation,
            }
        )
        return json.loads(canonical_encode(receipt))

    def tamper_record_direct(self, target_resource: str, payload: Mapping[str, Any]) -> int:
        """Simulate out-of-band or unauthorized neighbor write (recorded in receiver commit feed)."""
        cur_rev = self._revisions.get(target_resource, 0)
        new_rev = cur_rev + 1
        body = json.loads(canonical_encode(dict(payload)))
        self._records[target_resource] = body
        self._revisions[target_resource] = new_rev
        self._watermark += 1
        self._commit_feed.append(
            {
                "seq": len(self._commit_feed) + 1,
                "watermark": self._watermark,
                "kind": "unscoped_write",
                "target": target_resource,
                "before_revision": cur_rev,
                "after_revision": new_rev,
                "payload_sha256": canonical_digest(body),
            }
        )
        return new_rev


CEK_SCHEMA_SQL: Tuple[str, ...] = (
    (
        "CREATE TABLE IF NOT EXISTS cek_schema("
        "version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS cek_intents("
        "intent_id TEXT PRIMARY KEY, spec_json TEXT NOT NULL, created_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS cek_executions("
        "execution_id TEXT PRIMARY KEY, intent_id TEXT NOT NULL, deployment_id TEXT NOT NULL, "
        "descriptor_json TEXT NOT NULL, context_json TEXT NOT NULL, created_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS cek_consumed_tokens("
        "token_id TEXT PRIMARY KEY, slot_id TEXT NOT NULL, execution_id TEXT NOT NULL, "
        "policy_version TEXT NOT NULL, consumed_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS cek_effects("
        "slot_id TEXT PRIMARY KEY, intent_id TEXT NOT NULL, originating_execution_id TEXT NOT NULL, "
        "last_attempt_id TEXT NOT NULL, fence_generation INTEGER NOT NULL, token_id TEXT NOT NULL, "
        "policy_version TEXT NOT NULL, tool_name TEXT NOT NULL, target_resource TEXT NOT NULL, "
        "payload_sha256 TEXT NOT NULL, payload_json TEXT NOT NULL, state TEXT NOT NULL, "
        "attempts INTEGER NOT NULL, receiver_watermark INTEGER NOT NULL DEFAULT 0, "
        "receipt_json TEXT, updated_at REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS cek_events("
        "seq INTEGER PRIMARY KEY AUTOINCREMENT, slot_id TEXT NOT NULL, execution_id TEXT NOT NULL, "
        "kind TEXT NOT NULL, body_json TEXT NOT NULL, prev_hash TEXT NOT NULL, event_hash TEXT NOT NULL)"
    ),
    "CREATE INDEX IF NOT EXISTS idx_cek_effects_intent ON cek_effects(intent_id)",
    "CREATE INDEX IF NOT EXISTS idx_cek_events_slot ON cek_events(slot_id, seq)",
)


class CausalEffectTx:
    """Connection-composable, transaction-aware causal effect kernel (no nested transactions).

    Every mutating method requires an already-active SQLite transaction on ``conn``
    and never issues ``BEGIN``, ``COMMIT``, ``ROLLBACK``, or ``conn.close()``.
    """

    @staticmethod
    def ensure_schema(conn: sqlite3.Connection) -> None:
        for stmt in CEK_SCHEMA_SQL:
            conn.execute(stmt)
        cur_v_row = conn.execute("SELECT MAX(version) AS v FROM cek_schema").fetchone()
        cur_v = int(cur_v_row[0] or 0) if cur_v_row is not None else 0
        if cur_v < 2:
            ts = time.time()
            if cur_v < 1:
                conn.execute("INSERT OR IGNORE INTO cek_schema(version, applied_at) VALUES(1, ?)", (ts,))
            conn.execute("INSERT OR IGNORE INTO cek_schema(version, applied_at) VALUES(2, ?)", (ts,))

    @staticmethod
    def _require_tx(conn: sqlite3.Connection) -> None:
        if not conn.in_transaction:
            raise RuntimeError("CausalEffectTx requires an active transaction")

    @staticmethod
    def append_event_in_tx(
        conn: sqlite3.Connection,
        *,
        slot_id: str,
        execution_id: str,
        kind: str,
        body: Mapping[str, Any],
    ) -> str:
        CausalEffectTx._require_tx(conn)
        last = conn.execute(
            "SELECT event_hash FROM cek_events WHERE slot_id=? ORDER BY seq DESC LIMIT 1",
            (slot_id,),
        ).fetchone()
        prev_hash = str(last[0]) if last is not None else ("0" * 64)
        body_json = canonical_encode(dict(body))
        ev_hash = canonical_digest([slot_id, execution_id, kind, prev_hash, json.loads(body_json)])
        conn.execute(
            "INSERT INTO cek_events(slot_id, execution_id, kind, body_json, prev_hash, event_hash) "
            "VALUES(?,?,?,?,?,?)",
            (slot_id, execution_id, kind, body_json, prev_hash, ev_hash),
        )
        return ev_hash

    @staticmethod
    def get_effect_in_tx(conn: sqlite3.Connection, slot_id: str) -> Optional[Dict[str, Any]]:
        row = conn.execute(
            "SELECT slot_id, intent_id, originating_execution_id, last_attempt_id, fence_generation, "
            "token_id, policy_version, tool_name, target_resource, payload_sha256, payload_json, "
            "state, attempts, receiver_watermark, receipt_json, updated_at "
            "FROM cek_effects WHERE slot_id=?",
            (slot_id,),
        ).fetchone()
        if row is None:
            return None
        cols = (
            "slot_id", "intent_id", "originating_execution_id", "last_attempt_id", "fence_generation",
            "token_id", "policy_version", "tool_name", "target_resource", "payload_sha256", "payload_json",
            "state", "attempts", "receiver_watermark", "receipt_json", "updated_at",
        )
        res = dict(zip(cols, row))
        res["payload"] = json.loads(res["payload_json"])
        res["receipt"] = json.loads(res["receipt_json"]) if res["receipt_json"] else None
        return res

    @staticmethod
    def get_events_in_tx(conn: sqlite3.Connection, slot_id: str) -> List[Dict[str, Any]]:
        rows = conn.execute(
            "SELECT seq, slot_id, execution_id, kind, body_json, prev_hash, event_hash "
            "FROM cek_events WHERE slot_id=? ORDER BY seq ASC",
            (slot_id,),
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "seq": int(r[0]),
                    "slot_id": str(r[1]),
                    "execution_id": str(r[2]),
                    "kind": str(r[3]),
                    "body": json.loads(r[4]),
                    "prev_hash": str(r[5]),
                    "event_hash": str(r[6]),
                }
            )
        return out

    @staticmethod
    def register_execution_in_tx(
        conn: sqlite3.Connection,
        *,
        intent: IntentSpec,
        deployment: DeploymentDescriptor,
        execution: ExecutionContext,
        now: Optional[float] = None,
    ) -> Dict[str, str]:
        CausalEffectTx._require_tx(conn)
        intent_id = intent.intent_id()
        dep_id = deployment.deployment_id()
        exe_id = execution.execution_id()
        ts = float(time.time() if now is None else now)
        conn.execute(
            "INSERT OR IGNORE INTO cek_intents(intent_id, spec_json, created_at) VALUES(?,?,?)",
            (intent_id, canonical_encode(intent.to_dict()), ts),
        )
        conn.execute(
            "INSERT OR IGNORE INTO cek_executions("
            "execution_id, intent_id, deployment_id, descriptor_json, context_json, created_at) "
            "VALUES(?,?,?,?,?,?)",
            (
                exe_id,
                intent_id,
                dep_id,
                canonical_encode(deployment.to_dict()),
                canonical_encode(execution.to_dict()),
                ts,
            ),
        )
        return {"intent_id": intent_id, "deployment_id": dep_id, "execution_id": exe_id}

    @staticmethod
    def reserve_and_burn_in_tx(
        conn: sqlite3.Connection,
        *,
        intent: IntentSpec,
        deployment: DeploymentDescriptor,
        execution: ExecutionContext,
        attempt: AttemptFence,
        slot: EffectSlot,
        token: CapabilityToken,
        root_secret: Union[bytes, str],
        tool_name: str,
        payload: Mapping[str, Any],
        amount_usd: Optional[float] = None,
        payee: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Reserve an EffectSlot and burn a single-use token inside caller's transaction."""
        CausalEffectTx._require_tx(conn)
        intent_id = intent.intent_id()
        dep_id = deployment.deployment_id()
        exe_id = execution.execution_id()
        att_id = attempt.attempt_id()
        slot_id = slot.slot_id()
        if execution.intent_id != intent_id or execution.deployment_id != dep_id:
            raise ValueError("ExecutionContext does not match IntentSpec / DeploymentDescriptor")
        if attempt.execution_id != exe_id:
            raise ValueError("AttemptFence does not match ExecutionContext")
        if slot.intent_id != intent_id:
            raise ValueError("EffectSlot does not match IntentSpec")

        norm_payload = json.loads(canonical_encode(dict(payload)))
        payload_hash = canonical_digest(norm_payload)
        ts = float(time.time() if now is None else now)

        CausalEffectTx.register_execution_in_tx(
            conn, intent=intent, deployment=deployment, execution=execution, now=ts
        )
        existing = CausalEffectTx.get_effect_in_tx(conn, slot_id)
        if existing is not None:
            state = str(existing["state"])
            orig_exe = str(existing["originating_execution_id"])
            if state == EffectOutcome.COMMITTED:
                return {
                    "ok": True,
                    "action": "already_committed",
                    "state": EffectOutcome.COMMITTED,
                    "slot_id": slot_id,
                    "originating_execution_id": orig_exe,
                    "prior_execution": orig_exe != exe_id,
                    "receipt": existing["receipt"],
                }
            if state == EffectOutcome.ISOLATED_VIOLATION:
                return {
                    "ok": False,
                    "action": "deny",
                    "reason": "effect_slot_latched_isolated",
                    "state": EffectOutcome.ISOLATED_VIOLATION,
                    "slot_id": slot_id,
                }
            if state in (
                EffectOutcome.RESERVED_AND_BURNED,
                EffectOutcome.DISPATCHED,
                EffectOutcome.IN_DOUBT_FENCED,
            ):
                return {
                    "ok": False,
                    "action": "reconcile_required",
                    "reason": "effect_in_doubt_fenced",
                    "state": EffectOutcome.IN_DOUBT_FENCED,
                    "slot_id": slot_id,
                    "originating_execution_id": orig_exe,
                    "fence_generation": int(existing["fence_generation"]),
                }
            if state == EffectOutcome.ABORTED_PROVEN:
                if attempt.lease_generation <= int(existing["fence_generation"]):
                    return {
                        "ok": False,
                        "action": "deny",
                        "reason": "retry_requires_higher_fence_generation",
                        "state": EffectOutcome.ABORTED_PROVEN,
                        "slot_id": slot_id,
                    }
                if str(existing["payload_sha256"]) != payload_hash:
                    return {
                        "ok": False,
                        "action": "deny",
                        "reason": "intent_payload_drift_on_retry",
                        "state": EffectOutcome.ISOLATED_VIOLATION,
                        "slot_id": slot_id,
                    }

        def _registry_token_available(tid: str) -> bool:
            return (
                conn.execute("SELECT 1 FROM cek_consumed_tokens WHERE token_id=?", (tid,)).fetchone()
                is None
            )

        auth = verify_capability_and_authorize(
            token,
            root_secret,
            tool_name=tool_name,
            amount_usd=amount_usd,
            payee=payee,
            idempotency_key=slot_id,
            now=ts,
            consume_single_use=False,
            enrolled_token_checker=_registry_token_available,
        )
        if not auth.get("authorized"):
            return {
                "ok": False,
                "action": "deny",
                "reason": str(auth.get("reason") or "capability_denied"),
                "state": EffectOutcome.PLANNED,
                "slot_id": slot_id,
            }

        tok_policy = str(auth.get("policy_version") or deployment.policy_version)
        if tok_policy != deployment.policy_version:
            return {
                "ok": False,
                "action": "deny",
                "reason": "policy_version_mismatch",
                "state": EffectOutcome.PLANNED,
                "slot_id": slot_id,
            }

        is_single_use = any(cav.single_use is True for cav in token.caveats)
        burned_new_token = False
        if is_single_use:
            already = conn.execute(
                "SELECT slot_id FROM cek_consumed_tokens WHERE token_id=?", (token.token_id,)
            ).fetchone()
            if already is not None:
                return {
                    "ok": False,
                    "action": "deny",
                    "reason": "token_already_consumed",
                    "state": EffectOutcome.PLANNED,
                    "slot_id": slot_id,
                }
            conn.execute(
                "INSERT INTO cek_consumed_tokens(token_id, slot_id, execution_id, policy_version, consumed_at) "
                "VALUES(?,?,?,?,?)",
                (token.token_id, slot_id, exe_id, deployment.policy_version, ts),
            )
            burned_new_token = True

        if existing is None:
            conn.execute(
                "INSERT INTO cek_effects("
                "slot_id, intent_id, originating_execution_id, last_attempt_id, fence_generation, "
                "token_id, policy_version, tool_name, target_resource, payload_sha256, payload_json, "
                "state, attempts, receiver_watermark, receipt_json, updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    slot_id, intent_id, exe_id, att_id, attempt.lease_generation,
                    token.token_id, deployment.policy_version, tool_name,
                    intent.target_resource, payload_hash, canonical_encode(norm_payload),
                    EffectOutcome.RESERVED_AND_BURNED, 1, 0, None, ts,
                ),
            )
        else:
            conn.execute(
                "UPDATE cek_effects SET last_attempt_id=?, fence_generation=?, "
                "token_id=?, policy_version=?, state=?, attempts=attempts+1, updated_at=? WHERE slot_id=?",
                (
                    att_id, attempt.lease_generation, token.token_id,
                    deployment.policy_version, EffectOutcome.RESERVED_AND_BURNED, ts, slot_id,
                ),
            )

        ev_hash = CausalEffectTx.append_event_in_tx(
            conn,
            slot_id=slot_id,
            execution_id=exe_id,
            kind="reserved_and_burned",
            body={
                "attempt_id": att_id,
                "fence_generation": attempt.lease_generation,
                "token_id": token.token_id,
                "single_use_burned": burned_new_token,
                "policy_version": deployment.policy_version,
                "payload_sha256": payload_hash,
                "audience": auth.get("audience"),
            },
        )
        return {
            "ok": True,
            "action": "reserved",
            "state": EffectOutcome.RESERVED_AND_BURNED,
            "slot_id": slot_id,
            "originating_execution_id": str(existing["originating_execution_id"]) if existing else exe_id,
            "attempt_id": att_id,
            "fence_generation": attempt.lease_generation,
            "payload_sha256": payload_hash,
            "policy_version": deployment.policy_version,
            "event_hash": ev_hash,
            "burned_new_token": burned_new_token,
            "token_id": token.token_id,
            "audience": auth.get("audience"),
        }

    @staticmethod
    def claim_dispatch_in_tx(
        conn: sqlite3.Connection,
        *,
        slot_id: str,
        execution_id: str,
        attempt_id: str,
        expected_fence_generation: int,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        CausalEffectTx._require_tx(conn)
        row = CausalEffectTx.get_effect_in_tx(conn, slot_id)
        if row is None:
            raise KeyError(f"unknown slot_id: {slot_id}")
        if (
            str(row["state"]) != EffectOutcome.RESERVED_AND_BURNED
            or int(row["fence_generation"]) != int(expected_fence_generation)
        ):
            return {
                "ok": False,
                "state": str(row["state"]),
                "reason": "claim_cas_failed",
                "slot_id": slot_id,
            }
        ts = float(time.time() if now is None else now)
        cur = conn.execute(
            "UPDATE cek_effects SET state=?, last_attempt_id=?, updated_at=? "
            "WHERE slot_id=? AND state=? AND fence_generation=?",
            (
                EffectOutcome.DISPATCHED,
                attempt_id,
                ts,
                slot_id,
                EffectOutcome.RESERVED_AND_BURNED,
                int(expected_fence_generation),
            ),
        )
        if cur.rowcount != 1:
            return {"ok": False, "state": str(row["state"]), "reason": "claim_cas_failed", "slot_id": slot_id}
        CausalEffectTx.append_event_in_tx(
            conn,
            slot_id=slot_id,
            execution_id=execution_id,
            kind="dispatched",
            body={
                "attempt_id": attempt_id,
                "fence_generation": int(expected_fence_generation),
                "target": str(row["target_resource"]),
            },
        )
        return {
            "ok": True,
            "state": EffectOutcome.DISPATCHED,
            "slot_id": slot_id,
            "attempt_id": attempt_id,
            "fence_generation": int(expected_fence_generation),
            "target": str(row["target_resource"]),
            "payload": row["payload"],
            "payload_sha256": str(row["payload_sha256"]),
        }

    @staticmethod
    def transition_post_io_in_tx(
        conn: sqlite3.Connection,
        *,
        slot_id: str,
        execution_id: str,
        new_state: str,
        receipt: Optional[Mapping[str, Any]],
        reason: str,
        expected_fence_generation: Optional[int] = None,
        allowed_prev_states: Optional[Tuple[str, ...]] = None,
        new_fence_generation: Optional[int] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        CausalEffectTx._require_tx(conn)
        row = CausalEffectTx.get_effect_in_tx(conn, slot_id)
        if row is None:
            raise KeyError(f"unknown slot_id: {slot_id}")
        orig_exe = str(row["originating_execution_id"])
        cur_state = str(row["state"])
        cur_gen = int(row["fence_generation"])
        target_gen = cur_gen if new_fence_generation is None else int(new_fence_generation)

        if (
            (expected_fence_generation is not None and cur_gen != int(expected_fence_generation))
            or (allowed_prev_states is not None and cur_state not in allowed_prev_states)
        ):
            CausalEffectTx.append_event_in_tx(
                conn,
                slot_id=slot_id,
                execution_id=execution_id,
                kind="stale_post_io_fenced_noop",
                body={
                    "attempted_state": new_state,
                    "expected_fence_generation": expected_fence_generation,
                    "current_fence_generation": cur_gen,
                    "current_state": cur_state,
                    "reason": reason,
                },
            )
            return {
                "ok": False,
                "state": cur_state,
                "reason": "fenced_by_concurrent_generation",
                "fenced_noop": True,
                "slot_id": slot_id,
                "originating_execution_id": orig_exe,
                "prior_execution": orig_exe != execution_id,
                "receipt": row["receipt"],
            }

        watermark = int((receipt or {}).get("applied_cursor") or (receipt or {}).get("committed_watermark") or 0)
        ts = float(time.time() if now is None else now)
        cur = conn.execute(
            "UPDATE cek_effects SET state=?, fence_generation=?, receiver_watermark=?, "
            "receipt_json=?, updated_at=? WHERE slot_id=? AND fence_generation=? AND state=?",
            (
                new_state,
                target_gen,
                watermark,
                canonical_encode(dict(receipt)) if receipt is not None else None,
                ts,
                slot_id,
                cur_gen,
                cur_state,
            ),
        )
        if cur.rowcount != 1:
            return {
                "ok": False,
                "state": cur_state,
                "reason": "fenced_by_concurrent_generation",
                "fenced_noop": True,
                "slot_id": slot_id,
            }
        CausalEffectTx.append_event_in_tx(
            conn,
            slot_id=slot_id,
            execution_id=execution_id,
            kind=new_state,
            body={
                "reason": reason,
                "fence_generation": target_gen,
                "receipt": dict(receipt) if receipt is not None else None,
            },
        )
        return {
            "ok": new_state == EffectOutcome.COMMITTED,
            "state": new_state,
            "reason": reason,
            "fenced_noop": False,
            "slot_id": slot_id,
            "originating_execution_id": orig_exe,
            "prior_execution": orig_exe != execution_id,
            "receipt": dict(receipt) if receipt is not None else None,
        }


class CausalEffectOutbox:
    """Crash-consistent SQLite WAL outbox performing atomic token burn + effect reservation."""

    SCHEMA_VERSION = 2

    def __init__(self, db_path: Union[str, Path]) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _migrate(self) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cek_schema("
                "version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)"
            )
            row = conn.execute("SELECT MAX(version) AS v FROM cek_schema").fetchone()
            cur_v = int(row["v"] or 0) if row is not None else 0
            if cur_v < 1:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS cek_intents("
                    "intent_id TEXT PRIMARY KEY, spec_json TEXT NOT NULL, created_at REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS cek_executions("
                    "execution_id TEXT PRIMARY KEY, intent_id TEXT NOT NULL, deployment_id TEXT NOT NULL, "
                    "descriptor_json TEXT NOT NULL, context_json TEXT NOT NULL, created_at REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS cek_consumed_tokens("
                    "token_id TEXT PRIMARY KEY, slot_id TEXT NOT NULL, execution_id TEXT NOT NULL, "
                    "policy_version TEXT NOT NULL, consumed_at REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS cek_effects("
                    "slot_id TEXT PRIMARY KEY, intent_id TEXT NOT NULL, originating_execution_id TEXT NOT NULL, "
                    "last_attempt_id TEXT NOT NULL, fence_generation INTEGER NOT NULL, token_id TEXT NOT NULL, "
                    "policy_version TEXT NOT NULL, tool_name TEXT NOT NULL, target_resource TEXT NOT NULL, "
                    "payload_sha256 TEXT NOT NULL, payload_json TEXT NOT NULL, state TEXT NOT NULL, "
                    "attempts INTEGER NOT NULL, receiver_watermark INTEGER NOT NULL DEFAULT 0, "
                    "receipt_json TEXT, updated_at REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS cek_events("
                    "seq INTEGER PRIMARY KEY AUTOINCREMENT, slot_id TEXT NOT NULL, execution_id TEXT NOT NULL, "
                    "kind TEXT NOT NULL, body_json TEXT NOT NULL, prev_hash TEXT NOT NULL, event_hash TEXT NOT NULL)"
                )
                conn.execute("INSERT INTO cek_schema(version, applied_at) VALUES(1, ?)", (time.time(),))
            if cur_v < 2:
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_cek_effects_intent ON cek_effects(intent_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_cek_events_slot ON cek_events(slot_id, seq)"
                )
                conn.execute("INSERT INTO cek_schema(version, applied_at) VALUES(2, ?)", (time.time(),))
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def _append_event(
        self,
        conn: sqlite3.Connection,
        *,
        slot_id: str,
        execution_id: str,
        kind: str,
        body: Mapping[str, Any],
    ) -> str:
        last = conn.execute(
            "SELECT event_hash FROM cek_events WHERE slot_id=? ORDER BY seq DESC LIMIT 1",
            (slot_id,),
        ).fetchone()
        prev_hash = str(last["event_hash"]) if last is not None else ("0" * 64)
        body_json = canonical_encode(dict(body))
        ev_hash = canonical_digest([slot_id, execution_id, kind, prev_hash, json.loads(body_json)])
        conn.execute(
            "INSERT INTO cek_events(slot_id, execution_id, kind, body_json, prev_hash, event_hash) "
            "VALUES(?,?,?,?,?,?)",
            (slot_id, execution_id, kind, body_json, prev_hash, ev_hash),
        )
        return ev_hash

    def register_execution(
        self,
        *,
        intent: IntentSpec,
        deployment: DeploymentDescriptor,
        execution: ExecutionContext,
    ) -> Dict[str, str]:
        """Persist orthogonal Intent/Deployment/Execution identity records in the unified outbox."""
        intent_id = intent.intent_id()
        dep_id = deployment.deployment_id()
        exe_id = execution.execution_id()
        ts = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT OR IGNORE INTO cek_intents(intent_id, spec_json, created_at) VALUES(?,?,?)",
                (intent_id, canonical_encode(intent.to_dict()), ts),
            )
            conn.execute(
                "INSERT OR IGNORE INTO cek_executions("
                "execution_id, intent_id, deployment_id, descriptor_json, context_json, created_at) "
                "VALUES(?,?,?,?,?,?)",
                (
                    exe_id,
                    intent_id,
                    dep_id,
                    canonical_encode(deployment.to_dict()),
                    canonical_encode(execution.to_dict()),
                    ts,
                ),
            )
            conn.execute("COMMIT")
            return {"intent_id": intent_id, "deployment_id": dep_id, "execution_id": exe_id}
        finally:
            conn.close()

    def get_effect(self, slot_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM cek_effects WHERE slot_id=?", (slot_id,)).fetchone()
            if row is None:
                return None
            res = dict(row)
            res["payload"] = json.loads(res["payload_json"])
            res["receipt"] = json.loads(res["receipt_json"]) if res["receipt_json"] else None
            return res
        finally:
            conn.close()

    def get_events(self, slot_id: str) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT seq, slot_id, execution_id, kind, body_json, prev_hash, event_hash "
                "FROM cek_events WHERE slot_id=? ORDER BY seq ASC",
                (slot_id,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["body"] = json.loads(d.pop("body_json"))
                out.append(d)
            return out
        finally:
            conn.close()

    def reserve_and_burn(
        self,
        *,
        intent: IntentSpec,
        deployment: DeploymentDescriptor,
        execution: ExecutionContext,
        attempt: AttemptFence,
        slot: EffectSlot,
        token: CapabilityToken,
        root_secret: Union[bytes, str],
        tool_name: str,
        payload: Mapping[str, Any],
        amount_usd: Optional[float] = None,
        payee: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically authorize capability, burn single-use token, and reserve EffectSlot."""
        intent_id = intent.intent_id()
        dep_id = deployment.deployment_id()
        exe_id = execution.execution_id()
        att_id = attempt.attempt_id()
        slot_id = slot.slot_id()

        if execution.intent_id != intent_id or execution.deployment_id != dep_id:
            raise ValueError("ExecutionContext does not match IntentSpec / DeploymentDescriptor")
        if attempt.execution_id != exe_id:
            raise ValueError("AttemptFence does not match ExecutionContext")
        if slot.intent_id != intent_id:
            raise ValueError("EffectSlot does not match IntentSpec")

        norm_payload = json.loads(canonical_encode(dict(payload)))
        payload_hash = canonical_digest(norm_payload)
        ts = float(time.time() if now is None else now)

        conn = self._connect()
        burned_new_token = False
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT OR IGNORE INTO cek_intents(intent_id, spec_json, created_at) VALUES(?,?,?)",
                (intent_id, canonical_encode(intent.to_dict()), ts),
            )
            conn.execute(
                "INSERT OR IGNORE INTO cek_executions("
                "execution_id, intent_id, deployment_id, descriptor_json, context_json, created_at) "
                "VALUES(?,?,?,?,?,?)",
                (
                    exe_id,
                    intent_id,
                    dep_id,
                    canonical_encode(deployment.to_dict()),
                    canonical_encode(execution.to_dict()),
                    ts,
                ),
            )

            existing = conn.execute(
                "SELECT * FROM cek_effects WHERE slot_id=?", (slot_id,)
            ).fetchone()

            if existing is not None:
                state = str(existing["state"])
                orig_exe = str(existing["originating_execution_id"])
                if state == EffectOutcome.COMMITTED:
                    conn.execute("COMMIT")
                    return {
                        "ok": True,
                        "action": "already_committed",
                        "state": EffectOutcome.COMMITTED,
                        "slot_id": slot_id,
                        "originating_execution_id": orig_exe,
                        "prior_execution": orig_exe != exe_id,
                        "receipt": json.loads(existing["receipt_json"]) if existing["receipt_json"] else None,
                    }
                if state == EffectOutcome.ISOLATED_VIOLATION:
                    conn.execute("COMMIT")
                    return {
                        "ok": False,
                        "action": "deny",
                        "reason": "effect_slot_latched_isolated",
                        "state": EffectOutcome.ISOLATED_VIOLATION,
                        "slot_id": slot_id,
                    }
                if state in (
                    EffectOutcome.RESERVED_AND_BURNED,
                    EffectOutcome.DISPATCHED,
                    EffectOutcome.IN_DOUBT_FENCED,
                ):
                    conn.execute("COMMIT")
                    return {
                        "ok": False,
                        "action": "reconcile_required",
                        "reason": "effect_in_doubt_fenced",
                        "state": EffectOutcome.IN_DOUBT_FENCED,
                        "slot_id": slot_id,
                        "originating_execution_id": orig_exe,
                        "fence_generation": int(existing["fence_generation"]),
                    }
                if state == EffectOutcome.ABORTED_PROVEN:
                    if attempt.lease_generation <= int(existing["fence_generation"]):
                        conn.execute("COMMIT")
                        return {
                            "ok": False,
                            "action": "deny",
                            "reason": "retry_requires_higher_fence_generation",
                            "state": EffectOutcome.ABORTED_PROVEN,
                            "slot_id": slot_id,
                        }
                    if str(existing["payload_sha256"]) != payload_hash:
                        conn.execute("COMMIT")
                        return {
                            "ok": False,
                            "action": "deny",
                            "reason": "intent_payload_drift_on_retry",
                            "state": EffectOutcome.ISOLATED_VIOLATION,
                            "slot_id": slot_id,
                        }

            auth = verify_capability_and_authorize(
                token,
                root_secret,
                tool_name=tool_name,
                amount_usd=amount_usd,
                payee=payee,
                idempotency_key=slot_id,
                now=ts,
                consume_single_use=False,
            )
            if not auth.get("authorized"):
                conn.execute("ROLLBACK")
                return {
                    "ok": False,
                    "action": "deny",
                    "reason": str(auth.get("reason") or "capability_denied"),
                    "state": EffectOutcome.PLANNED,
                    "slot_id": slot_id,
                }

            tok_policy = str(auth.get("policy_version") or deployment.policy_version)
            if tok_policy != deployment.policy_version:
                conn.execute("ROLLBACK")
                return {
                    "ok": False,
                    "action": "deny",
                    "reason": "policy_version_mismatch",
                    "state": EffectOutcome.PLANNED,
                    "slot_id": slot_id,
                }

            is_single_use = any(cav.single_use is True for cav in token.caveats)
            if is_single_use:
                already = conn.execute(
                    "SELECT slot_id FROM cek_consumed_tokens WHERE token_id=?",
                    (token.token_id,),
                ).fetchone()
                if already is not None:
                    conn.execute("ROLLBACK")
                    return {
                        "ok": False,
                        "action": "deny",
                        "reason": "token_already_consumed",
                        "state": EffectOutcome.PLANNED,
                        "slot_id": slot_id,
                    }
                conn.execute(
                    "INSERT INTO cek_consumed_tokens(token_id, slot_id, execution_id, policy_version, consumed_at) "
                    "VALUES(?,?,?,?,?)",
                    (token.token_id, slot_id, exe_id, deployment.policy_version, ts),
                )
                burned_new_token = True

            if existing is None:
                conn.execute(
                    "INSERT INTO cek_effects("
                    "slot_id, intent_id, originating_execution_id, last_attempt_id, fence_generation, "
                    "token_id, policy_version, tool_name, target_resource, payload_sha256, payload_json, "
                    "state, attempts, receiver_watermark, receipt_json, updated_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        slot_id,
                        intent_id,
                        exe_id,
                        att_id,
                        attempt.lease_generation,
                        token.token_id,
                        deployment.policy_version,
                        tool_name,
                        intent.target_resource,
                        payload_hash,
                        canonical_encode(norm_payload),
                        EffectOutcome.RESERVED_AND_BURNED,
                        1,
                        0,
                        None,
                        ts,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE cek_effects SET originating_execution_id=?, last_attempt_id=?, fence_generation=?, "
                    "token_id=?, policy_version=?, state=?, attempts=attempts+1, updated_at=? WHERE slot_id=?",
                    (
                        exe_id,
                        att_id,
                        attempt.lease_generation,
                        token.token_id,
                        deployment.policy_version,
                        EffectOutcome.RESERVED_AND_BURNED,
                        ts,
                        slot_id,
                    ),
                )

            ev_hash = self._append_event(
                conn,
                slot_id=slot_id,
                execution_id=exe_id,
                kind="reserved_and_burned",
                body={
                    "attempt_id": att_id,
                    "fence_generation": attempt.lease_generation,
                    "token_id": token.token_id,
                    "single_use_burned": burned_new_token,
                    "policy_version": deployment.policy_version,
                    "payload_sha256": payload_hash,
                },
            )
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

        if burned_new_token:
            revoke_capability_token(token.token_id, reason="2pcec_co_commit")

        return {
            "ok": True,
            "action": "reserved",
            "state": EffectOutcome.RESERVED_AND_BURNED,
            "slot_id": slot_id,
            "originating_execution_id": exe_id,
            "fence_generation": attempt.lease_generation,
            "payload_sha256": payload_hash,
            "policy_version": deployment.policy_version,
            "event_hash": ev_hash,
        }

    def execute_fenced(
        self,
        *,
        slot_id: str,
        execution_id: str,
        apply_fn: Callable[[str, int, str, Dict[str, Any]], Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Transition reserved slot to dispatched, invoke fenced receiver, and handle crash/timeout ambiguity."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM cek_effects WHERE slot_id=?", (slot_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise KeyError(f"unknown slot_id: {slot_id}")
            if str(row["state"]) != EffectOutcome.RESERVED_AND_BURNED:
                conn.execute("ROLLBACK")
                return {
                    "ok": False,
                    "state": str(row["state"]),
                    "reason": f"cannot_dispatch_from_state:{row['state']}",
                    "slot_id": slot_id,
                }
            fence_gen = int(row["fence_generation"])
            target = str(row["target_resource"])
            payload = json.loads(row["payload_json"])
            expected_hash = str(row["payload_sha256"])
            conn.execute(
                "UPDATE cek_effects SET state=?, updated_at=? WHERE slot_id=?",
                (EffectOutcome.DISPATCHED, time.time(), slot_id),
            )
            self._append_event(
                conn,
                slot_id=slot_id,
                execution_id=execution_id,
                kind="dispatched",
                body={"fence_generation": fence_gen, "target": target},
            )
            conn.execute("COMMIT")
        finally:
            conn.close()

        try:
            receipt = dict(apply_fn(slot_id, fence_gen, target, payload))
        except (TimeoutError, ConnectionError, OSError) as exc:
            return self._transition_post_io(
                slot_id=slot_id,
                execution_id=execution_id,
                new_state=EffectOutcome.IN_DOUBT_FENCED,
                receipt=None,
                reason=f"transport_ambiguous:{type(exc).__name__}",
                expected_fence_generation=fence_gen,
                allowed_prev_states=(EffectOutcome.DISPATCHED,),
            )

        if (
            str(receipt.get("slot_id", "")) == slot_id
            and str(receipt.get("payload_sha256", "")) == expected_hash
            and str(receipt.get("target", "")) == target
        ):
            return self._transition_post_io(
                slot_id=slot_id,
                execution_id=execution_id,
                new_state=EffectOutcome.COMMITTED,
                receipt=receipt,
                reason="verified_commit",
                expected_fence_generation=fence_gen,
                allowed_prev_states=(EffectOutcome.DISPATCHED,),
            )
        return self._transition_post_io(
            slot_id=slot_id,
            execution_id=execution_id,
            new_state=EffectOutcome.ISOLATED_VIOLATION,
            receipt=receipt,
            reason="receipt_mismatch",
            expected_fence_generation=fence_gen,
            allowed_prev_states=(EffectOutcome.DISPATCHED,),
        )

    def _transition_post_io(
        self,
        *,
        slot_id: str,
        execution_id: str,
        new_state: str,
        receipt: Optional[Mapping[str, Any]],
        reason: str,
        expected_fence_generation: Optional[int] = None,
        allowed_prev_states: Optional[Tuple[str, ...]] = None,
        new_fence_generation: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compare-and-swap post-I/O transition guarded by fence_generation and allowed previous states."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM cek_effects WHERE slot_id=?", (slot_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise KeyError(f"unknown slot_id: {slot_id}")
            orig_exe = str(row["originating_execution_id"])
            cur_state = str(row["state"])
            cur_gen = int(row["fence_generation"])
            target_gen = cur_gen if new_fence_generation is None else int(new_fence_generation)

            if (
                (expected_fence_generation is not None and cur_gen != int(expected_fence_generation))
                or (allowed_prev_states is not None and cur_state not in allowed_prev_states)
            ):
                self._append_event(
                    conn,
                    slot_id=slot_id,
                    execution_id=execution_id,
                    kind="stale_post_io_fenced_noop",
                    body={
                        "attempted_state": new_state,
                        "expected_fence_generation": expected_fence_generation,
                        "current_fence_generation": cur_gen,
                        "current_state": cur_state,
                        "reason": reason,
                    },
                )
                conn.execute("COMMIT")
                return {
                    "ok": False,
                    "state": cur_state,
                    "reason": "fenced_by_concurrent_generation",
                    "fenced_noop": True,
                    "slot_id": slot_id,
                    "originating_execution_id": orig_exe,
                    "prior_execution": orig_exe != execution_id,
                    "receipt": json.loads(row["receipt_json"]) if row["receipt_json"] else None,
                }

            watermark = int((receipt or {}).get("committed_watermark") or 0)
            where_sql = "slot_id=? AND fence_generation=? AND state=?"
            params: Tuple[Any, ...] = (
                new_state,
                target_gen,
                watermark,
                canonical_encode(dict(receipt)) if receipt is not None else None,
                time.time(),
                slot_id,
                cur_gen,
                cur_state,
            )
            cur = conn.execute(
                f"UPDATE cek_effects SET state=?, fence_generation=?, receiver_watermark=?, "
                f"receipt_json=?, updated_at=? WHERE {where_sql}",
                params,
            )
            if cur.rowcount != 1:
                conn.execute("ROLLBACK")
                return {
                    "ok": False,
                    "state": cur_state,
                    "reason": "fenced_by_concurrent_generation",
                    "fenced_noop": True,
                    "slot_id": slot_id,
                }
            self._append_event(
                conn,
                slot_id=slot_id,
                execution_id=execution_id,
                kind=new_state,
                body={
                    "reason": reason,
                    "fence_generation": target_gen,
                    "receipt": dict(receipt) if receipt is not None else None,
                },
            )
            conn.execute("COMMIT")
            return {
                "ok": new_state == EffectOutcome.COMMITTED,
                "state": new_state,
                "reason": reason,
                "fenced_noop": False,
                "slot_id": slot_id,
                "originating_execution_id": orig_exe,
                "prior_execution": orig_exe != execution_id,
                "receipt": dict(receipt) if receipt is not None else None,
            }
        finally:
            conn.close()

    def reconcile_in_doubt(
        self,
        *,
        slot_id: str,
        reconciling_execution_id: str,
        new_fence_generation: int,
        advance_receiver_fence_fn: Callable[[str, int], int],
        lookup_receiver_fn: Callable[[str], Mapping[str, Any]],
        min_authoritative_watermark: int = 1,
    ) -> Dict[str, Any]:
        """Fence any zombie previous worker at the receiver, then resolve an in-doubt effect read-only."""
        effect = self.get_effect(slot_id)
        if effect is None:
            raise KeyError(f"unknown slot_id: {slot_id}")

        state = str(effect["state"])
        orig_exe = str(effect["originating_execution_id"])
        if state == EffectOutcome.COMMITTED:
            return {
                "ok": True,
                "state": EffectOutcome.COMMITTED,
                "reason": "already_committed",
                "slot_id": slot_id,
                "originating_execution_id": orig_exe,
                "prior_execution": orig_exe != reconciling_execution_id,
                "earned_new_completion": False,
                "receipt": effect["receipt"],
            }
        if state not in (
            EffectOutcome.DISPATCHED,
            EffectOutcome.IN_DOUBT_FENCED,
            EffectOutcome.RESERVED_AND_BURNED,
        ):
            return {
                "ok": False,
                "state": state,
                "reason": f"not_in_doubt:{state}",
                "slot_id": slot_id,
                "earned_new_completion": False,
            }

        if new_fence_generation <= int(effect["fence_generation"]):
            raise ValueError("reconciliation requires new_fence_generation > effect.fence_generation")
        advance_receiver_fence_fn(str(effect["intent_id"]), new_fence_generation)

        probe = dict(lookup_receiver_fn(slot_id))
        watermark = int(probe.get("watermark") or 0)
        in_doubt_states = (
            EffectOutcome.DISPATCHED,
            EffectOutcome.IN_DOUBT_FENCED,
            EffectOutcome.RESERVED_AND_BURNED,
        )
        prior_gen = int(effect["fence_generation"])
        if watermark < min_authoritative_watermark:
            return self._transition_post_io(
                slot_id=slot_id,
                execution_id=reconciling_execution_id,
                new_state=EffectOutcome.IN_DOUBT_FENCED,
                receipt=None,
                reason="replica_watermark_behind",
                expected_fence_generation=prior_gen,
                allowed_prev_states=in_doubt_states,
                new_fence_generation=new_fence_generation,
            )

        if probe.get("committed") and isinstance(probe.get("receipt"), Mapping):
            rec = dict(probe["receipt"])
            if (
                str(rec.get("payload_sha256", "")) == str(effect["payload_sha256"])
                and str(rec.get("target", "")) == str(effect["target_resource"])
            ):
                res = self._transition_post_io(
                    slot_id=slot_id,
                    execution_id=reconciling_execution_id,
                    new_state=EffectOutcome.COMMITTED,
                    receipt=rec,
                    reason="reconciled_committed_from_receiver",
                    expected_fence_generation=prior_gen,
                    allowed_prev_states=in_doubt_states,
                    new_fence_generation=new_fence_generation,
                )
                res["earned_new_completion"] = False
                return res
            res = self._transition_post_io(
                slot_id=slot_id,
                execution_id=reconciling_execution_id,
                new_state=EffectOutcome.ISOLATED_VIOLATION,
                receipt=rec,
                reason="reconciled_payload_conflict",
                expected_fence_generation=prior_gen,
                allowed_prev_states=in_doubt_states,
                new_fence_generation=new_fence_generation,
            )
            res["earned_new_completion"] = False
            return res

        res = self._transition_post_io(
            slot_id=slot_id,
            execution_id=reconciling_execution_id,
            new_state=EffectOutcome.ABORTED_PROVEN,
            receipt=None,
            reason="fenced_non_arrival_proven",
            expected_fence_generation=prior_gen,
            allowed_prev_states=in_doubt_states,
            new_fence_generation=new_fence_generation,
        )
        res["ok"] = res.get("state") == EffectOutcome.ABORTED_PROVEN and not res.get("fenced_noop")
        res["earned_new_completion"] = False
        return res
