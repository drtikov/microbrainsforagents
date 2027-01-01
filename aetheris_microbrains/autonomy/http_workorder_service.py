"""Standalone zero-dep HTTP/1.1 work-order & `_changes` receiver service (`v0.58.0`).

Pure Python standard library (`ThreadingHTTPServer` + SQLite WAL + Ed25519 receipts).
Runs as an isolated child OS process with its own state directory and receiver keypair,
supporting machine-probed capability grades (`R3`, `R2`, `R1`, `R0`):
  - `R3_COOPERATING_FENCED_FEED`: native monotonic fence + slot receipts + `_changes` + signed probes.
  - `R2_MVCC_CAS_CHANGE_FEED`: optimistic-concurrency `If-Match` / rev tokens + `_changes` + atomic
    MVCC Fence-Tombstone CAS (`PUT /v1/orders/<ns>/<key>/_mvcc_fence`).
  - `R1_READBACK_NO_FEED`: point-in-time readback only (no `_changes` feed, no fence probe).
  - `R0_OPAQUE_UNVERIFIED`: fire-and-acknowledge only (no readback, no `_changes`, no fence probe).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sqlite3
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from ..core.causal_effect_kernel import canonical_digest, canonical_encode
from ..core.ed25519_and_uri_guard import ed25519_public_key_from_seed
from ..core.evidence_provenance_kernel import EvidenceProvenanceKernel

GRADE_R0 = "R0_OPAQUE_UNVERIFIED"
GRADE_R1 = "R1_READBACK_NO_FEED"
GRADE_R2 = "R2_MVCC_CAS_CHANGE_FEED"
GRADE_R3 = "R3_COOPERATING_FENCED_FEED"
VALID_GRADES = frozenset({GRADE_R0, GRADE_R1, GRADE_R2, GRADE_R3})

GRADE_CODES: Dict[str, int] = {
    GRADE_R0: 0,
    GRADE_R1: 1,
    GRADE_R2: 2,
    GRADE_R3: 3,
}


def make_rev_token(revision: int, payload_sha256: str) -> str:
    rev = int(revision)
    if rev <= 0:
        return "0-init"
    return f"{rev}-{str(payload_sha256 or '0' * 16)[:16]}"


class _WorkOrderStore:
    """Thread-safe SQLite store owned strictly by the remote HTTP receiver process."""

    def __init__(self, state_dir: Path, capability_grade: str = GRADE_R2) -> None:
        if capability_grade not in VALID_GRADES:
            raise ValueError(f"invalid capability_grade: {capability_grade!r}")
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "http_orders.sqlite"
        self.key_path = self.state_dir / "http_receiver.key"
        self.capability_grade = capability_grade
        self._lock = threading.RLock()
        self.seed = self._load_or_create_seed()
        self.pubkey_hex = ed25519_public_key_from_seed(self.seed).hex()
        self._init_schema()

    def _load_or_create_seed(self) -> bytes:
        if self.key_path.is_file():
            raw = self.key_path.read_bytes()
            if len(raw) == 32:
                return raw
        seed = secrets.token_bytes(32)
        self.key_path.write_bytes(seed)
        return seed

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._conn()) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS http_meta("
                "namespace TEXT PRIMARY KEY, receiver_id TEXT NOT NULL, receiver_epoch TEXT NOT NULL, "
                "retention_floor_cursor INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS http_orders("
                "namespace TEXT NOT NULL, resource_key TEXT NOT NULL, revision INTEGER NOT NULL, "
                "rev_token TEXT NOT NULL, status TEXT NOT NULL, payload_sha256 TEXT NOT NULL, "
                "body_json TEXT NOT NULL, installed_fence INTEGER NOT NULL DEFAULT 0, "
                "last_slot_id TEXT, last_generation INTEGER, last_receipt_nonce TEXT, "
                "PRIMARY KEY(namespace, resource_key))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS http_receipts("
                "namespace TEXT NOT NULL, slot_id TEXT NOT NULL, resource_key TEXT NOT NULL, "
                "original_generation INTEGER NOT NULL, attempt_id TEXT NOT NULL, "
                "expected_revision INTEGER NOT NULL, applied_revision INTEGER NOT NULL, "
                "payload_sha256 TEXT NOT NULL, receipt_nonce TEXT NOT NULL UNIQUE, "
                "applied_cursor INTEGER NOT NULL, applied_rev_token TEXT NOT NULL, "
                "applied_at REAL NOT NULL, PRIMARY KEY(namespace, slot_id))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS http_changes("
                "cursor_seq INTEGER PRIMARY KEY AUTOINCREMENT, namespace TEXT NOT NULL, "
                "resource_key TEXT NOT NULL, verb TEXT NOT NULL, change_kind TEXT NOT NULL, "
                "old_revision INTEGER, new_revision INTEGER, old_payload_sha256 TEXT, "
                "new_payload_sha256 TEXT, slot_id TEXT, generation INTEGER, "
                "receipt_nonce TEXT, attributed INTEGER NOT NULL)"
            )
            db.execute("COMMIT")

    def _ensure_meta(self, db: sqlite3.Connection, ns: str) -> Dict[str, Any]:
        row = db.execute("SELECT * FROM http_meta WHERE namespace=?", (ns,)).fetchone()
        if row is not None:
            return dict(row)
        rid = f"http-recv-{self.pubkey_hex[:12]}"
        epoch = secrets.token_hex(8)
        now = time.time()
        db.execute(
            "INSERT INTO http_meta(namespace, receiver_id, receiver_epoch, retention_floor_cursor, created_at) "
            "VALUES(?,?,?,0,?)",
            (ns, rid, epoch, now),
        )
        return dict(db.execute("SELECT * FROM http_meta WHERE namespace=?", (ns,)).fetchone())

    def _head_cursor(self, db: sqlite3.Connection, ns: str) -> int:
        row = db.execute(
            "SELECT COALESCE(MAX(cursor_seq), 0) FROM http_changes WHERE namespace=?", (ns,)
        ).fetchone()
        return int(row[0] if row else 0)

    def get_meta(self, ns: str) -> Dict[str, Any]:
        with self._lock, closing(self._conn()) as db:
            db.execute("BEGIN IMMEDIATE")
            meta = self._ensure_meta(db, ns)
            head = self._head_cursor(db, ns)
            db.execute("COMMIT")
        payload = {
            "namespace": ns,
            "receiver_id": str(meta["receiver_id"]),
            "receiver_epoch": str(meta["receiver_epoch"]),
            "capability_grade": self.capability_grade,
            "retention_floor_cursor": int(meta["retention_floor_cursor"]),
            "head_cursor": head,
            "signer_pubkey_hex": self.pubkey_hex,
        }
        signed = EvidenceProvenanceKernel.mint_signed_receipt(
            receipt_kind="receiver_meta_v1",
            payload=payload,
            signer_principal=f"receiver:{meta['receiver_id']}",
            signing_seed32=self.seed,
            ttl_ns=300_000_000_000,
        )
        return {"ok": True, **payload, "signed_meta": signed}

    def get_order(self, ns: str, resource_key: str) -> Tuple[int, Dict[str, Any]]:
        if self.capability_grade == GRADE_R0:
            return 501, {"ok": False, "error": "readback_unsupported_for_r0"}
        with self._lock, closing(self._conn()) as db:
            db.execute("BEGIN")
            meta = self._ensure_meta(db, ns)
            row = db.execute(
                "SELECT * FROM http_orders WHERE namespace=? AND resource_key=?",
                (ns, resource_key),
            ).fetchone()
            head = self._head_cursor(db, ns)
            db.execute("COMMIT")
        if row is None:
            return 200, {
                "ok": True,
                "exists": False,
                "namespace": ns,
                "resource_key": resource_key,
                "revision": 0,
                "rev_token": "0-init",
                "status": "absent",
                "payload_sha256": "",
                "body": {},
                "installed_fence": 0,
                "head_cursor": head,
                "receiver_id": str(meta["receiver_id"]),
                "receiver_epoch": str(meta["receiver_epoch"]),
            }
        return 200, {
            "ok": True,
            "exists": True,
            "namespace": ns,
            "resource_key": resource_key,
            "revision": int(row["revision"]),
            "rev_token": str(row["rev_token"]),
            "status": str(row["status"]),
            "payload_sha256": str(row["payload_sha256"]),
            "body": json.loads(row["body_json"]),
            "installed_fence": int(row["installed_fence"]),
            "head_cursor": head,
            "receiver_id": str(meta["receiver_id"]),
            "receiver_epoch": str(meta["receiver_epoch"]),
        }

    def get_receipt(self, ns: str, slot_id: str) -> Tuple[int, Dict[str, Any]]:
        if self.capability_grade == GRADE_R0:
            return 501, {"ok": False, "error": "receipts_unsupported_for_r0"}
        with self._lock, closing(self._conn()) as db:
            row = db.execute(
                "SELECT * FROM http_receipts WHERE namespace=? AND slot_id=?", (ns, slot_id)
            ).fetchone()
        if row is None:
            return 404, {"ok": False, "exists": False, "slot_id": slot_id}
        return 200, {"ok": True, "exists": True, "receipt": dict(row)}

    def put_order(
        self,
        ns: str,
        resource_key: str,
        body: Mapping[str, Any],
        if_match: Optional[str],
    ) -> Tuple[int, Dict[str, Any]]:
        slot_id = str(body.get("slot_id") or "").strip()
        attempt_id = str(body.get("attempt_id") or "").strip()
        fence_gen = int(body.get("fence_generation", 1))
        expected_rev = int(body.get("expected_revision", 0))
        payload = body.get("payload")
        if not isinstance(payload, Mapping) or not slot_id or not attempt_id:
            return 400, {"ok": False, "error": "invalid_put_payload"}
        norm_json = canonical_encode(dict(payload))
        payload_sha = canonical_digest(dict(payload))
        now = time.time()

        with self._lock, closing(self._conn()) as db:
            db.execute("BEGIN IMMEDIATE")
            meta = self._ensure_meta(db, ns)
            existing_rcpt = db.execute(
                "SELECT * FROM http_receipts WHERE namespace=? AND slot_id=?",
                (ns, slot_id),
            ).fetchone()
            if existing_rcpt is not None:
                if (
                    str(existing_rcpt["resource_key"]) == resource_key
                    and str(existing_rcpt["payload_sha256"]) == payload_sha
                ):
                    head = self._head_cursor(db, ns)
                    db.execute("COMMIT")
                    return 200, {
                        "ok": True,
                        "deduplicated": True,
                        "receipt": dict(existing_rcpt),
                        "receiver_id": str(meta["receiver_id"]),
                        "receiver_epoch": str(meta["receiver_epoch"]),
                        "head_cursor": head,
                    }
                db.execute("ROLLBACK")
                return 409, {"ok": False, "error": "slot_payload_conflict"}

            cur_row = db.execute(
                "SELECT * FROM http_orders WHERE namespace=? AND resource_key=?",
                (ns, resource_key),
            ).fetchone()
            cur_rev = int(cur_row["revision"]) if cur_row is not None else 0
            cur_token = str(cur_row["rev_token"]) if cur_row is not None else "0-init"
            cur_sha = str(cur_row["payload_sha256"]) if cur_row is not None else None
            installed_fence = int(cur_row["installed_fence"]) if cur_row is not None else 0

            if self.capability_grade == GRADE_R3 and fence_gen < installed_fence:
                db.execute("ROLLBACK")
                return 409, {
                    "ok": False,
                    "error": "fenced_stale_generation",
                    "installed_fence": installed_fence,
                }

            if self.capability_grade in (GRADE_R2, GRADE_R3):
                if if_match and if_match != cur_token:
                    db.execute("ROLLBACK")
                    return 409, {
                        "ok": False,
                        "error": "mvcc_revision_conflict",
                        "expected_if_match": if_match,
                        "current_rev_token": cur_token,
                        "current_revision": cur_rev,
                    }
                if cur_rev != expected_rev:
                    db.execute("ROLLBACK")
                    return 409, {
                        "ok": False,
                        "error": "mvcc_revision_conflict",
                        "expected_revision": expected_rev,
                        "current_revision": cur_rev,
                    }

            new_rev = cur_rev + 1
            new_token = make_rev_token(new_rev, payload_sha)
            new_fence = max(installed_fence, fence_gen)
            nonce = secrets.token_hex(12)
            verb = "INSERT" if cur_row is None else "UPDATE"

            db.execute(
                "INSERT INTO http_orders("
                "namespace, resource_key, revision, rev_token, status, payload_sha256, "
                "body_json, installed_fence, last_slot_id, last_generation, last_receipt_nonce"
                ") VALUES(?,?,?,?, 'closed', ?,?,?,?,?,?) "
                "ON CONFLICT(namespace, resource_key) DO UPDATE SET "
                "revision=excluded.revision, rev_token=excluded.rev_token, status='closed', "
                "payload_sha256=excluded.payload_sha256, body_json=excluded.body_json, "
                "installed_fence=excluded.installed_fence, last_slot_id=excluded.last_slot_id, "
                "last_generation=excluded.last_generation, last_receipt_nonce=excluded.last_receipt_nonce",
                (
                    ns,
                    resource_key,
                    new_rev,
                    new_token,
                    payload_sha,
                    norm_json,
                    new_fence,
                    slot_id,
                    fence_gen,
                    nonce,
                ),
            )
            cur_ch = db.execute(
                "INSERT INTO http_changes("
                "namespace, resource_key, verb, change_kind, old_revision, new_revision, "
                "old_payload_sha256, new_payload_sha256, slot_id, generation, receipt_nonce, attributed"
                ") VALUES(?,?,?,'BUSINESS_TRANSITION',?,?,?,?,?,?,?,1)",
                (
                    ns,
                    resource_key,
                    verb,
                    cur_rev if cur_row is not None else None,
                    new_rev,
                    cur_sha,
                    payload_sha,
                    slot_id,
                    fence_gen,
                    nonce,
                ),
            )
            applied_cursor = int(cur_ch.lastrowid or 0)
            db.execute(
                "INSERT INTO http_receipts("
                "namespace, slot_id, resource_key, original_generation, attempt_id, "
                "expected_revision, applied_revision, payload_sha256, receipt_nonce, "
                "applied_cursor, applied_rev_token, applied_at"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    ns,
                    slot_id,
                    resource_key,
                    fence_gen,
                    attempt_id,
                    expected_rev,
                    new_rev,
                    payload_sha,
                    nonce,
                    applied_cursor,
                    new_token,
                    now,
                ),
            )
            rcpt = dict(
                db.execute(
                    "SELECT * FROM http_receipts WHERE namespace=? AND slot_id=?", (ns, slot_id)
                ).fetchone()
            )
            db.execute("COMMIT")

        return 200, {
            "ok": True,
            "deduplicated": False,
            "receipt": rcpt,
            "rev_token": new_token,
            "receiver_id": str(meta["receiver_id"]),
            "receiver_epoch": str(meta["receiver_epoch"]),
            "head_cursor": applied_cursor,
        }

    def mvcc_fence_tombstone(
        self,
        ns: str,
        resource_key: str,
        body: Mapping[str, Any],
        if_match: Optional[str],
    ) -> Tuple[int, Dict[str, Any]]:
        if self.capability_grade not in (GRADE_R2, GRADE_R3):
            return 501, {"ok": False, "error": "mvcc_fence_unsupported_for_grade"}
        slot_id = str(body.get("slot_id") or "").strip()
        expected_epoch = str(body.get("expected_epoch") or "").strip()
        new_gen = int(body.get("new_generation", 2))
        if not slot_id:
            return 400, {"ok": False, "error": "missing_slot_id"}

        with self._lock, closing(self._conn()) as db:
            db.execute("BEGIN IMMEDIATE")
            meta = self._ensure_meta(db, ns)
            if expected_epoch and str(meta["receiver_epoch"]) != expected_epoch:
                db.execute("ROLLBACK")
                return 409, {"ok": False, "outcome": "receiver_epoch_mismatch"}

            rcpt_row = db.execute(
                "SELECT * FROM http_receipts WHERE namespace=? AND slot_id=?",
                (ns, slot_id),
            ).fetchone()
            if rcpt_row is not None:
                head = self._head_cursor(db, ns)
                floor_c = int(meta["retention_floor_cursor"])
                rcpt = dict(rcpt_row)
                db.execute("COMMIT")
                signed = EvidenceProvenanceKernel.mint_receiver_fence_probe_receipt(
                    namespace=ns,
                    receiver_id=str(meta["receiver_id"]),
                    receiver_epoch=str(meta["receiver_epoch"]),
                    resource_key=resource_key,
                    slot_id=slot_id,
                    installed_fence=new_gen,
                    original_generation=int(rcpt["original_generation"]),
                    probe_outcome="applied",
                    barrier_cursor=head,
                    retention_floor_cursor=floor_c,
                    receipt_digest=canonical_digest(rcpt),
                    signing_seed32=self.seed,
                )
                return 200, {
                    "ok": True,
                    "outcome": "applied",
                    "fenced_tombstone_installed": False,
                    "receiver_id": str(meta["receiver_id"]),
                    "receiver_epoch": str(meta["receiver_epoch"]),
                    "barrier_cursor": head,
                    "retention_floor_cursor": floor_c,
                    "receipt": rcpt,
                    "signed_provenance_receipt": signed,
                }

            cur_row = db.execute(
                "SELECT * FROM http_orders WHERE namespace=? AND resource_key=?",
                (ns, resource_key),
            ).fetchone()
            cur_rev = int(cur_row["revision"]) if cur_row is not None else 0
            cur_token = str(cur_row["rev_token"]) if cur_row is not None else "0-init"
            cur_sha = str(cur_row["payload_sha256"]) if cur_row is not None else ""
            installed_fence = int(cur_row["installed_fence"]) if cur_row is not None else 0

            if if_match and if_match != cur_token:
                db.execute("ROLLBACK")
                return 409, {
                    "ok": False,
                    "outcome": "mvcc_tombstone_cas_conflict",
                    "expected_if_match": if_match,
                    "current_rev_token": cur_token,
                    "current_revision": cur_rev,
                }

            new_rev = cur_rev + 1
            tomb_payload = {
                "aetheris_mvcc_fence": True,
                "slot_id": slot_id,
                "fenced_generation": new_gen,
            }
            tomb_sha = canonical_digest(tomb_payload)
            new_token = make_rev_token(new_rev, tomb_sha)
            nonce = secrets.token_hex(12)
            new_fence = max(installed_fence, new_gen)
            db.execute(
                "INSERT INTO http_orders("
                "namespace, resource_key, revision, rev_token, status, payload_sha256, "
                "body_json, installed_fence, last_slot_id, last_generation, last_receipt_nonce"
                ") VALUES(?,?,?,?, 'fenced_tombstone', ?,?,?,?,?,?) "
                "ON CONFLICT(namespace, resource_key) DO UPDATE SET "
                "revision=excluded.revision, rev_token=excluded.rev_token, status='fenced_tombstone', "
                "payload_sha256=excluded.payload_sha256, body_json=excluded.body_json, "
                "installed_fence=excluded.installed_fence, last_slot_id=excluded.last_slot_id, "
                "last_generation=excluded.last_generation, last_receipt_nonce=excluded.last_receipt_nonce",
                (
                    ns,
                    resource_key,
                    new_rev,
                    new_token,
                    tomb_sha,
                    canonical_encode(tomb_payload),
                    new_fence,
                    slot_id,
                    new_gen,
                    nonce,
                ),
            )
            cur_ch = db.execute(
                "INSERT INTO http_changes("
                "namespace, resource_key, verb, change_kind, old_revision, new_revision, "
                "old_payload_sha256, new_payload_sha256, slot_id, generation, receipt_nonce, attributed"
                ") VALUES(?,?,?,'MVCC_FENCE_TOMBSTONE',?,?,?,?,?,?,?,1)",
                (
                    ns,
                    resource_key,
                    "INSERT" if cur_row is None else "UPDATE",
                    cur_rev if cur_row is not None else None,
                    new_rev,
                    cur_sha or None,
                    tomb_sha,
                    slot_id,
                    new_gen,
                    nonce,
                ),
            )
            barrier_cursor = int(cur_ch.lastrowid or 0)
            floor_c = int(meta["retention_floor_cursor"])
            db.execute("COMMIT")

        signed = EvidenceProvenanceKernel.mint_receiver_fence_probe_receipt(
            namespace=ns,
            receiver_id=str(meta["receiver_id"]),
            receiver_epoch=str(meta["receiver_epoch"]),
            resource_key=resource_key,
            slot_id=slot_id,
            installed_fence=new_gen,
            original_generation=None,
            probe_outcome="absent_fenced",
            barrier_cursor=barrier_cursor,
            retention_floor_cursor=floor_c,
            receipt_digest=tomb_sha,
            signing_seed32=self.seed,
        )
        return 200, {
            "ok": True,
            "outcome": "absent_fenced",
            "fenced_tombstone_installed": True,
            "new_expected_revision": new_rev,
            "new_rev_token": new_token,
            "receiver_id": str(meta["receiver_id"]),
            "receiver_epoch": str(meta["receiver_epoch"]),
            "barrier_cursor": barrier_cursor,
            "retention_floor_cursor": floor_c,
            "receipt": None,
            "signed_provenance_receipt": signed,
        }

    def fence_probe_r3(self, ns: str, body: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if self.capability_grade != GRADE_R3:
            return 501, {"ok": False, "error": "native_fence_probe_requires_r3"}
        resource_key = str(body.get("resource_key") or "").strip()
        slot_id = str(body.get("slot_id") or "").strip()
        expected_epoch = str(body.get("expected_epoch") or "").strip()
        new_gen = int(body.get("new_generation", 2))
        with self._lock, closing(self._conn()) as db:
            db.execute("BEGIN IMMEDIATE")
            meta = self._ensure_meta(db, ns)
            if expected_epoch and str(meta["receiver_epoch"]) != expected_epoch:
                db.execute("ROLLBACK")
                return 409, {"ok": False, "outcome": "receiver_epoch_mismatch"}
            cur_row = db.execute(
                "SELECT installed_fence FROM http_orders WHERE namespace=? AND resource_key=?",
                (ns, resource_key),
            ).fetchone()
            inst = max(int(cur_row[0]) if cur_row else 0, new_gen)
            if cur_row is not None:
                db.execute(
                    "UPDATE http_orders SET installed_fence=? WHERE namespace=? AND resource_key=?",
                    (inst, ns, resource_key),
                )
            rcpt_row = db.execute(
                "SELECT * FROM http_receipts WHERE namespace=? AND slot_id=?", (ns, slot_id)
            ).fetchone()
            head = self._head_cursor(db, ns)
            floor_c = int(meta["retention_floor_cursor"])
            rcpt = dict(rcpt_row) if rcpt_row is not None else None
            db.execute("COMMIT")
        outcome = "applied" if rcpt is not None else "absent_fenced"
        signed = EvidenceProvenanceKernel.mint_receiver_fence_probe_receipt(
            namespace=ns,
            receiver_id=str(meta["receiver_id"]),
            receiver_epoch=str(meta["receiver_epoch"]),
            resource_key=resource_key,
            slot_id=slot_id,
            installed_fence=inst,
            original_generation=(int(rcpt["original_generation"]) if rcpt is not None else None),
            probe_outcome=outcome,
            barrier_cursor=head,
            retention_floor_cursor=floor_c,
            receipt_digest=canonical_digest(rcpt) if rcpt is not None else canonical_digest(["absent", slot_id, new_gen]),
            signing_seed32=self.seed,
        )
        return 200, {
            "ok": True,
            "outcome": outcome,
            "receiver_id": str(meta["receiver_id"]),
            "receiver_epoch": str(meta["receiver_epoch"]),
            "barrier_cursor": head,
            "retention_floor_cursor": floor_c,
            "receipt": rcpt,
            "signed_provenance_receipt": signed,
        }

    def get_changes(self, ns: str, since: int, to_cursor: Optional[int]) -> Tuple[int, Dict[str, Any]]:
        if self.capability_grade not in (GRADE_R2, GRADE_R3):
            return 501, {"ok": False, "error": "change_feed_unsupported_for_grade"}
        with self._lock, closing(self._conn()) as db:
            db.execute("BEGIN")
            meta = self._ensure_meta(db, ns)
            head = self._head_cursor(db, ns)
            barrier = head if to_cursor is None else min(head, max(since, int(to_cursor)))
            rows = [
                dict(r)
                for r in db.execute(
                    "SELECT cursor_seq, namespace, resource_key, verb, change_kind, "
                    "old_revision, new_revision, old_payload_sha256, new_payload_sha256, "
                    "slot_id, generation, receipt_nonce, attributed "
                    "FROM http_changes WHERE namespace=? AND cursor_seq>? AND cursor_seq<=? "
                    "ORDER BY cursor_seq ASC",
                    (ns, int(since), int(barrier)),
                ).fetchall()
            ]
            floor_c = int(meta["retention_floor_cursor"])
            db.execute("COMMIT")
        payload = {
            "namespace": ns,
            "receiver_id": str(meta["receiver_id"]),
            "receiver_epoch": str(meta["receiver_epoch"]),
            "capability_grade": self.capability_grade,
            "baseline_cursor": int(since),
            "barrier_cursor": int(barrier),
            "retention_floor_cursor": floor_c,
            "changes_digest": canonical_digest(rows),
        }
        signed = EvidenceProvenanceKernel.mint_signed_receipt(
            receipt_kind="remote_change_window_v1",
            payload=payload,
            signer_principal=f"receiver:{meta['receiver_id']}",
            signing_seed32=self.seed,
            ttl_ns=300_000_000_000,
        )
        return 200, {
            "ok": True,
            **payload,
            "changes": rows,
            "signed_window_receipt": signed,
        }


def make_http_workorder_server(
    state_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    capability_grade: str = GRADE_R2,
) -> Tuple[ThreadingHTTPServer, _WorkOrderStore]:
    store = _WorkOrderStore(state_dir, capability_grade=capability_grade)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Mapping[str, Any]) -> None:
            raw = json.dumps(dict(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")
            self.send_response(int(code))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length") or "0")
            if n <= 0 or n > 1_048_576:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            if parts == ["health"]:
                self._send_json(200, {"ok": True, "grade": store.capability_grade})
                return
            if len(parts) == 3 and parts[0] == "v1" and parts[1] == "meta":
                self._send_json(200, store.get_meta(parts[2]))
                return
            if len(parts) == 4 and parts[0] == "v1" and parts[1] == "orders":
                code, obj = store.get_order(parts[2], parts[3])
                self._send_json(code, obj)
                return
            if len(parts) == 4 and parts[0] == "v1" and parts[1] == "receipts":
                code, obj = store.get_receipt(parts[2], parts[3])
                self._send_json(code, obj)
                return
            if len(parts) == 3 and parts[0] == "v1" and parts[1] == "changes":
                qs = parse_qs(parsed.query)
                since = int((qs.get("since") or ["0"])[0])
                to_raw = (qs.get("to") or [None])[0]
                to_c = int(to_raw) if to_raw is not None else None
                code, obj = store.get_changes(parts[2], since, to_c)
                self._send_json(code, obj)
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_PUT(self) -> None:
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            fault = (self.headers.get("X-Fault-Mode") or "").strip().lower()
            if_match = (self.headers.get("If-Match") or "").strip() or None
            body = self._read_json()

            if len(parts) == 5 and parts[0] == "v1" and parts[1] == "orders" and parts[4] == "_mvcc_fence":
                code, obj = store.mvcc_fence_tombstone(parts[2], parts[3], body, if_match)
                self._send_json(code, obj)
                return
            if len(parts) == 4 and parts[0] == "v1" and parts[1] == "orders":
                if fault == "drop_before_commit":
                    self.connection.close()
                    return
                code, obj = store.put_order(parts[2], parts[3], body, if_match)
                if fault == "drop_after_commit":
                    self.connection.close()
                    return
                self._send_json(code, obj)
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            body = self._read_json()
            if len(parts) == 3 and parts[0] == "v1" and parts[1] == "fence_probe":
                code, obj = store.fence_probe_r3(parts[2], body)
                self._send_json(code, obj)
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

    httpd = ThreadingHTTPServer((host, int(port)), Handler)
    return httpd, store


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone Aetheris HTTP Change-Feed Receiver (v0.58.0)")
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--grade", default=GRADE_R2, choices=sorted(VALID_GRADES))
    parser.add_argument("--ready-file", type=Path, default=None)
    args = parser.parse_args(argv)

    httpd, store = make_http_workorder_server(
        args.state_dir,
        host=args.host,
        port=args.port,
        capability_grade=args.grade,
    )
    bound_host, bound_port = httpd.server_address[0], httpd.server_address[1]
    info = {
        "ok": True,
        "url": f"http://{bound_host}:{bound_port}",
        "port": int(bound_port),
        "capability_grade": store.capability_grade,
        "pubkey_hex": store.pubkey_hex,
        "pid": os.getpid(),
    }
    if args.ready_file is not None:
        args.ready_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.ready_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, sort_keys=True), encoding="utf-8")
        os.replace(tmp, args.ready_file)
    print(json.dumps(info, sort_keys=True), flush=True)
    try:
        httpd.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
