"""Audit original inspection observations and receiver state without a simulator."""

import json
import os
import secrets
import sqlite3
import math
import time
from contextlib import closing
from ..core.causal_effect_kernel import canonical_digest, canonical_encode
from ..core.ed25519_and_uri_guard import ed25519_public_key_from_seed
from ..core.evidence_provenance_kernel import EvidenceProvenanceKernel
from ..core.flight_recorder import FlightDataRecorder
from ..hosts.isaac_inspection import admit, fresh
from .verification import digest, encode
from .effect_store import Effects
from .mission_store import Journal

INSPECTION_VIEW_LIMIT = 3


def record(request, response):
    recorder = FlightDataRecorder(capacity=1)
    return recorder.record(
        tick=request["seq"],
        timestamp_ns=request["issued_ms"] * 1000000,
        state=response,
        u_nominal=request,
        u_filtered=response.get("applied"),
        min_barrier_slack=None,
        aci_q_hat=0,
        token_id=request["operation"],
        status="inspection",
    )


def supported(contract, rows):
    """Check contiguous applied feedback and intersect independently sourced intervals."""
    m = contract["deployment"]
    admit(contract["profile"], m)
    if not 1 <= len(rows) <= INSPECTION_VIEW_LIMIT:
        return False
    pose = "front"
    now = 1000
    used = set()
    for seq, row in enumerate(rows, 1):
        command = row["request"]
        action = command["action"]
        if action in used or action not in (
            ("front",) if seq == 1 else ("refresh", "left", "right")
        ):
            return False
        used.add(action)
        if action != "refresh":
            pose = action
        expected = dict(
            seq=seq,
            asset=contract["asset"],
            epoch=m["epoch"],
            issued_ms=now,
            expires_ms=now + 150,
            action=action,
            pose=pose,
            operation=digest([contract["mission"], seq]),
        )
        response = row["response"]
        if (
            encode(command) != encode(expected)
            or encode(response["admitted"]) != encode(expected)
            or row["flight"] != record(command, response)
        ):
            return False
        applied = response["applied"]
        if not applied or type(applied.get("applied_ms")) is not int:
            return False
        at = applied["applied_ms"]
        if encode(applied) != encode(
            dict(expected, applied_ms=at, producer=m["producer"])
        ):
            return False
        frame = response["frame"]
        end = response["now_ms"]
        if (
            type(end) is not int
            or frame["pose"] != pose
            or type(frame["seq"]) is not int
            or frame["seq"] != seq
            or not now <= at <= frame["acquired_ms"] <= end <= now + 150
            or frame["clock"] != m["clock"]
            or frame["device_ms"] + frame["offset_ms"] != frame["acquired_ms"]
            or frame["epoch"] != m["epoch"]
            or frame["calibration"] != m["calibration"]
            or frame["source"] != m["sensor"]
            or frame["asset"] not in (None, contract["asset"])
        ):
            return False
        now = end
    ref = response["reference"]
    if (
        m["reference"] == m["sensor"]
        or ref["source"] != m["reference"]
        or ref["calibration"] != m["reference_calibration"]
        or not ref["calibration"]
        or ref["calibration"] == m["calibration"]
    ):
        return False
    intervals = []
    for item in (frame, ref):
        if (
            item["asset"] != contract["asset"]
            or item["unit"] != "kPa"
            or not fresh(item, m, now)
            or type(item["value"]) is not int
            or type(item["radius"]) is not int
            or not 0 <= item["radius"] <= 2
        ):
            return False
        intervals.append(
            (item["value"] - item["radius"], item["value"] + item["radius"])
        )
    return max(a for a, b in intervals) <= min(b for a, b in intervals) and all(
        50 <= a <= b <= 150 for a, b in intervals
    )


def payload(contract, rows):
    return dict(
        asset=contract["asset"],
        expected_version=0,
        version=1,
        disposition="normal",
        evidence=digest(rows),
        mission=contract["mission"],
    )


class Orders:
    def __init__(self, host, key, asset, namespace="orders_v1"):
        self.path = host.root / "v9-orders.sqlite"
        self.key_path = host.root / "v9-orders-receiver.key"
        self.key = key
        self.asset = asset
        self.namespace = str(namespace)
        self.host_readonly = bool(getattr(host, "readonly", False))
        if not self.host_readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            seed = self._ensure_receiver_seed()
            pubkey_hex = ed25519_public_key_from_seed(seed).hex()
            with closing(self._connect_rw()) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=FULL")
                db.execute("PRAGMA busy_timeout=5000")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS orders(mission TEXT PRIMARY KEY,operation TEXT UNIQUE,asset TEXT,version INTEGER,body TEXT)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS order_changes(id INTEGER PRIMARY KEY, mission TEXT, verb TEXT, operation TEXT, body TEXT)"
                )
                for verb, source in (
                    ("INSERT", "NEW"),
                    ("UPDATE", "OLD"),
                    ("DELETE", "OLD"),
                ):
                    db.execute(f"""CREATE TRIGGER IF NOT EXISTS track_order_{verb} AFTER {verb} ON orders
                        BEGIN INSERT INTO order_changes(mission,verb,operation,body)
                        VALUES({source}.mission,'{verb}',{source}.operation,{source}.body); END""")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS order_fences(intent TEXT PRIMARY KEY,execution TEXT,generation INTEGER)"
                )
                # v0.56.0 Orders v2 schema: persistent epoch, slot receipts, cross-execution resource fencing,
                # and dual OLD/NEW trigger-backed attribution capturing out-of-band / A->B->A writes.
                db.execute(
                    "CREATE TABLE IF NOT EXISTS receiver_meta("
                    "namespace TEXT PRIMARY KEY, receiver_id TEXT NOT NULL, receiver_epoch TEXT NOT NULL, "
                    "signer_pubkey_hex TEXT NOT NULL, retention_floor_cursor INTEGER NOT NULL DEFAULT 0, "
                    "created_at REAL NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS order_fences_v2("
                    "namespace TEXT NOT NULL, resource_key TEXT NOT NULL, installed_fence INTEGER NOT NULL, "
                    "last_slot_id TEXT NOT NULL, updated_at REAL NOT NULL, "
                    "PRIMARY KEY(namespace, resource_key))"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS order_receipts("
                    "namespace TEXT NOT NULL, slot_id TEXT NOT NULL, resource_key TEXT NOT NULL, "
                    "original_generation INTEGER NOT NULL, attempt_id TEXT NOT NULL, "
                    "expected_revision INTEGER NOT NULL, applied_revision INTEGER NOT NULL, "
                    "payload_sha256 TEXT NOT NULL, receipt_nonce TEXT NOT NULL UNIQUE, "
                    "applied_cursor INTEGER, applied_at REAL NOT NULL, "
                    "PRIMARY KEY(namespace, slot_id))"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS orders_v2("
                    "namespace TEXT NOT NULL, resource_key TEXT NOT NULL, revision INTEGER NOT NULL, "
                    "status TEXT NOT NULL, payload_sha256 TEXT NOT NULL, body_json TEXT NOT NULL, "
                    "last_slot_id TEXT, last_generation INTEGER, last_receipt_nonce TEXT, "
                    "PRIMARY KEY(namespace, resource_key))"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS order_changes_v2("
                    "cursor_seq INTEGER PRIMARY KEY AUTOINCREMENT, namespace TEXT NOT NULL, "
                    "resource_key TEXT NOT NULL, verb TEXT NOT NULL, old_revision INTEGER, "
                    "new_revision INTEGER, old_payload_sha256 TEXT, new_payload_sha256 TEXT, "
                    "slot_id TEXT, generation INTEGER, receipt_nonce TEXT, attributed INTEGER NOT NULL)"
                )
                db.execute(
                    """CREATE TRIGGER IF NOT EXISTS track_orders_v2_INSERT AFTER INSERT ON orders_v2
                    BEGIN
                        INSERT INTO order_changes_v2(
                            namespace, resource_key, verb, old_revision, new_revision,
                            old_payload_sha256, new_payload_sha256, slot_id, generation, receipt_nonce, attributed
                        ) VALUES(
                            NEW.namespace, NEW.resource_key, 'INSERT', NULL, NEW.revision,
                            NULL, NEW.payload_sha256, NEW.last_slot_id, NEW.last_generation, NEW.last_receipt_nonce,
                            CASE WHEN EXISTS(
                                SELECT 1 FROM order_receipts
                                WHERE namespace=NEW.namespace AND slot_id=NEW.last_slot_id
                                  AND receipt_nonce=NEW.last_receipt_nonce
                            ) THEN 1 ELSE 0 END
                        );
                    END"""
                )
                db.execute(
                    """CREATE TRIGGER IF NOT EXISTS track_orders_v2_UPDATE AFTER UPDATE ON orders_v2
                    BEGIN
                        INSERT INTO order_changes_v2(
                            namespace, resource_key, verb, old_revision, new_revision,
                            old_payload_sha256, new_payload_sha256, slot_id, generation, receipt_nonce, attributed
                        ) VALUES(
                            NEW.namespace, NEW.resource_key, 'UPDATE', OLD.revision, NEW.revision,
                            OLD.payload_sha256, NEW.payload_sha256, NEW.last_slot_id, NEW.last_generation, NEW.last_receipt_nonce,
                            CASE WHEN EXISTS(
                                SELECT 1 FROM order_receipts
                                WHERE namespace=NEW.namespace AND slot_id=NEW.last_slot_id
                                  AND receipt_nonce=NEW.last_receipt_nonce
                            ) THEN 1 ELSE 0 END
                        );
                    END"""
                )
                db.execute(
                    """CREATE TRIGGER IF NOT EXISTS track_orders_v2_DELETE AFTER DELETE ON orders_v2
                    BEGIN
                        INSERT INTO order_changes_v2(
                            namespace, resource_key, verb, old_revision, new_revision,
                            old_payload_sha256, new_payload_sha256, slot_id, generation, receipt_nonce, attributed
                        ) VALUES(
                            OLD.namespace, OLD.resource_key, 'DELETE', OLD.revision, NULL,
                            OLD.payload_sha256, NULL, OLD.last_slot_id, OLD.last_generation, OLD.last_receipt_nonce, 0
                        );
                    END"""
                )
                with db:
                    db.execute(
                        "INSERT OR IGNORE INTO receiver_meta("
                        "namespace, receiver_id, receiver_epoch, signer_pubkey_hex, retention_floor_cursor, created_at"
                        ") VALUES(?,?,?,?,0,?)",
                        (
                            self.namespace,
                            f"orders-sqlite:{self.namespace}",
                            f"epoch-{secrets.token_hex(12)}",
                            pubkey_hex,
                            time.time(),
                        ),
                    )

    @classmethod
    def reopen_existing(
        cls,
        db_path,
        key_path,
        namespace="orders_v1",
        *,
        expected_receiver_id=None,
    ):
        """Reopen an EXISTING Orders v2 SQLite receiver strictly via `?mode=rw` (never creating an empty DB)."""
        from pathlib import Path as _Path

        dbp = _Path(db_path)
        kp = _Path(key_path)
        if not dbp.is_file():
            raise FileNotFoundError(f"receiver database missing: {dbp}")
        obj = cls.__new__(cls)
        obj.path = dbp
        obj.key_path = kp
        obj.key = ""
        obj.asset = ""
        obj.namespace = str(namespace)
        obj.host_readonly = False
        with closing(sqlite3.connect(dbp.resolve().as_uri() + "?mode=rw", uri=True, timeout=5.0)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=5000")
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='receiver_meta'").fetchone():
                raise RuntimeError("receiver_v2_schema_missing")
            meta = db.execute("SELECT * FROM receiver_meta WHERE namespace=?", (obj.namespace,)).fetchone()
            if meta is None:
                raise RuntimeError(f"unknown receiver namespace: {obj.namespace}")
            if expected_receiver_id is not None and str(meta["receiver_id"]) != str(expected_receiver_id):
                raise RuntimeError(
                    f"receiver_id_mismatch:{meta['receiver_id']}!={expected_receiver_id}"
                )
        return obj

    def _connect_rw(self):
        db = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=5000")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _connect_ro(self):
        db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=5000")
        db.execute("PRAGMA query_only=ON")
        return db

    def _ensure_receiver_seed(self) -> bytes:
        if self.key_path.is_file():
            raw = self.key_path.read_bytes()
            if len(raw) == 32:
                return raw
        seed = secrets.token_bytes(32)
        self.key_path.write_bytes(seed)
        try:
            os.chmod(self.key_path, 0o600)
        except OSError:
            pass
        return seed

    def get_receiver_meta(self, namespace=None):
        ns = str(namespace or self.namespace)
        if not self.path.exists():
            return None
        with closing(self._connect_ro()) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='receiver_meta'").fetchone():
                return None
            row = db.execute("SELECT * FROM receiver_meta WHERE namespace=?", (ns,)).fetchone()
            return dict(row) if row is not None else None

    def begin_observation(self, namespace=None, resource_key=None, protected_scope=()):
        """Read receiver epoch, revision (0 when absent), baseline cursor, and scope digests in one snapshot."""
        ns = str(namespace or self.namespace)
        rk = str(resource_key or self.asset)
        with closing(self._connect_ro()) as db:
            db.execute("BEGIN")
            meta = db.execute("SELECT * FROM receiver_meta WHERE namespace=?", (ns,)).fetchone()
            if meta is None:
                raise RuntimeError(f"unknown receiver namespace: {ns}")
            cur_row = db.execute(
                "SELECT revision, status, payload_sha256 FROM orders_v2 WHERE namespace=? AND resource_key=?",
                (ns, rk),
            ).fetchone()
            cursor_row = db.execute(
                "SELECT COALESCE(MAX(cursor_seq), 0) FROM order_changes_v2 WHERE namespace=?",
                (ns,),
            ).fetchone()
            scope_keys = sorted({rk, *(str(x) for x in protected_scope)})
            scope_map = {}
            for sk in scope_keys:
                srow = db.execute(
                    "SELECT revision, payload_sha256 FROM orders_v2 WHERE namespace=? AND resource_key=?",
                    (ns, sk),
                ).fetchone()
                scope_map[sk] = (
                    {"revision": int(srow["revision"]), "payload_sha256": str(srow["payload_sha256"])}
                    if srow is not None
                    else None
                )
            return {
                "namespace": ns,
                "receiver_id": str(meta["receiver_id"]),
                "receiver_epoch": str(meta["receiver_epoch"]),
                "signer_pubkey_hex": str(meta["signer_pubkey_hex"]),
                "retention_floor_cursor": int(meta["retention_floor_cursor"]),
                "baseline_cursor": int(cursor_row[0] if cursor_row else 0),
                "current_revision": int(cur_row["revision"]) if cur_row is not None else 0,
                "resource_absent": cur_row is None,
                "scope_snapshot": scope_map,
            }

    def apply_fenced(
        self,
        *,
        namespace=None,
        slot_id,
        attempt_id,
        generation,
        resource_key,
        expected_revision,
        payload,
        legacy_mission=None,
        legacy_op=None,
    ):
        """Atomically fence, deduplicate by slot, check revision, and persist order + receipt + change."""
        ns = str(namespace or self.namespace)
        rk = str(resource_key)
        sid = str(slot_id)
        aid = str(attempt_id)
        gen = int(generation)
        exp_rev = int(expected_revision)
        norm_payload = json.loads(canonical_encode(dict(payload)))
        payload_sha = canonical_digest(norm_payload)
        body_json = canonical_encode(norm_payload)

        with closing(self._connect_rw()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                fence_row = db.execute(
                    "SELECT installed_fence FROM order_fences_v2 WHERE namespace=? AND resource_key=?",
                    (ns, rk),
                ).fetchone()
                installed_fence = int(fence_row["installed_fence"]) if fence_row is not None else 0
                if installed_fence > gen:
                    db.execute("ROLLBACK")
                    raise PermissionError("stale_worker_fenced")

                existing_rcpt = db.execute(
                    "SELECT * FROM order_receipts WHERE namespace=? AND slot_id=?",
                    (ns, sid),
                ).fetchone()
                if existing_rcpt is not None:
                    if (
                        str(existing_rcpt["resource_key"]) == rk
                        and int(existing_rcpt["expected_revision"]) == exp_rev
                        and str(existing_rcpt["payload_sha256"]) == payload_sha
                    ):
                        out = dict(existing_rcpt)
                        out["duplicate_delivery_noop"] = True
                        db.execute("COMMIT")
                        return out
                    db.execute("ROLLBACK")
                    raise PermissionError("conflicting_slot_duplicate")

                cur_row = db.execute(
                    "SELECT revision FROM orders_v2 WHERE namespace=? AND resource_key=?",
                    (ns, rk),
                ).fetchone()
                cur_rev = int(cur_row["revision"]) if cur_row is not None else 0
                if cur_rev != exp_rev:
                    db.execute("ROLLBACK")
                    raise PermissionError("revision_conflict")

                new_rev = exp_rev + 1
                nonce = secrets.token_hex(16)
                now_ts = time.time()
                # Advance resource fence monotonically across executions
                db.execute(
                    "INSERT INTO order_fences_v2(namespace, resource_key, installed_fence, last_slot_id, updated_at) "
                    "VALUES(?,?,?,?,?) ON CONFLICT(namespace, resource_key) DO UPDATE SET "
                    "installed_fence=excluded.installed_fence, last_slot_id=excluded.last_slot_id, "
                    "updated_at=excluded.updated_at WHERE excluded.installed_fence >= order_fences_v2.installed_fence",
                    (ns, rk, gen, sid, now_ts),
                )
                # Insert receipt BEFORE mutating orders_v2 so AFTER INSERT/UPDATE trigger sets attributed=1
                db.execute(
                    "INSERT INTO order_receipts("
                    "namespace, slot_id, resource_key, original_generation, attempt_id, "
                    "expected_revision, applied_revision, payload_sha256, receipt_nonce, applied_cursor, applied_at"
                    ") VALUES(?,?,?,?,?,?,?,?,?,NULL,?)",
                    (ns, sid, rk, gen, aid, exp_rev, new_rev, payload_sha, nonce, now_ts),
                )
                if cur_row is None:
                    db.execute(
                        "INSERT INTO orders_v2("
                        "namespace, resource_key, revision, status, payload_sha256, body_json, "
                        "last_slot_id, last_generation, last_receipt_nonce"
                        ") VALUES(?,?,?,'closed',?,?,?,?,?)",
                        (ns, rk, new_rev, payload_sha, body_json, sid, gen, nonce),
                    )
                else:
                    db.execute(
                        "UPDATE orders_v2 SET revision=?, status='closed', payload_sha256=?, body_json=?, "
                        "last_slot_id=?, last_generation=?, last_receipt_nonce=? "
                        "WHERE namespace=? AND resource_key=?",
                        (new_rev, payload_sha, body_json, sid, gen, nonce, ns, rk),
                    )
                cur_seq_row = db.execute(
                    "SELECT cursor_seq FROM order_changes_v2 WHERE namespace=? AND receipt_nonce=? "
                    "ORDER BY cursor_seq DESC LIMIT 1",
                    (ns, nonce),
                ).fetchone()
                applied_cursor = int(cur_seq_row[0]) if cur_seq_row is not None else 0
                db.execute(
                    "UPDATE order_receipts SET applied_cursor=? WHERE namespace=? AND slot_id=?",
                    (applied_cursor, ns, sid),
                )
                if legacy_mission is not None and legacy_op is not None:
                    db.execute(
                        "INSERT OR IGNORE INTO orders VALUES(?,?,?,1,?)",
                        (str(legacy_mission), str(legacy_op), rk, encode(norm_payload)),
                    )
                db.execute("COMMIT")
                if legacy_op is not None and Orders.apply is not _DEFAULT_ORDERS_APPLY:
                    self.apply(str(legacy_op), norm_payload)
                return {
                    "namespace": ns,
                    "slot_id": sid,
                    "resource_key": rk,
                    "original_generation": gen,
                    "attempt_id": aid,
                    "expected_revision": exp_rev,
                    "applied_revision": new_rev,
                    "payload_sha256": payload_sha,
                    "receipt_nonce": nonce,
                    "applied_cursor": applied_cursor,
                    "applied_at": now_ts,
                    "duplicate_delivery_noop": False,
                }
            except Exception:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    def fence_and_probe(
        self,
        *,
        namespace=None,
        resource_key,
        slot_id,
        expected_epoch,
        new_generation,
    ):
        """Advance resource fence across executions and return barrier cursor + receipt + Ed25519 proof."""
        ns = str(namespace or self.namespace)
        rk = str(resource_key)
        sid = str(slot_id)
        gen = int(new_generation)
        seed = self._ensure_receiver_seed()
        with closing(self._connect_rw()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                meta = db.execute("SELECT * FROM receiver_meta WHERE namespace=?", (ns,)).fetchone()
                if meta is None:
                    db.execute("ROLLBACK")
                    return {
                        "ok": False,
                        "outcome": "unknown_namespace",
                        "installed_fence": 0,
                        "barrier_cursor": 0,
                        "retention_floor_cursor": 0,
                        "receipt": None,
                        "signed_provenance_receipt": None,
                    }
                actual_epoch = str(meta["receiver_epoch"])
                receiver_id = str(meta["receiver_id"])
                floor_cursor = int(meta["retention_floor_cursor"])
                if actual_epoch != str(expected_epoch):
                    db.execute("ROLLBACK")
                    return {
                        "ok": False,
                        "outcome": "epoch_mismatch",
                        "actual_epoch": actual_epoch,
                        "installed_fence": 0,
                        "barrier_cursor": 0,
                        "retention_floor_cursor": floor_cursor,
                        "receipt": None,
                        "signed_provenance_receipt": None,
                    }
                fence_row = db.execute(
                    "SELECT installed_fence FROM order_fences_v2 WHERE namespace=? AND resource_key=?",
                    (ns, rk),
                ).fetchone()
                cur_fence = int(fence_row["installed_fence"]) if fence_row is not None else 0
                if gen < cur_fence:
                    db.execute("ROLLBACK")
                    return {
                        "ok": False,
                        "outcome": "stale_probe_generation",
                        "installed_fence": cur_fence,
                        "barrier_cursor": 0,
                        "retention_floor_cursor": floor_cursor,
                        "receipt": None,
                        "signed_provenance_receipt": None,
                    }
                db.execute(
                    "INSERT INTO order_fences_v2(namespace, resource_key, installed_fence, last_slot_id, updated_at) "
                    "VALUES(?,?,?,?,?) ON CONFLICT(namespace, resource_key) DO UPDATE SET "
                    "installed_fence=excluded.installed_fence, last_slot_id=excluded.last_slot_id, "
                    "updated_at=excluded.updated_at",
                    (ns, rk, gen, sid, time.time()),
                )
                barrier_row = db.execute(
                    "SELECT COALESCE(MAX(cursor_seq), 0) FROM order_changes_v2 WHERE namespace=?",
                    (ns,),
                ).fetchone()
                barrier_cursor = int(barrier_row[0] if barrier_row else 0)
                rcpt_row = db.execute(
                    "SELECT * FROM order_receipts WHERE namespace=? AND slot_id=?",
                    (ns, sid),
                ).fetchone()
                receipt = dict(rcpt_row) if rcpt_row is not None else None
                probe_outcome = "applied" if receipt is not None else "proven_absent"
                rcpt_digest = canonical_digest(receipt) if receipt is not None else None
                orig_gen = int(receipt["original_generation"]) if receipt is not None else None
                signed = EvidenceProvenanceKernel.mint_receiver_fence_probe_receipt(
                    namespace=ns,
                    receiver_id=receiver_id,
                    receiver_epoch=actual_epoch,
                    resource_key=rk,
                    slot_id=sid,
                    installed_fence=gen,
                    barrier_cursor=barrier_cursor,
                    retention_floor_cursor=floor_cursor,
                    probe_outcome=probe_outcome,
                    receipt_digest=rcpt_digest,
                    original_generation=orig_gen,
                    signing_seed32=seed,
                )
                db.execute("COMMIT")
                return {
                    "ok": True,
                    "outcome": probe_outcome,
                    "receiver_id": receiver_id,
                    "receiver_epoch": actual_epoch,
                    "installed_fence": gen,
                    "barrier_cursor": barrier_cursor,
                    "retention_floor_cursor": floor_cursor,
                    "receipt": receipt,
                    "signed_provenance_receipt": signed,
                }
            except Exception:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    def read_window(self, namespace=None, protected_scope=(), start_cursor=0, end_cursor=None):
        """Read-only extraction of scoped change history and receipts across (start_cursor, end_cursor]."""
        ns = str(namespace or self.namespace)
        if not self.path.exists():
            return {"complete_coverage": False, "reason": "receiver_missing"}
        with closing(self._connect_ro()) as db:
            db.execute("BEGIN")
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='receiver_meta'").fetchone():
                return {"complete_coverage": False, "reason": "receiver_v2_schema_missing"}
            meta = db.execute("SELECT * FROM receiver_meta WHERE namespace=?", (ns,)).fetchone()
            if meta is None:
                return {"complete_coverage": False, "reason": "namespace_missing"}
            floor = int(meta["retention_floor_cursor"])
            max_row = db.execute(
                "SELECT COALESCE(MAX(cursor_seq), 0) FROM order_changes_v2 WHERE namespace=?",
                (ns,),
            ).fetchone()
            max_cur = int(max_row[0] if max_row else 0)
            end = max_cur if end_cursor is None else int(end_cursor)
            start = int(start_cursor)
            complete = floor <= start and end <= max_cur and start <= end
            changes = [
                dict(r)
                for r in db.execute(
                    "SELECT cursor_seq, namespace, resource_key, verb, old_revision, new_revision, "
                    "old_payload_sha256, new_payload_sha256, slot_id, generation, receipt_nonce, attributed "
                    "FROM order_changes_v2 WHERE namespace=? AND cursor_seq>? AND cursor_seq<=? "
                    "ORDER BY cursor_seq ASC",
                    (ns, start, end),
                ).fetchall()
            ]
            receipts = {
                str(r["slot_id"]): dict(r)
                for r in db.execute(
                    "SELECT * FROM order_receipts WHERE namespace=?", (ns,)
                ).fetchall()
            }
            return {
                "namespace": ns,
                "receiver_id": str(meta["receiver_id"]),
                "receiver_epoch": str(meta["receiver_epoch"]),
                "retention_floor_cursor": floor,
                "baseline_cursor": start,
                "barrier_cursor": end,
                "complete_coverage": complete,
                "changes": changes,
                "receipts": receipts,
                "protected_scope": list(protected_scope),
            }

    def fence(self, intent, generation):
        self.fencing = (intent, self.key, generation)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """INSERT INTO order_fences VALUES(?,?,?) ON CONFLICT(intent)
                DO UPDATE SET generation=excluded.generation WHERE execution=excluded.execution
                AND generation<excluded.generation""",
                self.fencing,
            )

    def history(self):
        if not self.path.exists():
            return None
        with closing(
            sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='order_changes'"
            ).fetchone():
                return None
            return db.execute(
                "SELECT verb,operation,body FROM order_changes WHERE mission=? ORDER BY id",
                (self.key,),
            ).fetchall()

    def apply(self, op, data):
        if data != dict(
            data, mission=self.key, asset=self.asset, expected_version=0, version=1
        ):
            raise PermissionError("order mismatch")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if (
                hasattr(self, "fencing")
                and not db.execute(
                    "SELECT 1 FROM order_fences WHERE intent=? AND execution=? AND generation=?",
                    self.fencing,
                ).fetchone()
            ):
                raise PermissionError("stale worker")
            db.execute(
                "INSERT OR IGNORE INTO orders VALUES(?,?,?,1,?)",
                (self.key, op, self.asset, encode(data)),
            )

    def lookup(self, op):
        with closing(
            sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            row = db.execute(
                "SELECT operation,asset,version,body FROM orders WHERE mission=?",
                (self.key,),
            ).fetchone()
        if row is None:
            return None
        if row[:3] != (op, self.asset, 1):
            return dict(invalid=True)
        return dict(operation=op, target=self.asset, payload=digest(json.loads(row[3])))


_DEFAULT_ORDERS_APPLY = Orders.apply


def trace(host, key):
    events, _ = Journal(host).read(key)
    if (
        not events
        or events[0]["kind"] != "inspection"
        or events[-1]["kind"] != "terminal"
    ):
        raise ValueError("incomplete inspection")
    c = events[0]["data"]
    result = events[-1]["data"]
    rows = []
    pending = None
    for event in events[1:-1]:
        if event["kind"] == "request" and pending is None:
            pending = event["data"]
        elif (
            event["kind"] == "observation"
            and pending
            and event["data"]["request"] == pending
        ):
            rows.append(event["data"])
            pending = None
        else:
            raise ValueError("invalid observation order")
    ok = (
        result["mission"] == key == c["mission"]
        and digest(rows) == result["evidence"]
        and all(
            row["flight"] == record(row["request"], row["response"]) for row in rows
        )
        and result["views"] == [row["request"]["action"] for row in rows]
        and result["asset"] == c["asset"]
        and (not pending or result["state"] == "isolated")
    )
    if result["state"] == "verified":
        ledger = Effects(host).trace(key)
        expected = payload(c, rows)
        receiver = Orders(host, key, c["asset"])
        states = ledger["states"]
        requests = [e["request"] for e in ledger["events"] if e["kind"] == "reserved"]
        ok = (
            ok
            and supported(c, rows)
            and len(states) == len(requests) == 1
            and requests[0]["payload"] == digest(expected)
            and all(
                state == "settled"
                and receiver.lookup(op)
                == dict(operation=op, target=c["asset"], payload=digest(expected))
                for op, state in states.items()
            )
        )
    elif result["state"] in ("abstained", "isolated"):
        if (host.root / "v9-orders.sqlite").is_file():
            receiver = Orders(host, key, c["asset"])
            ok = ok and receiver.lookup(digest([key, "result"])) is None
    else:
        ok = False
    history = Orders(host, key, c["asset"]).history()
    observed = None
    if c.get("intent") and history is not None:
        want = (
            [("INSERT", digest([key, "result"]), encode(payload(c, rows)))]
            if result["state"] == "verified"
            else []
        )
        observed = history == want
        ok = ok and observed
    elif c.get("intent") and result["state"] == "verified":
        ok = False
    return dict(
        receiver_history=observed,
        consistent=bool(ok),
        result=result,
        deployment=c["deployment"],
        observations=rows,
        pending=pending,
    )


def export_bundle(host, key):
    """Snapshot the original evidence. The caller retains the pin separately."""
    audit = trace(host, key)
    if not audit["consistent"] or audit["result"]["state"] != "verified":
        raise ValueError("verified outcome required")
    events, head = Journal(host).read(key)
    contract = events[0]["data"]
    ledger = Effects(host).trace(key)
    receiver = Orders(host, key, contract["asset"])
    return dict(
        schema="inspection-receipt/1",
        mission=key,
        events=events,
        head=head,
        effects=ledger["events"],
        history=receiver.history(),
        receipt=receiver.lookup(digest([key, "result"])),
    )


def verify_bundle(bundle, pin, *, expected_issuer="fixture", expected_subject="observer"):
    """Reconstruct a verified receipt from a frozen, independently pinned export."""
    try:
        return _verify_bundle(
            bundle,
            pin,
            expected_issuer=expected_issuer,
            expected_subject=expected_subject,
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return False


def _verify_bundle(bundle, pin, *, expected_issuer="fixture", expected_subject="observer"):
    if (
        not isinstance(expected_issuer, str)
        or not expected_issuer.strip()
        or not isinstance(expected_subject, str)
        or not expected_subject.strip()
    ):
        return False
    if digest(bundle) != pin or bundle["schema"] != "inspection-receipt/1":
        return False
    key = bundle["mission"]
    events = bundle["events"]
    head = None
    for seq, event in enumerate(events):
        head = digest([key, seq, head, event])
    if head != bundle["head"] or not events:
        return False
    if events[0]["kind"] != "inspection" or events[-1]["kind"] != "terminal":
        return False
    c = events[0]["data"]
    result = events[-1]["data"]
    rows = []
    if (len(events) - 2) % 2:
        return False
    for request, observation in zip(events[1:-1:2], events[2:-1:2]):
        if request["kind"] != "request" or observation["kind"] != "observation":
            return False
        row = observation["data"]
        if encode(request["data"]) != encode(row["request"]):
            return False
        rows.append(row)
    op = digest([key, "result"])
    body = payload(c, rows)
    expected = dict(operation=op, target=c["asset"], payload=digest(body))
    effects = bundle["effects"]
    if not effects or any(e.get("operation") != op for e in effects):
        return False
    if sum(event["kind"] == "dispatched" for event in effects) > 2:
        return False
    previous = None
    transitions = {
        None: ("reserved",),
        "reserved": ("dispatched",),
        "dispatched": ("unknown", "settled"),
        "unknown": ("dispatched", "settled"),
    }
    for event in effects:
        if event["kind"] not in transitions.get(previous, ()):
            return False
        previous = event["kind"]
    request = effects[0]["request"]
    # Verification commits to the caller-pinned expected_issuer / expected_subject
    # without treating the bundle as source attestation.
    from ..core.mission_authority import Grant, decide

    grant = Grant(
        expected_issuer,
        expected_subject,
        c["profile"],
        ("close",),
        (c["asset"],),
        ("internal",),
        c["expiry"],
        "v9/1",
    )
    grant_id = "v8-" + digest([key, None, grant.record()])
    issued = request["issued"]
    if (
        type(issued) not in (int, float)
        or not math.isfinite(issued)
        or effects[0]["grant"] != grant_id
        or decide(grant, request, issued) != "allow"
        or request["size"] != len(encode(body).encode())
        or request["pin"] != digest([c["asset"], c["deployment"]])
    ):
        return False
    return (
        key == c["mission"] == result["mission"]
        and result["asset"] == c["asset"]
        and result["state"] == "verified"
        and result["evidence"] == digest(rows)
        and result["views"] == [row["request"]["action"] for row in rows]
        and supported(c, rows)
        and previous == "settled"
        and request["tool"] == "close"
        and request["target"] == c["asset"]
        and request["payload"] == digest(body)
        and bundle["receipt"] == expected
        and effects[-1]["receipt"] == dict(evidence=digest(expected))
        and encode(bundle["history"]) == encode([["INSERT", op, encode(body)]])
    )
