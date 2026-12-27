"""Private v3 host ledger. Only closed runs created by this host can be repaired."""

import json
import re
import sqlite3
import time
from pathlib import Path
from .store import Registry
from . import operations
from .verification import digest
from ..core.runtime_paths import get_state_dir, file_lock

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS v3_source(delivery TEXT PRIMARY KEY,epoch TEXT,ordinal INTEGER)""",
    """CREATE TABLE IF NOT EXISTS v3_audits(delivery TEXT PRIMARY KEY,checked REAL)""",
    """CREATE TABLE IF NOT EXISTS v3_offers(delivery TEXT, at REAL, fingerprint TEXT)""",
    """CREATE TABLE IF NOT EXISTS v3_faults(campaign TEXT,cluster TEXT,family TEXT,candidate INTEGER,baseline INTEGER,PRIMARY KEY(campaign,cluster))""",
    """CREATE TABLE IF NOT EXISTS v3_members(delivery TEXT PRIMARY KEY,campaign TEXT,stage TEXT)""",
    """CREATE TABLE IF NOT EXISTS deliveries(
 id TEXT PRIMARY KEY, scope TEXT, origin TEXT, fingerprint TEXT,
 created REAL, deadline REAL, head TEXT, state TEXT, reason TEXT, attempts INTEGER,
 repair_intent TEXT, receipt TEXT)""",
    """CREATE TABLE IF NOT EXISTS effects(
 delivery TEXT, kind TEXT, event_id TEXT UNIQUE, PRIMARY KEY(delivery,kind))""",
    """CREATE TABLE IF NOT EXISTS observations(
 seq INTEGER PRIMARY KEY, delivery TEXT, stage TEXT, reason TEXT, at REAL)""",
    """CREATE TABLE IF NOT EXISTS campaigns(
 id TEXT PRIMARY KEY, scope TEXT, manifest TEXT, opened REAL, closed REAL, decision TEXT)""",
    """CREATE TABLE IF NOT EXISTS routes(scope TEXT PRIMARY KEY,generation INTEGER,campaign TEXT,mode TEXT)""",
)


def change(db, key, state, reason="", receipt=None):
    operations.publish(
        db, "delivery", key, state=state, reason=reason, receipt=receipt, at=time.time()
    )
    db.execute(
        "UPDATE deliveries SET state=?,reason=?,receipt=? WHERE id=?",
        (state, reason, receipt, key),
    )
    db.execute(
        "INSERT INTO observations(delivery,stage,reason,at) VALUES(?,?,?,?)",
        (key, state, reason, time.time()),
    )


def lookup(db, key):
    row = db.execute("SELECT * FROM deliveries WHERE id=?", (key,)).fetchone()
    if not row:
        raise ValueError("unknown delivery")
    return row


class Host:
    def __init__(self, root=None, *, readonly=False):
        self.readonly = readonly
        self.root = Path(root) if root else get_state_dir() / "autonomy" / "v3"
        self.registry = Registry(self.root / "delivery.sqlite")
        if not readonly:
            with self.registry.transaction(True) as db:
                for stmt in SCHEMA + operations.TABLES:
                    db.execute(stmt)

    def directory(self, key):
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("invalid delivery")
        return self.root / key

    def submit(
        self,
        producer,
        epoch,
        offset,
        record,
        *,
        origin="replay",
        destination="local",
        defer=False,
    ):
        from ..blackbox.delivery import expected_children, emit_delivery
        from .campaigns import ensure

        if self.readonly:
            raise PermissionError("offline host")

        if (
            origin not in ("synthetic", "replay", "live")
            or destination != "local"
            or type(offset) is not int
            or offset < 0
            or offset >= 2**63
            or not all(
                type(v) is str and 0 < len(v) <= 128 for v in (epoch, destination)
            )
        ):
            raise ValueError("invalid source")
        if type(record) is not dict or len(json.dumps(record, allow_nan=False)) > 65536:
            raise ValueError("invalid record")
        record = json.loads(json.dumps(record))
        kinds = expected_children(producer, record)
        ensure(self, producer)
        key = digest([producer, epoch, offset, destination])
        fingerprint = digest([origin, record])
        now = time.time()
        with self.registry.transaction(True) as db:
            db.execute("INSERT INTO v3_offers VALUES(?,?,?)", (key, now, fingerprint))
            prior = db.execute("SELECT * FROM deliveries WHERE id=?", (key,)).fetchone()
            if prior:
                if prior["fingerprint"] != fingerprint:
                    change(db, key, "quarantined", "conflicting_delivery")
            else:
                db.execute(
                    "INSERT INTO deliveries VALUES(?,?,?,?,?,?,NULL,'recording','',0,NULL,NULL)",
                    (key, producer, origin, fingerprint, now, now + 30),
                )
                children = {kind.value: digest([key, kind.value]) for kind in kinds}
                db.execute(
                    "INSERT INTO v3_clocks VALUES(?,?,?)", (key, now, time.monotonic())
                )
                db.executemany(
                    "INSERT INTO effects VALUES(?,?,?)",
                    ((key, k, v) for k, v in children.items()),
                )
                change(db, key, "recording")
                db.execute("INSERT INTO v3_source VALUES(?,?,?)", (key, epoch, offset))
                route = db.execute(
                    "SELECT campaign,mode FROM routes WHERE scope=?", (producer,)
                ).fetchone()
                if route:
                    campaign, stage = route
                    if (
                        stage == "canary"
                        and origin == "live"
                        and db.execute(
                            """SELECT 1 FROM v3_members m JOIN deliveries d ON m.delivery=d.id
                        WHERE campaign=? AND stage='canary' AND origin='live'""",
                            (campaign,),
                        ).fetchone()
                    ):
                        stage = "baseline"
                    db.execute(
                        "INSERT INTO v3_members VALUES(?,?,?)", (key, campaign, stage)
                    )
        if not prior:
            try:
                head = emit_delivery(
                    self.directory(key), key, producer, record, children
                )
            except Exception:
                with self.registry.transaction(True) as db:
                    if lookup(db, key)["state"] == "recording":
                        change(db, key, "unknown_effect", "recording_interrupted")
            else:
                with self.registry.transaction(True) as db:
                    if lookup(db, key)["state"] == "recording":
                        db.execute(
                            "UPDATE deliveries SET head=? WHERE id=?", (head, key)
                        )
                        change(db, key, "pending")
        return self.status(key) if defer else self.reconcile(key)

    def status(self, key):
        with self.registry.transaction() as db:
            j = lookup(db, key)
            out = {
                k: j[k]
                for k in (
                    "id",
                    "scope",
                    "origin",
                    "state",
                    "reason",
                    "attempts",
                    "receipt",
                )
            }
            out["children"] = db.execute(
                "SELECT COUNT(*) FROM effects WHERE delivery=?", (key,)
            ).fetchone()[0]
            out["history"] = [
                r[0]
                for r in db.execute(
                    "SELECT stage FROM observations WHERE delivery=? ORDER BY seq",
                    (key,),
                )
            ]
            return out

    def replay(self, key):
        from ..blackbox.index_recovery import reconcile

        with self.registry.transaction() as db:
            j = lookup(db, key)
            children = db.execute(
                "SELECT * FROM effects WHERE delivery=?", (key,)
            ).fetchall()
            if not j["head"]:
                return dict(id=key, observed="unverifiable", consistent=False)
            try:
                observed, receipt = reconcile(
                    self.directory(key), j, children, allow_insert=False, offline=True
                )
            except (OSError, ValueError, RuntimeError, sqlite3.Error):
                observed, receipt = "unverifiable", None
            return dict(
                id=key,
                observed=observed,
                consistent=bool(
                    receipt and receipt == j["receipt"] and observed == "confirmed"
                ),
            )

    def reconcile(self, key):
        if self.readonly:
            raise PermissionError("offline host")
        with file_lock(self.directory(key).with_suffix(".maintenance"), timeout_s=8):
            start = time.monotonic()
            self._inspect(key)
            with self.registry.transaction(True) as db:
                row = lookup(db, key)
                if row["attempts"]:
                    db.execute(
                        "INSERT OR IGNORE INTO v3_costs VALUES(?,?,?,?,?)",
                        (
                            key,
                            row["attempts"],
                            time.monotonic() - start,
                            row["state"],
                            time.time(),
                        ),
                    )
        return self.status(key)

    def _inspect(self, key):
        from ..blackbox.index_recovery import reconcile, Conflict

        with self.registry.transaction(True) as db:
            j = lookup(db, key)
            if j["state"] not in ("recording", "pending", "inspecting", "repairing"):
                return
            if operations.expired(db, j) or j["attempts"] >= 3:
                change(db, key, "unknown_effect", "budget_expired")
                return
            if j["state"] == "recording":
                return
            db.execute("UPDATE deliveries SET attempts=attempts+1 WHERE id=?", (key,))
            change(db, key, "inspecting")
            children = db.execute(
                "SELECT * FROM effects WHERE delivery=?", (key,)
            ).fetchall()
        try:
            state, receipt = reconcile(
                self.directory(key), j, children, allow_insert=False
            )
            if state == "missing_index":
                with self.registry.transaction(True) as db:
                    live = lookup(db, key)
                    if live["state"] != "inspecting":
                        return
                    if operations.expired(db, live) or not self._authorized(db, live):
                        change(db, key, "isolated", "inspect_only")
                        return
                    if live["repair_intent"]:
                        change(db, key, "unknown_effect", "write_already_reserved")
                        return
                    db.execute(
                        "UPDATE deliveries SET repair_intent=? WHERE id=?",
                        (receipt, key),
                    )
                    change(db, key, "repairing")
                    db.execute(
                        "INSERT INTO v3_fences VALUES(?,?)", (key, live["attempts"])
                    )
                # Serialize admission conflicts against the single destination transaction.
                with self.registry.transaction(True) as db:
                    live = lookup(db, key)
                    if live["state"] != "repairing":
                        return
                    if not db.execute(
                        "SELECT 1 FROM v3_fences WHERE delivery=? AND generation=?",
                        (key, live["attempts"]),
                    ).fetchone():
                        change(db, key, "isolated", "stale_writer")
                        return
                    if operations.expired(db, live) or not self._authorized(db, live):
                        change(db, key, "isolated", "route_changed")
                        return
                    state, receipt = reconcile(
                        self.directory(key), live, children, allow_insert=True
                    )
            elif j["repair_intent"]:
                state = "confirmed_after_restart"
            accepted = operations.acknowledge(self.directory(key), receipt)
            with self.registry.transaction(True) as db:
                current = lookup(db, key)
                if current["state"] not in ("inspecting", "repairing"):
                    return
                if not accepted or operations.expired(db, current):
                    change(db, key, "unavailable", "consumer_ack_failed")
                else:
                    change(db, key, state, "exact_readback", receipt)
        except (Conflict, ValueError, RuntimeError) as exc:
            reason = str(exc) if isinstance(exc, Conflict) else "invalid_log"
            with self.registry.transaction(True) as db:
                if lookup(db, key)["state"] in ("inspecting", "repairing"):
                    change(
                        db,
                        key,
                        "unknown_effect"
                        if reason == "unknown_effect"
                        else "quarantined",
                        reason,
                    )
        except (OSError, sqlite3.Error):
            with self.registry.transaction(True) as db:
                live = lookup(db, key)
                if live["state"] in ("repairing", "inspecting"):
                    change(
                        db,
                        key,
                        "unavailable" if live["attempts"] >= 3 else "pending",
                        "storage",
                    )

    def _authorized(self, db, job):
        if job["origin"] != "live":
            return True
        from .campaigns import manifest, DAY

        route = db.execute(
            """SELECT r.campaign,COALESCE(w.started,c.opened) opened,r.mode,w.seen FROM routes r JOIN campaigns c ON c.id=r.campaign
           LEFT JOIN v3_window w ON w.campaign=c.id AND w.stage=r.mode
           JOIN v3_members m ON m.campaign=r.campaign AND m.stage=r.mode
           JOIN v3_source s ON s.delivery=m.delivery
           WHERE m.delivery=? AND r.scope=? AND r.mode IN ('canary','probation','expanded')
           AND s.ordinal=(SELECT COUNT(*) FROM v3_source p JOIN deliveries x ON p.delivery=x.id
              WHERE x.scope=r.scope AND x.origin='live' AND p.epoch=s.epoch AND p.ordinal<s.ordinal)
           AND c.closed IS NULL AND NOT EXISTS (
              SELECT 1 FROM v3_members n JOIN deliveries d ON n.delivery=d.id
              WHERE n.campaign=c.id AND d.state IN ('quarantined','unknown_effect','unavailable')
           )""",
            (job["id"], job["scope"]),
        ).fetchone()
        return bool(
            route
            and operations.continuous(db, route["campaign"])
            and route["campaign"] == digest(manifest(job["scope"]))
            and (not route["seen"] or route["seen"] <= time.time())
            and route["opened"]
            <= time.time()
            < route["opened"] + (60 if route["mode"] == "canary" else 7 * DAY)
        )

    def sweep(self, limit=32):
        from .scheduling import schedule

        with self.registry.transaction() as db:
            keys = schedule(db, limit)
        return [self.reconcile(key) for key in keys]
