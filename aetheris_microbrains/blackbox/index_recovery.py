"""Closed, private recorder runs only. Never repair arbitrary workspace paths."""

from contextlib import closing, nullcontext
from hashlib import sha256
import re
import sqlite3
import time

from .events import EventKind
from .log import EventLog
from ..core.runtime_paths import file_lock
from ..autonomy.verification import digest

FIELDS = "run_id,seq,kind,actor,ts,hash"
MAX_BYTES = 8 * 1024 * 1024


class Conflict(ValueError):
    pass


def bounded(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise Conflict("unsupported_storage")
    data = path.read_bytes()
    if len(data) > MAX_BYTES:
        raise Conflict("oversized")
    return data


def checkpoint(root):
    return sha256(bounded(root / "events.jsonl")).hexdigest()


def connect(path, mode):
    if path.is_symlink() or not path.is_file():
        raise Conflict("missing_index")
    return sqlite3.connect(
        path.resolve().as_uri() + "?mode=" + mode, uri=True, timeout=1
    )


def read_index(db, run_id):
    schema = db.execute("SELECT type FROM sqlite_master WHERE name='events'").fetchone()
    cols = db.execute("PRAGMA table_info(events)").fetchall()
    if (
        schema != ("table",)
        or [c[1] for c in cols] != FIELDS.split(",")
        or [c[5] for c in cols] != [1, 2, 0, 0, 0, 0]
        or db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name='events'"
        ).fetchone()
    ):
        raise Conflict("unexpected_schema")
    if db.execute("SELECT run_id,status FROM runs LIMIT 2").fetchall() != [
        (run_id, "completed")
    ]:
        raise Conflict("unsealed_run")
    return db.execute(
        "SELECT " + FIELDS + " FROM events ORDER BY seq LIMIT 1001"
    ).fetchall()


def expected(root, j, children):
    if root.is_symlink() or checkpoint(root) != j["head"]:
        raise Conflict("checkpoint_changed")
    log = EventLog(root / "events.jsonl", run_id=j["id"])
    if log.verify() > 1000:
        raise Conflict("prefix_too_large")
    entries = list(log.iter_events())
    if (
        len(entries) < 2
        or entries[0].kind != EventKind.RUN_START
        or entries[-1].kind != EventKind.RUN_END
    ):
        raise Conflict("unsealed_run")
    if len(set(e.event_id for e in entries)) != len(entries):
        raise Conflict("duplicate_effect")
    expected_ids = {r["event_id"]: r["kind"] for r in children}
    actual = {e.event_id: e.kind.value for e in entries[1:-1]}
    if actual != expected_ids:
        raise Conflict(
            "unknown_effect"
            if actual.items() <= expected_ids.items()
            else "unexpected_effect"
        )
    rows = []
    for e in entries:
        if e.run_id != j["id"]:
            raise Conflict("foreign_run")
        for ref in e.refs:
            if not re.fullmatch("[a-f0-9]{64}", ref):
                raise Conflict("invalid_reference")
            blob = root / "blobs" / ref[:2] / ref[2:]
            if (
                not blob.resolve().is_relative_to(root.resolve())
                or sha256(bounded(blob)).hexdigest() != ref
            ):
                raise Conflict("blob_unavailable")
        rows.append((e.run_id, e.seq, e.kind.value, e.actor.value, e.ts, e.hash))
    if checkpoint(root) != j["head"]:
        raise Conflict("checkpoint_changed")
    return rows


def compare(rows, actual):
    if any(
        type(r[1]) is not int or r[1] < 0 or r[1] >= len(rows) or rows[r[1]] != r
        for r in actual
    ):
        raise Conflict("conflicting_index")
    missing = sorted(set(rows) - set(actual))
    if len(missing) > 1 or any(m[1] in (0, len(rows) - 1) for m in missing):
        raise Conflict("outside_repair_scope")
    return missing


def reconcile(root, j, children, *, allow_insert, offline=False):
    """The caller holds the exclusive registry transaction during the destination write."""
    path = root / "index.db"
    if not root.is_dir() or root.is_symlink():
        raise Conflict("missing_run")
    if offline and allow_insert:
        raise ValueError("offline replay cannot insert")
    with nullcontext() if offline else file_lock(root / "events.jsonl", timeout_s=2):
        rows = expected(root, j, children)
        with closing(connect(path, "ro")) as db:
            missing = compare(rows, read_index(db, j["id"]))
        if missing and not allow_insert:
            return "missing_index", digest(missing)
        inserted = False
        if missing:
            with closing(connect(path, "rw")) as db, db:
                db.execute("BEGIN IMMEDIATE")
                gap = compare(rows, read_index(db, j["id"]))
                if gap:
                    if (
                        gap != missing
                        or checkpoint(root) != j["head"]
                        or digest(gap) != j["repair_intent"]
                        or not j["created"] <= time.time() < j["deadline"]
                    ):
                        raise Conflict("concurrent_change")
                    db.execute("""CREATE TABLE IF NOT EXISTS v3_writer(
                       run_id TEXT PRIMARY KEY,generation INTEGER NOT NULL,intent TEXT NOT NULL)""")
                    previous = db.execute(
                        "SELECT generation FROM v3_writer WHERE run_id=?", (j["id"],)
                    ).fetchone()
                    if previous:
                        raise Conflict("write_already_committed")
                    db.execute(
                        "INSERT INTO v3_writer VALUES(?,?,?)",
                        (j["id"], j["attempts"], j["repair_intent"]),
                    )
                    db.execute(
                        "INSERT INTO events(" + FIELDS + ") VALUES(?,?,?,?,?,?)", gap[0]
                    )
                    inserted = True
        with closing(connect(path, "ro")) as reader:
            if read_index(reader, j["id"]) != rows or checkpoint(root) != j["head"]:
                raise Conflict("readback_failed")
            for r in rows[1:-1]:
                if (
                    reader.execute(
                        "SELECT " + FIELDS + " FROM events WHERE run_id=? AND seq=?",
                        r[:2],
                    ).fetchone()
                    != r
                ):
                    raise Conflict("lookup_failed")
        return ("recovered" if inserted else "confirmed"), digest(rows)
