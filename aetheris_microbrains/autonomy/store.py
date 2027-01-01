"""One local authority for jobs, managed revisions, receipts and the outbox."""

from contextlib import contextmanager, closing
import json
from pathlib import Path
import re
import sqlite3
import time
import uuid
from ..core.runtime_paths import get_state_dir
from .verification import digest, encode, validate

SCHEMA = """
CREATE TABLE IF NOT EXISTS blobs(id TEXT PRIMARY KEY, source TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS targets(
 name TEXT PRIMARY KEY, generation INTEGER, stable TEXT, candidate TEXT, mode TEXT,
 plan TEXT, profile TEXT, job TEXT, deadline REAL, origin TEXT);
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, target TEXT, generation INTEGER, base TEXT, plan TEXT, profile TEXT,
 state TEXT, owner TEXT, deadline REAL, candidate TEXT, reason TEXT, created REAL);
CREATE TABLE IF NOT EXISTS events(producer TEXT, invocation TEXT, job TEXT, PRIMARY KEY(producer,invocation));
CREATE TABLE IF NOT EXISTS attempts(
 job TEXT, slot INTEGER, subject TEXT, strategy TEXT, verdict TEXT,
 PRIMARY KEY(job,slot));
CREATE TABLE IF NOT EXISTS probes(
 job TEXT, slot INTEGER, phase TEXT, retry INTEGER, ordinal INTEGER,
 side TEXT, subject TEXT, result TEXT, duration_ms INTEGER,
 PRIMARY KEY(job,slot,phase,retry,ordinal));
CREATE TABLE IF NOT EXISTS outbox(
 seq INTEGER PRIMARY KEY, job TEXT, state TEXT, generation INTEGER, reason TEXT, at REAL);
"""


class LostLease(Exception):
    """The durable state has already advanced."""


def snapshot(db, source):
    key = digest(source)
    db.execute("INSERT OR IGNORE INTO blobs VALUES(?,?)", (key, source))
    return key


def load(db, key):
    row = db.execute("SELECT source FROM blobs WHERE id=?", (key,)).fetchone()
    if row is None or digest(row[0]) != key:
        raise ValueError("snapshot unavailable")
    return row[0]


def get(db, job):
    record = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
    if not record:
        raise ValueError("unknown incident")
    return record


def target(db, name):
    row = db.execute("SELECT * FROM targets WHERE name=?", (name,)).fetchone()
    if not row:
        raise ValueError("unknown target")
    return row


def transition(db, key, state, reason=""):
    row = get(db, key)
    generation = target(db, row["target"])["generation"]
    db.execute("UPDATE jobs SET state=?,reason=? WHERE id=?", (state, reason, key))
    db.execute(
        "INSERT INTO outbox(job,state,generation,reason,at) VALUES(?,?,?,?,?)",
        (key, state, generation, reason, time.time()),
    )


def owned(db, key, owner):
    job = get(db, key)
    t = target(db, job["target"])
    stage = job["state"]
    if (
        stage not in ("running", "canary")
        or owner != job["owner"]
        or t["generation"] != job["generation"] + int(stage == "canary")
        or t["profile"] != job["profile"]
        or t["stable"] != job["base"]
        or t["job"] != key
        or t["mode"] != stage
    ):
        raise LostLease
    if not job["created"] <= time.time() < min(job["deadline"], t["deadline"]):
        raise TimeoutError
    return job


def restore(db, t, reason):
    key = t["job"]
    try:
        base = load(db, t["stable"])
        if validate(json.loads(t["plan"]), base) != t["profile"]:
            raise ValueError("unavailable fallback")
        state, mode = "rolled_back", "stable"
    except ValueError:
        state, mode = "disabled", "disabled"
    db.execute(
        """UPDATE targets SET generation=generation+1,candidate=NULL,
                  mode=?,job=NULL,deadline=NULL WHERE name=?""",
        (mode, t["name"]),
    )
    transition(db, key, state, reason)


class Registry:
    def __init__(self, path=None):
        self.path = (
            Path(path) if path else get_state_dir() / "autonomy" / "registry.sqlite"
        )

    @contextmanager
    def transaction(self, write=False):
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        uri = self.path.resolve().as_uri() + ("?mode=rwc" if write else "?mode=ro")
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA busy_timeout=5000")
            if write:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=FULL")
                db.execute("PRAGMA foreign_keys=ON")
            else:
                db.execute("PRAGMA query_only=ON")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    def enroll(self, name, source, plan, origin="host"):
        if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_/-]{0,95}", name):
            raise ValueError("invalid target")
        profile = validate(plan, source)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(SCHEMA)
        with self.transaction(True) as db:
            base = snapshot(db, source)
            prior = db.execute("SELECT * FROM targets WHERE name=?", (name,)).fetchone()
            if prior:
                if prior["stable"] == base and prior["profile"] == profile:
                    return base
                raise ValueError("target already enrolled")
            db.execute(
                "INSERT INTO targets VALUES(?,0,?,NULL,'stable',?,?,NULL,NULL,?)",
                (name, base, encode(plan), profile, origin),
            )
        return base

    def enqueue(self, name, invocation, *, generation, base, check_id):
        """Trusted host API. Child probes never call this method."""
        if not isinstance(invocation, str) or not 1 <= len(invocation) <= 160:
            raise ValueError("invalid invocation")
        with self.transaction(True) as db:
            t = target(db, name)
            previous = db.execute(
                "SELECT job FROM events WHERE producer=? AND invocation=?",
                (name, invocation),
            ).fetchone()
            if previous:
                old = get(db, previous[0])
                if (
                    old["generation"],
                    old["base"],
                    json.loads(old["plan"])["target"][0][0],
                ) != (generation, base, check_id):
                    raise ValueError("conflicting delivery")
                return previous[0]
            plan = json.loads(t["plan"])
            if (t["generation"], t["stable"], plan["target"][0][0]) != (
                generation,
                base,
                check_id,
            ) or t["mode"] == "disabled":
                raise ValueError("stale or unknown failure")
            key = digest([name, base, t["profile"]])
            if not db.execute("SELECT 1 FROM jobs WHERE id=?", (key,)).fetchone():
                if t["mode"] != "stable":
                    raise ValueError("target busy")
                db.execute(
                    "INSERT INTO jobs VALUES(?,?,?,?,?,?,'queued',NULL,NULL,NULL,'',?)",
                    (key, name, generation, base, t["plan"], t["profile"], time.time()),
                )
                transition(db, key, "queued")
            db.execute("INSERT INTO events VALUES(?,?,?)", (name, invocation, key))
            return key

    def claim(self, key=None, name=None):
        with self.transaction(True) as db:
            row = db.execute(
                """SELECT * FROM jobs WHERE state='queued' AND (? IS NULL OR id=?)
                              AND (? IS NULL OR target=?) ORDER BY created LIMIT 1""",
                (key, key, name, name),
            ).fetchone()
            if not row:
                return None
            key = row["id"]
            t = target(db, row["target"])
            if (t["generation"], t["stable"], t["profile"], t["mode"]) != (
                row["generation"],
                row["base"],
                row["profile"],
                "stable",
            ):
                transition(db, key, "superseded")
                return None
            owner = uuid.uuid4().hex
            deadline = time.time() + 300
            db.execute(
                "UPDATE targets SET mode='running',job=?,deadline=? WHERE name=?",
                (key, deadline, t["name"]),
            )
            db.execute(
                "UPDATE jobs SET owner=?,deadline=? WHERE id=?", (owner, deadline, key)
            )
            transition(db, key, "running")
            return dict(get(db, key))

    def stop(self, key, owner, reason):
        with self.transaction(True) as db:
            row = get(db, key)
            t = target(db, row["target"])
            if t["job"] != key or row["owner"] != owner:
                return
            if t["mode"] == "canary":
                restore(db, t, reason)
            elif t["mode"] == "running":
                db.execute(
                    "UPDATE targets SET mode='stable',job=NULL,deadline=NULL WHERE name=?",
                    (t["name"],),
                )
                transition(db, key, reason)

    def watchdog(self):
        with self.transaction(True) as db:
            now = time.time()
            rows = db.execute(
                """SELECT t.* FROM targets t JOIN jobs j ON t.job=j.id
                  WHERE min(t.deadline,j.deadline)<=? OR j.created>? OR j.profile!=t.profile""",
                (now, now),
            ).fetchall()
            for t in rows:
                if t["mode"] == "canary":
                    restore(db, t, "watchdog")
                else:
                    db.execute(
                        "UPDATE targets SET mode='stable',job=NULL,deadline=NULL WHERE name=?",
                        (t["name"],),
                    )
                    transition(db, t["job"], "inconclusive", "lease_expired")
            return len(rows)

    def late_failure(self, name, generation, subject, reason):
        """Fence a failed stable revision. Never rewind across a newer winner."""
        with self.transaction(True) as db:
            t = target(db, name)
            if (t["generation"], t["stable"], t["mode"]) != (
                generation,
                subject,
                "stable",
            ):
                return False
            job = db.execute(
                """SELECT j.* FROM jobs j JOIN outbox o ON j.id=o.job
                WHERE j.target=? AND j.candidate=? AND j.state='finalized'
                AND o.generation=? AND o.state='finalized'""",
                (name, subject, generation),
            ).fetchone()
            if job is None:
                return False
            try:
                base = load(db, job["base"])
                if validate(json.loads(job["plan"]), base) != t["profile"]:
                    raise ValueError("fallback profile unavailable")
                mode, state = "stable", "rolled_back"
            except ValueError:
                mode, state = "disabled", "disabled"
            db.execute(
                "UPDATE targets SET stable=?,generation=generation+1,mode=? WHERE name=?",
                (job["base"], mode, name),
            )
            transition(db, job["id"], state, reason)
            return True

    def current(self, name):
        with self.transaction() as db:
            t = target(db, name)
            if t["mode"] == "disabled":
                raise ValueError("disabled")
            return dict(t), load(db, t["stable"])

    def status(self, key):
        with self.transaction() as db:
            j = get(db, key)
            t = target(db, j["target"])

            def rows(query):
                return [dict(row) for row in db.execute(query, (key,))]

            return dict(
                incident=key,
                target=j["target"],
                state=j["state"],
                reason=j["reason"],
                base=j["base"],
                candidate=j["candidate"],
                active=t["stable"] if t["mode"] != "disabled" else None,
                generation=t["generation"],
                mode=t["mode"],
                origin=t["origin"],
                attempts=rows(
                    "SELECT slot,strategy,verdict,subject FROM attempts WHERE job=? ORDER BY slot"
                ),
                history=rows(
                    "SELECT seq,state,generation,reason FROM outbox WHERE job=? ORDER BY seq"
                ),
                probes=db.execute(
                    "SELECT count(*) FROM probes WHERE job=?", (key,)
                ).fetchone()[0],
            )
