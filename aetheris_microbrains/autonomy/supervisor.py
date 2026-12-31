"""Contract v2. Serialized local publications, fenced consumer acknowledgments."""

import json
import subprocess
import time
from .contracts import Contract, coverage, observe, qualify, serve, threshold
from .store import Registry
from .verification import digest, encode

TABLES = (
    """CREATE TABLE IF NOT EXISTS v2_shadow(
 job TEXT,generation INTEGER, batches INTEGER, matched INTEGER, excluded INTEGER,
 mismatches INTEGER, PRIMARY KEY(job,generation))""",
    """CREATE TABLE IF NOT EXISTS v2_jobs(
 id TEXT PRIMARY KEY, target TEXT, contract TEXT, started REAL, deadline REAL,
 state TEXT, reason TEXT, generation INTEGER, artifact TEXT, receipt TEXT)""",
    """CREATE TABLE IF NOT EXISTS v2_routes(
 target TEXT PRIMARY KEY, generation INTEGER, serving TEXT, pending TEXT, mode TEXT)""",
    """CREATE TABLE IF NOT EXISTS v2_trials(
 job TEXT, ordinal INTEGER, candidate TEXT, result TEXT, PRIMARY KEY(job,ordinal), UNIQUE(job,candidate))""",
    """CREATE TABLE IF NOT EXISTS v2_events(
 seq INTEGER PRIMARY KEY,job TEXT, generation INTEGER,state TEXT,at REAL)""",
    """CREATE TABLE IF NOT EXISTS v2_acks(
 job TEXT PRIMARY KEY, generation INTEGER,batch TEXT, artifact TEXT, at REAL)""",
)


_SAFE_SQL_IDENT_RE = None
_ALLOWED_SUPERVISOR_TABLES = frozenset({"v2_shadow", "v2_jobs", "v2_routes", "v2_trials", "v2_events", "v2_acks"})
_ALLOWED_SUPERVISOR_KEYS = frozenset({"id", "job", "target", "seq"})


def validate_sqlite_identifier(name: str, *, allowed=None) -> str:
    """Fail-closed SQLite table/column identifier validator."""
    import re

    raw = str(name or "")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", raw):
        raise ValueError(f"unsafe_sqlite_identifier:{raw!r}")
    if allowed is not None and raw not in allowed:
        raise ValueError(f"disallowed_sqlite_identifier:{raw!r}")
    return raw


def one(db, table, key, value):
    t = validate_sqlite_identifier(table, allowed=_ALLOWED_SUPERVISOR_TABLES)
    k = validate_sqlite_identifier(key, allowed=_ALLOWED_SUPERVISOR_KEYS)
    return db.execute(f"SELECT * FROM {t} WHERE {k}=?", (value,)).fetchone()


def event(db, key, g, state):
    db.execute(
        "INSERT INTO v2_events(job,generation,state,at) VALUES(?,?,?,?)",
        (key, g, state, time.time()),
    )


def sealed(db, row):
    """Reconstruct evidence from the immutable subject before using a route."""
    try:
        c = Contract(**json.loads(row["contract"]))
        if c.key != row["id"] or row["target"] != c.name:
            return False
        cert = qualify(c, row["artifact"], time.time() + 5)
        if cert["receipt"] != row["receipt"]:
            return False
        if row["artifact"] == c.base:
            return True
        trial = db.execute(
            "SELECT result FROM v2_trials WHERE job=? AND candidate=?",
            (c.key, digest(row["artifact"])),
        ).fetchone()
        return bool(trial and trial[0] == encode(cert))
    except (TypeError, ValueError, OSError, TimeoutError, subprocess.SubprocessError):
        return False


def healthy(db, key, c):
    if not key:
        return False
    row = one(db, "v2_jobs", "id", key)
    if not row or row["state"] != "verified":
        return False
    ack = one(db, "v2_acks", "job", key)
    if (
        not ack
        or ack["generation"] != row["generation"]
        or ack["artifact"] != digest(row["artifact"])
        or ack["batch"] != digest([key, row["generation"], row["receipt"]])
        or not sealed(db, row)
    ):
        return False
    old = Contract(**json.loads(row["contract"]))
    if (old.profile, old.version, old.name) != (c.profile, c.version, c.name):
        return False
    return True


def close(db, j, reason):
    c = Contract(**json.loads(j["contract"]))
    route = one(db, "v2_routes", "target", c.name)
    if route["pending"] != j["id"]:
        return
    g = route["generation"] + 1
    fallback = route["serving"] if healthy(db, route["serving"], c) else None
    mode = "restored" if fallback else "isolated"
    db.execute(
        "UPDATE v2_routes SET generation=?,serving=?,pending=NULL,mode=? WHERE target=?",
        (g, fallback, mode, c.name),
    )
    db.execute(
        "UPDATE v2_jobs SET state=?,reason=? WHERE id=?", (mode, reason, j["id"])
    )
    event(db, j["id"], g, mode)


def reconcile(db):
    now = time.time()
    rows = db.execute(
        "SELECT * FROM v2_jobs WHERE state IN ('search','canary') AND (deadline<=? OR started>?)",
        (now, now),
    ).fetchall()
    for j in rows:
        close(db, j, "expired")
    return len(rows)


class Supervisor:
    def __init__(self, registry=None):
        self.registry = registry or Registry()
        with self.registry.transaction(True) as db:
            for stmt in TABLES:
                db.execute(stmt)

    def watchdog(self):
        with self.registry.transaction(True) as db:
            return reconcile(db)

    def isolate(self, name, reason):
        with self.registry.transaction(True) as db:
            t = one(db, "v2_routes", "target", name)
            if t and t["mode"] != "isolated":
                g = t["generation"] + 1
                db.execute(
                    "UPDATE v2_routes SET generation=?,serving=NULL,pending=NULL,mode='isolated' WHERE target=?",
                    (g, name),
                )
                for key in (t["serving"], t["pending"]):
                    if key:
                        db.execute(
                            "UPDATE v2_jobs SET state='isolated',reason=? WHERE id=?",
                            (reason, key),
                        )
                        event(db, key, g, "isolated")

    def observe_batch(self, c, g, matched, excluded, mismatches):
        with self.registry.transaction(True) as db:
            t = one(db, "v2_routes", "target", c.name)
            if not t or t["generation"] != g or t["serving"] != c.key:
                return False
            db.execute(
                """INSERT INTO v2_shadow VALUES(?,?,1,?,?,?)
                ON CONFLICT(job,generation) DO UPDATE SET batches=batches+1,
                matched=matched+excluded.matched, excluded=excluded+excluded.excluded,
                mismatches=mismatches+excluded.mismatches""",
                (c.key, g, matched, excluded, mismatches),
            )
            if mismatches:
                db.execute(
                    "UPDATE v2_routes SET generation=generation+1,serving=NULL,mode='isolated' WHERE target=?",
                    (c.name,),
                )
                db.execute(
                    "UPDATE v2_jobs SET state='isolated',reason='shadow_divergence' WHERE id=?",
                    (c.key,),
                )
                event(db, c.key, g + 1, "isolated")
            return True

    def reserve(self, c):
        from dataclasses import asdict

        with self.registry.transaction(True) as db:
            reconcile(db)
            if one(db, "v2_jobs", "id", c.key):
                return False
            t = one(db, "v2_routes", "target", c.name)
            if t and t["pending"]:
                return False
            now = time.time()
            count = db.execute(
                "SELECT count(*) FROM v2_jobs WHERE target=? AND started>?",
                (c.name, now - 86400),
            ).fetchone()[0]
            if count >= 3:
                return False
            g = t["generation"] + 1 if t else 1
            prev = t["serving"] if t and healthy(db, t["serving"], c) else None
            db.execute(
                "INSERT OR REPLACE INTO v2_routes VALUES(?,?,?,?,'search')",
                (c.name, g, prev, c.key),
            )
            db.execute(
                "INSERT INTO v2_jobs VALUES(?,?,?,?,?,'search','',?,NULL,NULL)",
                (c.key, c.name, encode(asdict(c)), now, now + 300, g),
            )
            event(db, c.key, g, "search")
            return True

    def trial(self, c, slot, artifact, deadline):
        with self.registry.transaction(True) as db:
            j = one(db, "v2_jobs", "id", c.key)
            if j["state"] != "search" or time.time() >= deadline or slot > 3:
                raise ValueError("expired")
            db.execute(
                "INSERT INTO v2_trials VALUES(?,?,?,NULL)",
                (c.key, slot, digest(artifact)),
            )
        rows = c.domain()
        report = coverage(c, artifact, rows, observe(c, artifact, rows, deadline))
        with self.registry.transaction(True) as db:
            if one(db, "v2_jobs", "id", c.key)["state"] != "search":
                raise ValueError("stale")
            db.execute(
                "UPDATE v2_trials SET result=? WHERE job=? AND ordinal=?",
                (encode(report), c.key, slot),
            )
        return report

    def search(self, c, deadline):
        rows = c.domain()
        observed = observe(c, c.base, rows, deadline)
        if encode(observed) != encode(observe(c, c.base, rows, deadline)):
            raise ValueError("unstable")
        if not coverage(c, c.base, rows, observed)["errors"]:
            return c.base
        # Replay a compatible winner first, with all checks and budget charges intact.
        with self.registry.transaction() as db:
            prior = db.execute(
                "SELECT contract,artifact FROM v2_jobs WHERE state='verified' ORDER BY started DESC LIMIT 32"
            ).fetchall()
        for row in prior:
            old = Contract(**json.loads(row["contract"]))
            if (old.profile, old.version, old.base) == (c.profile, c.version, c.base):
                artifact = row["artifact"]
                if not self.trial(c, 1, artifact, deadline)["errors"]:
                    return artifact
                raise ValueError("incompatible_memory")
        if c.profile != "refresh":
            for i, op in enumerate(("alias_first", "consistent"), 1):
                if not self.trial(c, i, op, deadline)["errors"]:
                    return op
        else:
            # Infer an initial boundary from base observations at old=None.
            k = max(
                [x for (old, x), y in zip(rows, observed) if old is None and y is None]
                + [-3]
            )
            for i in range(1, 4):
                candidate = threshold(k)
                report = self.trial(c, i, candidate, deadline)
                if not report["errors"]:
                    return candidate
                old, x = rows[report["witness"]]
                # In this grammar a suppressed positive requires a smaller threshold.
                k = x - 1 if c.oracle([old, x]) is not None else x
        raise ValueError("exhausted")

    def ack(self, key, g, batch, artifact):
        with self.registry.transaction(True) as db:
            j = one(db, "v2_jobs", "id", key)
            if (
                not j
                or j["generation"] != g
                or digest(j["artifact"]) != artifact
                or batch != digest([key, g, j["receipt"]])
            ):
                return False
            t = one(db, "v2_routes", "target", j["target"])
            if j["state"] == "verified":
                return t["serving"] == key and t["generation"] == g + 1
            if j["state"] != "canary" or t["generation"] != g or t["pending"] != key:
                return False
            if not sealed(db, j):
                close(db, j, "incomplete_receipt")
                return False
            if not j["started"] <= time.time() < j["deadline"]:
                close(db, j, "expired")
                return False
            db.execute(
                "INSERT INTO v2_acks VALUES(?,?,?,?,?)",
                (key, g, batch, artifact, time.time()),
            )
            db.execute(
                "UPDATE v2_routes SET generation=?,serving=?,pending=NULL,mode='verified' WHERE target=?",
                (g + 1, key, j["target"]),
            )
            db.execute("UPDATE v2_jobs SET state='verified' WHERE id=?", (key,))
            event(db, key, g + 1, "verified")
            return True

    def process(self, c, consumer):
        try:
            c.validate()
        except (ValueError, TypeError):
            self.isolate(c.name, "unsupported")
            return dict(target=c.name, state="unsupported")
        if not self.reserve(c):
            status = self.status(c)
            if status.get("current"):
                with self.registry.transaction(True) as db:
                    t = one(db, "v2_routes", "target", c.name)
                    if (
                        t["generation"] == status["generation"]
                        and t["mode"] == "verified"
                        and not healthy(db, c.key, c)
                    ):
                        db.execute(
                            "UPDATE v2_routes SET generation=generation+1,serving=NULL,mode='isolated' WHERE target=?",
                            (c.name,),
                        )
                        db.execute(
                            "UPDATE v2_jobs SET state='isolated',reason='evidence_lost' WHERE id=?",
                            (c.key,),
                        )
                        event(db, c.key, t["generation"] + 1, "isolated")
                return self.status(c)
            return status
        try:
            with self.registry.transaction() as db:
                j = one(db, "v2_jobs", "id", c.key)
            artifact = self.search(c, j["deadline"])
            check = qualify(c, artifact, j["deadline"])
            with self.registry.transaction(True) as db:
                live = one(db, "v2_jobs", "id", c.key)
                if live["state"] != "search" or time.time() >= live["deadline"]:
                    raise ValueError("expired")
                db.execute(
                    "UPDATE v2_jobs SET state='canary',deadline=?,artifact=?,receipt=? WHERE id=?",
                    (time.time() + 60, artifact, check["receipt"], c.key),
                )
                event(db, c.key, j["generation"], "canary")
            g = j["generation"]
            batch = digest([c.key, g, check["receipt"]])
            reply = consumer(c, artifact, g, batch)
            if reply != (g, batch, digest(artifact)) or not self.ack(c.key, *reply):
                raise ValueError("consumer_unconfirmed")
        except Exception as error:
            with self.registry.transaction(True) as db:
                close(
                    db,
                    one(db, "v2_jobs", "id", c.key),
                    str(error)
                    if str(error)
                    in (
                        "unstable",
                        "expired",
                        "exhausted",
                        "denied",
                        "consumer_unconfirmed",
                    )
                    else "invalid_evidence",
                )
        return self.status(c)

    def status(self, c):
        with self.registry.transaction() as db:
            j = one(db, "v2_jobs", "id", c.key)
            if not j:
                return dict(target=c.name, state="suppressed")
            route = one(db, "v2_routes", "target", c.name)
            shadow = one(db, "v2_shadow", "job", c.key)
            trials = [
                json.loads(r[0]) if r[0] else None
                for r in db.execute(
                    "SELECT result FROM v2_trials WHERE job=? ORDER BY ordinal",
                    (c.key,),
                )
            ]
            return dict(
                target=c.name,
                state=j["state"],
                reason=j["reason"],
                trials=trials,
                generation=route["generation"],
                current=route["serving"] == c.key,
                receipt=j["receipt"],
                coverage=len(c.domain()) if j["receipt"] else 0,
                shadow=dict(shadow) if shadow else None,
            )

    def pin(self, c):
        with self.registry.transaction() as db:
            t = one(db, "v2_routes", "target", c.name)
            if not t or not healthy(db, t["serving"], c):
                raise ValueError("isolated")
            artifact = one(db, "v2_jobs", "id", t["serving"])["artifact"]
            return lambda row: serve(c, artifact, row)
