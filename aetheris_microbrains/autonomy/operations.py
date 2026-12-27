"""Scheduling, local consumer dispatch and durable transition publication."""

import json
import sqlite3
import sys
import subprocess
import time
from pathlib import Path
from .verification import digest, encode

TABLES = (
    """CREATE TABLE IF NOT EXISTS v3_watch(campaign TEXT PRIMARY KEY,wall REAL,steady REAL)""",
    """CREATE INDEX IF NOT EXISTS by_delivery ON v3_offers(delivery)""",
    """CREATE INDEX IF NOT EXISTS by_epoch ON v3_source(epoch,ordinal)""",
    """CREATE INDEX IF NOT EXISTS by_campaign ON v3_members(campaign,stage)""",
    """CREATE INDEX IF NOT EXISTS by_work ON deliveries(scope,state,deadline)""",
    """CREATE INDEX IF NOT EXISTS by_event ON observations(delivery,seq)""",
    """CREATE TABLE IF NOT EXISTS v3_costs(delivery TEXT,attempt INTEGER,elapsed REAL,outcome TEXT,at REAL,PRIMARY KEY(delivery,attempt))""",
    """CREATE TABLE IF NOT EXISTS v3_outbox(seq INTEGER PRIMARY KEY,topic TEXT,subject TEXT,body TEXT)""",
    """CREATE TABLE IF NOT EXISTS v3_cursor(name TEXT PRIMARY KEY,seq INTEGER)""",
    """CREATE TABLE IF NOT EXISTS v3_clocks(delivery TEXT PRIMARY KEY,wall REAL,steady REAL)""",
    """CREATE TABLE IF NOT EXISTS v3_window(campaign TEXT PRIMARY KEY,stage TEXT,started REAL,seen REAL)""",
    """CREATE TABLE IF NOT EXISTS v3_batches(scope TEXT,epoch TEXT,origin TEXT,size INTEGER,head TEXT,PRIMARY KEY(scope,epoch))""",
    """CREATE TABLE IF NOT EXISTS v3_fences(delivery TEXT PRIMARY KEY,generation INTEGER)""",
    """CREATE TABLE IF NOT EXISTS v3_models(campaign TEXT PRIMARY KEY,body TEXT)""",
)


def publish(db, topic, subject, **body):
    db.execute(
        "INSERT INTO v3_outbox(topic,subject,body) VALUES(?,?,?)",
        (topic, subject, encode(body)),
    )


def continuous(db, campaign):
    prior = db.execute(
        "SELECT wall,steady FROM v3_watch WHERE campaign=?", (campaign,)
    ).fetchone()
    if not prior:
        return True
    elapsed = time.monotonic() - prior["steady"]
    return elapsed >= 0 and abs(time.time() - prior["wall"] - elapsed) <= 2


def drain(host, limit=128):
    """Publish to a local immutable feed. A crash before cursor advance reuses the same IDs."""
    if host.readonly:
        raise PermissionError("offline host")
    root = host.root / "feed"
    if root.is_symlink():
        raise ValueError("invalid feed directory")
    root.mkdir(exist_ok=True)
    with host.registry.transaction(True) as db:
        rows = db.execute(
            """SELECT * FROM v3_outbox WHERE seq>COALESCE(
           (SELECT seq FROM v3_cursor WHERE name='feed'),0) ORDER BY seq LIMIT ?""",
            (limit,),
        ).fetchall()
        for row in rows:
            path = root / f"{row['seq']:020d}.json"
            data = encode(dict(row, body=json.loads(row["body"])))
            if path.exists():
                if path.read_text(encoding="ascii") != data:
                    raise ValueError("feed conflict")
            else:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(data, encoding="ascii")
                tmp.replace(path)
        if rows:
            db.execute(
                "INSERT OR REPLACE INTO v3_cursor VALUES('feed',?)", (rows[-1]["seq"],)
            )
    return len(rows)


def acknowledge(root, receipt):
    for _ in range(2):
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    str(Path(__file__).with_name("consumer.py")),
                    str(root.absolute()),
                ],
                capture_output=True,
                timeout=3,
                check=True,
            )
            return result.stdout.strip() == receipt.encode("ascii")
        except (OSError, subprocess.SubprocessError):
            continue
    return False


def dispatch(host, key, *, allow_stale=False):
    from .deliveries import lookup
    from ..blackbox.index_recovery import expected

    with host.registry.transaction() as db:
        job = lookup(db, key)
        generation = db.execute(
            "SELECT generation FROM routes WHERE scope=?", (job["scope"],)
        ).fetchone()
        result = dict(
            id=key,
            generation=generation[0] if generation else None,
            status="unavailable",
        )
        if not job["head"] or job["state"] == "quarantined":
            return result
        children = db.execute(
            "SELECT * FROM effects WHERE delivery=?", (key,)
        ).fetchall()
        try:
            rows = expected(host.directory(key), job, children)
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            return result
        if job["receipt"] == digest(rows) and acknowledge(
            host.directory(key), job["receipt"]
        ):
            result.update(status="current", rows=rows[1:-1])
        elif allow_stale:
            result.update(status="stale", cutoff=job["head"], rows=rows[1:-1])
        return result


def expired(db, job):
    now = time.time()
    anchor = db.execute(
        "SELECT wall,steady FROM v3_clocks WHERE delivery=?", (job["id"],)
    ).fetchone()
    if not job["created"] <= now < job["deadline"]:
        return True
    if anchor:
        elapsed = time.monotonic() - anchor["steady"]
        return elapsed < 0 or elapsed >= 30 or abs(now - anchor["wall"] - elapsed) > 2
    return False


def metrics(host):
    with host.registry.transaction() as db:
        return [
            dict(row)
            for row in db.execute("""SELECT d.scope,d.origin,d.state,count(*) AS deliveries,
          sum(d.attempts) AS attempts,sum(d.receipt IS NOT NULL) AS confirmed,
          sum(COALESCE(c.elapsed,0)) AS seconds,
          sum((SELECT COUNT(*) FROM v3_offers o WHERE o.delivery=d.id)-1) AS redeliveries
          FROM deliveries d LEFT JOIN (SELECT delivery,sum(elapsed) elapsed FROM v3_costs GROUP BY delivery) c
          ON c.delivery=d.id GROUP BY d.scope,d.origin,d.state ORDER BY 1,2,3""")
        ]
