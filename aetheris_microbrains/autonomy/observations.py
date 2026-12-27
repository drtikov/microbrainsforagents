"""One durable decision per drained batch. Never reuse a delivery for training."""

import json
import time
from .verification import digest, encode
from . import operations

TABLES = (
    """CREATE TABLE IF NOT EXISTS v4_episodes(id TEXT PRIMARY KEY, scope TEXT, campaign TEXT, started REAL, snapshot TEXT, experiment TEXT, stage TEXT, arm TEXT, swap INTEGER, actual TEXT, result TEXT)""",
    """CREATE TABLE IF NOT EXISTS v4_members(delivery TEXT PRIMARY KEY,episode TEXT,cluster TEXT)""",
    """CREATE INDEX IF NOT EXISTS v4_by_episode ON v4_members(episode)""",
    """CREATE INDEX IF NOT EXISTS v4_by_cluster ON v4_members(cluster)""",
    """CREATE INDEX IF NOT EXISTS v4_by_trial ON v4_episodes(experiment,stage)""",
    """CREATE TABLE IF NOT EXISTS v4_trials(id TEXT PRIMARY KEY,scope TEXT,campaign TEXT,stage TEXT,started REAL,until_at REAL,artifact TEXT,report TEXT,cutoff REAL)""",
    """CREATE TABLE IF NOT EXISTS v4_routes(scope TEXT PRIMARY KEY,generation INTEGER,experiment TEXT)""",
    """CREATE TABLE IF NOT EXISTS v4_events(seq INTEGER PRIMARY KEY,experiment TEXT,stage TEXT,at REAL,reason TEXT)""",
    """CREATE TABLE IF NOT EXISTS v4_corrections(delivery TEXT PRIMARY KEY,at REAL,reason TEXT)""",
    """CREATE TRIGGER IF NOT EXISTS v4_revoke AFTER UPDATE OF receipt ON deliveries
WHEN OLD.receipt IS NOT NULL AND NEW.receipt IS NULL AND EXISTS(
SELECT 1 FROM v4_members WHERE delivery=NEW.id)
BEGIN
INSERT OR IGNORE INTO v4_corrections VALUES(NEW.id,(julianday('now')-2440587.5)*86400,NEW.reason);
END""",
)


def initialize(host):
    if host.readonly:
        raise PermissionError("offline host")
    with host.registry.transaction(True) as db:
        for stmt in TABLES:
            db.execute(stmt)


def snapshot(db, keys):
    if len(keys) < 2:
        return None
    rows = db.execute("""SELECT d.*,s.epoch,(SELECT count(*) FROM effects e WHERE e.delivery=d.id) width
        FROM deliveries d JOIN v3_source s ON s.delivery=d.id
        WHERE state IN ('pending','recording','inspecting','repairing') LIMIT 33""").fetchall()
    if len(rows) != len(keys) or len({r["scope"] for r in rows}) != 1:
        return None
    by_id = {r["id"]: r for r in rows}
    now = time.time()
    jobs = []
    for key in keys:
        r = by_id.get(key)
        if (
            not r
            or r["origin"] != "live"
            or r["state"] != "pending"
            or r["attempts"]
            or not 0 <= now - r["created"] < 5
        ):
            return None
        jobs.append(
            dict(
                id=key,
                width=r["width"],
                age=now - r["created"],
                cluster=digest([r["scope"], r["epoch"]]),
            )
        )
    return rows[0]["scope"], now, jobs


def finish(host, key, actual):
    with host.registry.transaction(True) as db:
        ep = db.execute("SELECT * FROM v4_episodes WHERE id=?", (key,)).fetchone()
        jobs = json.loads(ep["snapshot"])
        observed = []
        for j in jobs:
            row = db.execute(
                """SELECT d.receipt,d.created,d.attempts,c.elapsed,
              (SELECT MIN(seq) FROM observations WHERE delivery=d.id AND stage='inspecting') first_seq,
              (SELECT MIN(at) FROM observations WHERE delivery=d.id AND stage IN
              ('confirmed','confirmed_after_restart','recovered')) ack
              FROM deliveries d LEFT JOIN v3_costs c ON c.delivery=d.id AND c.attempt=1
              WHERE d.id=?""",
                (j["id"],),
            ).fetchone()
            if (
                not row["receipt"]
                or row["attempts"] != 1
                or not row["elapsed"]
                or not row["ack"]
                or row["ack"] < ep["started"]
                or not row["first_seq"]
            ):
                break
            latency = row["ack"] - row["created"]
            observed.append(
                dict(
                    **j,
                    sequence=row["first_seq"],
                    service=row["elapsed"],
                    latency=latency,
                    late=int(latency >= 5),
                )
            )
        overlap = db.execute(
            "SELECT 1 FROM deliveries WHERE created>? LIMIT 1", (ep["started"],)
        ).fetchone()
        dispatched = [j["id"] for j in sorted(observed, key=lambda j: j["sequence"])]
        valid = dispatched == actual and len(observed) == len(jobs) and not overlap
        db.execute(
            "UPDATE v4_episodes SET actual=?,result=? WHERE id=?",
            (encode(dispatched), encode(observed if valid else []), key),
        )
        operations.publish(db, "episode", key, complete=valid, at=time.time())


def replay(host, key):
    with host.registry.transaction() as db:
        ep = db.execute("SELECT * FROM v4_episodes WHERE id=?", (key,)).fetchone()
        if not ep:
            raise ValueError("unknown decision")
        jobs = json.loads(ep["snapshot"])
        order = [j["id"] for j in jobs]
        if ep["arm"] == "candidate" and ep["swap"] is not None:
            i = ep["swap"]
            order[i], order[i + 1] = order[i + 1], order[i]
        ok = bool(
            ep["result"]
            and json.loads(ep["result"])
            and json.loads(ep["actual"]) == order
        )
        ok = (
            ok
            and not db.execute(
                """SELECT 1 FROM v4_members m JOIN deliveries d ON m.delivery=d.id
           WHERE episode=? AND receipt IS NULL""",
                (key,),
            ).fetchone()
        )
        if ep["experiment"] and ep["stage"] != "training":
            from .specialists import model
            from .prevention import propose

            trial = db.execute(
                "SELECT * FROM v4_trials WHERE id=?", (ep["experiment"],)
            ).fetchone()
            candidate = model(trial) if trial else None
            ok = bool(
                ok
                and candidate
                and propose(jobs, candidate, bounded=False) == ep["swap"]
            )
        return dict(
            id=key, stage=ep["stage"], arm=ep["arm"], expected=order, consistent=ok
        )
