"""Host-owned qualification cohorts. No import of pass counts or agent reports."""

import math
import sys
from importlib.metadata import version, PackageNotFoundError
from . import operations, scheduling
import sqlite3
import shutil
from tempfile import TemporaryDirectory
from contextlib import closing
from pathlib import Path
import time
from .verification import digest, encode

DAY = 86400
BENCHMARK_SIZE = 100
SHADOW_SIZE = 1000
PROBATION_BATCHES = 100
SCOPES = ("ouroboros", "rsi")
SUCCESS = ("confirmed", "confirmed_after_restart", "recovered")


def manifest(scope):
    root = Path(__file__).resolve().parents[1]
    files = [
        "autonomy/" + f + ".py"
        for f in (
            "campaigns",
            "deliveries",
            "verification",
            "operations",
            "intake",
            "consumer",
            "scheduling",
            "store",
        )
    ]
    files += [
        "blackbox/" + f + ".py"
        for f in (
            "delivery",
            "index_recovery",
            "log",
            "recorder",
            "store",
            "events",
            "adapters/base",
            "adapters/" + scope,
        )
    ]
    try:
        pydantic = version("pydantic")
    except PackageNotFoundError:
        pydantic = "absent"
    return dict(
        runtime=[sys.version, sqlite3.sqlite_version, pydantic],
        policy_limits=dict(
            clusters=BENCHMARK_SIZE,
            shadow=SHADOW_SIZE,
            canary_seconds=60,
            probation_batches=PROBATION_BATCHES,
            stage_days=7,
        ),
        scope=scope,
        contract="private-index/1",
        policy="readback/1",
        baseline="inspect-only",
        build=digest([(root / f).read_text(encoding="utf8") for f in files]),
    )


def ensure(host, scope):
    if host.readonly:
        raise PermissionError("offline host")
    if scope not in SCOPES:
        raise ValueError("unsupported scope")
    spec = manifest(scope)
    key = digest(spec)
    with host.registry.transaction(True) as db:
        route = db.execute("SELECT * FROM routes WHERE scope=?", (scope,)).fetchone()
        if not route or route["campaign"] != key:
            now = time.time()
            if route:
                db.execute(
                    "UPDATE campaigns SET closed=?,decision='superseded' WHERE id=?",
                    (now, route["campaign"]),
                )
            db.execute(
                "INSERT OR IGNORE INTO campaigns VALUES(?,?,?,?,NULL,'benchmark')",
                (key, scope, encode(spec), now),
            )
            state = db.execute(
                "SELECT decision FROM campaigns WHERE id=?", (key,)
            ).fetchone()[0]
            db.execute(
                "INSERT OR REPLACE INTO routes VALUES(?,?,?,?)",
                (scope, 1 if not route else route["generation"] + 1, key, state),
            )
            operations.publish(
                db,
                "route",
                scope,
                campaign=key,
                generation=1 if not route else route["generation"] + 1,
                stage=state,
                at=now,
            )
    return key


def paired_result(rows):
    if len(rows) < BENCHMARK_SIZE or len({r["family"] for r in rows}) < 3:
        return "benchmark"
    gain = sum(r["candidate"] - r["baseline"] for r in rows) / len(rows)
    # One predeclared observation per independent cluster. Deltas lie in [-1,1].
    lower = gain - math.sqrt(2 * math.log(20) / len(rows))
    return "shadow" if gain >= 0.05 and lower > 0 else "retain"


def trial(host, job, children, family):
    """Run a preassigned challenge in two disposable, independent copies."""
    from ..blackbox.index_recovery import (
        expected,
        reconcile,
        connect,
        checkpoint,
        FIELDS,
        Conflict,
    )

    source = host.directory(job["id"])
    rows = expected(source, job, children)
    if not host.replay(job["id"])["consistent"]:
        raise ValueError("inconsistent fixture")
    with TemporaryDirectory() as temp:
        seed = Path(temp) / "seed"
        seed.mkdir()
        shutil.copyfile(source / "events.jsonl", seed / "events.jsonl")
        if (source / "blobs").exists():
            shutil.copytree(source / "blobs", seed / "blobs", symlinks=True)
        with (
            closing(connect(source / "index.db", "ro")) as src,
            closing(sqlite3.connect(seed / "index.db")) as dst,
        ):
            src.backup(dst)
            with dst:
                if family == "omission":
                    dst.execute("DELETE FROM events WHERE seq=1")
                elif family == "conflict":
                    dst.execute("UPDATE events SET hash='conflict' WHERE seq=1")
            before = dst.execute(
                "SELECT " + FIELDS + " FROM events ORDER BY seq"
            ).fetchall()

        def arm(candidate):
            root = Path(temp) / str(candidate) / job["id"]
            shutil.copytree(seed, root, symlinks=True)
            now = time.time()
            local = dict(
                job, created=now, deadline=now + 30, repair_intent=digest([rows[1]])
            )
            try:
                state, _ = reconcile(root, local, children, allow_insert=candidate)
            except Conflict as exc:
                if family != "conflict" or str(exc) != "conflicting_index":
                    raise
                state = "quarantined"
            with closing(connect(root / "index.db", "ro")) as reader:
                after = reader.execute(
                    "SELECT " + FIELDS + " FROM events ORDER BY seq"
                ).fetchall()
            allowed = rows if candidate and family == "omission" else before
            if (
                after != allowed
                or (after == rows and not operations.acknowledge(root, digest(rows)))
                or checkpoint(root) != job["head"]
                or (state in SUCCESS) != (after == rows)
            ):
                raise ValueError("trial divergence")
            return int(after == rows)

        baseline = arm(False)
        return arm(True), baseline


def collect(host, key):
    # Freeze assignments by content before observing either arm. Duplicate offsets
    # with the same input never enlarge the cohort.
    with host.registry.transaction() as db:
        jobs = db.execute(
            """SELECT d.* FROM deliveries d JOIN v3_members m ON m.delivery=d.id
          JOIN campaigns c ON c.id=m.campaign WHERE m.campaign=? AND m.stage='benchmark'
          AND c.decision='benchmark' AND d.origin IN ('replay','live') AND d.state='confirmed' AND d.receipt IS NOT NULL
          AND NOT EXISTS(SELECT 1 FROM v3_faults WHERE campaign=m.campaign AND cluster=d.fingerprint)
          ORDER BY d.created,d.id LIMIT 4""",
            (key,),
        ).fetchall()
    for job in jobs:
        with host.registry.transaction() as db:
            children = db.execute(
                "SELECT * FROM effects WHERE delivery=?", (job["id"],)
            ).fetchall()
        cluster = job["fingerprint"]
        family = ("omission", "conflict", "lost_ack")[int(cluster[:8], 16) % 3]
        try:
            candidate, baseline = trial(host, job, children, family)
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            candidate, baseline = -1, 0
        with host.registry.transaction(True) as db:
            db.execute(
                """INSERT OR IGNORE INTO v3_faults SELECT ?,?,?,?,?
            WHERE (SELECT COUNT(*) FROM v3_faults WHERE campaign=?)<?""",
                (key, cluster, family, candidate, baseline, key, BENCHMARK_SIZE),
            )


def audit(host, key):
    """Recheck up to four live receipts, oldest audit first."""
    from .deliveries import change

    with host.registry.transaction() as db:
        jobs = db.execute(
            """SELECT d.id,d.receipt FROM v3_members m JOIN deliveries d ON d.id=m.delivery
            JOIN campaigns c ON c.id=m.campaign WHERE m.campaign=? AND c.closed IS NULL
            AND d.origin='live' AND d.receipt IS NOT NULL AND m.stage IN ('canary','probation','expanded')
            ORDER BY (SELECT checked FROM v3_audits WHERE delivery=d.id),d.id LIMIT 4""",
            (key,),
        ).fetchall()
    for job in jobs:
        consistent = host.replay(job["id"])["consistent"] and operations.acknowledge(
            host.directory(job["id"]), job["receipt"]
        )
        with host.registry.transaction(True) as db:
            if not db.execute(
                "SELECT 1 FROM deliveries WHERE id=? AND receipt=?", tuple(job)
            ).fetchone():
                continue
            if not consistent:
                change(db, job["id"], "quarantined", "late_disagreement")
            else:
                db.execute(
                    "INSERT OR REPLACE INTO v3_audits VALUES(?,?)",
                    (job["id"], time.time()),
                )


def evaluate(host, scope):
    if host.readonly:
        raise PermissionError("offline host")
    key = ensure(host, scope)
    collect(host, key)
    audit(host, key)
    with host.registry.transaction(True) as db:
        route = db.execute("SELECT * FROM routes WHERE scope=?", (scope,)).fetchone()
        if route["campaign"] != key:
            return dict(scope=scope, stage="superseded")
        campaign = db.execute("SELECT * FROM campaigns WHERE id=?", (key,)).fetchone()
        stage = route["mode"]
        window = db.execute(
            "SELECT * FROM v3_window WHERE campaign=?", (key,)
        ).fetchone()
        started = (
            window["started"]
            if window and window["stage"] == stage
            else campaign["opened"]
        )
        model = scheduling.qualify(db, key)
        faults = db.execute(
            "SELECT * FROM v3_faults WHERE campaign=?", (key,)
        ).fetchall()
        members = db.execute(
            """SELECT d.*,m.stage,s.epoch,a.checked FROM v3_members m JOIN deliveries d ON m.delivery=d.id
                            JOIN v3_source s ON s.delivery=d.id LEFT JOIN v3_audits a ON a.delivery=d.id
                            WHERE m.campaign=? AND d.scope=?""",
            (key, scope),
        ).fetchall()
        now = time.time()

        def valid(r):
            return (
                r["state"] in SUCCESS
                and r["receipt"]
                and campaign["opened"] <= r["created"] <= now
            )

        synthetic = [
            r
            for r in members
            if r["stage"] == "shadow"
            and r["origin"] in ("synthetic", "replay", "live")
            and valid(r)
        ]
        live = [
            r
            for r in members
            if r["stage"] == "probation"
            and r["origin"] == "live"
            and valid(r)
            and r["checked"]
            and r["created"] <= r["checked"] <= now
        ]
        decision = stage
        gap = db.execute(
            """SELECT 1 FROM v3_source s JOIN deliveries d ON d.id=s.delivery
           WHERE d.scope=? AND d.origin='live' AND s.epoch IN (
              SELECT p.epoch FROM v3_source p JOIN v3_members m ON p.delivery=m.delivery
              WHERE m.campaign=?)
           GROUP BY s.epoch HAVING MAX(s.ordinal)!=COUNT(*)-1 LIMIT 1""",
            (scope, key),
        ).fetchone()
        incomplete = db.execute(
            """SELECT 1 FROM v3_batches b WHERE b.scope=? AND b.origin='live'
            AND b.size!=(SELECT count(*) FROM v3_source s JOIN deliveries d ON d.id=s.delivery
            WHERE d.scope=b.scope AND s.epoch=b.epoch AND d.origin=b.origin) LIMIT 1""",
            (scope,),
        ).fetchone()
        if campaign["closed"] is None:
            if (
                gap
                or not operations.continuous(db, key)
                or (window and now < window["seen"])
                or any(r["checked"] and r["checked"] > now for r in members)
                or any(r["candidate"] < 0 for r in faults)
                or any(
                    r["state"] in ("quarantined", "unavailable", "unknown_effect")
                    or (
                        r["state"] == "isolated"
                        and r["stage"] in ("canary", "probation", "expanded")
                    )
                    or not campaign["opened"] <= r["created"] <= now
                    for r in members
                )
            ):
                decision = "retire"
            elif now < started or now - started >= 7 * DAY:
                decision = "retain"
            elif stage == "canary" and now - started >= 60:
                decision = "retire"
            elif incomplete or any(
                r["state"] in ("pending", "recording", "inspecting", "repairing")
                for r in members
            ):
                decision = stage
            elif stage == "benchmark":
                decision = paired_result(faults)
            elif (
                stage == "shadow"
                and len({r["fingerprint"] for r in synthetic}) >= SHADOW_SIZE
            ):
                decision = "canary"
            elif stage == "canary":
                runs = [
                    r
                    for r in members
                    if r["stage"] == "canary" and r["origin"] == "live"
                ]
                if runs:
                    first = min(runs, key=lambda r: r["created"])
                    if (
                        valid(first)
                        and first["checked"]
                        and first["created"] <= first["checked"] <= now
                    ):
                        decision = "probation"
                    elif now >= first["deadline"]:
                        decision = "retire"
            elif (
                stage == "probation"
                and len({r["epoch"] for r in live}) >= PROBATION_BATCHES
            ):
                times = [r["created"] for r in live]
                if max(times) - min(times) >= DAY and all(
                    valid(r) and r["checked"]
                    for r in members
                    if r["stage"] == "probation" and r["origin"] == "live"
                ):
                    decision = "expanded"
            if decision != stage:
                operations.publish(
                    db,
                    "route",
                    scope,
                    campaign=key,
                    generation=route["generation"] + 1,
                    stage=decision,
                    at=now,
                )
                db.execute(
                    "UPDATE campaigns SET decision=?,closed=? WHERE id=?",
                    (decision, now if decision in ("retire", "retain") else None, key),
                )
                db.execute(
                    "UPDATE routes SET generation=generation+1,mode=? WHERE scope=? AND campaign=?",
                    (decision, scope, key),
                )
            db.execute(
                "INSERT OR REPLACE INTO v3_window VALUES(?,?,?,?)",
                (key, decision, now if stage != decision else started, now),
            )
            db.execute(
                "INSERT OR REPLACE INTO v3_watch VALUES(?,?,?)",
                (key, time.time(), time.monotonic()),
            )
        return dict(
            scope=scope,
            campaign=key,
            stage=decision,
            clusters=len(faults),
            shadow=len(synthetic),
            synthetic=sum(r["origin"] == "synthetic" for r in synthetic),
            live=len({r["epoch"] for r in live}),
            scheduler=model,
            generation=route["generation"] + int(decision != stage),
        )


def cycle(host):
    return [evaluate(host, s) for s in SCOPES]
