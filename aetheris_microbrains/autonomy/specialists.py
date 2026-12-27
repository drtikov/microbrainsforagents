"""Host-owned automatic publication. One experiment per shared worker."""

import json
import time
import subprocess
import sys
from pathlib import Path
from . import operations, experiments, prevention
from .verification import digest, encode
from .campaigns import DAY, SCOPES

MIN_ROWS = 100
MIN_MISSES = 30
SHADOW = 20
WINDOW = {
    "shadow": 7 * DAY,
    "canary": 3600,
    "trial": 3 * DAY,
    "followup": DAY,
    "serving": 7 * DAY,
}


def build():
    return digest(
        [
            Path(__file__).with_name(name + ".py").read_text(encoding="utf8")
            for name in (
                "specialists",
                "experiments",
                "factory",
                "prevention",
                "observations",
                "supervisor_v4",
            )
        ]
    )


def worker(name, payload):
    if name not in ("factory", "experiments"):
        raise ValueError("unsupported worker")
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(Path(__file__).with_name(name + ".py"))],
        input=encode(payload),
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
    )
    return json.loads(result.stdout)


def current(db):
    return db.execute("""SELECT t.*,r.generation FROM v4_routes r JOIN v4_trials t ON r.experiment=t.id
        WHERE stage NOT IN ('retired','retained') LIMIT 1""").fetchone()


def transition(db, t, stage, reason):
    now = time.time()
    changed = db.execute(
        """UPDATE v4_trials SET stage=?,started=?,until_at=? WHERE id=? AND stage=?""",
        (stage, now, now + WINDOW.get(stage, 0), t["id"], t["stage"]),
    )
    if changed.rowcount != 1:
        return
    db.execute(
        "UPDATE v4_routes SET generation=generation+1 WHERE experiment=?", (t["id"],)
    )
    db.execute(
        "INSERT INTO v4_events(experiment,stage,at,reason) VALUES(?,?,?,?)",
        (t["id"], stage, now, reason),
    )
    operations.publish(db, "specialist", t["id"], stage=stage, reason=reason, at=now)


def authority(db, t):
    route = db.execute(
        """SELECT r.mode,w.started,c.closed FROM routes r JOIN campaigns c ON c.id=r.campaign
        JOIN v3_window w ON w.campaign=c.id AND w.stage=r.mode WHERE r.scope=? AND r.campaign=?""",
        (t["scope"], t["campaign"]),
    ).fetchone()
    if (
        not route
        or route["closed"]
        or route["mode"] != "expanded"
        or not operations.continuous(db, t["campaign"])
    ):
        return 0
    return route["started"] + 7 * DAY - time.time()


def model(t):
    try:
        artifact = json.loads(t["artifact"])
        if (
            digest(artifact) == t["id"]
            and artifact["campaign"] == t["campaign"]
            and artifact["build"] == build()
            and prevention.valid(artifact["model"])
        ):
            return artifact["model"]
    except (ValueError, TypeError, KeyError):
        pass
    return None


def opportunity(db, scope):
    route = db.execute(
        "SELECT campaign,mode FROM routes WHERE scope=?", (scope,)
    ).fetchone()
    if not route or route["mode"] in ("retire", "retain", "superseded"):
        return None
    prior = (
        db.execute(
            "SELECT max(cutoff) FROM v4_trials WHERE scope=?", (scope,)
        ).fetchone()[0]
        or 0
    )
    rows = db.execute(
        """SELECT id,started,result FROM v4_episodes WHERE campaign=? AND started>?
        AND stage='observe' AND result IS NOT NULL AND result!='[]' AND NOT EXISTS(
          SELECT 1 FROM v4_members m JOIN v4_corrections c ON m.delivery=c.delivery WHERE m.episode=v4_episodes.id)
        ORDER BY started DESC LIMIT 512""",
        (route["campaign"], prior),
    ).fetchall()
    seen = set()
    selected = []
    for row in rows:
        jobs = json.loads(row["result"])
        groups = {j["cluster"] for j in jobs}
        if groups & seen:
            continue
        seen.update(groups)
        selected.append((row["id"], row["started"], jobs))
    selected.reverse()
    if len(selected) < MIN_ROWS:
        return None
    delayed = [r for r in selected if any(j["late"] for j in r[2])]
    if (
        len(delayed) < 20
        or len({int(r[1] // 3600) for r in delayed}) < 3
        or sum(j["late"] for r in delayed for j in r[2]) < MIN_MISSES
    ):
        return None
    return dict(
        scope=scope,
        campaign=route["campaign"],
        cutoff=selected[-1][1],
        samples=len(selected),
        delayed=len(delayed),
        rows=[r[2] for r in selected],
        ids=[r[0] for r in selected],
    )


def discover(host):
    with host.registry.transaction() as db:
        if (
            current(db)
            or db.execute(
                "SELECT 1 FROM deliveries WHERE state IN ('pending','recording','inspecting','repairing')"
            ).fetchone()
        ):
            return
        options = [item for scope in SCOPES if (item := opportunity(db, scope))]
    if not options:
        return
    item = max(options, key=lambda o: o["delayed"])
    report = worker("factory", item["rows"])
    report["required"] = experiments.required(item["rows"])
    artifact = dict(
        version=1,
        build=build(),
        campaign=item["campaign"],
        scope=item["scope"],
        source=digest(item["rows"]),
        model=report.pop("model"),
        required=report["required"],
    )
    key = digest(artifact)
    if len(encode(artifact)) > 262144:
        return
    with host.registry.transaction(True) as db:
        if (
            current(db)
            or db.execute("SELECT 1 FROM v4_trials WHERE id=?", (key,)).fetchone()
        ):
            return
        if not db.execute(
            "SELECT 1 FROM routes WHERE scope=? AND campaign=?",
            (item["scope"], item["campaign"]),
        ).fetchone():
            return
        db.execute(
            "INSERT INTO v4_trials VALUES(?,?,?,'fitted',?,?,?,?,?)",
            (
                key,
                item["scope"],
                item["campaign"],
                time.time(),
                0,
                encode(artifact),
                encode(report),
                item["cutoff"],
            ),
        )
        db.execute(
            """INSERT INTO v4_routes VALUES(?,0,?) ON CONFLICT(scope)
            DO UPDATE SET experiment=excluded.experiment""",
            (item["scope"], key),
        )
        db.executemany(
            "UPDATE v4_episodes SET experiment=?,stage='training' WHERE id=?",
            ((key, i) for i in item["ids"]),
        )
        transition(
            db, current(db), "shadow" if artifact["model"] else "retained", "replay"
        )


def decide(db, t):
    now = time.time()
    stage = t["stage"]
    if not model(t) or now < t["started"]:
        return "retired", "invalid_artifact_or_clock"
    if not db.execute(
        """SELECT 1 FROM routes WHERE scope=? AND campaign=? AND mode NOT IN ('retire','retain','superseded')""",
        (t["scope"], t["campaign"]),
    ).fetchone():
        return "retired", "campaign_closed"
    if stage != "shadow" and authority(db, t) <= 0:
        return "retired", "authority_expired"
    bad = db.execute(
        """SELECT 1 FROM v4_episodes e JOIN v4_members m ON e.id=m.episode
        JOIN deliveries d ON d.id=m.delivery WHERE e.experiment=? AND
        (d.receipt IS NULL OR e.result='[]' OR e.result IS NULL) LIMIT 1""",
        (t["id"],),
    ).fetchone()
    if (
        bad
        or db.execute(
            """SELECT 1 FROM v4_corrections c JOIN v4_members m ON c.delivery=m.delivery
        JOIN v4_episodes e ON e.id=m.episode WHERE e.experiment=? LIMIT 1""",
            (t["id"],),
        ).fetchone()
    ):
        return "retired", "unverified_outcome"
    if stage == "followup" and now >= t["until_at"]:
        pending = db.execute(
            """SELECT 1 FROM v4_members m JOIN v4_episodes e ON m.episode=e.id
            LEFT JOIN v3_audits a ON m.delivery=a.delivery WHERE e.experiment=? AND e.stage='trial'
            AND (a.checked IS NULL OR a.checked<?) LIMIT 1""",
            (t["id"], t["started"]),
        ).fetchone()
        return (
            ("retained", "missing_followup")
            if pending
            else ("serving", "followup_passed")
        )
    if now >= t["until_at"]:
        return "retained", "expired"
    rows = db.execute(
        "SELECT * FROM v4_episodes WHERE experiment=? AND stage=? ORDER BY started",
        (t["id"], stage),
    ).fetchall()
    if stage == "shadow" and len(rows) >= SHADOW and authority(db, t) >= 4 * DAY + 3600:
        gain = 0
        from .factory import misses

        for row in rows:
            jobs = json.loads(row["result"])
            gain += misses(jobs, None) - misses(jobs, row["swap"])
        if gain > 0:
            return "canary", "shadow_gain"
    if stage == "canary" and any(r["arm"] == "candidate" for r in rows):
        return "trial", "verified_dispatch"
    if stage == "serving":
        arms = {
            name: [json.loads(r["result"]) for r in rows[-512:] if r["arm"] == name]
            for name in ("candidate", "baseline")
        }
        if min(map(len, arms.values())) >= 20:

            def observed(group):
                return sum(j["late"] for row in group for j in row) / sum(
                    map(len, group)
                )

            if observed(arms["candidate"]) > observed(arms["baseline"]):
                return "retired", "late_rate_regression"
    if stage == "trial":
        arms = {
            name: [json.loads(r["result"]) for r in rows if r["arm"] == name]
            for name in ("candidate", "baseline")
        }
        n = json.loads(t["artifact"])["required"]
        if (
            min(map(len, arms.values())) >= n
            and rows[-1]["started"] - rows[0]["started"] >= DAY
        ):
            result = worker("experiments", arms)
            return ("followup" if result["passed"] else "retained"), encode(result)
    return None


def cycle(host):
    with host.registry.transaction(True) as db:
        active = current(db)
        if active:
            verdict = decide(db, active)
            if verdict:
                transition(db, active, *verdict)
    if not active:
        discover(host)
    return status(host)


def status(host, opportunities=False):
    with host.registry.transaction() as db:
        if opportunities:
            return [
                dict(scope=scope, samples=item["samples"], delayed=item["delayed"])
                for scope in SCOPES
                if (item := opportunity(db, scope))
            ]
        results = []
        for row in db.execute("""SELECT id,scope,stage,started,until_at,report,artifact,campaign,
              (SELECT reason FROM v4_events WHERE experiment=t.id ORDER BY seq DESC LIMIT 1) reason
              FROM v4_trials t ORDER BY started DESC LIMIT 20"""):
            candidate = model(row)
            info = dict(row)
            info.pop("artifact")
            info["report"] = json.loads(row["report"])
            info["strategy"] = (
                candidate.get("template", candidate["kind"]) if candidate else None
            )
            results.append(info)
        return results
