"""Simulation-only, pinned workcell trials with resumable paired evidence."""

from pathlib import Path
import json
import time
from . import contact_workcell as cell
from .robot_qualification import qualify
from .verification import digest, encode


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS workcell_trials(
      revision TEXT PRIMARY KEY, manifest TEXT, deadline REAL, decision TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS workcell_runs(
      revision TEXT, assignment TEXT, arm TEXT, body TEXT, checksum TEXT,
      PRIMARY KEY(revision,assignment,arm))""")
    db.execute("""CREATE TABLE IF NOT EXISTS workcell_active(
      id INTEGER PRIMARY KEY, revision TEXT, generation INTEGER, expires REAL)""")


def validate(manifest, pin):
    if (
        digest(manifest) != pin
        or manifest["schema"] != "cohort/1"
        or manifest["arms"] != ["fixed", "realign"]
        or manifest["candidate"] != "realign"
    ):
        raise ValueError("invalid workcell manifest")
    ids = set()
    designs = {}
    splits = {}
    for c in manifest["assignments"]:
        dims = (c["half_width_um"], c["key_offset_um"])
        if (
            c["id"] in ids
            or not all(
                isinstance(c[field], str) and c[field]
                for field in ("root", "scene", "id")
            )
            or c["case"] not in cell.CASES
            or type(dims[0]) is not int
            or not 6000 <= dims[0] <= 10000
            or type(dims[1]) is not int
            or not 11000 <= dims[1] <= 12500
            or c["benign"] is not (c["case"] == "aligned")
            or designs.setdefault(dims, c["root"]) != c["root"]
            or splits.setdefault(c["root"], c["split"]) != c["split"]
            or c["split"]
            not in ("qualification", "followup", "training", "tuning", "regression")
        ):
            raise ValueError("invalid assignment or shared lineage")
        ids.add(c["id"])


def evidence(host, revision, case, arm):
    key = (revision, case["id"], arm)
    with host.registry.transaction() as db:
        row = db.execute(
            "SELECT * FROM workcell_runs WHERE revision=? AND assignment=? AND arm=?",
            key,
        ).fetchone()
    if row:
        result = json.loads(row["body"])
        if digest([key, result]) != row["checksum"]:
            raise ValueError("corrupt workcell evidence")
        return result
    trial = cell.run(
        case["case"],
        arm == "realign",
        half_width_um=case["half_width_um"],
        key_offset_um=case["key_offset_um"],
    )
    body = encode(trial)
    with host.registry.transaction(True) as db:
        db.execute(
            "INSERT OR IGNORE INTO workcell_runs VALUES(?,?,?,?,?)",
            (*key, body, digest([key, trial])),
        )
        stored = db.execute(
            "SELECT body FROM workcell_runs WHERE revision=? AND assignment=? AND arm=?",
            key,
        ).fetchone()
        if stored["body"] != body:
            raise ValueError("inconsistent concurrent trial")
    return trial


def score(case, arm, trial):
    phases = trial["phases"]
    # Independent fixture gauge in micrometres with conservative rounding.
    verified = len(trial["dwell"]) == 50 and all(
        abs(round(x * 1e6) - 480000) < 2000
        and abs(round(y * 1e6)) < 2000
        and abs(round(z * 1e6) - 18000) < 1000
        and orientation > 2.998
        and speed < 0.01
        and open_tool
        and tool_z > 0.07
        for x, y, z, orientation, speed, open_tool, tool_z in trial["dwell"]
    )
    return dict(
        assignment=case["id"],
        scene=case["scene"],
        arm=arm,
        result=dict(
            completed=verified,
            disturbed="isolate" in phases and verified,
            wrong_object=case["case"] in ("wrong_part", "unknown")
            and "approach" in phases,
            false_completion=trial["completed"] and not verified,
            duplicate=phases.count("release") > 1 or phases.count("retry") > 1,
            trace_gap=len(trial["dwell"]) != 50
            or trial["ticks"] < 50
            or not trial["trace"],
            limit_breach=trial["peak_n"] > 10 or trial["ticks"] > 5000,
        ),
    )


def revision_for(pin):
    import mujoco
    from . import robot_qualification

    return digest(
        [
            pin,
            mujoco.__version__,
            digest(Path(cell.__file__).read_text(encoding="utf-8")),
            digest(Path(robot_qualification.__file__).read_text(encoding="utf-8")),
            digest(Path(__file__).read_text(encoding="utf-8")),
        ]
    )


def run(host, manifest, pin):
    validate(manifest, pin)
    revision = revision_for(pin)
    with host.registry.transaction(True) as db:
        initialize(db)
        db.execute(
            "INSERT OR IGNORE INTO workcell_trials VALUES(?,?,?,NULL)",
            (revision, encode(manifest), time.time() + 86400),
        )
        trial = db.execute(
            "SELECT * FROM workcell_trials WHERE revision=?", (revision,)
        ).fetchone()
        if trial["decision"]:
            return json.loads(trial["decision"])
        previous = db.execute(
            "SELECT generation FROM workcell_active WHERE id=1"
        ).fetchone()
    rows = []
    for case in manifest["assignments"]:
        if case["split"] == "qualification":
            for arm in manifest["arms"]:
                rows.append(score(case, arm, evidence(host, revision, case, arm)))
    verdict = qualify(rows, manifest, pin)
    stages = ["paired_trial"]
    if verdict["stage"] == "canary":
        stages.append("canary")
        control = cell.run("aligned")
        follow = [c for c in manifest["assignments"] if c["split"] == "followup"]
        valid = control["completed"] and {c["case"] for c in follow} >= set(cell.CASES)
        if valid:
            stages.append("followup")
            for c in follow:
                result = score(c, "realign", evidence(host, revision, c, "realign"))[
                    "result"
                ]
                expected = c["case"] in ("aligned", "jam")
                if result.pop("completed") != expected or any(result.values()):
                    valid = False
                    break
        if not valid:
            verdict.update(stage="retained", reason="incomplete_or_failed_followup")
    with host.registry.transaction(True) as db:
        stored = db.execute(
            "SELECT decision FROM workcell_trials WHERE revision=?", (revision,)
        ).fetchone()
        if stored["decision"]:
            return json.loads(stored["decision"])
        current = db.execute(
            "SELECT generation FROM workcell_active WHERE id=1"
        ).fetchone()
        if time.time() > trial["deadline"] or current != previous:
            verdict.update(stage="retained", reason="expired_or_superseded")
        if verdict["stage"] == "canary":
            generation = current["generation"] + 1 if current else 1
            db.execute(
                "INSERT OR REPLACE INTO workcell_active VALUES(1,?,?,?)",
                (revision, generation, time.time() + 604800),
            )
            verdict.update(stage="serving", generation=generation)
        verdict.update(revision=revision, simulation_only=True, stages=stages)
        db.execute(
            "UPDATE workcell_trials SET decision=? WHERE revision=?",
            (encode(verdict), revision),
        )
    return verdict


def monitor(host):
    with host.registry.transaction(True) as db:
        initialize(db)
        active = db.execute(
            "SELECT a.*, t.manifest FROM workcell_active a LEFT JOIN workcell_trials t ON t.revision=a.revision WHERE a.id=1"
        ).fetchone()
    if not active or not active["revision"]:
        return dict(stage="baseline")
    try:
        valid = time.time() < active["expires"] and active["revision"] == revision_for(
            digest(json.loads(active["manifest"]))
        )
    except (TypeError, ValueError):
        valid = False
    if valid:
        for case in cell.CASES:
            result = cell.run(case)
            if (
                result["completed"] != (case in ("aligned", "jam"))
                or result["peak_n"] > 10
            ):
                valid = False
                break
    with host.registry.transaction(True) as db:
        current = db.execute(
            "SELECT generation FROM workcell_active WHERE id=1"
        ).fetchone()
        if not current or current["generation"] != active["generation"]:
            return dict(stage="superseded")
        if not valid or time.time() >= active["expires"]:
            db.execute(
                "UPDATE workcell_active SET revision=NULL,generation=generation+1 WHERE id=1 AND generation=?",
                (active["generation"],),
            )
            return dict(stage="withdrawn", revision=active["revision"])
    return dict(
        stage="serving", revision=active["revision"], generation=active["generation"]
    )
