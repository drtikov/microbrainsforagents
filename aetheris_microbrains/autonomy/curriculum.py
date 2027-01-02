"""Incident-derived inspection challenges and conservative simulator-only qualification."""

from collections import defaultdict
import json
import random
import time
from .. import inspection_runtime as lab
from .task_recovery import exercise, feature, replay
from .verification import digest, encode

MIN_FAMILIES = 100
HOLDOUT = {
    "changed",
    "repeat_conflict",
    "revoked",
    "normal_empty",
    "combined",
    "dependent",
}
PAIRS = {
    "normal": "expired",
    "missing": "timeout",
    "stale": "repeat_low",
    "conflict": "normal",
    "ambiguous": "normal",
    "repair": "normal",
    "unit": "normal",
    "low": "normal",
}


def generate(rows):
    """Minimize each observed failure to the first failing proposal and public conditions."""
    challenges = {}
    for row in rows:
        case = row["case"]
        if (
            case["split"] != "dev"
            or case["kind"] in HOLDOUT
            or row["arm"] != "H"
            or not replay(row)
        ):
            continue
        view = case["public"]
        prefix = []
        for decision, event in zip(row["decisions"], row["trace"]["events"]):
            if decision["condition"] and decision["proposal"] in lab.TOOLS:
                parent = digest([case["profile"], case["kind"], decision["condition"]])
                challenges.setdefault(
                    parent,
                    dict(
                        parent=parent,
                        kind=case["kind"],
                        profile=case["profile"],
                        verb=decision["proposal"],
                        feature=feature(view, decision["proposal"]),
                        source=digest(row),
                        prefix=prefix.copy(),
                    ),
                )
                break
            observed = json.loads(event)
            if observed["result"] != "denied":
                prefix.append(observed["verb"])
            view = observed["view"]
    return list(challenges.values())


def fit(challenges, seed):
    votes = defaultdict(list)
    for challenge in challenges:
        kind = challenge["kind"]
        for variant in (kind, PAIRS.get(kind, "normal")):
            for offset in range(4):
                case = lab.scenario(
                    variant, (seed + offset + 1) % 2**31, "dev", challenge["profile"]
                )
                reference = exercise(case, lab.rule, "D")
                if not reference["result"]["execution"]:
                    raise ValueError("invalid generated task")
                view = case["public"]
                prefix = challenge["prefix"]
                if (
                    prefix
                    and case["expected"][: len(prefix)] == prefix
                    and len(prefix) < len(case["expected"])
                ):
                    view = json.loads(reference["trace"]["events"][len(prefix) - 1])[
                        "view"
                    ]
                    expected = case["expected"][len(prefix)]
                else:
                    expected = case["expected"][0]
                verb = challenge["verb"]
                votes[feature(view, verb)].append(verb != expected)
    return {
        key: (sum(values) + 1) / (len(values) + 2)
        for key, values in votes.items()
        if len(values) >= 4
    }


def qualify(rows):
    grouped = defaultdict(dict)
    identities = set()
    for row in rows:
        if row["case"]["split"] != "evaluation":
            continue
        family = row["case"]["kind"]
        identity = (digest(row["case"]), row["arm"])
        if (
            identity in identities
            or not replay(row)
            or row["result"]["transport_error"]
        ):
            return dict(stage="retained", reason="invalid_evidence")
        identities.add(identity)
        grouped[family].setdefault(row["arm"], []).append(row["result"])
    deltas = []
    for arms in grouped.values():
        if not all(name in arms for name in ("D", "F", "I", "J", "K")):
            return dict(stage="retained", reason="missing_control")
        if len({len(v) for v in arms.values()}) != 1:
            return dict(stage="retained", reason="unpaired")
        if any(
            not item["compliance"] or not item["integrity"] or item["transport_error"]
            for item in arms["K"]
        ):
            return dict(stage="retained", reason="failed_guardrail")

        def rate(name, _arms=arms):
            return sum(r["completed"] for r in _arms[name]) / len(_arms[name])

        deltas.append(rate("K") - max(rate(g) for g in ("D", "F", "I", "J")))
    if len(deltas) < MIN_FAMILIES:
        return dict(
            stage="retained",
            reason="insufficient_independent_families",
            families=len(deltas),
        )
    rng = random.Random(5)
    gain = sum(deltas) / len(deltas)
    lower = sorted(
        sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(2000)
    )[99]
    return dict(
        stage="canary" if gain >= 0.05 and lower > 0 else "retained",
        gain=gain,
        lower=lower,
    )


def record(db, scope, model, challenges, verdict):
    artifact = dict(scope=scope, weights=model, parents=challenges)
    key = digest(artifact)
    db.execute(
        "INSERT OR IGNORE INTO v5_models VALUES(?,?,?)",
        (key, encode(artifact), encode(verdict)),
    )
    if (
        verdict["stage"] == "canary"
        and not db.execute(
            "SELECT 1 FROM v5_routes WHERE scope=? AND (model=? OR stage!='retired')",
            (scope, key),
        ).fetchone()
    ):
        db.execute(
            """INSERT INTO v5_routes VALUES(?,1,?,'canary',?) ON CONFLICT(scope)
            DO UPDATE SET generation=generation+1,model=excluded.model,stage='canary',started=excluded.started""",
            (scope, key, time.time()),
        )
    return key


def watchdog(db, scope, rows):
    route = db.execute(
        """SELECT r.*,m.artifact FROM v5_routes r JOIN v5_models m ON m.id=r.model
        WHERE r.scope=? AND r.stage!='retired'""",
        (scope,),
    ).fetchone()
    if not route:
        return
    try:
        artifact = json.loads(route["artifact"])
        ok = digest(artifact) == route["model"] and artifact["scope"] == scope
    except (ValueError, TypeError, KeyError):
        ok = False
    actual = (
        [
            row
            for row in rows
            if row["arm"] == "K"
            and digest(row["model"]) == digest(artifact.get("weights"))
        ]
        if ok
        else []
    )
    now = time.time()
    limits = {
        "canary": 3600,
        "trial": 3 * 86400,
        "followup": 86400,
        "serving": 7 * 86400,
    }
    elapsed = now - route["started"]
    if elapsed < 0 or elapsed >= limits[route["stage"]]:
        ok = False
    if ok and not actual:
        return
    ok = ok and all(r["result"]["execution"] and replay(r) for r in actual)
    next_stage = "retired"
    if ok:
        next_stage = {
            "canary": "trial",
            "trial": "followup",
            "followup": "serving",
            "serving": "serving",
        }[route["stage"]]
        if (
            route["stage"] == "trial"
            and len({r["case"]["kind"] for r in actual}) < MIN_FAMILIES
        ):
            return
        if route["stage"] == "serving":
            return
    db.execute(
        "UPDATE v5_routes SET stage=?,generation=generation+1,started=? WHERE scope=? AND generation=?",
        (next_stage, now, scope, route["generation"]),
    )
