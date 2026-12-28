"""Disposable, paired insertion experiments. Pilot roots overlap discovery."""

from ..world.mission_effects import forecast, score
from .robot_qualification import qualify
from .skill_graph import Recovery, execute
from .skill_search import witnesses, synthesize
from .verification import digest


def eligible(journal, study):
    events, _ = journal.read(study)
    if (
        not events
        or events[0]["kind"] != "study"
        or digest(["study", events[0]["data"]]) != study
    ):
        raise ValueError("unbound study")
    if events[-1]["data"].get("stage") != "eligible":
        return None
    revision = events[0]["data"]["bundle"]
    artifacts, _ = journal.read(revision)
    if (
        len(artifacts) != 1
        or artifacts[0]["kind"] != "skill"
        or digest(["skill", artifacts[0]["data"]]) != revision
    ):
        raise ValueError("unknown skill")
    data = artifacts[0]["data"]
    if data["scope"] != "workcell-sim" or synthesize(data["pairs"]) != {
        k: v for k, v in data.items() if k not in ("pairs", "incident", "scope")
    }:
        raise ValueError("incompatible skill")
    return revision, data


def ranked(data, view, remaining):
    prediction = forecast(data["pairs"], view)
    if not prediction or prediction["gain"] <= 0:
        remaining["observations"] -= 1
        return False
    return Recovery(**data["params"]).decide(view, remaining)


def register_study(journal, bundle, cohorts, discovery_roots):
    """Pin all stages before the first score. Each stage needs fresh roots."""
    roots = set(discovery_roots)
    scenes = set()
    if len(cohorts) != 5 or not roots:
        raise ValueError("incomplete study")
    for cohort in cohorts:
        local = set()
        local_scenes = set()
        for case in cohort["assignments"]:
            if (
                case["split"] != "qualification"
                or case["root"] in roots
                or case["scene"] in scenes
            ):
                raise ValueError("reused evidence")
            local.add(case["root"])
            local_scenes.add(case["scene"])
        roots.update(local)
        scenes.update(local_scenes)
    return journal.publish(
        "study", bundle=bundle, cohorts=cohorts, discovery=sorted(discovery_roots)
    )


def advance(journal, study, rows):
    events, head = journal.read(study)
    if (
        not events
        or events[0]["kind"] != "study"
        or digest(["study", events[0]["data"]]) != study
    ):
        raise ValueError("invalid study")
    prior = events[-1]["data"]["stage"] if len(events) > 1 else "candidate"
    if prior in ("withdrawn", "retained") or len(events) > 5:
        raise ValueError("study closed")
    manifest = events[0]["data"]["cohorts"][len(events) - 1]
    decision = release(rows, manifest, digest(manifest), prior)
    journal.append(study, head, "assessment", rows=rows, **decision)
    return decision


def release(rows, manifest, pin, previous="candidate"):
    if manifest.get("arms") != list("ABCDEF") or manifest.get("candidate") != "F":
        raise ValueError("missing controls")
    decision = qualify(rows, manifest, pin)
    if previous != "candidate":
        following = {
            "canary": "trial",
            "trial": "followup",
            "followup": "eligible",
            "eligible": "eligible",
        }
        decision["stage"] = (
            following[previous] if decision["stage"] == "canary" else "withdrawn"
        )
    return decision


def trial(arm, case, pairs, graphs, bias=0):
    predictions = []

    def choose(view, remaining):
        if arm == "A":
            return Recovery(0).decide(view, remaining)
        if arm == "B":
            return Recovery(2000).decide(view, remaining)
        if arm == "C":
            # Pooled observational success rate, without matched contrasts.
            rate = sum(p["retry"] for p in pairs) / len(pairs)
            pred = dict(probability=rate, action="realign_once", support=len(pairs))
            allow = rate >= 0.5
        else:
            pred = forecast(pairs, view)
            allow = pred is not None and pred["gain"] > 0
        predictions.append(pred)
        if not allow:
            remaining["observations"] -= 1
            return False
        return graphs.get(arm, Recovery(0)).decide(view, remaining)

    r = execute(case, choose, width=7600, sensor_bias_um=bias)
    action = r["decisions"][0]["action"] if r["decisions"] else None
    pred = predictions[0] if predictions else None
    return dict(
        arm=arm,
        scene=case,
        sensor_bias_um=bias,
        decisions=r["decisions"],
        trace=r["trace"],
        ticks=r["ticks"],
        action=action,
        seated=r["completed"],
        forecast=pred,
        brier=score(pred, action, r["completed"]),
    )


def experiment(journal, incident):
    pairs = witnesses()
    strategies = {arm: synthesize(pairs, arm == "F") for arm in "EF"}
    if not all(strategies.values()):
        return dict(stage="retained", reason="no_viable_guard")
    lineage = journal.publish(
        "skill", scope="workcell-sim", incident=incident, pairs=pairs, **strategies["F"]
    )
    graphs = {arm: Recovery(**s["params"]) for arm, s in strategies.items()}
    manifest = dict(
        schema="pilot/1",
        scope="insertion-only",
        width_um=7600,
        scenes=["aligned", "jam", "blocked", "reversed"],
        arms=list("ABCDEF"),
        skills=strategies,
        root="keyed-workcell",
        split="regression",
        bias_control_um=9000,
    )
    pin = journal.publish("manifest", manifest=manifest)

    def resume(arm, case, bias=0):
        key = digest([pin, arm, case, bias])
        past, _ = journal.read(key)
        if past:
            return past[0]["data"]
        row = trial(arm, case, pairs, graphs, bias)
        journal.append(key, None, "trial", **row)
        return row

    rows = [
        resume(arm, case) for case in manifest["scenes"] for arm in manifest["arms"]
    ]
    control = resume("F", "blocked", manifest["bias_control_um"])
    decision = dict(
        stage="retained", reason="discovery_root_reused", independent_families=0
    )
    report = journal.publish(
        "experiment",
        pin=pin,
        manifest=manifest,
        rows=rows,
        bias_control=control,
        skill=lineage,
        decision=decision,
    )
    return dict(experiment=report, skill=lineage, **decision)
