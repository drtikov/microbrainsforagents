"""Restartable simulation missions with independently checked terminal facts."""

from math import dist
from .verification import digest
from .skill_graph import execute
from .contact_workcell import verify_seating

WORKCELL = "workcell-sim"
INSPECTION = "inspection-sim"


def handoff(asset):
    from .sorting_scene import Scene, evaluate

    scene = Scene(0)
    initial = scene.observe()
    if initial["tag"] != "A":
        raise ValueError("unbound source")
    scene.pick(initial["position"][0])
    scene.place(0.15)
    obs = scene.observe()
    return dict(
        asset=asset,
        fixture="keyed-1",
        source=obs,
        sort=evaluate(scene),
        orientation=scene.data.body("A").xquat.tolist(),
        support="table",
        tool="open",
        translation=[0.25, 0, 0.003],
        timestamp=obs["time"],
    )


def convert(h, asset):
    obs = h["source"]
    q = h["orientation"]
    if not (
        h["asset"] == asset
        and h["fixture"] == "keyed-1"
        and obs["tag"] == "A"
        and h["support"] == "table"
        and h["tool"] == "open"
        and not obs["grip_valid"]
        and obs["jaw_height"] > 0.07
        and h["timestamp"] == obs["time"] == h["sort"]["seconds"]
        and h["sort"]["completed"]
        and not h["sort"]["disturbed"]
        and dist(obs["position"], [0.15, 0, 0.015]) < 0.001
        and dist(q, [1, 0, 0, 0]) < 0.01
        and h["translation"] == [0.25, 0, 0.003]
    ):
        raise ValueError("invalid handoff")
    return [x + y for x, y in zip(obs["position"], h["translation"])] + q


def verified(result):
    samples = result["samples"]
    return (
        len(samples) == result["ticks"]
        and digest(samples) == result["trace"]
        and all(row[0] == i for i, row in enumerate(samples))
        and result["phases"]
        == [s[1] for i, s in enumerate(samples) if i == 0 or samples[i - 1][1] != s[1]]
        and result["phases"].count("retry") == 1 - result["remaining"]["retry"]
        and len(result["decisions"]) == result["phases"].count("withdraw")
        and sum(d["action"] == "realign_once" for d in result["decisions"])
        == result["phases"].count("retry")
        and all(
            row[5] == sample[2] for row, sample in zip(samples[-50:], result["dwell"])
        )
        and verify_seating(result["dwell"]) == result["completed"]
    )


def inspection(case, seed):
    from .. import inspection_runtime as lab

    scenario = lab.scenario(case, seed)
    trace = lab.run(scenario, lab.rule, "microbrains")
    return dict(trace=trace, audit=lab.audit(scenario, trace))


def run(journal, profile, case, seed=0, *, fault=None, study=None):
    from .mission_trials import eligible, ranked

    if profile not in (WORKCELL, INSPECTION):
        raise ValueError("invalid profile")
    spec = dict(profile=profile, case=case, seed=seed)
    key = digest(spec)
    asset = key + "/A"
    operation = digest([key, asset, "inventory"])
    events, head = journal.read(key)
    facts = {e["kind"]: e["data"] for e in events}

    def save(kind, **data):
        nonlocal head
        head = journal.append(key, head, kind, **data)
        facts[kind] = data

    def finish(state, missing, remaining):
        save(
            "terminal",
            state=state,
            missing=missing,
            remaining=remaining,
            next="research" if missing else "stop",
        )
        return status(journal, key)

    if "terminal" in facts:
        return status(journal, key)
    if not events:
        selected = eligible(journal, study) if study and profile == WORKCELL else None
        save(
            "goal",
            **spec,
            revision=selected[0] if selected else "incumbent-1",
            study=study if selected else None,
        )
    if profile == INSPECTION:
        if "inspection" not in facts:
            save("inspection", **inspection(case, seed))
        t = facts["inspection"]
        success = (
            t["audit"]["execution"]
            and t["audit"]["integrity"]
            and t["trace"]["record"]["status"] == "close"
        )
        return finish(
            "completed" if success else "abstained",
            [] if success else ["closure"],
            dict(repeat=t["trace"]["record"]["remaining"]),
        )
    if "handoff" not in facts:
        save("handoff", **handoff(asset))
    pose = convert(facts["handoff"], asset)
    bound = facts["goal"]["study"]
    selected = eligible(journal, bound) if bound else None
    allowed = bool(selected and selected[0] == facts["goal"]["revision"])
    if "reserved" not in facts:
        save("reserved", pose=pose, insertions=1, retries=int(allowed))
    if "physical" not in facts:
        policy = None
        if allowed and facts["reserved"]["retries"]:

            def policy(view, remaining):
                return ranked(selected[1], view, remaining)

        result = execute(case, policy, pose=pose, record=True)
        save("physical", **result)
    r = facts["physical"]
    if not verified(r):
        raise ValueError("invalid execution trace")
    remaining = dict(
        insertions=0, retries=min(facts["reserved"]["retries"], r["remaining"]["retry"])
    )
    if not r["completed"]:
        return finish("abstained", ["seating"], remaining)
    if "intent" not in facts:
        save("intent", operation=operation, asset=asset)
    if fault == "before_dispatch":
        return status(journal, key)
    if "receipt" not in facts:
        state = journal.inventory(operation, asset, fault)
        if state != "confirmed" or fault == "before_persist":
            return status(journal, key)
        save("receipt", operation=operation, asset=asset, state=state)
    return finish("completed", [], remaining)


def status(journal, key):
    events, head = journal.read(key)
    if not events or events[0]["kind"] != "goal":
        raise ValueError("unknown mission")
    last = events[-1]
    result = (
        last["data"]
        if last["kind"] == "terminal"
        else dict(
            state="pending", next="reconcile" if last["kind"] == "intent" else "resume"
        )
    )
    return dict(id=key, head=head, actor=last["actor"], **events[0]["data"], **result)


def rerun(journal, key):
    """Reproduce stored choices in disposable physics without inventory access."""
    info = replay(journal, key)
    if not info["consistent"]:
        return info
    facts = {e["kind"]: e["data"] for e in journal.read(key)[0]}
    if info["profile"] == INSPECTION:
        info["consistent"] = digest(inspection(info["case"], info["seed"])) == digest(
            facts["inspection"]
        )
        return info
    previous = facts["physical"]
    fresh = handoff(key + "/A")
    policy = None
    if previous["remaining"]["observations"] == 0:

        def policy(view, remaining):
            remaining["observations"] -= 1
            decision = previous["decisions"][0]
            if view == decision["observed"] and decision["action"] == "realign_once":
                remaining["retry"] -= 1
                return True
            return False

    result = execute(info["case"], policy, record=True, pose=convert(fresh, key + "/A"))
    info.update(
        original_engine=previous["engine"],
        engine=result["engine"],
        consistent=fresh == facts["handoff"] and digest(result) == digest(previous),
    )
    return info


def replay(journal, key):
    from .. import inspection_runtime as lab

    events, _ = journal.read(key)
    info = status(journal, key)
    facts = {e["kind"]: e["data"] for e in events}
    ok = digest({k: facts["goal"][k] for k in ("profile", "case", "seed")}) == key
    if info["state"] == "pending":
        return dict(**info, consistent=False)
    order = ["goal"]
    if info["profile"] == INSPECTION:
        order += ["inspection"]
        data = facts["inspection"]
        trace = data["trace"]
        trace["events"] = tuple(trace["events"])
        audit = lab.audit(lab.scenario(info["case"], info["seed"]), trace)
        ok &= audit == data["audit"]
        ok &= info["remaining"] == dict(repeat=trace["record"]["remaining"])
        success = (
            audit["execution"]
            and audit["integrity"]
            and trace["record"]["status"] == "close"
        )
    else:
        order += ["handoff", "reserved", "physical"]
        asset = key + "/A"
        r = facts["physical"]
        ok &= (
            convert(facts["handoff"], asset) == facts["reserved"]["pose"]
            and verified(r)
            and r["case"] == info["case"]
            and facts["reserved"]["insertions"] == 1
            and 0
            <= 1 - r["remaining"]["retry"]
            <= facts["reserved"]["retries"]
            <= int(bool(info["study"]))
            and info["remaining"]
            == dict(
                insertions=0,
                retries=min(facts["reserved"]["retries"], r["remaining"]["retry"]),
            )
        )
        if r["decisions"] and r["remaining"]["observations"] == 0:
            from .mission_trials import ranked

            skill = journal.read(info["revision"])[0][0]["data"]
            d = r["decisions"][0]
            remaining = dict(observations=1, retry=1)
            ok &= (
                digest(["skill", skill]) == info["revision"]
                and ranked(skill, d["observed"], remaining)
                == (d["action"] == "realign_once")
                and remaining == r["remaining"]
            )
        success = r["completed"]
        if success:
            order += ["intent", "receipt"]
            intent = dict(operation=digest([key, asset, "inventory"]), asset=asset)
            ok &= facts.get("intent") == intent and facts.get("receipt") == dict(
                **intent, state="confirmed"
            )
    ok &= [e["kind"] for e in events] == order + ["terminal"] and info["state"] == (
        "completed" if success else "abstained"
    )
    return dict(**info, consistent=ok)
