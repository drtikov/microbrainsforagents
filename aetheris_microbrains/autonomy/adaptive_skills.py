"""Bounded observation policies and paired discovery experiments."""

from itertools import product
from random import Random
from statistics import mean
from .verification import digest
from .contact_workcell import run, verify_seating

FIXED = ["attached", "offset", "nominal"]
CAMERA = ["attached", "measure", "fresh", "rebind"]
STOP = ["stop"]


def scenes(seed, incident):
    rng = Random(digest([seed, incident]))
    shift = rng.randrange(5500, 8500)
    base = dict(
        case="aligned",
        shift=0,
        bias=0,
        camera_error=0,
        age=0,
        width=rng.randrange(7000, 9000),
    )
    return [
        dict(base, **changes)
        for changes in [
            {},
            dict(case="jam"),
            dict(shift=shift),
            dict(shift=-shift),
            dict(case="blocked"),
            dict(case="reversed"),
            dict(shift=shift, bias=7000),
            dict(shift=-shift, age=5),
            dict(shift=shift, age=None),
            dict(shift=shift, bias=-shift, camera_error=-shift),
            dict(shift=-shift, camera_error=rng.randrange(-250, 251)),
        ]
    ]


def compile_graph(nodes):
    if nodes == STOP:
        return nodes
    if not nodes or nodes[0] != "attached" or nodes[-1] not in ("nominal", "rebind"):
        raise ValueError("invalid graph")
    order = ["attached", "offset", "measure", "fresh", "displaced"]
    guards = nodes[:-1]
    if (
        guards != [g for g in order if g in guards]
        or ("measure" in guards) != ("fresh" in guards)
        or ("measure" in guards) != (nodes[-1] == "rebind")
        or ("displaced" in guards and "fresh" not in guards)
    ):
        raise ValueError("unbound observation or repeated primitive")
    return nodes


def decide(graph, view, observe, model=None):
    record = dict(observed=view, measurement=None, action="stop", correction=None)
    if model is not None:
        estimates = predict(model, view)
        record["forecast"] = estimates
        if not estimates:
            return record
        immediate = max(estimates["stop"]["upper"], estimates["nominal"]["upper"])
        if estimates["rebind"]["lower"] <= immediate:
            graph = (
                ["attached", "nominal"]
                if estimates["nominal"]["lower"] > estimates["stop"]["upper"]
                else STOP
            )
    for node in compile_graph(graph):
        if node == "stop" or (node == "attached" and not view["attached"]):
            break
        if node == "offset" and abs(view["offset_um"]) < 2000:
            break
        if node == "measure":
            record["measurement"] = observe()
        if node == "fresh":
            reading = record["measurement"]
            if not reading or reading["age"] > 1 or abs(reading["x"]) > 10000:
                break
        if node == "displaced" and abs(reading["x"]) < 2000:
            break
        if node in ("rebind", "nominal"):
            record.update(
                action=node, correction=reading["x"] if node == "rebind" else 0
            )
    return record


def simulate(scene, graph, pose):
    decisions = []
    policy = graph if isinstance(graph, dict) else dict(nodes=graph)

    def choose(view):
        view["offset_um"] += scene["bias"]

        def camera():
            if scene["age"] is None:
                return dict(age=5, x=0, timeout=True)
            return dict(x=scene["shift"] + scene["camera_error"], age=scene["age"])

        decision = decide(policy["nodes"], view, camera, policy.get("model"))
        decisions.append(decision)
        return decision["action"] != "stop"

    result = run(
        scene["case"],
        shift_um=scene["shift"],
        start_pose=pose,
        half_width_um=scene["width"],
        decide=choose,
        select_target=lambda: decisions[0]["correction"],
        record=True,
    )
    result["decisions"] = decisions
    return result


def audit(scene, result):
    samples = result["samples"]
    decisions = result["decisions"]
    retries = result["phases"].count("retry")
    if (
        digest(samples) != result["trace"]
        or len(samples) != result["ticks"]
        or any(row[0] != i for i, row in enumerate(samples))
        or len(decisions) != result["phases"].count("withdraw")
        or len(decisions) > 1
        or retries != sum(d["action"] != "stop" for d in decisions)
        or not all(s[5] == d[2] for s, d in zip(samples[-50:], result["dwell"]))
    ):
        raise ValueError("broken trial evidence")
    seated = verify_seating(result["dwell"], 0.48 + scene["shift"] / 1e6)
    if seated != result["completed"]:
        raise ValueError("false completion")
    return dict(
        seated=seated,
        ticks=len(samples),
        trace=result["trace"],
        decisions=decisions,
        retries=retries,
    )


def candidates():
    yield STOP
    for offset, camera in product([False, True], [False, True]):
        prefix = ["attached"] + (["offset"] if offset else [])
        if camera:
            for guard in ([], ["displaced"]):
                yield compile_graph(prefix + ["measure", "fresh"] + guard + ["rebind"])
        else:
            yield prefix + ["nominal"]


def rank_graphs(graphs, evaluate):
    """Keep the shortest graph per action sequence before scoring."""
    distinct = {}
    for graph in sorted(graphs, key=len):
        signature, outcomes = evaluate(graph)
        score = [sum(column) for column in zip(*outcomes)]
        distinct.setdefault(tuple(signature), dict(graph=graph, score=score))
    return sorted(
        distinct.values(), key=lambda x: (x["score"], -len(x["graph"])), reverse=True
    )


def search(records):
    # All forks have the same prefix. A guard may select only an executed fork.
    def evaluate(graph):
        outcomes = []
        signature = []
        for forks in records:
            decision = forks["stop"]["decisions"]
            if not decision:
                continue
            view = decision[0]["observed"]
            if any(row["decisions"][0]["observed"] != view for row in forks.values()):
                raise ValueError("unmatched discovery forks")
            chosen = decide(
                graph,
                view,
                lambda _forks=forks: _forks["rebind"]["decisions"][0]["measurement"],
            )
            row = forks[chosen["action"]]
            signature.append((chosen["action"], chosen["measurement"] is not None))
            outcomes.append(
                (
                    int(row["seated"]),
                    -row["retries"],
                    -int(chosen["measurement"] is not None),
                )
            )
        return signature, outcomes

    return rank_graphs(candidates(), evaluate)


def predict(records, view):
    # Local estimates over two observable partitions. No hidden scene labels.
    compatible = [
        r
        for r in records
        if r["stop"]["decisions"]
        and r["stop"]["decisions"][0]["observed"]["attached"] == view["attached"]
    ]
    groups = []
    for field, tolerance in (("offset_um", 1500), ("peak_n", 2.0)):
        group = [
            r
            for r in compatible
            if abs(r["stop"]["decisions"][0]["observed"][field] - view[field])
            <= tolerance
        ]
        if not group:
            return None
        groups.append(group)
    result = {}
    for action in ("stop", "nominal", "rebind"):
        estimates = [mean(int(r[action]["seated"]) for r in group) for group in groups]
        result[action] = dict(
            probability=mean(estimates), lower=min(estimates), upper=max(estimates)
        )
    return result
