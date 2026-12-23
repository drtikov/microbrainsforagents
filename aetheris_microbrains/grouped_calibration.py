"""Prospective family-weighted calibration. No runtime promotion."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import json
import random
import time

from .core.temporal_evidence import finite
from .episode_review import explain
from .measurement_lab import require
from .trials import registry

LANES = ("development", "calibration", "evaluation")


def validate(plan):
    require(
        type(plan["version"]) is int
        and plan["version"] == 2
        and plan["anchor"] in ("execution", "decision")
        and plan["design"] in ("new_families", "forward")
    )
    for name in (
        "endpoint",
        "policy_revision",
        "probability_source",
        "regime",
        "clock",
        "precision_rationale",
    ):
        require(isinstance(plan[name], str) and plan[name].strip())
    require(
        all(
            finite(plan[k])
            for k in (
                "horizon_s",
                "margin",
                "missing_limit",
                "start_s",
                "calibration_s",
                "evaluation_s",
                "cutoff_s",
            )
        )
    )
    require(
        plan["horizon_s"] > 0
        and 0 <= plan["margin"] < 1
        and 0 <= plan["missing_limit"] < 1
        and plan["start_s"]
        < plan["calibration_s"]
        < plan["evaluation_s"]
        < plan["cutoff_s"]
        and type(plan["minimum"]) is int
        and plan["minimum"] >= 2
        and type(plan["seed"]) is int
    )
    require(
        isinstance(plan["families"], dict)
        and plan["families"]
        and isinstance(plan["actions"], list)
        and plan["actions"]
    )
    require(
        all(
            isinstance(x, str) and x.strip()
            for x in [*plan["families"], *plan["families"].values(), *plan["actions"]]
        )
    )


def fit(groups):
    # Weighted pool-adjacent-violators. Each family contributes one unit.
    points = defaultdict(lambda: [0.0, 0.0])
    for rows in groups.values():
        for p, y in rows:
            points[p][0] += y / len(rows)
            points[p][1] += 1 / len(rows)
    blocks = []
    for p, (total, n) in sorted(points.items()):
        blocks.append((p, total, n))
        while len(blocks) > 1:
            a, b = blocks[-2:]
            if a[1] * b[2] <= b[1] * a[2]:
                break
            blocks[-2:] = [(p, a[1] + b[1], a[2] + b[2])]
    return [(p, s / n) for p, s, n in blocks]


def score(plan, episodes):
    validate(plan)
    require(len(episodes) <= 20000)
    lanes = {lane: defaultdict(list) for lane in LANES}
    owners = {}
    previous = {}
    exclusions = Counter()
    assets = set()
    inventory = Counter()
    assigned = defaultdict(set)
    for e in sorted(episodes, key=lambda r: (r["decision_time_s"], r["identity"])):
        t = e["decision_time_s"]
        if not plan["start_s"] <= t <= plan["cutoff_s"] or any(
            e.get(k) != plan[k]
            for k in (
                "endpoint",
                "regime",
                "policy_revision",
                "probability_source",
                "horizon_s",
                "clock",
            )
        ):
            exclusions["outside_protocol"] += 1
            continue
        asset = e["asset"]
        f = plan["families"][asset]
        assets.add(asset)
        idx = int(t >= plan["calibration_s"]) + int(t >= plan["evaluation_s"])
        lane = LANES[idx]
        assigned[lane].add(asset)
        if plan["design"] == "new_families":
            require(owners.setdefault(f, lane) == lane)
        if e["followup"] != "observed":
            exclusions[e["followup"]] += 1
            continue
        if e["action"] not in plan["actions"] or not e["confirmation_eligible"]:
            exclusions["ineligible"] += 1
            continue
        require(
            e["horizon_anchor"] == plan["anchor"]
            and finite(e["observed_s"])
            and e["observed_s"] <= plan["cutoff_s"]
        )
        if idx < 2:
            require(e["observed_s"] < plan[("calibration_s", "evaluation_s")[idx]])
        if asset in previous and previous[asset] >= t:
            exclusions["overlap"] += 1
            continue
        previous[asset] = e["observed_s"]
        p = e["probability"]
        require(finite(p) and 0 <= p <= 1 and e["outcome"] in ("failure", "success"))
        lanes[lane][f].append((p, int(e["outcome"] == "failure")))
        inventory[e["outcome"]] += 1
    if plan["design"] == "forward":
        require(
            assigned["evaluation"] <= assigned["development"]
            and assigned["calibration"] <= assigned["development"]
        )
    n = sum(inventory.values())
    missing = sum(
        v for k, v in exclusions.items() if k not in ("outside_protocol", "overlap")
    )
    result = dict(
        version=2,
        authority=False,
        automatic_promotion=False,
        regime=plan["regime"],
        decisions=len(episodes),
        assets=len(assets),
        outcomes=dict(inventory),
        scored=n,
        missing=missing,
        repeats=len(episodes) - exclusions["outside_protocol"] - len(assets),
        families={k: len(v) for k, v in lanes.items()},
        exclusions=dict(exclusions),
    )
    if any(
        len(g) < plan["minimum"] or len({y for r in g.values() for _, y in r}) < 2
        for g in lanes.values()
    ):
        return dict(result, status="insufficient_support")
    dev, cal, test = lanes.values()
    base = mean(mean(y for _, y in r) for r in dev.values())
    curve = fit(cal)
    scores = []
    bands = defaultdict(list)
    for rows in test.values():
        errors = []
        for p, y in rows:
            adjusted = next((v for k, v in curve if k >= p), curve[-1][1])
            errors.append([(a - y) ** 2 for a in (p, base, adjusted)])
            bands[min(4, int(p * 5))].append((p, y, adjusted))
        scores.append(tuple(map(mean, zip(*errors))))
    raw, constant, candidate = map(mean, zip(*scores))
    rng = random.Random(plan["seed"])
    bounds = []
    for i in (0, 1):
        diffs = [row[2] - row[i] for row in scores]
        draws = sorted(
            sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(1000)
        )
        bounds.append([draws[24], draws[975]])
    # Missing training labels may also change the fitted curve. Withhold review.
    eligible = all(hi < -plan["margin"] for _, hi in bounds)
    status = "retain_baseline"
    if missing / (missing + n) > plan["missing_limit"] or (eligible and missing):
        status = "inconclusive"
    elif eligible:
        status = "review_candidate"
    return dict(
        result,
        status=status,
        raw=raw,
        constant=constant,
        candidate=candidate,
        paired_intervals=dict(raw=bounds[0], constant=bounds[1]),
        curve=curve,
        bands=[
            dict(lower=i / 5, n=len(v), means=list(map(mean, zip(*v))))
            for i, v in sorted(bands.items())
        ],
    )


def revision():
    folder = Path(__file__).parent
    return registry.digest(
        registry.encode(
            [
                registry.digest((folder / p).read_bytes())
                for p in (
                    "grouped_calibration.py",
                    "episode_review.py",
                    "decision_review.py",
                    "evidence_snapshot.py",
                )
            ]
        )
    )


def grouped(*, workspace, operation, plan=None, plan_id=None, runs=None, host=None):
    """Use the host API for independence metadata. JSON callers cannot supply a verifier."""
    require(operation in ("register", "preview", "finalize", "read"))
    with registry.ledger(
        Path(workspace), readonly=operation in ("preview", "read")
    ) as (db, append):
        if operation == "register":
            validate(plan)
            require(
                len(set(plan["families"].values()))
                >= plan["minimum"] * (3 if plan["design"] == "new_families" else 1)
            )
            require(
                plan["minimum"] >= 30
                and plan["clock"] == "utc"
                and plan["start_s"] > time.time()
            )
            sealed = dict(plan=plan, revision=revision(), protocol="grouped.v2")
            pid = registry.digest(registry.encode(sealed))
            require(
                not db.execute("SELECT 1 FROM grouped WHERE plan=?", (pid,)).fetchone()
            )
            append(
                dict(
                    type="group_plan",
                    plan_id=pid,
                    sealed=sealed,
                    registered_s=time.time(),
                )
            )
            return dict(authority=False, plan_id=pid)
        entries = {
            k: json.loads(v)
            for k, v in db.execute(
                "SELECT kind,body FROM grouped WHERE plan=?", (plan_id,)
            )
        }
        sealed = entries["group_plan"]["sealed"]
        plan = sealed["plan"]
        if operation == "read":
            return dict(authority=False, receipts=entries)
        require("group_terminal" not in entries and sealed["revision"] == revision())
        if operation == "finalize":
            require(time.time() >= plan["cutoff_s"])
            # External JSON cannot establish completeness or bind a reviewer.
            require(
                host is not None
                and host.complete(
                    plan_id, tuple(sorted(r["expected_sha256"] for r in runs))
                )
                is True
            )
        projection = explain(
            runs=runs,
            as_of_s=min(time.time(), plan["cutoff_s"]),
            anchor=plan["anchor"],
            host=host,
        )
        require(projection["ok"])
        result = score(plan, projection["episodes"])
        result.update(
            plan_id=plan_id,
            input_digest=projection["digest"],
            terminal=operation == "finalize",
        )
        if operation == "preview" and result["status"] == "review_candidate":
            result["status"] = "preview_only"
        if operation == "finalize":
            append(
                dict(
                    type="group_terminal",
                    plan_id=plan_id,
                    result=result,
                    finalized_s=time.time(),
                )
            )
        return result
