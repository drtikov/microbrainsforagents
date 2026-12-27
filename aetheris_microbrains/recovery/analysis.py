"""Fixed sample, paired randomization blocks within one repository and verifier."""

import math
from random import Random

SEED = 3105
DRAWS = 2000


def interval(differences, *, draws=DRAWS, seed=SEED):
    if len(differences) < 2:
        return None
    rng = Random(seed)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(draws))
    return [samples[int(0.025 * draws)], samples[int(0.975 * draws)]]


def simulate(pairs, baseline=0.4, lift=0.1, *, repeats=200):
    """Planning sensitivity under independent Bernoulli outcomes, with null calibration."""
    if not 2 <= pairs <= 5000 or not 0 < baseline < baseline + lift < 1 or not 1 <= repeats <= 1000:
        raise ValueError("Invalid simulation design")
    rng = Random(SEED)

    def simulate_lift(delta):
        positive = covered = release = 0
        for i in range(repeats):
            diffs = [
                int(rng.random() < baseline + delta) - int(rng.random() < baseline)
                for _ in range(pairs)
            ]
            lo, hi = interval(diffs, draws=400, seed=SEED + i)
            positive += lo > 0
            covered += lo <= delta <= hi
            release += lo > 0 and sum(diffs) / pairs >= 0.10
        return dict(
            positive=positive / repeats, coverage=covered / repeats, joint_rule=release / repeats
        )

    return dict(
        pairs=pairs,
        baseline=baseline,
        lift=lift,
        repeats=repeats,
        seed=SEED,
        null=simulate_lift(0),
        alternative=simulate_lift(lift),
        authority=False,
    )


def summarize(rows, plan, *, state, now):
    """Each row is a randomized session, including losses and abstentions."""
    arms = {}
    for arm in ("control", "treatment"):
        group = [r for r in rows if r["arm"] == arm]
        n = len(group)
        passed = sum(r["passed"] for r in group)
        times = sorted(r["elapsed_ms"] for r in group if r["elapsed_ms"] is not None)
        arms[arm] = dict(
            assigned=n,
            verified=passed,
            rate=passed / n if n else None,
            missing=sum(r["missing"] and not r["passed"] for r in group),
            attempts=sum(r["attempts"] for r in group),
            acknowledged=sum(r["delivery"] == "acknowledged" for r in group),
            abstained=sum(r["delivery"] == "abstained" for r in group),
            late=sum(r["delivery"] == "late" for r in group),
            unknown_exposure=sum(r["delivery"] in ("unknown", "pending") for r in group),
            time_to_pass_seconds=[r["time_to_pass"] for r in group if r["passed"]],
            censored=n - passed,
            timed=len(times),
            p95_ms=times[math.ceil(0.95 * len(times)) - 1] if times else None,
        )
    a, b = arms["control"], arms["treatment"]
    gain = b["rate"] - a["rate"] if a["assigned"] and b["assigned"] else None
    bounds = (
        None
        if gain is None
        else [gain - a["missing"] / a["assigned"], gain + b["missing"] / b["assigned"]]
    )
    complete = len(rows) == 2 * plan["pairs"] and all(
        r["terminal"] or now >= r["deadline"] for r in rows
    )
    checks = dict(
        complete=complete,
        closed=state == "closed",
        field=plan["mode"] == "field",
        latency=all(
            x["timed"]
            and not x["late"]
            and x["timed"] == x["assigned"]
            and x["p95_ms"] <= plan["budget_ms"]
            for x in arms.values()
        ),
        exposure=b["acknowledged"] > 0
        and not a["acknowledged"]
        and not (a["unknown_exposure"] or b["unknown_exposure"]),
        robust=bounds is not None and bounds[0] > 0,
        improvement=gain is not None and gain >= 0.10 - 1e-12,
    )
    ci = None
    if complete and state == "closed":
        diffs = []
        for i in range(0, len(rows), 2):
            pair = {r["arm"]: r["passed"] for r in rows[i : i + 2]}
            if len(pair) != 2:
                raise ValueError("Unbalanced assignment block")
            diffs.append(pair["treatment"] - pair["control"])
        ci = interval(diffs)
    checks["positive_interval"] = ci is not None and ci[0] > 0
    return dict(
        authority=False,
        state=state,
        mode=plan["mode"],
        arms=arms,
        difference=gain,
        missing_bounds=bounds,
        ci95=ci,
        checks=checks,
        decision="request_replication" if all(checks.values()) else "hold",
    )
