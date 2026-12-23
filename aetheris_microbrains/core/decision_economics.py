"""Compare host estimates in one unit after mandatory gates, with no execution."""

import math

FIELDS = (
    "compute",
    "tokens",
    "delay",
    "human",
    "downtime",
    "failure",
    "recovery",
    "failure_probability",
    "failure_upper",
)


def expected_cost(estimate):
    """Failure and recovery are conditional losses. Other amounts are unconditional."""
    if (
        not isinstance(estimate, dict)
        or set(estimate) != set(FIELDS)
        or not all(
            type(v) in (float, int) and 0 <= v <= 1e100 and math.isfinite(v)
            for v in estimate.values()
        )
    ):
        raise ValueError("incomplete or invalid decision cost")
    p, upper = estimate["failure_probability"], estimate["failure_upper"]
    if not p <= upper <= 1:
        raise ValueError("invalid risk interval")
    parts = {k: estimate[k] for k in FIELDS[:5]}
    parts.update(
        failure=p * estimate["failure"],
        recovery=p * estimate["recovery"],
        uncertainty=(upper - p) * (estimate["failure"] + estimate["recovery"]),
    )
    return dict(
        components=parts,
        failure_probability=p,
        failure_upper=upper,
        expected=math.fsum(v for k, v in parts.items() if k != "uncertainty"),
        conservative=math.fsum(parts.values()),
    )


def compare_costs(estimates, *, gate_decision, allowed, unit):
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("cost unit required")
    report = dict(unit=unit, authority=False, selected=None, candidates={}, excluded={})
    if gate_decision != "allow":
        return dict(report, decision="deny" if gate_decision == "deny" else "escalate")
    if not isinstance(allowed, (set, list, tuple, frozenset)) or not isinstance(
        estimates, dict
    ):
        raise ValueError("explicit admissible options required")
    for option in sorted(set(allowed) | set(estimates)):
        if not isinstance(option, str) or not option:
            raise ValueError("invalid option")
        if option not in allowed:
            report["excluded"][option] = "policy"
            continue
        try:
            report["candidates"][option] = expected_cost(estimates.get(option))
        except ValueError:
            report["excluded"][option] = "missing_or_invalid_cost"
    if not report["candidates"]:
        return dict(report, decision="escalate")
    report["selected"] = min(
        report["candidates"], key=lambda k: (report["candidates"][k]["conservative"], k)
    )
    return dict(report, decision="review_estimate")
