"""Advisory loss-based review routing for a fixed independently labelled cohort."""

import math
from .conformal_safety import binomial_upper_failure_bound

ROUTES = {
    "agent": "operator",
    "evaluator": "second_evaluator",
    "ground_truth": "independent_review",
}
# Columns are loss if the proposal is correct / incorrect. Units are policy-defined.
DEFAULT_LOSS = {"proceed": (0, 100), "collect": (3, 8), "review": (6, 6)}


def assess_deferral(
    *,
    level,
    policy,
    failures=None,
    samples=None,
    evidence_complete=False,
    retries_left=0,
    ensemble=None,
    loss=None,
    confidence=0.95,
    calibration_id=None,
):
    """Use a one-sided upper bound for monotone losses. Never grant authority."""
    route = ROUTES[level]
    if isinstance(policy, str):
        policy = policy.upper()
    matrix = DEFAULT_LOSS if loss is None else loss
    if (
        not isinstance(matrix, dict)
        or set(matrix) != set(DEFAULT_LOSS)
        or not all(
            isinstance(row, (tuple, list))
            and len(row) == 2
            and all(type(v) in (float, int) and math.isfinite(v) for v in row)
            and 0 <= row[0] <= row[1]
            for row in matrix.values()
        )
    ):
        raise ValueError("invalid loss matrix")
    if (
        type(retries_left) is not int
        or retries_left < 0
        or type(confidence) not in (int, float)
        or not 0 < confidence < 1
    ):
        raise ValueError("invalid review policy")
    valid = (
        isinstance(calibration_id, str)
        and bool(calibration_id.strip())
        and type(samples) is int
        and type(failures) is int
        and 0 <= failures <= samples
        and 0 < samples <= 2**53
    )
    upper = None
    method = None
    if valid:
        if samples <= 1000:
            method = "clopper_pearson"
            upper = binomial_upper_failure_bound(failures, samples, confidence)
        else:
            method = "hoeffding"
            upper = min(
                1.0,
                failures / samples
                + math.sqrt(-math.log1p(-confidence) / (2 * samples)),
            )
    costs = {k: a + (b - a) * upper for k, (a, b) in matrix.items()} if valid else {}
    result = dict(
        level=level,
        bound_method=method,
        authority=False,
        risk_upper=upper,
        loss_upper=costs,
        calibration_id=calibration_id if valid else None,
        confidence=confidence,
        samples=samples if valid else None,
        failures=failures if valid else None,
    )
    if policy in ("DENY", "SAFE_HOLD", "SAFE_STOP", "REJECT"):
        return dict(result, decision=policy, route=None, reason="binding_policy")
    uncertain = ensemble is not None and (
        getattr(ensemble, "abstention_triggered", None) is not False
        or getattr(ensemble, "status", None) != "CONSENSUS_APPROVED"
    )
    if policy != "ALLOW" or uncertain:
        return dict(
            result, decision="ESCALATE", route=route, reason="policy_or_ensemble_review"
        )
    if not valid or evidence_complete is not True:
        return dict(
            result,
            decision="COLLECT" if retries_left else "ESCALATE",
            route="read_only_evidence" if retries_left else route,
            reason="insufficient_evidence",
        )
    options = ["review"] + (["collect"] if retries_left else []) + ["proceed"]
    action = min(options, key=costs.get)
    return dict(
        result,
        decision={"review": "ESCALATE", "collect": "COLLECT", "proceed": "KEEP_POLICY"}[
            action
        ],
        route={"review": route, "collect": "read_only_evidence", "proceed": None}[
            action
        ],
        reason="lowest_loss_bound",
    )
