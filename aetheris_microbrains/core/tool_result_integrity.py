"""Check tool results against host-supplied expectations without executing retries."""

import math
from collections.abc import Mapping
from .calibrated_deferral import assess_deferral


def inspect_result(
    result,
    *,
    expected_count=None,
    items_key="items",
    required_fields=(),
    services=(),
    expected_steps=(),
    mutation=False,
    retries_left=0,
):
    if type(retries_left) is not int or retries_left < 0 or type(mutation) is not bool:
        raise ValueError("invalid retry policy")
    if expected_count is not None and (
        type(expected_count) is not int or expected_count < 0
    ):
        raise ValueError("invalid count")
    gaps = []
    if not isinstance(result, Mapping):
        result = {}
        gaps.append("invalid_response")
    if not result:
        gaps.append("empty_response")
    if result.get("complete", True) is not True:
        gaps.append("incomplete")
    if result.get("status") in ("partial", "incomplete", "failed", "error"):
        gaps.append("incomplete_status")
    if items_key in result and not isinstance(result[items_key], list):
        gaps.append("invalid_collection")
    if (
        result.get("ok", True) is not True
        or result.get("success", True) is not True
        or result.get("isError", False) is not False
        or result.get("is_error", False) is not False
        or result.get("error")
        or result.get("errors")
    ):
        gaps.append("execution_error")
    if any(
        result.get(key, False) is not False
        for key in ("partial", "truncated", "partial_execution")
    ):
        gaps.append("partial_execution")
    if result.get("has_more", False) is not False or result.get("next_cursor") not in (
        None,
        "",
    ):
        gaps.append("pagination_pending")
    for keys in (required_fields, services, expected_steps):
        if not isinstance(keys, (list, tuple)) or not all(
            isinstance(k, str) and k for k in keys
        ):
            raise ValueError("invalid expectations")
    for key in required_fields:
        v = result.get(key)
        if (
            v is None
            or v == ""
            or (isinstance(v, (list, dict)) and not v and expected_count != 0)
            or (isinstance(v, float) and not math.isfinite(v))
        ):
            gaps.append("missing_field:" + key)
    for service in services:
        states = result.get("services")
        if not isinstance(states, Mapping) or states.get(service) is not True:
            gaps.append("missing_service:" + service)
    steps = result.get("completed_steps", [])
    for step in expected_steps:
        if not isinstance(steps, list) or step not in steps:
            gaps.append("missing_step:" + step)
    items = result.get(items_key)
    count = len(items) if isinstance(items, list) else None
    total = result.get("total", expected_count)
    if "total" in result or expected_count is not None:
        if (
            type(total) is not int
            or total < 0
            or count != total
            or (expected_count is not None and expected_count != count)
        ):
            gaps.append("count_mismatch")
    target = expected_count if expected_count is not None else total
    coverage = (
        min(1.0, count / target)
        if count is not None and type(target) is int and 0 < target <= 2**53
        else None
    )
    can_retry = not mutation and not expected_steps and retries_left > 0
    review = (
        assess_deferral(
            level="agent", policy="ALLOW", retries_left=retries_left if can_retry else 0
        )
        if gaps
        else None
    )
    next_step = (
        ("verify_effect" if mutation else "accept_result")
        if not gaps
        else (
            "fetch_next_page"
            if can_retry and gaps == ["pagination_pending"]
            else "retry_read"
            if review["decision"] == "COLLECT"
            else "operator_review"
        )
    )
    return dict(
        complete=not gaps,
        completeness_score=coverage,
        received=count,
        expected=target if type(target) is int and target >= 0 else None,
        gaps=gaps,
        evidence_sufficient=not gaps
        and not mutation
        and bool(required_fields or services or expected_count is not None),
        retries_left=retries_left if can_retry else 0,
        next_step=next_step,
        handoff=dict(missing=gaps, next_step=next_step, verify_before_repeat=mutation),
    )


def score_handoff(report, handoff):
    """Evaluate transfer fidelity independently of task success."""
    required = report["handoff"]
    checks = {
        k: isinstance(handoff, Mapping)
        and k in handoff
        and type(handoff[k]) is type(v)
        and handoff[k] == v
        for k, v in required.items()
    }
    return dict(checks=checks, score=sum(checks.values()) / len(checks))
