"""Evaluate structured assertions against host-pinned observations, never commands."""

from decimal import Decimal, InvalidOperation
import math
from .calibrated_deferral import assess_deferral
from .tool_result_integrity import inspect_result

KINDS = {
    "tests_passed": "test_report",
    "position_reached": "measured_position",
    "repair_verified": "post_repair_check",
    "measurement_in_range": "measurement",
    "scientific_claim_promoted": "scientific_discovery_receipt",
}


def number(n):
    if isinstance(n, Decimal):
        return n.is_finite() and abs(n) < Decimal("1e100")
    return type(n) in (float, int) and abs(n) < 1e100 and math.isfinite(n)


def _to_exact_decimal(n):
    if isinstance(n, Decimal):
        return n
    if type(n) is int:
        return Decimal(n)
    if type(n) is float and math.isfinite(n):
        try:
            return Decimal(str(n))
        except InvalidOperation:
            return None
    return None


def evaluate(claim, obs):
    if "derived" in obs or (
        isinstance(obs.get("measurement"), dict) and "derived" in obs["measurement"]
    ):
        # Derived claims require the profiled path in verify_claims.
        return None
    predicate = claim["predicate"]
    if obs.get("kind") != KINDS[predicate] or obs.get("complete") is not True:
        return None
    if predicate == "tests_passed":
        tests = obs.get("tests")
        n = claim.get("expected_count")
        if (
            type(n) is not int
            or n < 1
            or not inspect_result(obs, items_key="tests", expected_count=n)["complete"]
        ):
            return None
        if any(t == "failed" for t in tests):
            return False
        if not all(t == "passed" for t in tests):
            return None
        return True
    if predicate == "repair_verified":
        if obs.get("check_id") != claim.get("check_id") or not claim.get("check_id"):
            return None
        return obs.get("passed") if type(obs.get("passed")) is bool else None
    if predicate == "scientific_claim_promoted":
        if obs.get("claim_id") != claim.get("claim_id") or not claim.get("claim_id"):
            return None
        if obs.get("stale") is True or obs.get("contaminated") is True:
            return False
        return obs.get("promoted") if type(obs.get("promoted")) is bool else None
    if not claim.get("units") or claim["units"] != obs.get("units"):
        return None
    if predicate == "measurement_in_range":
        if not claim.get("metric") or claim["metric"] != obs.get("metric"):
            return None
        lo, hi, value = claim.get("min"), claim.get("max"), obs.get("value")
        if all(map(number, (lo, hi, value))):
            d_lo, d_hi, d_val = _to_exact_decimal(lo), _to_exact_decimal(hi), _to_exact_decimal(value)
            if d_lo is not None and d_hi is not None and d_val is not None and d_lo <= d_hi:
                return d_lo <= d_val <= d_hi
    else:
        target, value, tol = (
            claim.get("target"),
            obs.get("value"),
            claim.get("tolerance"),
        )
        if (
            number(tol)
            and tol >= 0
            and isinstance(target, list)
            and isinstance(value, list)
            and len(target) == len(value) == 3
            and all(map(number, target + value))
        ):
            return math.dist(target, value) <= tol
    return None


def verify_claims(
    ledger,
    claims,
    *,
    expected_head,
    trusted_sources,
    now_s,
    max_age_s,
    measurement_profiles=None,
    receipts=None,
):
    """trusted_sources maps each predicate to authorized (server,tool) pairs supplied by the host."""
    from copy import deepcopy
    from .temporal_evidence import available

    copy = deepcopy(ledger)
    try:
        chain = copy.verify_chain()
        intact = chain["ok"] and chain["head_hash"] == expected_head
    except (ValueError, TypeError, KeyError, AttributeError):
        intact = False
    if not number(now_s) or not number(max_age_s) or max_age_s < 0:
        raise ValueError("invalid clock")
    rows = []
    for i, claim in enumerate(claims):
        rejected = []
        yes = []
        no = []
        if (
            isinstance(claim, dict)
            and intact
            and isinstance(claim.get("predicate"), str)
            and claim["predicate"] in KINDS
            and all(
                isinstance(claim.get(k), str) and claim[k]
                for k in ("subject", "scope", "revision")
            )
        ):
            sources = trusted_sources.get(claim["predicate"], ())
            for event in copy.records:
                obs = event["observation"]
                tool = event["proposed_action"]
                stamp = obs.get("observed_at_s")
                if (
                    event["scenario_id"] != copy.scenario_id
                    or (tool["server"], tool["tool_name"]) not in sources
                    or not event["executed_action"]["forwarded"]
                    or event["execution_outcome"]["is_error"]
                    or (
                        "integrity" in event["execution_outcome"]
                        and (
                            not isinstance(
                                event["execution_outcome"]["integrity"], dict
                            )
                            or event["execution_outcome"]["integrity"].get("complete")
                            is not True
                        )
                    )
                    or event["policy_decision"] != "ALLOW"
                    or obs.get("external_observation")
                    or not available(
                        obs, recorded_at_s=event["timestamp_s"], cutoff_s=now_s
                    )
                    or not number(stamp)
                    or not number(event["timestamp_s"])
                    or not now_s - max_age_s <= stamp <= event["timestamp_s"] <= now_s
                    or any(
                        claim[k] != obs.get(k) for k in ("subject", "scope", "revision")
                    )
                    or not inspect_result(obs)["complete"]
                ):
                    continue
                if "after_s" in claim and (
                    not number(claim["after_s"]) or stamp <= claim["after_s"]
                ):
                    continue
                if (
                    measurement_profiles is not None
                    and claim["predicate"]
                    in ("measurement_in_range", "repair_verified")
                    and obs.get("kind") == KINDS[claim["predicate"]]
                ):
                    from .measurement_contract import assess

                    key = (
                        claim.get("metric")
                        if claim["predicate"] == "measurement_in_range"
                        else claim.get("check_id")
                    )
                    if (
                        obs.get(
                            "metric"
                            if claim["predicate"] == "measurement_in_range"
                            else "check_id"
                        )
                        != key
                    ):
                        continue
                    profile = (
                        measurement_profiles.get(key, {})
                        if isinstance(key, str)
                        else {}
                    )
                    report = assess(
                        obs,
                        profile,
                        recorded_at_s=event["timestamp_s"],
                        cutoff_s=now_s,
                        after_s=claim.get("after_s"),
                        receipts=receipts,
                        prefix=expected_head,
                        band=(claim.get("min"), claim.get("max"))
                        if claim["predicate"] == "measurement_in_range"
                        else None,
                    )
                    if not report["eligible"]:
                        rejected.append(
                            dict(
                                hash=event["chain_proof"]["event_hash"],
                                reasons=report["reasons"],
                            )
                        )
                        continue
                    if "derived" in obs["measurement"]:
                        obs = dict(
                            obs,
                            measurement={
                                k: v
                                for k, v in obs["measurement"].items()
                                if k != "derived"
                            },
                        )
                    if claim["predicate"] == "measurement_in_range":
                        obs = dict(
                            obs, value=report["normalized"], units=report["unit"]
                        )
                vote = evaluate(claim, obs)
                if vote is not None:
                    (yes if vote else no).append(event["chain_proof"]["event_hash"])
        status = (
            "CONFLICTING"
            if yes and (no or rejected)
            else "CONTRADICTED"
            if no
            else "VERIFIED"
            if yes
            else "UNSUPPORTED"
        )
        route = None
        if status != "VERIFIED":
            route = assess_deferral(
                level="ground_truth" if status == "CONFLICTING" else "evaluator",
                policy="ESCALATE",
            )["route"]
        rows.append(
            dict(
                index=i,
                status=status,
                support=yes,
                contradictions=no,
                route=route,
                **({"rejected": rejected} if measurement_profiles is not None else {}),
            )
        )
    return dict(
        chain_verified=intact,
        claims=rows,
        all_verified=bool(rows) and all(r["status"] == "VERIFIED" for r in rows),
        authority=False,
    )
