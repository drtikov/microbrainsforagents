"""As-of reconstruction for one asset, episode, revision and clock domain."""

from collections import deque
import math
from .state_freshness import verify_sensor_freshness

MODES = ("live", "replay", "simulation")


def finite(t):
    return type(t) in (float, int) and abs(t) < 1e100 and math.isfinite(t)


def available(observation, *, recorded_at_s, cutoff_s, mode="live", clock=None):
    """Apply both event time and availability time, including the ledger append time."""
    measured = observation.get("observed_at_s")
    received = observation.get("received_at_s", recorded_at_s)
    return (
        mode in MODES
        and (mode != "live" or observation.get("external_observation", False) is False)
        and observation.get("mode", "live") == mode
        and (clock is None or observation.get("clock") == clock)
        and all(finite(t) for t in (measured, received, recorded_at_s, cutoff_s))
        and measured <= received <= recorded_at_s <= cutoff_s
    )


def recovery_timeline(
    events,
    *,
    subject,
    scope,
    revision,
    clock,
    source,
    maintenance_source,
    cutoff_s,
    mode="live",
    max_age_s=300.0,
    max_gap_s=120.0,
    required_normals=2,
    after_s=None,
):
    """Use independently timestamped receipts. A clear alarm never certifies a repair."""
    if (
        mode not in MODES
        or type(required_normals) is not int
        or required_normals < 2
        or not all(
            isinstance(s, str) and s.strip()
            for s in (subject, scope, revision, clock, source, maintenance_source)
        )
        or not all(finite(v) for v in (cutoff_s, max_age_s, max_gap_s))
        or min(max_age_s, max_gap_s) <= 0
        or (after_s is not None and (not finite(after_s) or after_s > cutoff_s))
    ):
        raise ValueError("invalid timeline policy")
    included = []
    invalid = 0
    excluded = 0
    for e in events:
        if not isinstance(e, dict):
            invalid += 1
            continue
        received = e.get("received_at_s")
        logged = e.get("recorded_at_s", received)
        if any(finite(t) and t > cutoff_s for t in (received, logged)):
            continue
        if (e.get("subject"), e.get("scope"), e.get("revision"), e.get("mode")) != (
            subject,
            scope,
            revision,
            mode,
        ):
            excluded += 1
            continue
        kind = e.get("kind")
        if (
            kind not in ("alarm", "disconnect", "connect", "normal", "maintenance")
            or e.get("source")
            != (maintenance_source if kind == "maintenance" else source)
            or not available(
                e, recorded_at_s=logged, cutoff_s=cutoff_s, mode=mode, clock=clock
            )
            or not isinstance(e.get("event_id"), str)
            or not e["event_id"]
        ):
            invalid += 1
            continue
        if after_s is not None and e["observed_at_s"] <= after_s:
            excluded += 1
            continue
        included.append(e)
    included.sort(key=lambda e: (e["observed_at_s"], e["received_at_s"], e["event_id"]))
    seen = {}
    connection = "unknown"
    alarm = "unknown"
    service = None
    last = None
    normal = deque()
    transitions = []
    for e in included:
        key = e["event_id"]
        t = e["observed_at_s"]
        kind = e["kind"]
        if key in seen:
            if seen[key] != e:
                invalid += 1
            continue
        seen[key] = e
        if kind == "maintenance":
            if isinstance(e.get("document_id"), str) and e["document_id"].strip():
                service = key
            else:
                invalid += 1
        else:
            if last is not None and t == last:
                if kind != "normal" or not normal or normal[-1][0] != t:
                    invalid += 1
                continue
            if last is not None and t - last > min(max_gap_s, max_age_s):
                normal.clear()
                if alarm == "cleared":
                    alarm = "unknown"
            last = t
            if kind != "normal":
                normal.clear()
            if kind == "disconnect":
                connection = "offline"
                alarm = "unknown"
            elif kind == "connect":
                connection = "online"
                alarm = "unknown"
            elif kind == "alarm":
                connection = "online"
                alarm = "active"
                service = None
            elif connection != "offline":
                connection = "online"
                while normal and t - normal[0][0] > max_age_s:
                    normal.popleft()
                normal.append((t, key))
                alarm = "cleared" if len(normal) >= required_normals else "pending"
        transitions.append(
            dict(
                event_id=key,
                connection=connection,
                alarm=alarm,
                maintenance_event=service,
            )
        )
    fresh = (
        last is not None
        and verify_sensor_freshness(
            subject, observed_at_s=last, now_s=cutoff_s, max_age_ms=max_age_s * 1000
        ).fresh
    )
    normal = [pair for pair in normal if cutoff_s - pair[0] <= max_age_s]
    if alarm == "cleared" and len(normal) < required_normals:
        alarm = "pending"
    if not fresh or invalid:
        alarm = "unknown"
        connection = "unknown"
    if invalid:
        service = None
    return dict(
        subject=subject,
        scope=scope,
        revision=revision,
        source=source,
        mode=mode,
        clock=clock,
        cutoff_s=cutoff_s,
        connection=connection,
        alarm=alarm,
        maintenance_documented=service is not None,
        maintenance_event=service,
        causation_established=False,
        normal_events=[key for _, key in normal] if fresh and not invalid else [],
        transitions=transitions,
        excluded=excluded,
        invalid=invalid,
        fresh=fresh,
        authority=False,
        recovery_supported=bool(
            fresh and not invalid and alarm == "cleared" and service and mode == "live"
        ),
    )


def review_closure(
    ledger,
    *,
    expected_head,
    subject,
    scope,
    revision,
    clock,
    sources,
    checks,
    after_s,
    cutoff_s,
    max_age_s,
    external_observation,
    measurement_profiles=None,
    receipts=None,
):
    """Review a host-pinned ledger snapshot. A historical review needs its original snapshot."""
    from copy import deepcopy
    from .claim_evidence_verifier import verify_claims
    from .tool_result_integrity import inspect_result

    frozen = deepcopy(ledger)
    identity = dict(subject=subject, scope=scope, revision=revision)
    if (
        external_observation is not False
        or not finite(after_s)
        or not subject
        or not isinstance(checks, (list, tuple))
        or not checks
        or not all(isinstance(k, str) and k.strip() for k in checks)
        or not all(
            isinstance(sources[k], (list, tuple))
            and len(sources[k]) == 2
            and all(isinstance(v, str) and v for v in sources[k])
            for k in ("sensor", "maintenance", "check")
        )
        or len({tuple(sources[k]) for k in ("sensor", "maintenance", "check")}) != 3
    ):
        raise ValueError("invalid closure policy")
    chain = frozen.verify_chain()
    if not chain["ok"] or chain["head_hash"] != expected_head:
        raise ValueError("unverified head")
    events = []
    rejected = []
    for row in frozen.records:
        obs = row["observation"]
        if any(obs.get(k) != v for k, v in identity.items()):
            continue
        tool = row["proposed_action"]
        kind = obs.get("kind")
        role = (
            "check"
            if kind == "post_repair_check"
            else "maintenance"
            if kind == "maintenance"
            else "sensor"
        )
        if (tool["server"], tool["tool_name"]) != tuple(sources[role]):
            continue
        recorded = row["timestamp_s"]
        outcome = row["execution_outcome"]
        if (
            row["scenario_id"] != frozen.scenario_id
            or row["policy_decision"] != "ALLOW"
            or row["executed_action"]["forwarded"] is not True
            or outcome["is_error"]
            or outcome.get("integrity", {"complete": True}).get("complete") is not True
            or obs.get("complete") is not True
            or not inspect_result(obs)["complete"]
            or obs.get("mode") != "live"
            or "received_at_s" not in obs
            or not available(
                obs, recorded_at_s=recorded, cutoff_s=cutoff_s, clock=clock
            )
        ):
            raise ValueError("untrusted closure observation")
        if (
            measurement_profiles is not None
            and kind == "normal"
            and obs["observed_at_s"] > after_s
        ):
            from .measurement_contract import assess

            check = assess(
                obs,
                measurement_profiles.get("normal", {}),
                recorded_at_s=recorded,
                cutoff_s=cutoff_s,
                after_s=after_s,
                receipts=receipts,
                prefix=expected_head,
            )
            if not check["eligible"]:
                rejected.append(
                    dict(
                        hash=row["chain_proof"]["event_hash"],
                        reasons=check["reasons"],
                        observed_at_s=obs["observed_at_s"],
                        recorded_at_s=recorded,
                        classification=check.get("classification", "unconfirmed"),
                    )
                )
                continue
        if role == "maintenance" and cutoff_s - obs["observed_at_s"] > max_age_s:
            continue
        if role != "check":
            events.append(
                dict(
                    obs,
                    source=role,
                    event_id=row["chain_proof"]["event_hash"],
                    recorded_at_s=recorded,
                )
            )
    timeline = recovery_timeline(
        events,
        **identity,
        clock=clock,
        source="sensor",
        maintenance_source="maintenance",
        cutoff_s=cutoff_s,
        after_s=after_s,
        max_age_s=max_age_s,
    )
    # A rejected sample breaks continuity for this entire review window.
    if rejected:
        timeline.update(normal_events=[], recovery_supported=False)
        if timeline["alarm"] in ("cleared", "pending"):
            timeline["alarm"] = "unknown"
        timeline["transitions"].append(
            dict(
                event_id=None,
                connection=timeline["connection"],
                alarm=timeline["alarm"],
                reason="review_window_contains_rejection",
                rejected_events=[item["hash"] for item in rejected],
            )
        )
    claims = verify_claims(
        frozen,
        [
            dict(identity, predicate="repair_verified", check_id=c, after_s=after_s)
            for c in checks
        ],
        expected_head=expected_head,
        measurement_profiles=measurement_profiles,
        receipts=receipts,
        trusted_sources={"repair_verified": [tuple(sources["check"])]},
        now_s=cutoff_s,
        max_age_s=max_age_s,
    )
    return dict(
        timeline,
        head=expected_head,
        checks=claims["claims"],
        function_verified=claims["all_verified"],
        **(
            {"rejected_measurements": rejected}
            if measurement_profiles is not None
            else {}
        ),
        closure_supported=not rejected
        and timeline["recovery_supported"]
        and claims["all_verified"],
    )
