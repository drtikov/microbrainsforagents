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
