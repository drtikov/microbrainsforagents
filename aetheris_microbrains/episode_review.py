"""Read-only episode projection. Only a host callback can attest reviewer separation."""

from collections import Counter
from pathlib import Path
from .core.temporal_evidence import finite
from .core.measurement_contract import digest
from .measurement_lab import require
from .evidence_snapshot import snapshot, external_observation, ChainError
from .decision_review import decision_rows


def _episode(run, pin, row, cutoff, anchor, origin, attest):
    d, x, y = row["decision"], row["execution"], row["outcome"]
    key = [run, d["operation_id"], d["decision_id"]]
    action = x["action"] if x else None
    recommendation = row["recommendation"]
    h = d.get("horizon_s")
    start = d["as_of_s"] if anchor == "decision" else x and x["at_s"]
    end = start + h if finite(h) and h > 0 and start is not None else None
    times = d.get("feature_times")
    timed = bool(
        isinstance(times, list)
        and times
        and len(times) == len(d["evidence"])
        and d.get("clock")
        and all(
            isinstance(t, dict)
            and t.get("clock") == d["clock"]
            and all(
                finite(t.get(k)) and t[k] <= d["as_of_s"]
                for k in ("observed_s", "available_s", "recorded_s")
            )
            and t["observed_s"] <= t["available_s"] <= t["recorded_s"]
            for t in times
        )
    )
    if row["conflict"]:
        state = "conflicting"
    elif not x or x["at_s"] > cutoff:
        state = "unexecuted" if d["until_s"] <= cutoff else "pending"
    elif end is None or not finite(end) or end > d["until_s"]:
        state = "censored"
    elif cutoff < end:
        state = "pending"
    elif not y or y["at_s"] > cutoff:
        state = "missing"
    elif y["at_s"] < end or row["status"] not in ("success", "failure"):
        state = "censored"
    else:
        state = "observed"
    reasons = [] if state == "observed" else [state]
    if origin == "operational":
        if d.get("clock") != "utc" or not all(
            finite(p.get("recorded_s"))
            and p.get("as_of_s", p.get("at_s")) <= p["recorded_s"] <= cutoff
            for p in (d, x, y)
            if p
        ):
            reasons.append("recording_time_unverified")
    if not timed:
        reasons.append("feature_timing_unverified")
    if row["blocker"] and row["blocker"] != "failed_check":
        reasons.append(row["blocker"])
    if action not in recommendation["candidates"]:
        reasons.append("no_eligible_estimate")
    separation = "unknown"
    if attest and origin == "operational" and state == "observed":
        proof = attest(pin, tuple(key), row["citations"]["outcome"][0])
        if proof and all(
            isinstance(proof.get(k), str) and proof[k].strip()
            for k in ("operator", "reviewer", "source_lineage", "judge_lineage")
        ):
            separation = (
                "distinct"
                if (
                    proof["operator"] != proof["reviewer"]
                    and proof["source_lineage"] != proof["judge_lineage"]
                )
                else "shared"
            )
    if origin != "operational":
        reasons.append("non_operational_origin")
    if separation != "distinct":
        reasons.append("reviewer_unverified")
    return dict(
        schema="episode_review.v1",
        authority=False,
        identity=key,
        snapshot=pin,
        snapshot_integrity="verified",
        origin=origin,
        reviewer_separation=separation,
        decision_time_s=d["as_of_s"],
        execution_time_s=x and x["at_s"],
        as_of_s=cutoff,
        horizon_s=h,
        horizon_anchor=anchor,
        matures_s=end,
        followup=state,
        recommended=recommendation["selected"],
        action=action,
        override=bool(x and action != recommendation["selected"]),
        outcome=row["status"] if state == "observed" else None,
        observed_s=y and y["at_s"] if state == "observed" else None,
        probability=d["estimates"][action]["failure_probability"]
        if action in recommendation["candidates"]
        else None,
        citations=row["citations"],
        reasons=reasons,
        confirmation_eligible=not reasons,
        **{
            k: d.get(k)
            for k in (
                "asset",
                "endpoint",
                "regime",
                "policy_revision",
                "probability_source",
                "clock",
                "profile_digest",
            )
        },
    )


def explain(*, runs, as_of_s, anchor="execution", host=None):
    require(
        finite(as_of_s) and anchor in ("decision", "execution") and 0 < len(runs) <= 32
    )
    accepted = {}
    event_count = 0
    rejected = []
    for spec in sorted(runs, key=lambda s: s["expected_sha256"]):
        try:
            events, pin, _ = snapshot(
                Path(spec["root"]), max_bytes=64 << 20, forensic=True
            )
            require(pin == spec["expected_sha256"])
            event_count += len(events)
            require(event_count <= 100000)
            run = events[0].run_id
            hashes = [e.hash for e in events]
            old = accepted.get(run)
            if old:
                n = min(len(old[0]), len(hashes))
                if old[0][:n] != hashes[:n]:
                    raise RuntimeError("divergent run histories")
                if len(old[0]) >= len(hashes):
                    continue
            origin = "external" if external_observation(events) else "unknown"
            if origin == "unknown" and any(
                e.payload.get("synthetic") is True
                or e.payload.get("probability_source") == "fixture"
                for e in events
            ):
                origin = "synthetic"
            if origin == "unknown" and host:
                origin = host.origin(pin, run)
                require(origin in ("unknown", "synthetic", "external", "operational"))
            # Exclude evidence arriving after the requested prefix.
            visible = []
            for event in events:
                payload = event.payload
                if payload.get("phase") in ("decision", "execution", "outcome"):
                    at = (
                        payload.get("as_of_s")
                        if payload["phase"] == "decision"
                        else payload.get("at_s")
                    )
                    if finite(at) and at > as_of_s:
                        continue
                    if any(
                        k in payload and finite(payload[k]) and payload[k] > as_of_s
                        for k in ("available_s", "recorded_s")
                    ):
                        continue
                visible.append(event)
            rows = decision_rows(visible)
            items = [
                _episode(
                    run,
                    pin,
                    row,
                    as_of_s,
                    anchor,
                    origin,
                    host.attest if host else None,
                )
                for row in rows.values()
                if row["decision"]["as_of_s"] <= as_of_s
            ]
            accepted[run] = (hashes, items)
        except (
            ChainError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
            AttributeError,
            ArithmeticError,
            IndexError,
        ) as err:
            rejected.append(type(err).__name__)
    items = sorted(
        (e for _, part in accepted.values() for e in part), key=lambda e: e["identity"]
    )
    return dict(
        authority=False,
        episodes=items,
        accepted_runs=len(accepted),
        rejected_runs=rejected,
        counts=dict(Counter(e["followup"] for e in items)),
        total=len(items),
        digest=digest(items),
        ok=not rejected,
    )


def attempt(*, observation, profile, reference=None, **context):
    """Explain one attempt without producing an affirmative receipt."""
    from .core.measurement_contract import review

    result = review(
        observation=observation, profile=profile, reference=reference, **context
    )
    return attempt_record(result, observation, profile, reference, context)


def attempt_record(result, observation, profile, reference, context):
    return dict(
        authority=False,
        primary=digest(observation),
        profile=digest(profile),
        reference=digest(reference["observation"]) if reference else None,
        reference_profile=digest(reference["profile"]) if reference else None,
        reference_recorded_s=reference["recorded_at_s"] if reference else None,
        timing={
            k: context.get(k)
            for k in ("recorded_at_s", "after_s", "cutoff_s", "prefix")
        },
        band=context.get("band") or profile.get("range"),
        intervals=result.get("intervals"),
        reasons=result["reasons"],
        reference_reasons=result.get("reference_reasons", []),
        eligible=result["eligible"],
        classification=result.get("classification", "unconfirmed"),
        next_review=result.get("next_review"),
    )
