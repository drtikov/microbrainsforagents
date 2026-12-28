"""Advisory vision results are scoped to exactly one recorded observation."""


def validate_hint(reply, frame):
    if not isinstance(reply, dict):
        return None
    if any(
        key not in reply
        or type(reply[key]) is not type(frame[key])
        or reply[key] != frame[key]
        for key in ("epoch", "seq", "pose", "calibration", "asset")
    ):
        return None
    latency = reply.get("latency_ms")
    if type(latency) is not int or not 0 <= latency <= 2000:
        return None
    view = reply.get("view")
    return view if view in ("left", "right", "refresh") else None


def forecast_score(outcomes):
    """Score only withheld transitions. A prediction cannot serve as a reading."""
    groups = {}
    for row in outcomes:
        if (
            row["split"] != "heldout"
            or row["observed_source"] != "simulator"
            or type(row["resolved"]) is not bool
        ):
            raise ValueError("unusable transition label")
        for estimator in ("persistence", "paired", "cosmos"):
            result = groups.setdefault(
                (row["family"], estimator),
                dict(total=0, supported=0, squared=0, wrong_confident=0),
            )
            result["total"] += 1
            p = row.get(estimator)
            if p is None:
                continue
            if type(p) not in (int, float) or not 0 <= p <= 1:
                raise ValueError("invalid probability")
            error = abs(p - int(row["resolved"]))
            result["supported"] += 1
            result["squared"] += error**2
            result["wrong_confident"] += int(error >= 0.9)
    return [
        dict(
            family=family,
            estimator=name,
            coverage=r["supported"] / r["total"],
            brier=r["squared"] / r["supported"] if r["supported"] else None,
            wrong_confident=r["wrong_confident"],
        )
        for (family, name), r in groups.items()
    ]


def validate_chunk(chunk, profile):
    """Only accept proposals matching the enrolled decoder and current scene."""
    import math

    for field in (
        "embodiment",
        "joints",
        "units",
        "frame",
        "generation",
        "decoder",
        "gripper",
    ):
        if not profile.get(field) or profile[field] != chunk.get(field):
            raise ValueError("action contract mismatch")
    values = chunk["actions"]
    if not 0 < len(values) <= profile["horizon"]:
        raise ValueError("invalid action horizon")
    limits = profile["limits"]
    if len(limits) != len(profile["joints"]):
        raise ValueError("invalid joint limits")
    for row in values:
        if len(row) != len(limits) or any(
            type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi
            for x, (lo, hi) in zip(row, limits)
        ):
            raise ValueError("unusable action proposal")
    return tuple(values[0])
