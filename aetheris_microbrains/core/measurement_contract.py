"""Host-pinned scalar measurement checks. No file access or inferred conversions."""

import math
import hashlib
import json
from .temporal_evidence import available, finite

UNITS = {
    "volume_rate": {"m3/h": 1.0, "L/s": 3.6},
    "angle": {"rad": 1.0, "deg": math.pi / 180},
    "angular_rate": {"rad/s": 1.0, "deg/s": math.pi / 180},
    "length": {"m": 1.0, "mm": 0.001},
    "duration": {"s": 1.0, "ms": 0.001},
    "mass": {"kg": 1.0, "g": 0.001},
    "force": {"N": 1.0, "kN": 1000.0},
    "torque": {"Nm": 1.0, "Nmm": 0.001},
    "energy": {"J": 1.0},
}
TASKS = ("scalar", "trend", "peak", "frequency")


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def convert(value, quantity, unit, target):
    if not finite(value):
        raise ValueError("invalid scalar")
    table = UNITS[quantity]
    result = value * table[unit] / table[target]
    if not finite(result):
        raise ValueError("invalid conversion")
    return result


def binding(obs):
    return {
        k: obs[k]
        for k in (
            "subject",
            "scope",
            "revision",
            "clock",
            "mode",
            "observed_at_s",
            "measurement",
        )
    }


# Properties retained by a documented transformation. Unknown steps fail closed.
_LOST = {
    "convert": set(),
    "center": {"level", "peak", "mean"},
    "standardize": {"level", "peak", "mean", "scale"},
    "mean": {"shape", "peak", "level", "scale"},
    "similarity": {"level", "peak", "mean", "scale"},
    "confidence": {"level", "peak", "mean", "scale", "shape"},
}


def metric_support(descriptor, *, claim, expected_digest, subject, cutoff_s):
    """The host pins the descriptor. Applicability by itself never proves a claim."""
    unit = None
    lost = set()
    reasons = []
    try:
        d = descriptor
        if (
            digest(d) != expected_digest
            or d["subject"] != subject
            or type(d["version"]) is not int
            or d["version"] != 1
        ):
            reasons.append("unbound_metric")
        if not (
            d["sources"]
            and isinstance(d["sources"], list)
            and all(isinstance(s, str) and s.strip() for s in d["sources"])
            and all(
                isinstance(d[k], str) and d[k].strip()
                for k in ("quantity", "unit", "profile", "clock")
            )
        ):
            reasons.append("missing_lineage")
        if not (
            all(
                finite(t)
                for t in (d["start_s"], d["end_s"], d["available_s"], cutoff_s)
            )
            and d["start_s"] < d["end_s"] <= d["available_s"] <= cutoff_s
        ):
            reasons.append("unavailable_window")
        if not (
            type(d["valid"]) is int
            and type(d["expected"]) is int
            and d["valid"] == d["expected"] > 0
            and finite(d["largest_gap_s"])
            and d["largest_gap_s"] == 0
        ):
            reasons.append("incomplete_window")
        if not isinstance(d["steps"], list) or not 1 <= len(d["steps"]) <= 32:
            raise ValueError
        unit = d["unit"]
        for step in d["steps"]:
            op = step["operation"]
            if not step["revision"] or not isinstance(step["parameters"], dict):
                raise ValueError
            lost.update(_LOST[op])
            if op == "convert":
                target = step["parameters"]["to"]
                convert(1, d["quantity"], unit, target)
                unit = target
            if op in ("standardize", "similarity"):
                spread = step["parameters"]["spread"]
                if not finite(spread) or spread <= 0:
                    reasons.append("degenerate_signal")
        if claim not in ("level", "scale", "shape", "mean", "peak") or claim in lost:
            reasons.append("inapplicable_metric")
    except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
        reasons.append("invalid_metric")
    return dict(
        authority=False,
        output_unit=unit,
        applicable=not reasons,
        reasons=reasons,
        lost=sorted(lost),
        needed=None
        if not reasons
        else "fresh_absolute_samples"
        if claim in ("level", "peak", "mean", "scale")
        else "complete_raw_window",
    )


def _single(
    observation, profile, *, recorded_at_s, cutoff_s, after_s=None, receipts=None
):
    """Receipts must come from the trusted host, never from the observation."""
    reasons = []
    result = dict(authority=False, eligible=False, reasons=reasons)
    try:
        o = observation
        m = o["measurement"]
        task = profile["task"]
        if "derived" in m or "derived" in o or "metric_digest" in profile:
            d = m["derived"]
            support = metric_support(
                d,
                claim="level",
                expected_digest=profile["metric_digest"],
                subject=o["subject"],
                cutoff_s=cutoff_s,
            )
            reasons.extend(support["reasons"])
            if not support["applicable"]:
                return result
            if (
                "derived" in o
                or d["quantity"] != profile["quantity"]
                or d["clock"] != o["clock"]
                or d["end_s"] != o["observed_at_s"]
                or d["available_s"] > recorded_at_s
                or support["output_unit"] != m["unit"]
            ):
                reasons.append("metric_identity_mismatch")
        if "value" in o and (not finite(o["value"]) or o["value"] != m["value"]):
            reasons.append("scalar_conflict")
        if "units" in o and o["units"] != m["unit"]:
            reasons.append("unit_conflict")
        if any(
            type(profile[k]) is not bool
            for k in ("require_reference", "require_window")
            if k in profile
        ):
            raise ValueError
        if not isinstance(profile["clock"], str) or not profile["clock"]:
            raise ValueError
        if (
            not isinstance(profile["input_unit"], str)
            or profile["input_unit"] not in UNITS[profile["quantity"]]
        ):
            raise ValueError
        if (
            task not in TASKS
            or type(m["measurement_version"]) is not int
            or m["measurement_version"] != 1
        ):
            raise ValueError
        if (
            o["mode"] != "live"
            or "received_at_s" not in o
            or not available(
                o,
                recorded_at_s=recorded_at_s,
                cutoff_s=cutoff_s,
                clock=profile["clock"],
            )
            or not finite(profile["max_age_s"])
            or not 0 <= cutoff_s - o["observed_at_s"] <= profile["max_age_s"]
            or (
                after_s is not None
                and (not finite(after_s) or o["observed_at_s"] <= after_s)
            )
        ):
            reasons.append("time_or_origin")
        for key in ("subject", "scope", "revision", "clock"):
            if not isinstance(o[key], str) or not o[key].strip():
                raise ValueError
        for key in (
            "channel",
            "quantity",
            "lineage",
            "source_revision",
            "calibration_revision",
        ):
            if (
                not isinstance(profile[key], str)
                or not profile[key].strip()
                or m[key] != profile[key]
            ):
                reasons.append(key)
        for key in ("frame", "axis", "polarity"):
            if key in profile or key in m:
                if (
                    key not in profile
                    or m[key] != profile[key]
                    or type(m[key]) is not type(profile[key])
                ):
                    reasons.append(key)
        lo, hi = profile["calibration_s"]
        if not finite(lo) or not finite(hi) or not lo <= o["observed_at_s"] <= hi:
            reasons.append("calibration")
        if m["unit"] != profile["input_unit"]:
            reasons.append("unexpected_unit")
        if "max_resolution" in profile:
            if (
                not finite(m["resolution"])
                or not finite(profile["max_resolution"])
                or not 0 < m["resolution"] <= profile["max_resolution"]
            ):
                reasons.append("resolution")
        value = convert(m["value"], profile["quantity"], m["unit"], profile["unit"])
        result.update(
            raw=m["value"], raw_unit=m["unit"], normalized=value, unit=profile["unit"]
        )
        if "range" in profile:
            low, high = profile["range"]
            if not all(map(finite, (low, high))) or not low <= value <= high:
                reasons.append("outside_range")
        if task != "scalar" or profile.get("require_window"):
            if not isinstance(m.get("window_ref"), str) or not m["window_ref"]:
                raise ValueError
            receipt = (receipts or {}).get(m.get("window_ref"))
            if not receipt:
                reasons.append("missing_window")
            else:
                start, end, ready = (
                    receipt["start_s"],
                    receipt["end_s"],
                    receipt["available_s"],
                )
                if (
                    receipt["version"] != 1
                    or receipt["binding"] != digest(binding(o))
                    or receipt["profile"] != digest(profile)
                    or not isinstance(receipt["samples_sha256"], str)
                    or len(receipt["samples_sha256"]) != 64
                    or receipt["supported"].get(task) is not True
                    or not all(map(finite, (start, end, ready)))
                    or not lo
                    <= start
                    < end
                    == o["observed_at_s"]
                    <= ready
                    <= recorded_at_s
                    or (after_s is not None and start <= after_s)
                ):
                    reasons.append("invalid_window")
        result["eligible"] = not reasons
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        reasons.append("invalid_contract")
    return result


def _bounds(value, profile, unit):
    u = profile.get("uncertainty")
    if u is None and profile.get("exact") is True:
        u = 0
    if not finite(u) or u < 0 or (u == 0 and profile.get("exact") is not True):
        return None
    d = convert(u, profile["quantity"], profile["unit"], unit)
    if d == 0:
        return [value, value] if u == 0 else None
    return [math.nextafter(value - d, -math.inf), math.nextafter(value + d, math.inf)]


def _classify(intervals, band):
    low, high = band
    if (
        not finite(low)
        or not finite(high)
        or low > high
        or any(x is None for x in intervals)
    ):
        return "insufficient"
    if all(low <= a <= b <= high for a, b in intervals):
        return "within_range"
    if all(b < low for _, b in intervals) or all(a > high for a, _ in intervals):
        return "outside_range"
    return "boundary_uncertain"


def _pair(o, p, recorded, cutoff, reference, after, receipts, band=None, prefix=None):
    from decimal import Decimal

    other = reference["observation"]
    ref = reference["profile"]
    rt = reference["recorded_at_s"]
    primary = _single(
        o, p, recorded_at_s=recorded, cutoff_s=cutoff, after_s=after, receipts=receipts
    )
    secondary = _single(
        other, ref, recorded_at_s=rt, cutoff_s=cutoff, after_s=after, receipts=receipts
    )
    r = dict(
        primary,
        eligible=False,
        asset="unresolved",
        mapping="unresolved",
        alternatives={},
        classification="insufficient",
        readings=[o, other],
        reference_reasons=secondary["reasons"],
    )
    if (
        set(primary["reasons"])
        - {"outside_range", "unexpected_unit", "source_revision"}
        or set(secondary["reasons"]) - {"outside_range"}
        or ref.get("require_reference")
        or p["lineage"] == ref["lineage"]
        or p.get("reference_lineage", ref["lineage"]) != ref["lineage"]
        or p["quantity"] != ref["quantity"]
        or any(o[k] != other[k] for k in ("subject", "scope", "revision", "clock"))
        or any(p.get(k) != ref.get(k) for k in ("frame", "axis", "polarity"))
        or not finite(p["max_skew_s"])
        or abs(o["observed_at_s"] - other["observed_at_s"]) > p["max_skew_s"]
    ):
        r["reasons"].append("reference_unusable")
        return r
    q = p["quantity"]
    x = primary["normalized"]
    y = convert(secondary["normalized"], q, ref["unit"], p["unit"])
    tol = p["tolerance"]
    low, high = p["range"]
    if not finite(tol) or tol < 0 or not finite(low) or not finite(high) or low > high:
        raise ValueError
    if band is not None:
        a, b = band
        if not finite(a) or not finite(b) or not low <= a <= b <= high:
            raise ValueError
        low, high = a, b
    intervals = [_bounds(x, p, p["unit"]), _bounds(y, ref, p["unit"])]
    agrees = abs(Decimal(str(x)) - Decimal(str(y))) <= Decimal(str(tol))
    state = _classify(intervals, (low, high))
    if state == "insufficient" and ((low <= x <= high) != (low <= y <= high)):
        state = "boundary_uncertain"
    r.update(
        agreement=agrees,
        intervals=intervals,
        classification=state,
        asset=state,
        mapping="consistent",
    )
    if not agrees:
        r["alternatives"] = {
            u: convert(r["raw"], q, u, p["unit"])
            for u in UNITS[q]
            if abs(convert(r["raw"], q, u, p["unit"]) - y) <= tol
        }
        r.update(
            mapping="suspect_scale" if r["alternatives"] else "disagreement",
            classification="disagreement",
            asset=_classify([intervals[1]], (low, high)),
        )
        r["reasons"].append("independent_disagreement")
    elif state != "within_range":
        r["reasons"].append(state)
        r["next_review"] = (
            "repeat_measurement" if state == "boundary_uncertain" else "inspect"
        )
    elif primary["eligible"] and secondary["eligible"]:
        r["eligible"] = True
        r["reference_receipt"] = dict(
            version=2,
            binding=digest(binding(o)),
            primary_hash=digest(o),
            reference_hash=digest(other),
            reference=reference,
            profile=digest(p),
            reference_profile=digest(ref),
            observed_at_s=other["observed_at_s"],
            lineage=ref["lineage"],
            available_s=float(max(recorded, rt)),
            recorded_at_s=float(recorded),
            after_s=float(after) if after is not None else None,
            band=[float(low), float(high)],
            intervals=intervals,
            prefix=prefix,
        )
    return r


def assess(
    observation,
    profile,
    *,
    recorded_at_s,
    cutoff_s,
    after_s=None,
    receipts=None,
    band=None,
    prefix=None,
):
    """Only trusted host receipts may supply the linked observations."""
    r = _single(
        observation,
        profile,
        recorded_at_s=recorded_at_s,
        cutoff_s=cutoff_s,
        after_s=after_s,
        receipts=receipts,
    )
    try:
        if not r["eligible"]:
            return r
        if band is not None and "range" in profile:
            low, high = profile["range"]
            if not all(map(finite, band)) or not low <= band[0] <= band[1] <= high:
                raise ValueError
        key = "reference:" + digest(binding(observation))
        ref = (receipts or {}).get(key)
        if (
            profile.get("require_reference")
            or profile.get("reference_lineage")
            or key in (receipts or {})
        ):
            if not ref or ref.get("version") != 2 or ref.get("available_s") > cutoff_s:
                raise ValueError
            pair = _pair(
                observation,
                profile,
                recorded_at_s,
                cutoff_s,
                ref["reference"],
                after_s,
                receipts,
                band,
                prefix,
            )
            if not pair["eligible"] or digest(pair["reference_receipt"]) != digest(ref):
                raise ValueError
            r["classification"] = "within_range"
        elif "uncertainty" in profile or "exact" in profile:
            bounds = _bounds(r["normalized"], profile, profile["unit"])
            for limit in (profile.get("range"), band):
                if limit is not None:
                    state = _classify([bounds], limit)
                    if state != "within_range":
                        r.update(eligible=False, classification=state)
                        r["reasons"].append(state)
                        break
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ):
        r["eligible"] = False
        r["reasons"].append("independent_reference_required")
    return r


def review(
    *,
    observation,
    profile,
    recorded_at_s,
    cutoff_s,
    reference=None,
    receipts=None,
    after_s=None,
    band=None,
    prefix=None,
):
    """Compare a pinned pair. Never mint normal evidence from proximity alone."""
    if reference is not None:
        return _pair(
            observation,
            profile,
            recorded_at_s,
            cutoff_s,
            reference,
            after_s,
            receipts,
            band,
            prefix,
        )
    return assess(
        observation,
        profile,
        recorded_at_s=recorded_at_s,
        cutoff_s=cutoff_s,
        after_s=after_s,
        receipts=receipts,
        band=band,
        prefix=prefix,
    )
