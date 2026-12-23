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


def assess(
    observation, profile, *, recorded_at_s, cutoff_s, after_s=None, receipts=None
):
    """Receipts must come from the trusted host, never from the observation."""
    reasons = []
    result = dict(authority=False, eligible=False, reasons=reasons)
    try:
        o = observation
        m = o["measurement"]
        task = profile["task"]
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
        if profile.get("require_reference"):
            ref = (receipts or {}).get("reference:" + digest(binding(o)))
            if (
                not ref
                or ref.get("agrees") is not True
                or ref.get("binding") != digest(binding(o))
                or ref.get("lineage") != profile["reference_lineage"]
                or not finite(ref["observed_at_s"])
                or (after_s is not None and ref["observed_at_s"] <= after_s)
                or not finite(profile["max_skew_s"])
                or abs(ref["observed_at_s"] - o["observed_at_s"])
                > profile["max_skew_s"]
                or ref.get("profile") != digest(profile)
                or not finite(ref["available_s"])
                or not o["observed_at_s"] <= ref["available_s"] <= recorded_at_s
                or not ref.get("lineage")
                or ref["lineage"] == profile["lineage"]
            ):
                reasons.append("independent_reference_required")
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


def review(
    *, observation, profile, recorded_at_s, cutoff_s, reference=None, receipts=None
):
    """Compare two independently sourced readings without changing either."""
    args = dict(recorded_at_s=recorded_at_s, cutoff_s=cutoff_s, receipts=receipts)
    r = assess(observation, profile, **args)
    r.update(asset="unresolved", mapping="unresolved", alternatives={})
    if not reference:
        return r
    other = reference["observation"]
    ref = reference["profile"]
    check = assess(
        other,
        ref,
        recorded_at_s=reference["recorded_at_s"],
        cutoff_s=cutoff_s,
        receipts=receipts,
    )
    if (
        not check["eligible"]
        or set(r["reasons"])
        - {
            "outside_range",
            "unexpected_unit",
            "source_revision",
            "independent_reference_required",
        }
        or profile["lineage"] == ref["lineage"]
        or profile.get("reference_lineage", ref["lineage"]) != ref["lineage"]
        or profile["quantity"] != ref["quantity"]
        or any(
            observation[k] != other[k]
            for k in ("subject", "scope", "revision", "clock")
        )
        or not finite(profile["max_skew_s"])
        or abs(observation["observed_at_s"] - other["observed_at_s"])
        > profile["max_skew_s"]
    ):
        r["reasons"].append("reference_unusable")
        r["eligible"] = False
        return r
    q = profile["quantity"]
    actual = convert(check["normalized"], q, ref["unit"], profile["unit"])
    tol = profile["tolerance"]
    low, high = profile["range"]
    if not finite(tol) or tol < 0:
        raise ValueError("invalid tolerance")
    r["asset"] = "within_range" if low <= actual <= high else "outside_range"
    if abs(r["normalized"] - actual) > tol:
        r["alternatives"] = {
            u: convert(r["raw"], q, u, profile["unit"])
            for u in UNITS[q]
            if abs(convert(r["raw"], q, u, profile["unit"]) - actual) <= tol
        }
        r["mapping"] = "suspect_scale" if r["alternatives"] else "disagreement"
        r["eligible"] = False
        r["reasons"].append("independent_disagreement")
    else:
        r["mapping"] = "consistent"
        r["reference_receipt"] = dict(
            agrees=True,
            observed_at_s=other["observed_at_s"],
            lineage=ref["lineage"],
            profile=digest(profile),
            available_s=max(recorded_at_s, reference["recorded_at_s"]),
            binding=digest(binding(observation)),
        )
    return r
