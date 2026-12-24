"""Offline comparisons. No actuation, service recommendation or remaining-life guarantee."""

import json
from itertools import product
from math import dist
from statistics import median, mean
from pathlib import Path
from .measurement_lab import require, interval
from .core.temporal_evidence import finite
from .core.measurement_contract import digest
from .process_archive import verify


def conditions(
    *, reference, observations, limits, tolerance, bias, slope_error, revision
):
    """Fit one environmental covariate within a matched operating regime."""
    lo, hi = interval(limits)
    require(revision and 3 <= len(reference) <= 5000 and 1 <= len(observations) <= 5000)
    require(all(finite(v) and v >= 0 for v in (bias, slope_error, tolerance)))
    require(
        all(
            r["healthy"] is True
            and r["quality"] is True
            and all(finite(r[k]) for k in ("ambient", "value", "time"))
            for r in reference
        )
    )
    regimes = {r["regime"] for r in reference}
    require(
        len(regimes) == 1
        and max(r["time"] for r in reference) < min(r["time"] for r in observations)
    )
    x = [r["ambient"] for r in reference]
    y = [r["value"] for r in reference]
    mx, my = mean(x), mean(y)
    denom = sum((v - mx) ** 2 for v in x)
    require(denom > 0)
    slope = sum((v - mx) * (w - my) for v, w in zip(x, y)) / denom
    rows = []
    for r in observations:
        t, v = r.get("ambient"), r.get("value")
        require(finite(r["time"]))
        raw = None if not finite(v) else not lo <= v <= hi
        item = dict(
            raw_violation=raw, status="insufficient", next_check="independent_reference"
        )
        rows.append(item)
        if (
            r.get("quality") is not True
            or not finite(t)
            or raw is None
            or r["regime"] not in regimes
            or t - bias < min(x)
            or t + bias > max(x)
        ):
            continue
        residuals = [
            v - my - (slope + b) * (t + a - mx)
            for a, b in product((-bias, bias), (-slope_error, slope_error))
        ]
        low, high = min(residuals), max(residuals)
        flag = low > tolerance or high < -tolerance
        status = (
            "persistent_deviation"
            if flag
            else "consistent"
            if low >= -tolerance and high <= tolerance
            else "ambiguous"
        )
        item.update(
            status=status,
            raw_residual=v - my,
            adjusted=[low, high],
            hypotheses={
                "persistent_deviation": ["process", "unmodelled_factor", "combined"],
                "consistent": ["operating_conditions"],
                "ambiguous": ["process", "sensor", "compensation", "combined"],
            }[status],
            next_check="repeat_at_reference_load"
            if flag
            else "independent_reference"
            if raw or status == "ambiguous"
            else None,
        )
    scores = {}
    for name in ("raw", "adjusted"):
        pairs = []
        for r, q in zip(observations, rows):
            if type(r.get("changed")) is not bool:
                continue
            prediction = (
                q["raw_violation"]
                if name == "raw"
                else (
                    None
                    if q["status"] in ("ambiguous", "insufficient")
                    else q["status"] == "persistent_deviation"
                )
            )
            pairs.append((prediction, r["changed"]))
        scores[name] = dict(
            labelled=len(pairs),
            abstained=sum(a is None for a, _ in pairs),
            misses=sum(a is False and y for a, y in pairs),
            false_alarms=sum(a is True and not y for a, y in pairs),
        )
    return dict(
        authority=False,
        revision=revision,
        reference_digest=digest(reference),
        slope=slope,
        rows=rows,
        scores=scores,
    )


def _point(view, point):
    # Input is (u,v,z) in pixels and metres. Camera-to-world rigid transform.
    require(len(point) == 3 and all(map(finite, point)) and point[2] > 0)
    u, v, z = point
    fx, fy, cx, cy = view["intrinsics"]
    require(all(map(finite, (fx, fy, cx, cy))) and min(fx, fy) > 0)
    camera = [(u - cx) * z / fx, (v - cy) * z / fy, z]
    return [
        sum(a * b for a, b in zip(row, camera)) + t
        for row, t in zip(view["rotation"], view["translation"])
    ]


def revisit(*, first, second, tolerance_m, max_pose_error_m, min_overlap):
    """Aligned landmark comparison. Inputs are supplied by an optional perception host."""
    require(
        all(finite(a) and a >= 0 for a in (tolerance_m, max_pose_error_m, min_overlap))
        and 0 < min_overlap <= 1
    )
    result = dict(
        authority=False, function_verified=False, source=digest([first, second])
    )
    if not first.get("target") or first["target"] != second.get("target"):
        return dict(result, status="uncertain_identity")
    if any(
        not first.get(k) or first[k] != second.get(k)
        for k in ("frame", "calibration", "clock")
    ):
        return dict(result, status="pose_unreliable")
    require(
        finite(first["time"])
        and finite(second["time"])
        and first["time"] < second["time"]
    )
    for v in (first, second):
        require(
            finite(v["error_m"]) and v["error_m"] >= 0 and 0 < len(v["points"]) <= 4096
        )
        mat = v["rotation"]
        require(
            len(mat) == len(v["translation"]) == 3
            and all(map(finite, v["translation"]))
            and all(len(row) == 3 and all(map(finite, row)) for row in mat)
        )
        if any(
            abs(sum(x * y for x, y in zip(a, b)) - int(i == j)) > 1e-6
            for i, a in enumerate(mat)
            for j, b in enumerate(mat)
        ):
            return dict(result, status="pose_unreliable")
        a, b, c = mat
        if (
            sum(
                c[i]
                * (a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3])
                for i in range(3)
            )
            < 0
        ):
            return dict(result, status="pose_unreliable")
    p, q = first["points"], second["points"]
    target = {
        k
        for k in p.keys() | q.keys()
        if p.get(k, {}).get("role") == "target" or q.get(k, {}).get("role") == "target"
    }
    differences = {}
    for k in sorted(p.keys() & q.keys()):
        if not all(
            r[k].get("visible") is True and r[k].get("uvz") is not None for r in (p, q)
        ):
            continue
        if p[k]["role"] != q[k]["role"]:
            return dict(result, status="uncertain_identity")
        differences[k] = [
            y - x
            for x, y in zip(_point(first, p[k]["uvz"]), _point(second, q[k]["uvz"]))
        ]
    anchors = [d for k, d in differences.items() if p[k]["role"] == "fixed"]
    common = [d for k, d in differences.items() if k in target]
    result.update(overlap=len(common) / max(len(target), 1), anchors=len(anchors))
    if len(anchors) < 3 or not common or result["overlap"] < min_overlap:
        return dict(result, status="insufficient_overlap")
    offset = list(map(median, zip(*anchors)))
    error = max(dist(d, offset) for d in anchors) + first["error_m"] + second["error_m"]
    if error > max_pose_error_m or dist(offset, [0] * 3) > max_pose_error_m:
        return dict(result, status="pose_unreliable")
    peak = max(dist(d, offset) for d in common)
    return dict(
        result,
        registration_error_m=error,
        peak_m=peak,
        translation_residual=offset,
        status="change_supported"
        if peak - error > tolerance_m
        else "visible_geometry_consistent"
        if peak + error <= tolerance_m
        else "ambiguous",
    )


def cycles(
    *,
    path,
    sha256,
    onset,
    intervention,
    max_gap,
    forecast_horizon,
    reference_cycle=None,
):
    """Read solver exports only. The caller pins the thresholds before inspection."""
    with Path(path).open("rb") as f:
        verify(f, sha256, 8 << 20)
        source = json.load(f)
    require(
        source["units"] == ["cycle", "N", "fraction"]
        and source["revision"]
        and finite(source["mesh_m"])
        and source["mesh_m"] > 0
    )
    require(
        all(map(finite, (onset, intervention, max_gap, forecast_horizon)))
        and 0 < onset < intervention <= 1
        and max_gap > 0
        and forecast_horizon > 0
    )
    rows = source["samples"]
    require(2 <= len(rows) <= 50000)
    for t, load, d, u in rows:
        require(
            type(t) is int
            and t >= 0
            and all(map(finite, (load, d, u)))
            and 0 <= d <= 1
            and 0 <= u <= 1
        )
    require(
        all(
            0 < b[0] - a[0] <= max_gap and a[2] - a[3] <= b[2] + b[3]
            for a, b in zip(rows, rows[1:])
        )
    )

    def crossing(threshold):
        below = None
        for t, _, d, u in rows:
            if d + u < threshold:
                below = t
            if d - u >= threshold:
                return dict(
                    status="crossed" if below is not None else "left_censored",
                    interval=[below, t],
                )
        return dict(
            status="right_censored" if below == rows[-1][0] else "uncertain",
            last_below=below,
        )

    start, end = crossing(onset), crossing(intervention)
    if reference_cycle is not None:
        require(finite(reference_cycle))
        start["reference_covered"] = (
            start["status"] == "crossed"
            and start["interval"][0] < reference_cycle <= start["interval"][1]
        )
    scores = {}
    for method in ("persistence", "trend"):
        hits = []
        missed = false = excluded = 0
        j = 0
        for i in range(1, len(rows)):
            t, _, d, u = rows[i]
            if d + u >= intervention:
                break
            j = max(i + 1, j)
            while j < len(rows) and rows[j][0] < t + forecast_horizon:
                j += 1
            if j == len(rows) or rows[j][0] != t + forecast_horizon:
                excluded += 1
                continue
            future = rows[j]
            if future[2] - future[3] < intervention <= future[2] + future[3]:
                excluded += 1
                continue
            slope = (
                0
                if method == "persistence"
                else (d - rows[i - 1][2]) / (t - rows[i - 1][0])
            )
            warn = d + slope * forecast_horizon >= intervention
            event = future[2] - future[3] >= intervention
            if warn and event:
                hits.append(future[0] - t)
            missed += event and not warn
            false += warn and not event
        scores[method] = dict(
            hits=len(hits),
            missed=missed,
            false_alarms=false,
            excluded=excluded,
            warning_horizon=median(hits) if hits else None,
        )
    return dict(
        authority=False,
        external_observation=True,
        solver_revision=source["revision"],
        mesh_m=source["mesh_m"],
        source=sha256,
        onset=start,
        intervention=end,
        forecast=scores,
        remaining_life=None,
    )


def compare_traces(*, baseline, current, band, source_unit, unit, quantity):
    """Two complete windows on the same sampling grid. Correlation is descriptive only."""
    from math import sqrt
    from .core.measurement_contract import convert

    low, high = interval(band)
    require(2 <= len(baseline) == len(current) <= 20000)
    missing = [
        i
        for i, (a, b) in enumerate(zip(baseline, current))
        if not finite(a) or not finite(b)
    ]
    if missing:
        return dict(
            authority=False,
            status="repeat_measurement",
            missing=missing,
            similarity=None,
        )
    x, y = (
        [convert(a, quantity, source_unit, unit) for a in v]
        for v in (baseline, current)
    )
    a, b = mean(x), mean(y)
    dx = [v - a for v in x]
    dy = [v - b for v in y]
    denominator = sqrt(sum(v * v for v in dx)) * sqrt(sum(v * v for v in dy))
    similarity = (
        None
        if not denominator
        else max(-1.0, min(1.0, sum(u * v for u, v in zip(dx, dy)) / denominator))
    )
    return dict(
        authority=False,
        unit=unit,
        baseline_mean=a,
        current_mean=b,
        change_fraction=(b - a) / abs(a) if a else None,
        similarity=similarity,
        status="mean_in_band" if low <= b <= high else "mean_outside_band",
        out_of_band_samples=sum(not low <= v <= high for v in y),
        source=digest([baseline, current]),
    )
