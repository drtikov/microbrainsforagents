"""Offline window analysis and non-actuating inspection review."""

import math
from itertools import combinations
from .core.measurement_contract import digest, binding, TASKS
from .core.temporal_evidence import finite
from .core.decision_economics import expected_cost


def require(condition):
    if not condition:
        raise ValueError("invalid study contract")


def interval(v):
    require(
        isinstance(v, list) and len(v) == 2 and all(map(finite, v)) and v[0] <= v[1]
    )
    return v


def window(*, observation, profile, samples, available_s):
    """Samples are ordered [measurement seconds, value, receipt seconds, optional reference clock]."""
    require(2 <= len(samples) <= 16384 and finite(available_s))
    require(
        all(
            len(s) == len(samples[0])
            and len(s) in (3, 4)
            and all(map(finite, s))
            and s[0] <= s[2] <= available_s
            for s in samples
        )
    )
    ts = [s[0] for s in samples]
    values = [s[1] for s in samples]
    require(ts[-1] == observation["observed_at_s"])
    dt = profile["period_s"]
    require(finite(dt) and dt > 0)
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    require(min(gaps) > 0)
    missing = sum(max(0, round(g / dt) - 1) for g in gaps)
    jitter = max(abs(g / dt - max(1, round(g / dt))) for g in gaps)
    lo, hi = interval(profile["rails"])
    clip = sum(v <= lo or v >= hi for v in values) / len(values)
    span = ts[-1] - ts[0]
    drift = None
    if len(samples[0]) == 4:
        require(all(a[3] < b[3] for a, b in zip(samples, samples[1:])))
        drift = abs(span / (samples[-1][3] - samples[0][3]) - 1) * 1e6
    quality = dict(
        missing=missing,
        jitter=jitter,
        clip=clip,
        gap_s=max(gaps),
        drift_ppm=drift,
        duration_s=span,
        rate_hz=1 / dt,
        noise_ratio=None,
        leakage=None,
    )
    # A declared coherent tone is required for this bounded spectral diagnostic.
    if "tone_hz" in profile and not missing and jitter < 1e-5:
        tone = profile["tone_hz"]
        require(finite(tone) and 0 < tone < 0.5 / dt)
        n = len(values)
        k = round(n * dt * tone)
        if 0 < k < n / 2:
            avg = sum(values) / n
            centered = [v - avg for v in values]
            power = sum(v * v for v in centered)

            def fraction(freq):
                return min(
                    1.0,
                    2
                    * sum(
                        sum(
                            v * f(2 * math.pi * i * dt * freq)
                            for i, v in enumerate(centered)
                        )
                        ** 2
                        for f in (math.sin, math.cos)
                    )
                    / (n * power),
                )

            if power > 0:
                quality["leakage"] = 1 - fraction(k / (n * dt))
                if abs(n * dt * tone - k) < 1e-6:
                    quality["noise_ratio"] = quality["leakage"]
    supported = {}
    for task, limits in profile["limits"].items():
        require(
            task in TASKS
            and {"jitter", "clip", "missing", "gap_s", "duration_s", "rate_hz"}
            <= set(limits)
        )
        require(all(k in quality and finite(v) and v >= 0 for k, v in limits.items()))
        ok = all(
            quality[k] is not None
            and (quality[k] >= v if k in ("duration_s", "rate_hz") else quality[k] <= v)
            for k, v in limits.items()
        )
        if task in ("frequency", "peak"):
            ok = (
                ok
                and not missing
                and not clip
                and profile.get("resampled", False) is False
            )
        if task == "frequency":
            ok = ok and "leakage" in limits and "noise_ratio" in limits
        supported[task] = ok
    return dict(
        authority=False,
        version=1,
        binding=digest(binding(observation)),
        profile=digest(profile),
        samples_sha256=digest(samples),
        start_s=ts[0],
        end_s=ts[-1],
        available_s=available_s,
        quality=quality,
        supported=supported,
    )


def shortlist(
    options, candidates, allowed, *, priors=None, unit=None, loss=None, used_lineages=()
):
    rows = {}
    excluded = []
    require(len(options) <= 64 and len(candidates) <= 64 and isinstance(allowed, list))
    if priors is not None:
        require(unit and finite(loss) and loss >= 0 and 1 <= len(priors) <= 16)
        for prior in priors:
            require(
                set(prior) == set(candidates)
                and all(finite(p) and p >= 0 for p in prior.values())
                and abs(sum(prior.values()) - 1) < 1e-8
            )
    for name, o in options.items():
        if (
            name not in allowed
            or o.get("read_only") is not True
            or o.get("available") is not True
            or not o.get("lineage")
            or o["lineage"] in used_lineages
        ):
            excluded.append(name)
            continue
        model = o["outcomes"]
        parts = {}
        for h in candidates:
            probs = model[h]
            require(
                1 <= len(probs) <= 32
                and all(finite(v) and 0 <= v <= 1 for v in probs.values())
                and abs(sum(probs.values()) - 1) < 1e-8
            )
            for y, p in probs.items():
                if p:
                    parts.setdefault(y, []).append(h)
        row = rows[name] = dict(
            worst_remaining=max(map(len, parts.values())), partitions=parts
        )
        if priors is not None:
            require(o["unit"] == unit)
            cost = expected_cost(o["cost"])["conservative"]
            row["net"] = [
                loss
                * (
                    sum(
                        max(prior[h] * model[h][y] for h in members)
                        for y, members in parts.items()
                    )
                    - max(prior.values())
                )
                - cost
                for prior in priors
            ]
    winners = []
    if rows and priors is None:
        best = min(r["worst_remaining"] for r in rows.values())
        if best < len(candidates):
            winners = [k for k, v in rows.items() if v["worst_remaining"] == best]
    elif rows:
        for i in range(len(priors)):
            best = max(r["net"][i] for r in rows.values())
            chosen = [
                k
                for k, r in rows.items()
                if best > 0 and math.isclose(r["net"][i], best)
            ]
            winners = chosen if i == 0 else [k for k in winners if k in chosen]
    return dict(
        options=rows,
        excluded=excluded,
        ties=winners,
        recommendation=winners[0] if len(winners) == 1 else None,
    )


def alternatives(
    *,
    models,
    readings,
    required,
    effects=None,
    allowed=(),
    options=None,
    resolution=None,
    priors=None,
    loss=None,
    unit=None,
    gate_decision="escalate",
):
    """Host supplies prequalified intervals including instrument and model uncertainty."""
    require(
        isinstance(models, dict)
        and 1 <= len(models) <= 64
        and required
        and len(readings) <= 256
    )
    require(all(isinstance(m, dict) and 1 <= len(m) <= 128 for m in models.values()))
    for model in models.values():
        for limits in model.values():
            interval(limits)
    observed = {}
    conflict = False
    for r in readings:
        if r.get("eligible") is not True:
            continue
        k = r["metric"]
        lo, hi = interval(r["interval"])
        a, b = observed.get(k, (lo, hi))
        observed[k] = max(a, lo), min(b, hi)
        conflict |= observed[k][0] > observed[k][1]
    missing = sorted(set(required) - observed.keys())
    remaining = []
    for h, m in models.items():
        if all(
            k not in m or (interval(m[k])[0] <= hi and m[k][1] >= lo)
            for k, (lo, hi) in observed.items()
        ):
            remaining.append(h)
    status = "multiple_candidates"
    if conflict:
        status = "conflict"
    elif missing:
        status = "missing_evidence"
    elif not remaining:
        status = "outside_model"
    elif len(remaining) == 1:
        status = (
            "single_candidate"
            if set(observed) <= models[remaining[0]].keys()
            else "missing_evidence"
        )
    elif resolution and set(resolution) == set().union(
        *(set(models[h]) for h in remaining)
    ):
        require(all(finite(v) and v >= 0 for v in resolution.values()))
        if all(
            k in models[a]
            and k in models[b]
            and all(
                abs(x - y) <= eps
                for x, y in zip(interval(models[a][k]), interval(models[b][k]))
            )
            for a, b in combinations(remaining, 2)
            for k, eps in resolution.items()
        ):
            status = "equivalent_in_declared_scope"
    findings = {}
    for k, bounds in (effects or {}).items():
        lo, hi = interval(bounds)
        if k not in observed or conflict:
            findings[k] = "unknown"
        else:
            a, b = observed[k]
            findings[k] = (
                "outside"
                if b < lo or a > hi
                else "inside"
                if lo <= a <= b <= hi
                else "uncertain"
            )
    report = dict(
        effects=findings,
        authority=False,
        causation_established=False,
        status=status,
        candidates=remaining if not conflict else [],
        missing=missing,
        observed=observed,
        recommendation=None,
        missing_predictions=sorted(
            {k for m in models.values() for k in observed if k not in m}
        ),
    )
    if (
        gate_decision == "allow"
        and options
        and not report["missing_predictions"]
        and len(remaining) > 1
        and status in ("multiple_candidates", "missing_evidence")
    ):
        report.update(
            shortlist(
                options,
                remaining,
                allowed,
                priors=priors,
                loss=loss,
                unit=unit,
                used_lineages={r.get("lineage") for r in readings},
            )
        )
    return report
