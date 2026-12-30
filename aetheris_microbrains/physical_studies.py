"""Bounded offline evaluation of local data. No model promotion or solver execution."""

from collections import defaultdict, Counter
from statistics import mean
from bisect import bisect_right

import json
import math
import random
import sqlite3
import zipfile
from pathlib import Path
from .core.measurement_contract import digest
from .core.temporal_evidence import finite
from .measurement_lab import require, interval, window


def study(kind, path, *, write_receipt=False):
    try:
        with Path(path).open("rb") as f:
            raw = f.read((16 << 20) + 1)
        require(len(raw) <= 16 << 20)
        data = json.loads(raw)
        require(isinstance(data, dict) and "host" not in data)
        if kind == "grouped":
            require(data["operation"] in ("read", "preview") or write_receipt)
            require(Path(data["workspace"]).resolve() == Path.cwd().resolve())
        from .diagnostic_episode import sequence, calibrate
        from .process_archive import inventory, mapping
        from .inspection_review import resolve, audit, passage, history
        from .inspection_physics import revisit, conditions, cycles, compare_traces
        from .inspection_study import readiness, demonstrate
        from .inspection_runtime import controls
        from .core.measurement_contract import metric_support
        from .task_view import project
        from .episode_review import explain, attempt
        from .grouped_calibration import grouped
        from .outcome_panels import panels
        from .diagnostic_adapters import isolated

        output = dict(
            metric=metric_support,
            traces=compare_traces,
            resolve=resolve,
            audit=audit,
            history=history,
            passage=passage,
            view=project,
            revisit=revisit,
            conditions=conditions,
            cycles=cycles,
            inspection=readiness,
            **{"context-trial": demonstrate, "inspection-runtime": controls},
            archive=inventory,
            explain=explain,
            attempt=attempt,
            grouped=grouped,
            mapping=mapping,
            panels=panels,
            sequence=sequence,
            calibrate=calibrate,
            information=lambda **kw: isolated("information", kw),
            electrical=lambda **kw: isolated("electrical", kw),
            window=window,
            transfer=transfer,
            channels=channels,
            structure=structure,
            degradation=degradation,
        )[kind](**data)
        output.update(authority=False, input_digest=digest(data))
        json.dumps(output, allow_nan=False)
        return output
    except (
        zipfile.BadZipFile,
        sqlite3.Error,
        RuntimeError,
        ImportError,
        ValueError,
        TypeError,
        ArithmeticError,
        KeyError,
        AttributeError,
        IndexError,
        RecursionError,
        OSError,
    ) as exc:
        return dict(
            ok=False,
            authority=False,
            error="invalid_study_input",
            kind=kind,
            reason=type(exc).__name__,
        )


def summary(vals):
    return mean(vals) if vals else None


def curve(points, grid):
    require(
        2 <= len(points) <= 16384
        and all(len(p) == 2 and all(map(finite, p)) for p in points)
    )
    x, y = zip(*points)
    require(all(b > a for a, b in zip(x, x[1:])))
    if grid[0] < x[0] or grid[-1] > x[-1]:
        return None

    def interp(t):
        j = min(len(x) - 1, bisect_right(x, t))
        return y[j - 1] + (y[j] - y[j - 1]) * (t - x[j - 1]) / (x[j] - x[j - 1])

    return [interp(t) for t in grid]


def transfer(
    *, manifest, rows, grid, inventory_only=False, split="grouped", coverage=0.9
):
    """Compare normalized force over stroke on an explicit common support."""
    require(split in ("grouped", "published") and 0 < coverage < 1 and finite(coverage))
    require(
        all(
            isinstance(manifest[k], str) and manifest[k].strip()
            for k in ("release", "license", "pairing", "schema")
        )
    )
    require(manifest["units"] == ["mm", "N"] and manifest["sha256"] == digest(rows))
    require(type(inventory_only) is bool)
    require(
        2 <= len(grid) <= 512
        and all(map(finite, grid))
        and all(a < b for a, b in zip(grid, grid[1:]))
    )
    require(
        0 < len(rows) <= 20000 and (inventory_only or len(rows) * len(grid) <= 2000000)
    )
    groups = defaultdict(list)
    ids = set()
    seen = {}
    simulated = {}
    rejected = Counter()
    for r in rows:
        lane = r[split]
        key = r["condition"]
        sid = r["simulation_id"]
        require(all(isinstance(v, str) and v for v in (key, sid, r["experiment_id"])))
        require(
            lane in ("train", "calibration", "evaluation")
            and r["experiment_id"] not in ids
        )
        ids.add(r["experiment_id"])
        for identity in (("condition", key), ("simulation", sid)):
            if seen.setdefault(identity, lane) != lane and split == "grouped":
                raise ValueError("split overlap")
        if r.get("available") is not True:
            rejected["missing"] += 1
            continue
        if key != r["simulation_condition"]:
            rejected["unmatched"] += 1
            continue
        if inventory_only:
            groups[lane, key].append(None)
            continue
        identity = (key, digest(r["simulated"]))
        require(simulated.setdefault(sid, identity) == identity)
        real, sim = (curve(r[k], grid) for k in ("measured", "simulated"))
        if real is None or sim is None:
            rejected["support"] += 1
            continue
        groups[lane, key].append((real, sim))
    report = dict(
        protocol_digest=digest(
            dict(grid=grid, split=split, coverage=coverage, manifest=manifest)
        ),
        external_observation=True,
        authority=False,
        split=split,
        count=len(rows),
        rejected=dict(rejected),
        groups=[
            dict(lane=partition, condition=k, n=len(v))
            for (partition, k), v in sorted(groups.items())
        ],
        rejection_rate=sum(rejected.values()) / len(rows),
        source=manifest,
        descriptive_only=True,
    )
    if inventory_only or {partition for partition, k in groups} != {
        "train",
        "calibration",
        "evaluation",
    }:
        return dict(
            report, status="inventory" if inventory_only else "insufficient_support"
        )

    def residual(pair):
        return [a - b for a, b in zip(*pair)]

    offset = mean(
        mean(mean(residual(p)) for p in v)
        for (partition, k), v in groups.items()
        if partition == "train"
    )
    scores = sorted(
        max(abs(z - offset) for p in v for z in residual(p))
        for (partition, k), v in groups.items()
        if partition == "calibration"
    )
    rank = math.ceil(coverage * (len(scores) + 1))
    radius = scores[rank - 1] if rank <= len(scores) else None
    metrics = {}
    for (partition, k), v in groups.items():
        if partition != "evaluation":
            continue
        residuals = [residual(p) for p in v]
        peaks = [max(p[0]) - max(p[1]) for p in v]
        center = mean(peaks)
        metrics[k] = dict(
            raw_mae=mean(mean(map(abs, z)) for z in residuals),
            adjusted_mae=mean(mean(abs(t - offset) for t in z) for z in residuals),
            peak_bias=mean(peaks),
            scatter=mean(abs(z - center) for z in peaks),
            covered=all(abs(t - offset) <= radius for z in residuals for t in z)
            if radius is not None
            else None,
        )
    require(len(metrics) <= 1024)
    scores = {k: v["adjusted_mae"] for k, v in metrics.items()}
    return dict(
        report,
        status="descriptive",
        conditions=metrics,
        unit="N",
        offset=offset,
        raw_mae=mean(m["raw_mae"] for m in metrics.values()),
        adjusted_mae=mean(scores.values()),
        worst=max(scores, key=scores.get),
        leave_one_out={
            k: summary([s for i, s in scores.items() if i != k]) for k in scores
        },
        width=2 * radius if radius is not None else None,
        coverage=mean(1.0 if m["covered"] else 0.0 for m in metrics.values())
        if radius is not None
        else None,
    )


def channels(*, rows, pair, shift=1):
    """Two categorical inputs, binary targets, preregistered history/command strata."""
    require(
        isinstance(pair, list)
        and all(isinstance(s, str) and s for s in pair)
        and len(pair) == 2
        and pair[0] != pair[1]
        and type(shift) is int
        and shift >= 1
        and 2 <= len(rows) <= 30000
    )
    groups = defaultdict(list)
    lanes = {}
    horizons = set()
    for r in rows:
        g = r["episode"]
        require(
            isinstance(g, str)
            and g
            and all(
                isinstance(v, str) or finite(v)
                for v in (
                    r["history"],
                    r["regime"],
                    r["command"],
                    *(r["channels"][k] for k in pair),
                )
            )
        )
        require(
            r["split"] in ("train", "evaluation")
            and lanes.setdefault(g, r["split"]) == r["split"]
        )
        require(type(r["target"]) is int and r["target"] in (0, 1))
        require(
            all(finite(r[k]) for k in ("available_s", "cutoff_s", "target_s"))
            and r["available_s"] <= r["cutoff_s"] < r["target_s"]
        )
        horizons.add(round(r["target_s"] - r["cutoff_s"], 9))
        groups[g].append(r)
    require(len(horizons) == 1)
    train = defaultdict(Counter)
    evals = defaultdict(list)
    rng = random.Random(137)
    for g, rs in sorted(groups.items()):
        rs.sort(key=lambda r: r["cutoff_s"])
        require(all(a["target_s"] <= b["cutoff_s"] for a, b in zip(rs, rs[1:])))
        require(
            len(rs) > shift
            and all(a["cutoff_s"] < b["cutoff_s"] for a, b in zip(rs, rs[1:]))
        )
        for i in range(shift, len(rs)):
            r = rs[i]
            context = (r["history"], r["regime"], r["command"])
            a, b = (r["channels"][k] for k in pair)
            vals = dict(
                base=(),
                first=(a,),
                second=(b,),
                both=(a, b),
                noise=(rng.randrange(2),),
                shifted=tuple(rs[i - shift]["channels"][k] for k in pair),
            )
            for name, val in vals.items():
                key = (name, context, val)
                if lanes[g] == "train":
                    train[key][r["target"]] += 1
                else:
                    evals[g].append((key, r["target"]))
    require(train and evals)
    reports = {}
    for g, cases in evals.items():
        losses = defaultdict(list)
        for key, y in cases:
            count = train[key]
            losses[key[0]].append(
                -math.log2((count[y] + 1) / (sum(count.values()) + 2))
            )
        s = {k: mean(v) for k, v in losses.items()}
        reports[g] = dict(
            loss=s,
            first_increment=s["second"] - s["both"],
            second_increment=s["first"] - s["both"],
            joint_gain=min(s["first"], s["second"]) - s["both"],
            interaction=s["first"] + s["second"] - s["base"] - s["both"],
        )
    gains = [v["joint_gain"] for v in reports.values()]
    require(len(gains) <= 1024)
    draws = (
        sorted(mean(rng.choices(gains, k=len(gains))) for _ in range(500))
        if len(gains) > 1
        else []
    )
    return dict(
        authority=False,
        causation_established=False,
        horizon_s=next(iter(horizons)),
        pair=pair,
        shift=shift,
        episodes=reports,
        joint_gain_bits=mean(gains),
        paired_interval=[draws[12], draws[487]] if draws else None,
        controls_pass=all(
            v["loss"]["both"]
            < min(v["loss"][k] for k in ("base", "first", "second", "noise", "shifted"))
            for v in reports.values()
        ),
    )


def structure(*, manifest, expected, states, observed, strain_limit):
    """Read solver summaries only. No plugin imports or model deserialization."""
    keys = (
        "solver_revision",
        "geometry_digest",
        "material_digest",
        "boundary_digest",
        "load_digest",
        "frame",
        "unit",
    )
    require(
        all(
            isinstance(expected[k], str) and expected[k] and manifest[k] == expected[k]
            for k in keys
        )
    )
    require(manifest["converged"] is True and manifest["reference_checked"] is True)
    require(expected["states_sha256"] == digest(states))
    require(len({s["id"] for s in states}) == len(states))
    require(
        all(
            finite(x)
            for x in (
                manifest["mesh"],
                manifest["mesh_delta"],
                expected["mesh_limit"],
                manifest["load"],
                strain_limit,
            )
        )
    )
    require(
        0 < manifest["mesh"] and 0 <= manifest["mesh_delta"] <= expected["mesh_limit"]
    )
    lo, hi = interval(expected["load_range"])
    require(lo <= manifest["load"] <= hi and 1 <= len(states) <= 256)
    a, b = interval(observed)
    candidates = {}
    for state in states:
        low, h = interval(state["surface"])
        if low <= b and h >= a:
            require(state["id"] not in candidates)
            candidates[state["id"]] = dict(
                internal=interval(state["internal"]),
                projected=interval(state["projected"]),
            )
    return dict(
        authority=False,
        external_observation=True,
        observed=observed,
        compatible=candidates,
        threshold_exceeded=True
        if a > strain_limit
        else False
        if b <= strain_limit
        else None,
        inspection_required=len(candidates) != 1 or b > strain_limit,
        status="outside_model"
        if not candidates
        else "ambiguous"
        if len(candidates) > 1
        else "conditional",
    )


def degradation(*, histories, horizon_s, threshold, warning_probability=0.5):
    """Assess persistence and linear trend against independently adjudicated outcomes."""
    require(
        finite(horizon_s)
        and horizon_s > 0
        and finite(threshold)
        and finite(warning_probability)
        and 0 < warning_probability <= 1
    )
    groups = {}
    seen = set()
    labels = set()
    excluded = Counter()
    entries = []
    for h in histories:
        key = h["asset"]
        lane = h["split"]
        require(
            lane in ("train", "calibration", "evaluation")
            and groups.setdefault(key, lane) == lane
        )
        if h.get("independent") is not True or not h.get("endpoint_ref"):
            excluded["unverified"] += 1
            continue
        require(
            key not in seen
            and isinstance(key, str)
            and key
            and isinstance(h["endpoint_ref"], str)
        )
        seen.add(key)
        require(h["endpoint_ref"] not in labels)
        labels.add(h["endpoint_ref"])
        points = h["history"]
        if len(points) < 2:
            excluded["short"] += 1
            continue
        require(all(len(p) == 3 and all(map(finite, p)) for p in points))
        require(all(a[0] < b[0] for a, b in zip(points, points[1:])))
        t, y, _ = points[-1]
        end = h["end_s"]
        require(
            finite(end)
            and t < end
            and h["endpoint"] in ("failure", "replacement", "censored", "observed")
        )
        require(all(finite(m) for m in h["interventions"]))
        if any(points[0][0] < m <= min(end, t + horizon_s) for m in h["interventions"]):
            excluded["intervention"] += 1
            continue
        failure = h["endpoint"] == "failure" and end - t <= horizon_s
        if not failure and (
            end - t < horizon_s
            or (end - t == horizon_s and h["endpoint"] == "replacement")
        ):
            excluded["censored"] += 1
            continue
        slope = (y - points[0][1]) / (t - points[0][0])
        entries.append(
            (
                lane,
                key,
                t,
                end,
                failure,
                dict(persistence=y, trend=y + slope * horizon_s),
            )
        )
    report = dict(
        authority=False,
        excluded=dict(excluded),
        eligible=len(entries),
        horizon_s=horizon_s,
    )
    by = {
        partition: [e for e in entries if e[0] == partition]
        for partition in set(groups.values())
    }
    if not all(
        by.get(partition) for partition in ("train", "calibration", "evaluation")
    ):
        return dict(report, status="insufficient_followup")
    for a, b in (("train", "calibration"), ("calibration", "evaluation")):
        require(max(e[2] + horizon_s for e in by[a]) < min(e[2] for e in by[b]))
    if not any(e[4] for e in by["train"]) or not any(e[4] for e in by["evaluation"]):
        return dict(report, status="insufficient_events")
    scores = {}
    for method in ("persistence", "trend"):
        rates = {}
        for crossed in (False, True):
            labels = [
                e[4] for e in by["train"] if (e[5][method] >= threshold) == crossed
            ]
            rates[crossed] = (sum(labels) + 1) / (len(labels) + 2)

        def risk(e):
            return rates[e[5][method] >= threshold]

        radius = max(abs(risk(e) - e[4]) for e in by["calibration"])
        evaluation = by["evaluation"]
        warnings = [e for e in evaluation if risk(e) >= warning_probability]
        scores[method] = dict(
            brier=mean((risk(e) - e[4]) ** 2 for e in evaluation),
            calibration_bias=mean(risk(e) - e[4] for e in evaluation),
            interval_width=mean(
                min(1, risk(e) + radius) - max(0, risk(e) - radius) for e in evaluation
            ),
            coverage=mean(abs(risk(e) - e[4]) <= radius for e in evaluation),
            missed=sum(e[4] and risk(e) < warning_probability for e in evaluation),
            false_per_s=sum(not e[4] for e in warnings)
            / sum(min(horizon_s, e[3] - e[2]) for e in evaluation),
            lead_s=summary([e[3] - e[2] for e in warnings if e[4]]),
        )
    return dict(report, status="descriptive", scores=scores, automatic_promotion=False)
