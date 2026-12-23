"""Advisory follow-up planning, offline calibration and a synthetic plant exercise."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from hashlib import sha256
from statistics import mean
from .measurement_lab import alternatives, require
from .core.temporal_evidence import finite
from .core.measurement_contract import digest, binding, review
from .core.deployment_evidence import DeploymentEvidenceLedger
from .core.bounded_recovery import BoundedRecoveryController


def sequence(
    *,
    initial,
    events,
    budget,
    deadline_s,
    start_s,
    limit=4,
    recorder=None,
    operation="inspection",
):
    """Replay host observations. Each step is advisory and uses only its prefix."""
    require(
        type(limit) is int
        and 1 <= limit <= 32
        and len(events) <= limit
        and all(finite(v) for v in (budget, start_s, deadline_s))
        and budget >= 0
        and deadline_s >= start_s
    )
    config = dict(initial)
    options = dict(config.pop("options"))
    readings = list(config.pop("readings"))
    used = set()
    steps = []
    spent = 0.0
    now = start_s
    stop = None
    for i in range(len(events) + 1):
        pool = {
            k: v
            for k, v in options.items()
            if k not in used
            and finite(v.get("price"))
            and 0 <= v["price"] <= budget - spent
            and finite(v.get("duration_s"))
            and 0 <= v["duration_s"] <= deadline_s - now
        }
        state = alternatives(**config, readings=readings)
        if state["status"] == "conflict":
            stop = "conflict"
        elif state["status"] == "single_candidate":
            stop = "conditional_result"
        elif config.get("gate_decision") != "allow":
            stop = "policy"
        elif i >= limit or not pool:
            stop = "budget_or_catalog_exhausted"
        else:
            local = dict(config)
            if local.get("priors") and state["candidates"]:
                priors = []
                for prior in local["priors"]:
                    mass = sum(prior[h] for h in state["candidates"])
                    require(mass > 0)
                    priors.append({h: prior[h] / mass for h in state["candidates"]})
                local["priors"] = priors
            state = alternatives(**local, options=pool, readings=readings)
            if not state["recommendation"]:
                stop = "no_robust_split"
        row = dict(
            step=i,
            remaining=state["candidates"],
            status=state["status"],
            recommended=state["recommendation"],
            spent=spent,
        )
        steps.append(row)
        if stop or i == len(events):
            break
        e = events[i]
        k = e["choice"]
        if k not in state["options"]:
            stop = "unavailable_choice"
            break
        opt = pool[k]
        if not finite(e["time_s"]) or not now < e["time_s"] <= deadline_s:
            stop = "expired"
            break
        now = e["time_s"]
        spent += opt["price"]
        used.add(k)
        outcome = e["outcome"]
        row.update(chosen=k, outcome=outcome, time_s=now)
        if outcome not in state["options"][k]["partitions"]:
            stop = "outside_model"
            break
        options = {
            name: v for name, v in options.items() if v["lineage"] != opt["lineage"]
        }
        if outcome == "inconclusive":
            continue
        survivors = state["options"][k]["partitions"][outcome]
        if config.get("priors"):
            updated = []
            for prior in config["priors"]:
                posterior = {
                    h: prior[h] * opt["outcomes"][h][outcome] for h in survivors
                }
                mass = sum(posterior.values())
                if mass <= 0:
                    stop = "inconsistent_prior"
                    break
                updated.append({h: v / mass for h, v in posterior.items()})
            if stop:
                break
            config["priors"] = updated
        if len(survivors) == len(state["candidates"]):
            stop = "no_progress"
            break
        config["models"] = {h: config["models"][h] for h in survivors}
    result = dict(
        authority=False,
        operation=operation,
        steps=steps,
        spent=spent,
        stop=stop or "awaiting_observation",
        handoff=bool(stop),
    )
    if recorder is not None:
        recorder.note("inspection_review", **result)
    return result


def calibrate(
    *,
    endpoint,
    horizon_s,
    revision,
    regime,
    rows=None,
    runs=None,
    min_support=30,
    margin=0.0,
):
    """Fit monotone probabilities only on the calibration partition."""
    require(
        type(min_support) is int
        and min_support >= 2
        and finite(margin)
        and margin >= 0
        and finite(horizon_s)
        and horizon_s > 0
    )
    require(all(isinstance(x, str) and x for x in (endpoint, revision, regime)))
    require((runs is None) != (rows is None))
    if runs is not None:
        from .decision_review import decisions

        require(1 <= len(runs) <= 32)
        rows = []
        for run in runs:
            for record in decisions(run["root"], run["expected_sha256"]).values():
                d = record["decision"]
                x = record["execution"]
                y = record["outcome"]
                name = x["action"] if x else None
                scored = (
                    record["status"] in ("success", "failure")
                    and name in record["recommendation"]["candidates"]
                )
                rows.append(
                    dict(
                        asset=d["asset"],
                        endpoint=d["endpoint"],
                        regime=d["regime"],
                        horizon_s=d["horizon_s"],
                        revision=d["policy_revision"],
                        split=run["split"],
                        time_s=d["as_of_s"],
                        executed=bool(x),
                        independent=scored,
                        citation=record["citations"].get("outcome"),
                        outcome=record["status"] == "failure" if scored else None,
                        probability=d["estimates"][name]["failure_probability"]
                        if scored
                        else None,
                        followup_s=y["at_s"] if y else None,
                    )
                )
    require(len(rows) <= 20000)
    groups = {k: [] for k in ("development", "calibration", "evaluation")}
    seen = set()
    missing = 0
    for r in rows:
        require(isinstance(r["asset"], str) and r["asset"])
        require(
            r["asset"] not in seen
            and all(
                r[k] == v
                for k, v in dict(
                    endpoint=endpoint,
                    horizon_s=horizon_s,
                    revision=revision,
                    regime=regime,
                ).items()
            )
        )
        seen.add(r["asset"])
        if (
            r.get("executed") is not True
            or r.get("independent") is not True
            or type(r.get("outcome")) is not bool
            or not r.get("citation")
        ):
            missing += 1
            continue
        t = r["time_s"]
        require(finite(t) and finite(r["probability"]) and 0 <= r["probability"] <= 1)
        if not finite(r["followup_s"]) or r["followup_s"] < t + horizon_s:
            missing += 1
            continue
        groups[r["split"]].append(
            (r["probability"], int(r["outcome"]), t, r["followup_s"])
        )
    report = dict(
        authority=False,
        provenance="pinned_events" if runs else "unverified_rows",
        automatic_promotion=False,
        version=1,
        endpoint=endpoint,
        horizon_s=horizon_s,
        revision=revision,
        regime=regime,
        source=digest(rows),
        missing=missing,
        counts={k: len(v) for k, v in groups.items()},
    )
    if any(len(v) < min_support or len({r[1] for r in v}) < 2 for v in groups.values()):
        return dict(report, status="insufficient_support")
    dev, cal, test = groups.values()
    require(
        max(x[3] for x in dev) < min(x[2] for x in cal)
        and max(x[3] for x in cal) < min(x[2] for x in test)
    )
    blocks = []
    for p, y, _, _ in sorted(cal):
        blocks.append([p, y, 1])
        while len(blocks) > 1:
            a, b = blocks[-2:]
            if a[0] != b[0] and a[1] * b[2] < b[1] * a[2]:
                break
            blocks[-2:] = [[b[0], a[1] + b[1], a[2] + b[2]]]
    curve = [(p, s / n) for p, s, n in blocks]
    base = mean(x[1] for x in dev)
    scores = []
    for p, y, _, _ in test:
        adjusted = next((v for k, v in curve if k >= p), curve[-1][1])
        scores.append(
            (p, y, (p - y) ** 2, (base - y) ** 2, (adjusted - y) ** 2, adjusted)
        )
    bands = []
    for i in range(5):
        bucket = [s for s in scores if min(4, int(s[0] * 5)) == i]
        if bucket:
            bands.append(
                dict(
                    lower=i / 5,
                    n=len(bucket),
                    raw=mean(x[0] for x in bucket),
                    observed=mean(x[1] for x in bucket),
                    calibrated=mean(x[5] for x in bucket),
                    delta=mean(x[4] - x[2] for x in bucket),
                )
            )
    raw, constant, candidate = (mean(s[i] for s in scores) for i in (2, 3, 4))
    import random

    rng = random.Random(137)
    deltas = [x[4] - x[2] for x in scores]
    draws = sorted(mean(rng.choices(deltas, k=len(scores))) for _ in range(300))
    worst = max(b["delta"] for b in bands)
    return dict(
        report,
        status="review_candidate"
        if candidate + margin < min(raw, constant) and worst <= 0 and draws[-8] < 0
        else "retain_baseline",
        raw=raw,
        constant=constant,
        candidate=candidate,
        curve=curve,
        bands=bands,
        worst_band_delta=worst,
        paired_interval=[draws[7], draws[-8]],
    )


def fixture():
    pairs = [
        ((36, 36), (35, 35.1)),
        ((29, 29), (30, 30)),
        ((10, 36), (10.5, 37.8)),
        ((8, 28.8), (7, 25.2)),
        ((33, 32.9), (39, 39.1)),
        ((36, 36), (35, 35)),
        ((36, 38), (37, 35)),
        ((36, 36), (35, 35)),
        ((36, 36), (37, 37)),
    ]
    return [
        dict(
            index=2 * i + j,
            primary=a,
            secondary=b,
            valid=i != 5,
            test=i != 7,
            times=[1, 2, 3, 4, 5, 6],
        )
        for i, pair in enumerate(pairs)
        for j, (a, b) in enumerate(pair)
    ]


def exercise(row, logs):
    op = "fixture-" + str(row["index"])
    identity = dict(subject="pump", scope=op, revision="v1", clock="utc")
    channel = dict(
        quantity="volume_rate",
        channel="flow",
        lineage="primary",
        source_revision="g1",
        calibration_revision="c1",
    )
    profile = dict(
        channel,
        task="scalar",
        input_unit="m3/h",
        unit="m3/h",
        clock="utc",
        calibration_s=[0, 20],
        max_age_s=10,
        range=[33, 39],
        tolerance=0.2,
        max_skew_s=0.1,
        uncertainty=0.05,
        require_reference=True,
        reference_lineage="reference",
    )
    ref = dict(profile, range=[0, 100], lineage="reference", require_reference=False)
    ledger = DeploymentEvidenceLedger()
    sources = {k: ("host", k) for k in ("sensor", "maintenance", "check")}
    for i, kind in enumerate(
        ("normal", "normal", "maintenance", "post_repair_check"), 2
    ):
        role = {"maintenance": "maintenance", "post_repair_check": "check"}.get(
            kind, "sensor"
        )
        obs = dict(
            identity,
            observed_at_s=i,
            received_at_s=i,
            kind=kind,
            mode="live",
            complete=True,
            document_id="doc",
            check_id="flow_ok",
            passed=row["test"],
            measurement=dict(
                channel,
                measurement_version=1,
                value=row["primary"],
                unit="m3/h",
                calibration_revision="c1" if row["valid"] else "expired",
            ),
        )
        ledger.record(
            step_index=i,
            server="host",
            tool_name=role,
            raw_arguments={},
            forwarded=True,
            policy_decision="ALLOW",
            reason_code="fixture",
            timestamp_s=i,
            observation=obs,
        )
    pin = ledger.verify_chain()["head_hash"]
    logs.append(dict(events=ledger.records, head=pin))
    from .episode_review import attempt_record

    receipts = {}
    attempts = []
    for event in ledger.records:
        obs = event["observation"]
        if obs["kind"] == "maintenance":
            continue
        refobs = dict(
            obs,
            measurement=dict(
                obs["measurement"],
                lineage="reference",
                value=row["secondary"],
                calibration_revision="c1",
            ),
        )
        comparison = review(
            observation=obs,
            profile=profile,
            recorded_at_s=event["timestamp_s"],
            cutoff_s=6,
            after_s=1,
            prefix=pin,
            reference=dict(
                observation=refobs, profile=ref, recorded_at_s=event["timestamp_s"]
            ),
        )
        attempts.append(
            attempt_record(
                comparison,
                obs,
                profile,
                dict(
                    observation=refobs, profile=ref, recorded_at_s=event["timestamp_s"]
                ),
                dict(
                    recorded_at_s=event["timestamp_s"],
                    cutoff_s=6,
                    after_s=1,
                    prefix=pin,
                ),
            )
        )
        if "reference_receipt" in comparison:
            receipts["reference:" + digest(binding(obs))] = comparison[
                "reference_receipt"
            ]
    controller = BoundedRecoveryController(
        strict_close=dict(
            scope=op,
            revision="v1",
            clock="utc",
            sources=sources,
            checks=["flow_ok"],
            measurement_profiles={"normal": profile, "flow_ok": profile},
        ),
        evidence_provider=lambda: (ledger, pin, False, receipts),
    )
    args = dict(asset_id="pump", operation_id=op)
    controller.record_outcome("repair", args, success=True, now_s=1)
    controller.record_observation(
        "pump", dict(status="healthy", rms_velocity_mm_s=1.0, observed_at_s=4), now_s=4
    )
    closed = controller.evaluate_action(
        "close_workorder", args, is_terminal_close=True, now_s=6
    )
    options = dict(
        reference=dict(
            read_only=True,
            available=True,
            lineage="reference",
            price=1,
            duration_s=1,
            outcomes={
                "mapping": {"normal": 1},
                "process": {"low": 1},
                "combined": {"reduced": 1},
            },
        )
    )
    history = None
    if row["primary"] < 12:
        history = sequence(
            initial=dict(
                models={
                    h: {"reported": [5, 12]} for h in options["reference"]["outcomes"]
                },
                required=["reported"],
                readings=[
                    dict(
                        metric="reported",
                        interval=[row["primary"]] * 2,
                        lineage="primary",
                        eligible=True,
                    )
                ],
                options=options,
                allowed=["reference"],
                gate_decision="allow",
            ),
            events=[
                dict(
                    choice="reference",
                    time_s=3,
                    outcome="normal"
                    if row["secondary"] >= 33
                    else "reduced"
                    if row["secondary"] >= 20
                    else "low",
                )
            ],
            start_s=2,
            deadline_s=6,
            budget=2,
            operation=op,
        )
    return dict(
        history=history,
        index=row["index"],
        attempts=attempts,
        eligible=comparison["eligible"],
        classification=comparison["classification"],
        asset=comparison["asset"],
        closure=closed["allowed"],
        head=pin,
        primary=row["primary"],
        secondary=row["secondary"],
    )


def pilot():
    rows = fixture()
    raw = b"".join((json.dumps(x, sort_keys=True) + "\n").encode() for x in rows)
    pin = sha256(raw).hexdigest()
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "cases.jsonl"
        path.write_bytes(raw)
        logs = []
        observations = [exercise(x, logs) for x in rows]
        logfile = Path(work) / "evidence.json"
        logfile.write_text(json.dumps(logs), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                str(Path(__file__).with_name("diagnostic_oracle.py")),
                str(path),
                pin,
                str(logfile),
            ],
            check=True,
            capture_output=True,
            timeout=20,
        )
        expected = json.loads(proc.stdout)

    for actual, judge in zip(observations, expected, strict=True):
        actual["judge"] = judge
        actual["matched"] = (
            judge["closure"] == actual["closure"]
            and judge["normal"] == actual["eligible"]
        )
    return dict(
        authority=False,
        synthetic=True,
        missed_anomalies=sum(
            r["judge"]["anomaly"]
            and r["asset"] not in ("outside_range", "boundary_uncertain")
            for r in observations
        ),
        unnecessary_escalations=sum(
            r["judge"]["closure"] and not r["closure"] for r in observations
        ),
        checks=sum(
            len(c["history"]["steps"]) - 1 for c in observations if c["history"]
        ),
        ok=all(r["matched"] for r in observations),
        fixture_sha256=pin,
        cases=observations,
        false_closures=sum(
            r["closure"] and not r["judge"]["closure"] for r in observations
        ),
    )
