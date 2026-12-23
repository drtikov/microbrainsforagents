"""Offline joins of pinned Black Box events. No authority or policy updates."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from .core.decision_economics import FIELDS, compare_costs
from .core.temporal_evidence import finite
from .evidence_snapshot import Actor, EventKind, snapshot

SCHEMA = "decision-review/v1"
COMPONENTS = FIELDS[:7]


def required(row, *keys):
    if any(not isinstance(row.get(k), str) or not row[k].strip() for k in keys):
        raise ValueError("missing decision identity")


def capture(recorder, phase, **data):
    """Call from an authenticated host, or its independent outcome reviewer."""
    from .blackbox.events import Actor as Role, EventKind as Kind

    kind, actor = {
        "decision": (Kind.GATE_DECISION, Role.SYSTEM),
        "execution": (Kind.ACTION, Role.SYSTEM),
        "outcome": (Kind.EVAL_RESULT, Role.JUDGE),
    }[phase]
    return recorder.record(
        kind, dict(data, review_schema=SCHEMA, phase=phase), actor=actor
    )


def capture_estimate(recorder, *, ledger_path, **decision):
    """Explicit offline dual receipt. Only the pinned event is used to score outcomes."""
    from .core.economics_ledger import record_decision_estimate

    required(
        decision, "decision_id", "operation_id", "price_revision", "probability_source"
    )
    report = compare_costs(
        **{k: decision[k] for k in ("estimates", "allowed", "unit", "gate_decision")}
    )
    receipt = record_decision_estimate(
        report,
        ledger_path=ledger_path,
        **{
            k: decision[k]
            for k in ("decision_id", "price_revision", "probability_source")
        },
    )
    return capture(recorder, "decision", **decision, estimate_receipt=receipt)


def decisions(root, expected_sha256):
    events, sha, _ = snapshot(Path(root), max_bytes=64 << 20)
    if sha != expected_sha256:
        raise ValueError("snapshot pin mismatch")
    return decision_rows(events)


def decision_rows(events):
    rows = {}
    roles = {
        "decision": (EventKind.GATE_DECISION, Actor.SYSTEM),
        "execution": (EventKind.ACTION, Actor.SYSTEM),
        "outcome": (EventKind.EVAL_RESULT, Actor.JUDGE),
    }
    for e in events:
        p = e.payload
        if p.get("review_schema") != SCHEMA:
            continue
        required(p, "decision_id", "operation_id", "phase")
        key = p["decision_id"]
        phase = p["phase"]
        if roles.get(phase) != (e.kind, e.actor):
            raise ValueError("invalid review actor")
        if phase == "decision" and key not in rows:
            required(
                p,
                "policy_revision",
                "risk",
                "unit",
                "price_revision",
                "probability_source",
            )
            if (
                not finite(p["as_of_s"])
                or not finite(p["until_s"])
                or p["until_s"] <= p["as_of_s"]
                or not isinstance(p["evidence"], list)
                or not p["evidence"]
                or not all(isinstance(v, str) and v for v in p["evidence"])
                or not isinstance(p["rejections"], dict)
                or not all(isinstance(v, str) and v for v in p["rejections"].values())
                or set(p["rejections"]).intersection(p["allowed"])
            ):
                raise ValueError("invalid decision")
            report = compare_costs(
                p["estimates"],
                gate_decision=p["gate_decision"],
                allowed=p["allowed"],
                unit=p["unit"],
            )
            if "estimate_receipt" in p:
                receipt = p["estimate_receipt"]
                if (
                    any(
                        receipt[k] != p[k]
                        for k in (
                            "unit",
                            "decision_id",
                            "price_revision",
                            "probability_source",
                        )
                    )
                    or receipt["selected"] != report["selected"]
                    or receipt["costs"] != report["candidates"]
                ):
                    raise ValueError("estimate mismatch")
            rows[key] = dict(
                decision=p,
                recommendation=report,
                execution=None,
                outcome=None,
                conflict=False,
                citations={},
            )
        if key not in rows:
            raise ValueError("missing prior decision")
        r = rows[key]
        d = r["decision"]
        if p["operation_id"] != d["operation_id"]:
            raise ValueError("operation mismatch")
        if phase in r["citations"]:
            if r[phase] != p:
                r["conflict"] = True
                r["citations"][phase].append(e.hash)
            continue
        if phase == "execution":
            required(p, "action")
            if (
                r["outcome"]
                or not finite(p["at_s"])
                or not d["as_of_s"] <= p["at_s"] <= d["until_s"]
            ):
                raise ValueError("invalid execution window")
            r[phase] = p
        if phase == "outcome":
            x = r["execution"]
            status = p["status"]
            if (
                status not in ("success", "failure", "cancelled", "unobservable")
                or not finite(p["at_s"])
                or not (x["at_s"] if x else d["as_of_s"]) <= p["at_s"] <= d["until_s"]
                or (not x and status != "cancelled")
                or p.get("action") != (x and x["action"])
                or ("handoff_ok" in p and type(p["handoff_ok"]) is not bool)
            ):
                raise ValueError("invalid outcome")
            r[phase] = p
        r["citations"][phase] = [e.hash]
    for r in rows.values():
        d, x, y = r["decision"], r["execution"], r["outcome"]
        r["status"] = (
            "conflicting" if r["conflict"] else y["status"] if y else "pending"
        )
        from .core.tool_result_integrity import inspect_result

        partial = False
        if y and ("tool_result" in y or "expectations" in d):
            r["integrity"] = inspect_result(
                y.get("tool_result"), **d.get("expectations", {})
            )
            partial = not r["integrity"]["complete"]
            if partial and r["status"] == "success":
                r["status"] = "unobservable"
        r["blocker"] = (
            "conflicting_records"
            if r["conflict"]
            else "policy"
            if d["gate_decision"] != "allow" or (x and x["action"] not in d["allowed"])
            else "missing_estimate"
            if not r["recommendation"]["selected"]
            or (x and x["action"] not in r["recommendation"]["candidates"])
            else "partial_result"
            if partial
            else "missing_followup"
            if r["status"] in ("pending", "unobservable")
            else "failed_check"
            if r["status"] == "failure"
            else None
        )
        r["next_review"] = {
            "conflicting_records": "independent_review",
            "policy": "review_policy",
            "missing_estimate": "complete_costs",
            "partial_result": "review_missing_evidence",
            "missing_followup": "request_observation",
            "failed_check": "inspect_failure",
            None: "none",
        }[r["blocker"]]
    return rows


def episode(*, root, expected_sha256, decision_id):
    return dict(authority=False, **decisions(root, expected_sha256)[decision_id])


def outcomes(*, root, expected_sha256):
    rows = decisions(root, expected_sha256)
    buckets = defaultdict(list)
    for r in rows.values():
        d = r["decision"]
        buckets[d["risk"], d["unit"], d["price_revision"]].append(r)
    groups = []
    for (risk, unit, revision), batch in sorted(buckets.items()):
        errors = defaultdict(list)
        counts = Counter(r["status"] for r in batch)
        scored = counts["success"] + counts["failure"]
        inspections = [r for r in batch if r["decision"].get("purpose") == "inspection"]
        completed = [r for r in inspections if r["status"] in ("success", "failure")]
        assessed = [
            r["outcome"]["resolved"]
            for r in completed
            if type(r["outcome"].get("resolved")) is bool
        ]
        handoff = []
        probabilities = []
        losses = []
        matches = 0
        for r in batch:
            d, x, y = r["decision"], r["execution"], r["outcome"]
            if r["conflict"]:
                continue
            if y and "handoff_ok" in y:
                handoff.append(y["handoff_ok"])
            if not x:
                continue
            name = x["action"]
            pred = r["recommendation"]["candidates"].get(name)
            matches += int(name == r["recommendation"]["selected"])
            if not pred or r["status"] not in ("success", "failure"):
                continue
            p = d["estimates"][name]["failure_probability"]
            probabilities.append(
                (p, int(y["status"] == "failure"), pred["failure_upper"])
            )
            actual = y.get("actual", {})
            if (
                y.get("unit") != unit
                or y.get("price_revision") != revision
                or not isinstance(actual, dict)
                or set(actual) != set(COMPONENTS)
                or not all(finite(v) and v >= 0 for v in actual.values())
            ):
                continue
            losses.append(sum(actual.values()))
            errors["total"].append(abs(losses[-1] - pred["expected"]))
            for k, v in actual.items():
                errors[k].append(abs(v - pred["components"][k]))
        groups.append(
            dict(
                risk=risk,
                unit=unit,
                price_revision=revision,
                count=len(batch),
                statuses=dict(counts),
                followup_coverage=scored / len(batch),
                completion_rate=counts["success"] / scored if scored else None,
                inspections=dict(
                    requested=len(inspections),
                    completed=len(completed),
                    resolution_observed=len(assessed),
                    resolution_rate=mean(assessed) if assessed else None,
                    followup=len(completed) / len(inspections) if inspections else None,
                ),
                handoff_count=len(handoff),
                handoff_rate=mean(handoff) if handoff else None,
                recommendation_matches=matches,
                priced_count=len(losses),
                incomplete_costs=scored - len(losses),
                observed_mean_loss=mean(losses) if losses else None,
                mae={k: mean(v) for k, v in errors.items()},
                calibration_count=len(probabilities),
                mean_probability=mean(p for p, _, _ in probabilities)
                if probabilities
                else None,
                failure_rate=mean(y for _, y, _ in probabilities)
                if probabilities
                else None,
                mean_upper=mean(u for _, _, u in probabilities)
                if probabilities
                else None,
                brier=mean((p - y) ** 2 for p, y, _ in probabilities)
                if probabilities
                else None,
            )
        )
    return dict(authority=False, verified_savings=None, count=len(rows), groups=groups)
