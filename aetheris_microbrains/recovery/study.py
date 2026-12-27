"""Manually opened, single-workspace experiments. No authority or command execution."""

import json
import math
from pathlib import Path
import secrets
import time
import uuid

from .. import r30, r30_shadow as shadow, sdk
from . import analysis
from .readiness import inspect_workspace, reader
from .receipts import ERRORS, binding, eligible_text, retained, storage, writer
from .verifier import Verification

HINTS = {
    "working_directory": "Check whether the current directory matches the project root.",
    "missing_dependency": "Check which dependencies are installed in the active environment.",
    "assertion": "Compare the expected and actual test results.",
    "syntax_error": "Inspect the location reported by the parser.",
    "timeout": "Compare the elapsed time with the configured deadline.",
    "missing_file": "Check whether the expected file exists.",
    "permission": "Check which access the operation requires.",
    "import_error": "Check which names the module exports.",
    "environment": "Compare the active interpreter and environment.",
    "version_conflict": "Compare the dependency version constraints.",
    "invalid_path": "Inspect the path components.",
    "network": "Check the availability of the required service.",
    "resource": "Check the available resource limits.",
    "invalid_argument": "Compare the arguments with the function signature.",
    "file_lock": "Check whether another process is using the file.",
    "encoding": "Check the expected character encoding.",
}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS study(id TEXT PRIMARY KEY,plan TEXT,digest TEXT,state TEXT,closed REAL);
CREATE UNIQUE INDEX IF NOT EXISTS one_study ON study((1)) WHERE state='open';
CREATE TABLE IF NOT EXISTS exclusion(study TEXT,reason TEXT,n INTEGER,PRIMARY KEY(study,reason));
CREATE TABLE IF NOT EXISTS assignment(
 id TEXT PRIMARY KEY,study TEXT,seq INTEGER,session TEXT,task TEXT,initial TEXT UNIQUE,
 arm TEXT,started REAL,assigned REAL,deadline REAL,UNIQUE(study,session),UNIQUE(study,task),UNIQUE(study,seq));
CREATE TABLE IF NOT EXISTS exposure(
 assignment TEXT PRIMARY KEY,check_id TEXT,delivery TEXT,acknowledged REAL,elapsed_ms REAL);
CREATE TABLE IF NOT EXISTS verification(
 assignment TEXT,attempt INTEGER,invocation TEXT UNIQUE,verifier TEXT,collection TEXT,result TEXT,
 started REAL,ended REAL,PRIMARY KEY(assignment,attempt));
"""


def field_requirements(report):
    funnel = report.get("funnel", {})
    return dict(
        verified=report.get("status") == "VERIFIED",
        source=report.get("baseline_identity") == "source",
        closed=report.get("closed") is True and report.get("window") == "closed",
        capture=(report.get("eligible_attempts") or 0) >= 100
        and (report.get("capture_fraction") or 0) >= 0.95,
        reconciled=report.get("host_delivery") == "reconciled"
        and report.get("workspace_binding") == "matched"
        and report.get("matched_without_callback") == 0
        and report.get("no_disposition") == 0
        and bool(report.get("verifier_digest")),
        reviews=all(
            k in funnel and (not funnel[k]["total"] or (funnel[k]["fraction"] or 0) >= 0.80)
            for k in ("predicted", "abstained", "disagreement")
        ),
    )


def _contract(workspace, verifier, adapter):
    model, trial = shadow.load_snapshot(shadow.marker(workspace))
    if not shadow.matches_trial(trial) or shadow.model_registry.retired(shadow.NAME):
        raise ValueError("Invalid snapshot")
    return dict(
        binding=binding(workspace),
        verifier=verifier.identity(),
        collection=r30.digest(sorted(verifier.tests)),
        adapter=r30.digest(adapter),
        revision=model["revision"],
        trial=shadow.trial_identity(model["revision"], trial),
        catalog=r30.digest([HINTS, r30.CHECKS]),
        protocol=2,
        seed=analysis.SEED,
        draws=analysis.DRAWS,
        attempts=3,
        followup_seconds=900,
        allocation="paired_sessions",
    ), model


def _proof(workspace, contract, enrollment):
    """Freeze the closed trial's scoring inputs and host receipts, excluding later trials."""
    active = shadow.status(workspace)
    trial = active.get("trial")
    if (
        not active["enabled"]
        or not shadow.matches_trial(trial)
        or shadow.trial_identity(active["revision"], trial) != contract["trial"]
        or active["revision"] != contract["revision"]
        or time.time() < trial["end"]
        or not retained(workspace, enrollment, contract)
    ):
        raise ValueError("Diagnostic evidence unavailable")
    with reader(sdk.ledger_path(workspace)) as ledger:
        rows = ledger.execute(
            f"""
            SELECT event,ts,session,prediction,baseline,
                   CASE WHEN reviewed_at<? THEN truth END,
                   CASE WHEN reviewed_at<? THEN reviewed_at END
            FROM shadow_observations LEFT JOIN shadow_reviews USING(event)
            WHERE {shadow.FIELD_SCOPE} ORDER BY event""",
            (trial["end"], trial["end"], *shadow.field_scope(active, trial["end"])),
        ).fetchall()
    with reader(storage(workspace, "host")) as db:
        cohort = db.execute("SELECT * FROM cohort WHERE id=?", (enrollment,)).fetchone()
        runs = db.execute(
            "SELECT * FROM host_run WHERE cohort=? ORDER BY invocation", (enrollment,)
        ).fetchall()
        callbacks = db.execute(
            """SELECT delivery.* FROM delivery JOIN host_run USING(invocation)
            WHERE cohort=? ORDER BY invocation,ordinal""",
            (enrollment,),
        ).fetchall()
    return r30.digest([rows, cohort, runs, callbacks])


def register(
    workspace,
    verifier,
    *,
    adapter,
    pairs,
    cutoff,
    budget_ms,
    mode="rehearsal",
    approval=None,
    rehearsal=None,
):
    """Field approval is supplied by the operator after reviewing the frozen design."""
    now = time.time()
    if (
        mode not in ("field", "rehearsal")
        or type(pairs) is not int
        or not (30 if mode == "field" else 2) <= pairs <= 5000
        or not adapter
        or type(cutoff) not in (int, float)
        or not math.isfinite(cutoff)
        or not now < cutoff
        or type(budget_ms) not in (int, float)
        or not 0 < budget_ms <= 60000
    ):
        raise ValueError("Invalid study plan")
    path = storage(workspace, "studies")
    if path.resolve().is_relative_to(Path(workspace).resolve()):
        raise ValueError("Study state must be outside the checkout")
    contract, _ = _contract(workspace, verifier, adapter)
    enrollment = None
    proof = None
    if mode == "field":
        evidence = inspect_workspace(workspace)
        if approval != "approve-local-hints" or not all(field_requirements(evidence).values()):
            raise ValueError("Field approval or evidence missing")
        if evidence["verifier_digest"] != r30.digest(contract["verifier"]):
            raise ValueError("Verifier differs from the enrolled runner")
        enrollment = evidence["enrollment"]
        proof = _proof(workspace, contract, enrollment)
        if (
            inspect_workspace(workspace) != evidence
            or _proof(workspace, contract, enrollment) != proof
        ):
            raise ValueError("Evidence changed during registration")
        previous = Study(workspace, rehearsal, verifier, adapter)
        result = previous.report()
        if (
            result["mode"] != "rehearsal"
            or result["state"] != "closed"
            or not result["checks"]["complete"]
            or not result["checks"]["latency"]
            or result["budget_ms"] > budget_ms
            or any(x["missing"] or x["unknown_exposure"] for x in result["arms"].values())
        ):
            raise ValueError("A completed matching rehearsal is required")
    plan = dict(
        contract=contract,
        pairs=pairs,
        opened=now,
        cutoff=cutoff,
        budget_ms=budget_ms,
        mode=mode,
        enrollment=enrollment,
        evidence_digest=proof,
        rehearsal=rehearsal if mode == "field" else None,
    )
    sid = uuid.uuid4().hex
    with writer(path, create=True) as db:
        for query in _SCHEMA.split(";"):
            if query.strip():
                db.execute(query)
        if db.execute("SELECT id FROM study WHERE state='open'").fetchone():
            raise ValueError("Close the current study first")
        db.execute(
            "INSERT INTO study VALUES(?,?,?,'open',NULL)", (sid, json.dumps(plan), r30.digest(plan))
        )
    return Study(workspace, sid, verifier, adapter)


def _load(db, sid):
    row = db.execute("SELECT plan,digest,state FROM study WHERE id=?", (sid,)).fetchone()
    if not row:
        raise ValueError("Unknown study")
    plan = json.loads(row[0])
    if r30.digest(plan) != row[1]:
        raise ValueError("Study plan changed")
    return plan, row[2]


def stop(workspace, sid):
    with writer(storage(workspace, "studies")) as db:
        if not db.execute(
            "UPDATE study SET state='stopped',closed=? WHERE id=? AND state='open'",
            (time.time(), sid),
        ).rowcount:
            raise ValueError("No matching open study")


def _rows(db, sid, plan):
    """Revalidate the persisted sequence before claiming any verified outcomes."""
    contract = plan["contract"]
    rows = []
    for key, seq, arm, start, assigned, deadline, delivery, elapsed in db.execute(
        """
        SELECT id,seq,arm,started,assigned,deadline,delivery,elapsed_ms FROM assignment
        LEFT JOIN exposure ON id=assignment WHERE study=? ORDER BY seq""",
        (sid,),
    ):
        if (
            seq != len(rows)
            or arm not in ("control", "treatment")
            or (seq % 2 and rows[-1]["arm"] == arm)
            or not plan["opened"] <= start <= assigned < min(deadline, plan["cutoff"])
            or deadline != start + contract["followup_seconds"]
            or delivery
            not in ("pending", "late", "abstained", "suppressed", "unknown", "acknowledged")
            or (
                delivery in ("acknowledged", "unknown")
                and (arm != "treatment" or plan["mode"] != "field")
            )
        ):
            raise ValueError("Inconsistent assignment or exposure")
        previous = assigned
        attempts = []
        for attempt, verifier, collection, result, started, ended in db.execute(
            """SELECT attempt,verifier,collection,result,started,ended FROM verification
               WHERE assignment=? ORDER BY attempt""",
            (key,),
        ):
            if (
                attempt != len(attempts) + 1
                or attempt > contract["attempts"]
                or verifier != contract["verifier"]
                or collection != contract["collection"]
                or result not in ("pending", "pass", "fail", "cancelled", "infrastructure")
                or (attempts and attempts[-1][0] in ("pass", "pending"))
                or not previous <= started <= deadline
                or (
                    ended is not None
                    if result == "pending"
                    else ended is None or not started <= ended <= deadline
                )
            ):
                raise ValueError("Inconsistent verifier receipt")
            attempts.append((result, ended))
            previous = ended
        passed = bool(attempts and attempts[-1][0] == "pass")
        terminal = passed or (len(attempts) == 3 and attempts[-1][0] != "pending")
        rows.append(
            dict(
                arm=arm,
                delivery=delivery or "pending",
                elapsed_ms=elapsed,
                attempts=len(attempts),
                passed=passed,
                terminal=terminal,
                deadline=deadline,
                missing=not passed
                and (not terminal or any(r not in ("pass", "fail") for r, _ in attempts)),
                time_to_pass=attempts[-1][1] - start if passed else None,
            )
        )
    return rows


def _evidence_retained(db, workspace, plan):
    if plan["mode"] == "rehearsal":
        return True
    try:
        rehearsal, state = _load(db, plan["rehearsal"])
        return (
            state == "closed"
            and rehearsal["mode"] == "rehearsal"
            and rehearsal["contract"] == plan["contract"]
            and _proof(workspace, plan["contract"], plan["enrollment"]) == plan["evidence_digest"]
        )
    except ERRORS:
        return False


def report(workspace, sid):
    with reader(storage(workspace, "studies")) as db:
        plan, state = _load(db, sid)
        evidence = _evidence_retained(db, workspace, plan)
        common = dict(
            evidence_retained=evidence,
            budget_ms=plan["budget_ms"],
            protocol_digest=r30.digest(plan),
            exclusions=dict(db.execute("SELECT reason,n FROM exclusion WHERE study=?", (sid,))),
        )
        if state == "open":
            n = db.execute("SELECT count(*) FROM assignment WHERE study=?", (sid,)).fetchone()[0]
            return dict(
                authority=False,
                state=state,
                assigned=n,
                target=2 * plan["pairs"],
                mode=plan["mode"],
                **common,
            )
        rows = _rows(db, sid, plan)
    result = analysis.summarize(rows, plan, state=state, now=time.time())
    if not evidence:
        result["decision"] = "hold"
    return dict(result, **common)


class Study:
    def __init__(self, workspace, sid, verifier, adapter):
        self.workspace = workspace
        self.id = sid
        self.path = storage(workspace, "studies")
        self.verifier = verifier
        self.adapter = adapter

    def _checked(self, db):
        plan, state = _load(db, self.id)
        if state != "open":
            raise ValueError("Study is closed")
        try:
            contract, model = _contract(self.workspace, self.verifier, self.adapter)
            if contract == plan["contract"] and _evidence_retained(db, self.workspace, plan):
                return plan, model
        except (ValueError, TypeError, OSError, KeyError, AttributeError):
            pass
        self._stop(db)
        return None, None

    def _stop(self, db):
        db.execute("UPDATE study SET state='stopped',closed=? WHERE id=?", (time.time(), self.id))

    def _exclude(self, db, reason):
        db.execute(
            """INSERT INTO exclusion VALUES (?,?,1)
            ON CONFLICT(study,reason) DO UPDATE SET n=n+1""",
            (self.id, reason),
        )

    def run_initial(self, runner, *, session, task, protected=True):
        """Host API for a preselected verification. Keep the primary result independent of storage."""
        run, receipt, _ = self.verifier.execute(runner, scope=r30.digest([self.id, session, task]))
        try:
            key = self.assign(session, task, receipt, run.excerpt, protected=protected)
        except ERRORS:
            key = None
        return run, key

    def run_followup(self, key, runner):
        """Reserve the attempt first. An interrupted attempt blocks further proof."""
        try:
            invocation = self._reserve(key)
        except ERRORS:
            invocation = None
        run, receipt, _ = self.verifier.execute(
            runner, scope=r30.digest([self.id, key]), invocation=invocation
        )
        try:
            recorded = invocation is not None and self.verify(key, receipt)
        except ERRORS:
            recorded = False
        return run, recorded

    def _reserve(self, key):
        with writer(self.path) as db:
            plan, _ = self._checked(db)
            if not plan:
                return None
            window = db.execute(
                "SELECT assigned,deadline FROM assignment WHERE study=? AND id=?", (self.id, key)
            ).fetchone()
            prior = db.execute(
                "SELECT result,ended FROM verification WHERE assignment=? ORDER BY attempt", (key,)
            ).fetchall()
            now = time.time()
            if (
                not window
                or len(prior) >= plan["contract"]["attempts"]
                or (prior and prior[-1][0] in ("pass", "pending"))
                or not (prior[-1][1] if prior else window[0]) <= now < window[1]
            ):
                return None
            invocation = uuid.uuid4().hex
            contract = plan["contract"]
            db.execute(
                "INSERT INTO verification VALUES(?,?,?,?,?,'pending',?,NULL)",
                (
                    key,
                    len(prior) + 1,
                    invocation,
                    contract["verifier"],
                    contract["collection"],
                    now,
                ),
            )
            return invocation

    def assign(self, session, task, initial, excerpt, *, protected=True):
        """One opaque exposure token, committed before any advisory can be rendered."""
        if not isinstance(initial, Verification):
            raise ValueError("Expected runner receipt")
        with writer(self.path) as db:
            plan, model = self._checked(db)
            if not plan:
                return None
            if not session or not task:
                return self._exclude(db, "missing_identity")
            if initial.result == "drift":
                self._stop(db)
                return None
            if initial.result != "fail":
                return self._exclude(db, "nonfailure")
            if not eligible_text(excerpt, protected=protected):
                return self._exclude(db, "privacy")
            now = time.time()
            deadline = initial.ended + plan["contract"]["followup_seconds"]
            if (
                not plan["opened"]
                <= initial.started
                <= initial.ended
                <= now
                < min(deadline, plan["cutoff"])
            ):
                return self._exclude(db, "outside_window")
            if not self._matches(plan, initial, r30.digest([self.id, session, task])):
                self._stop(db)
                return None
            sid = r30.digest([self.id, session])
            tid = r30.digest([self.id, task])
            if db.execute(
                """SELECT 1 FROM assignment WHERE (study=? AND (session=? OR task=?))
                OR initial=? UNION ALL SELECT 1 FROM verification WHERE invocation=?""",
                (self.id, sid, tid, initial.invocation, initial.invocation),
            ).fetchone():
                return self._exclude(db, "duplicate")
            seq = db.execute(
                "SELECT count(*) FROM assignment WHERE study=?", (self.id,)
            ).fetchone()[0]
            if seq >= plan["pairs"] * 2:
                return self._exclude(db, "full")
            if seq % 2:
                previous = db.execute(
                    "SELECT arm FROM assignment WHERE study=? AND seq=?", (self.id, seq - 1)
                ).fetchone()[0]
                arm = "control" if previous == "treatment" else "treatment"
            else:
                arm = secrets.choice(("treatment", "control"))
            key = uuid.uuid4().hex
            db.execute(
                "INSERT INTO assignment VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    self.id,
                    seq,
                    sid,
                    tid,
                    initial.invocation,
                    arm,
                    initial.ended,
                    now,
                    deadline,
                ),
            )
            prediction = r30.infer(model, excerpt)["prediction"]
            db.execute(
                "INSERT INTO exposure VALUES(?,?,?,NULL,NULL)",
                (key, r30.CHECKS.get(prediction), "pending"),
            )
        return key

    @staticmethod
    def _matches(plan, receipt, scope):
        return (
            receipt.verifier == plan["contract"]["verifier"]
            and (receipt.scope == scope or (plan["mode"] == "rehearsal" and receipt.scope is None))
            and receipt.collection == plan["contract"]["collection"]
            and isinstance(receipt.invocation, str)
            and len(receipt.invocation) == 32
            and all(x in "0123456789abcdef" for x in receipt.invocation)
        )

    def issue(self, key):
        """Consume once. If delivery is interrupted, exposure stays unknown."""
        return self._issue(key)[1]

    def _issue(self, key):
        with writer(self.path) as db:
            plan, _ = self._checked(db)
            if not plan:
                return False, None
            row = db.execute(
                """SELECT arm,started,assigned,deadline,check_id FROM assignment JOIN exposure ON id=assignment
                WHERE study=? AND id=? AND delivery='pending'""",
                (self.id, key),
            ).fetchone()
            if not row:
                return False, None
            arm, started, assigned, deadline, check = row
            now = time.time()
            label = next((k for k, v in r30.CHECKS.items() if v == check), None)
            state = "suppressed"
            hint = None
            if (
                not assigned <= now < min(deadline, plan["cutoff"])
                or (now - started) * 1000 > plan["budget_ms"]
                or db.execute("SELECT 1 FROM verification WHERE assignment=?", (key,)).fetchone()
            ):
                state = "late"
            elif not label:
                state = "abstained"
            elif arm == "treatment" and plan["mode"] == "field":
                state = "unknown"
                hint = HINTS.get(label)
            db.execute("UPDATE exposure SET delivery=? WHERE assignment=?", (state, key))
        # A slow commit can consume the rest of the delivery budget.
        if hint and (time.time() - started) * 1000 > plan["budget_ms"]:
            stop(self.workspace, self.id)
            return False, None
        return True, hint

    def deliver(self, key, send):
        """Call a trusted advisory channel once, keeping the ordinary response separate.

        A channel must explicitly acknowledge delivery. Exceptions leave exposure unknown.
        """
        if not key:
            return False
        try:
            consumed, hint = self._issue(key)
            if not consumed:
                return False
            if hint is not None:
                try:
                    shown = send(hint) is True
                except Exception:
                    # The channel may have shown the hint before it raised.
                    return False
            else:
                shown = False
            self.acknowledge(key, 0, shown=shown)
            return shown
        except ERRORS:
            return False

    def acknowledge(self, key, elapsed_ms, *, shown=False):
        if not 0 <= elapsed_ms <= 86400000:
            raise ValueError("Invalid timing")
        with writer(self.path) as db:
            plan, _ = self._checked(db)
            if not plan:
                return
            row = db.execute(
                """SELECT delivery,started FROM assignment JOIN exposure ON id=assignment
                WHERE study=? AND id=? AND delivery!='pending' AND elapsed_ms IS NULL""",
                (self.id, key),
            ).fetchone()
            if not row or (shown and row[0] != "unknown"):
                raise ValueError("Invalid exposure acknowledgement")
            now = time.time()
            elapsed_ms = max(elapsed_ms, (now - row[1]) * 1000)
            db.execute(
                "UPDATE exposure SET delivery=?,acknowledged=?,elapsed_ms=? WHERE assignment=?",
                ("acknowledged" if shown else row[0], now, elapsed_ms, key),
            )
            if elapsed_ms > plan["budget_ms"]:
                self._stop(db)

    def verify(self, key, receipt):
        if not isinstance(receipt, Verification):
            raise ValueError("Expected runner receipt")
        with writer(self.path) as db:
            plan, _ = self._checked(db)
            if not plan:
                return False
            row = db.execute(
                "SELECT assigned,deadline FROM assignment WHERE study=? AND id=?", (self.id, key)
            ).fetchone()
            if not row:
                raise ValueError("Unknown assignment")
            if not self._matches(
                plan, receipt, r30.digest([self.id, key])
            ) or receipt.result not in ("pass", "fail", "infrastructure", "cancelled"):
                self._stop(db)
                return False
            prior = db.execute(
                "SELECT result,ended,invocation,started FROM verification WHERE assignment=? ORDER BY attempt",
                (key,),
            ).fetchall()
            if prior and prior[-1][0] == "pending":
                _, _, invocation, reserved = prior[-1]
                if (
                    receipt.invocation != invocation
                    or not reserved <= receipt.started <= receipt.ended <= min(row[1], time.time())
                ):
                    return False
                db.execute(
                    "UPDATE verification SET result=?,started=?,ended=? WHERE invocation=?",
                    (receipt.result, receipt.started, receipt.ended, invocation),
                )
                return True
            if plan["mode"] == "field":
                return False
            if len(prior) >= 3 or (prior and prior[-1][0] == "pass"):
                return False
            if (
                not (prior[-1][1] if prior else row[0])
                <= receipt.started
                <= receipt.ended
                <= min(row[1], time.time())
            ):
                return False
            if db.execute(
                "SELECT 1 FROM assignment WHERE initial=? UNION ALL SELECT 1 FROM verification WHERE invocation=?",
                (receipt.invocation, receipt.invocation),
            ).fetchone():
                return False
            db.execute(
                "INSERT INTO verification VALUES(?,?,?,?,?,?,?,?)",
                (
                    key,
                    len(prior) + 1,
                    receipt.invocation,
                    receipt.verifier,
                    receipt.collection,
                    receipt.result,
                    receipt.started,
                    receipt.ended,
                ),
            )
            return True

    def close(self):
        with writer(self.path) as db:
            plan, _ = self._checked(db)
            if not plan:
                return
            rows = _rows(db, self.id, plan)
            now = time.time()
            if (len(rows) < 2 * plan["pairs"] and now < plan["cutoff"]) or any(
                not r["terminal"] and now < r["deadline"] for r in rows
            ):
                raise ValueError("Enrollment or follow-up still open")
            db.execute("UPDATE study SET state='closed',closed=? WHERE id=?", (now, self.id))

    def report(self):
        with reader(self.path) as db:
            plan, _ = _load(db, self.id)
            if plan["contract"] != _contract(self.workspace, self.verifier, self.adapter)[0]:
                raise ValueError("Study binding changed")
        return report(self.workspace, self.id)
