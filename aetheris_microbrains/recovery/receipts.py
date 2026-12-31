"""Independent local host receipts. No tool arguments or error text are persisted."""

from collections import Counter
from contextlib import closing, contextmanager
import os
import math
from pathlib import Path
import re
import sqlite3
import time
import uuid

from .. import r30, r30_shadow as shadow, sdk
from ..core.runtime_paths import get_state_dir
from .readiness import reader

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cohort(
 id TEXT PRIMARY KEY, binding TEXT, trial TEXT, revision TEXT,
 opened REAL, closed REAL, host TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS active ON cohort((1)) WHERE closed IS NULL;
CREATE TABLE IF NOT EXISTS host_run(
 invocation TEXT PRIMARY KEY, cohort TEXT, session TEXT, verifier TEXT,
 started REAL, ended REAL, result TEXT, event TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS delivery(
 invocation TEXT, ordinal INTEGER, disposition TEXT, elapsed_ms REAL, recorded REAL,
 PRIMARY KEY(invocation,ordinal));
"""
ERRORS = (
    sqlite3.Error,
    OSError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    OverflowError,
    RecursionError,
)
RESULTS = (
    "pass",
    "fail",
    "cancelled",
    "infrastructure",
    "privacy",
    "unsupported",
    "missing_session",
)
DISPOSITIONS = (
    "inserted",
    "duplicate",
    "empty",
    "obsolete",
    "snapshot_error",
    "inference_error",
    "storage_error",
    "stopped",
    "trial_changed",
    "input_error",
    "unknown",
    "privacy",
    "host_callback",
)


def binding(workspace):
    return r30.digest(str(sdk.ledger_path(workspace).resolve()))


def storage(workspace, name):
    key = r30.digest(os.path.normcase(str(Path(workspace).resolve())))
    return get_state_dir() / "recovery" / key / (name + ".sqlite")


@contextmanager
def writer(path, *, create=False):
    if create:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except FileExistsError:
            pass
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=0.25)
    ) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db


def _active(workspace):
    status = shadow.status(workspace)
    trial = status.get("trial")
    if (
        not status["enabled"]
        or not shadow.matches_trial(trial)
        or not trial["start"] <= time.time() < trial["end"]
    ):
        raise ValueError("A matching open shadow trial is required")
    return shadow.trial_identity(status["revision"], trial), status["revision"]


def _identity(workspace):
    return binding(workspace), *_active(workspace)


def enroll(workspace, host="sdk"):
    if host not in ("sdk", "claude", "codex") or not Path(workspace).is_dir():
        raise ValueError("Unsupported host or workspace")
    identity = _identity(workspace)
    path = storage(workspace, "host")
    if path.resolve().is_relative_to(Path(workspace).resolve()):
        raise ValueError("Use a state directory outside the checkout")
    with writer(path, create=True) as db:
        for query in _SCHEMA.split(";"):
            if query.strip():
                db.execute(query)
        if db.execute("SELECT id FROM cohort WHERE closed IS NULL").fetchone():
            raise ValueError("An enrollment is already open")
        key = uuid.uuid4().hex
        db.execute(
            "INSERT INTO cohort VALUES(?,?,?,?,?,NULL,?)", (key, *identity, time.time(), host)
        )
    return key


def eligible_text(text, *, protected):
    from ..core.secrets import scrub_tool_output
    from ..core.mcp_security import detect_prompt_injection

    if protected is not False or not isinstance(text, str) or not text.strip() or len(text) > 4096:
        return False
    return not (
        scrub_tool_output(text)["secrets_found"]
        or detect_prompt_injection(text)["injection_detected"]
    )


class Host:
    """The host creates a start before invoking the runner and commits its result first."""

    def __init__(self, workspace, enrollment):
        self.workspace = Path(workspace).resolve()
        self.path = storage(workspace, "host")
        self.enrollment = enrollment
        self._snapshot = None

    def _check(self, db):
        row = db.execute(
            "SELECT binding,trial,revision FROM cohort WHERE id=? AND closed IS NULL",
            (self.enrollment,),
        ).fetchone()
        if not row or row[0] != binding(self.workspace):
            raise ValueError("Inactive or changed enrollment")
        # Avoid parsing the entire specialist several times per callback. The observer
        # still validates the snapshot itself on every observed failure.
        stat = shadow.marker(self.workspace).stat()
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if self._snapshot is None or self._snapshot[0] != stamp:
            status = shadow.status(self.workspace)
            trial = status.get("trial")
            if not status["enabled"] or not shadow.matches_trial(trial):
                raise ValueError("Inactive trial")
            self._snapshot = stamp, status
        status = self._snapshot[1]
        trial = status["trial"]
        if (
            row[1:] != (shadow.trial_identity(status["revision"], trial), status["revision"])
            or not shadow.matches_trial(trial)
            or shadow.model_registry.retired(shadow.NAME)
            or not trial["start"] <= time.time() < trial["end"]
        ):
            raise ValueError("Inactive or changed enrollment")

    def start(self, session, verifier):
        if not verifier:
            raise ValueError("Stable verifier required")
        key = uuid.uuid4().hex
        sid = r30.digest([self.enrollment, session]) if session else ""
        with writer(self.path) as db:
            self._check(db)
            db.execute(
                "INSERT INTO host_run VALUES(?,?,?,?,?,NULL,NULL,?)",
                (
                    key,
                    self.enrollment,
                    sid,
                    r30.digest(verifier),
                    time.time(),
                    shadow.event_id(sid, key),
                ),
            )
        return key

    def finish(self, key, result):
        if result not in RESULTS:
            raise ValueError("Unrecognized terminal result")
        with writer(self.path) as db:
            if not db.execute(
                """UPDATE host_run SET result=CASE WHEN session='' AND ?='fail'
                 THEN 'missing_session' ELSE ? END,ended=? WHERE invocation=? AND cohort=?
                 AND ended IS NULL AND EXISTS (SELECT 1 FROM cohort WHERE id=? AND closed IS NULL)""",
                (result, result, time.time(), key, self.enrollment, self.enrollment),
            ).rowcount:
                raise ValueError("Unknown or terminal invocation")

    def payload(self, key, text, *, protected):
        """Create a host-bound payload for a normal post-tool hook in a separate process."""
        with reader(self.path) as db:
            self._check(db)
            row = db.execute(
                "SELECT session FROM host_run WHERE invocation=? AND cohort=? AND result='fail'",
                (key, self.enrollment),
            ).fetchone()
        if not row:
            raise ValueError("No matching eligible failure")
        if not eligible_text(text, protected=protected):
            return None
        return dict(
            cwd=str(self.workspace),
            session_id=row[0],
            tool_use_id=key,
            tool_name="Bash",
            tool_response=dict(stderr=text, exit_code=1),
            is_error=True,
        )

    def callback(self, key, text, *, protected):
        """Use only the post-guard diagnostic excerpt, never agent-provided metadata."""
        payload = self.payload(key, text, protected=protected)
        counts = Counter()
        started = time.perf_counter()
        if payload:
            shadow.observe(payload, failure=True, counts=counts)
        else:
            counts["privacy"] = 1
        disposition = next(iter(counts), "unknown")
        self.record(key, disposition, (time.perf_counter() - started) * 1000)
        return disposition

    def record(self, key, disposition, elapsed_ms):
        if disposition not in DISPOSITIONS:
            raise ValueError("Invalid callback disposition")
        if not 0 <= elapsed_ms <= 86400000:
            raise ValueError("Invalid elapsed time")
        with writer(self.path) as db:
            self._check(db)
            if not db.execute(
                "SELECT 1 FROM host_run WHERE invocation=? AND cohort=? AND result='fail'",
                (key, self.enrollment),
            ).fetchone():
                raise ValueError("No matching failure")
            db.execute(
                "INSERT INTO delivery SELECT ?,count(*)+1,?,?,? FROM delivery WHERE invocation=?",
                (key, disposition, elapsed_ms, time.time(), key),
            )

    def close(self):
        with writer(self.path) as db:
            if not db.execute(
                "UPDATE cohort SET closed=? WHERE id=? AND closed IS NULL",
                (time.time(), self.enrollment),
            ).rowcount:
                raise ValueError("No open enrollment")


def latest_capture(workspace, active, now, ledger=None):
    path = storage(workspace, "host")
    if not path.is_file():
        return {}
    try:
        with reader(path) as db:
            cohort = db.execute(
                """SELECT id,binding,opened,closed,host FROM cohort
                WHERE trial=? AND revision=? ORDER BY opened DESC,rowid DESC LIMIT 1""",
                (shadow.trial_identity(active["revision"], active["trial"]), active["revision"]),
            ).fetchone()
            if not cohort:
                return (
                    dict(host_delivery="different_trial")
                    if db.execute("SELECT 1 FROM cohort LIMIT 1").fetchone()
                    else {}
                )
            key, root, opened, closed, host = cohort
            if root != binding(workspace):
                return dict(workspace_binding="conflict", host_delivery="unknown")
            runs = db.execute(
                "SELECT invocation,session,event,result,started,ended FROM host_run WHERE cohort=?",
                (key,),
            ).fetchall()
            callbacks = db.execute(
                """SELECT invocation,disposition,recorded,ended,result,ordinal,elapsed_ms
                FROM delivery JOIN host_run USING(invocation)
                WHERE cohort=? ORDER BY invocation,ordinal""",
                (key,),
            ).fetchall()
            verifiers = db.execute(
                """SELECT DISTINCT verifier FROM host_run
                WHERE cohort=?""",
                (key,),
            ).fetchall()
        if (
            host not in ("sdk", "claude", "codex")
            or not re.fullmatch("[0-9a-f]{32}", key)
            or any(not re.fullmatch("[0-9a-f]{64}", v) for (v,) in verifiers)
            or any(
                not re.fullmatch("[0-9a-f]{32}", k)
                or (sid != "" and not re.fullmatch("[0-9a-f]{64}", sid))
                or event != shadow.event_id(sid, k)
                or (result is not None and result not in RESULTS)
                for k, sid, event, result, _, _ in runs
            )
        ):
            return dict(host_delivery="invalid")
        if (
            not active["trial"]["start"] <= opened < active["trial"]["end"]
            or opened > now
            or (closed is not None and not opened <= closed <= now)
        ):
            return dict(host_delivery="invalid")
        dispositions = Counter()
        attempts = Counter()
        eligible = [row for row in runs if row[3] == "fail"]
        cutoff = min(closed or now, active["trial"]["end"], now)
        for k, d, recorded, end, result, ordinal, elapsed in callbacks:
            attempts[k] += 1
            if (
                result != "fail"
                or d not in DISPOSITIONS
                or not end <= recorded <= cutoff
                or ordinal != attempts[k]
                or not 0 <= elapsed <= 86400000
            ):
                return dict(host_delivery="invalid")
            dispositions[d] += 1
        incomplete = sum(
            not end
            or not result
            or not opened <= start <= end <= cutoff
            or (result == "fail" and not sid)
            for _, sid, _, result, start, end in runs
        )
        details = dict(
            workspace_binding="matched",
            host=host,
            enrollment=key,
            closed=closed is not None,
            verifier_digest=verifiers[0][0] if len(verifiers) == 1 else None,
            started=len(runs),
            incomplete=incomplete,
            dispositions=dict(dispositions),
            results=dict(Counter(r[3] or "pending" for r in runs)),
            duplicate_callbacks=sum(n - 1 for n in attempts.values()),
            no_callback=sum(k not in attempts for k, *_ in eligible),
            no_disposition=dispositions["unknown"],
            storage_errors=dispositions["storage_error"],
            eligible_attempts=None if incomplete else len(eligible),
            capture_fraction=None,
        )
        if not eligible:
            return dict(
                details, host_delivery="incomplete" if incomplete else "no_eligible_failures"
            )
        if ledger is None:
            return dict(details, host_delivery="incomplete" if incomplete else "ledger_unavailable")
        observations = ledger.execute(
            f"SELECT event,session,ts FROM shadow_observations WHERE {shadow.FIELD_SCOPE} AND ts>=? AND ts<=?",
            (*shadow.field_scope(active, now), opened, cutoff),
        ).fetchall()
        observed = {event: (sid, ts) for event, sid, ts in observations}
        events = {k: event for k, _, event, *_ in eligible}
        if len(observed) != len(observations) or any(
            event in observed
            and (
                observed[event][0] != r30.digest(sid)
                or not math.isfinite(observed[event][1])
                or observed[event][1] < end
            )
            for k, sid, event, _, _, end in eligible
        ):
            return dict(details, host_delivery="conflict")
        inserted = set()
        for k, d, recorded, *_ in callbacks:
            if d in ("inserted", "duplicate"):
                event = events[k]
                if (
                    event not in observed
                    or observed[event][1] > recorded
                    or (d == "inserted" and k in inserted)
                ):
                    return dict(details, host_delivery="conflict")
                if d == "inserted":
                    inserted.add(k)
        matched = sum(event in observed for event in events.values())
        return dict(
            details,
            matched=matched,
            unmatched=len(eligible) - matched,
            matched_without_callback=sum(
                k not in attempts and event in observed for k, _, event, *_ in eligible
            ),
            unrelated_observations=len(observed) - matched,
            host_delivery="incomplete" if incomplete else "reconciled",
            capture_fraction=None if incomplete else matched / len(eligible),
        )
    except ERRORS:
        return dict(host_delivery="unavailable")


def retained(workspace, enrollment, contract):
    """Recheck consent and frozen receipt identity before exposing study advice."""
    with reader(storage(workspace, "host")) as db:
        return (
            db.execute(
                """SELECT 1 FROM cohort WHERE id=? AND binding=? AND trial=? AND revision=?
            AND closed IS NOT NULL""",
                (enrollment, contract["binding"], contract["trial"], contract["revision"]),
            ).fetchone()
            is not None
        )


def prune(workspace, withdraw=None):
    """Delete only the owning stores' rows. SQLite owns its journal lifecycle."""
    removed = 0
    if withdraw is not None and (
        len(withdraw) != 32 or not all(c in "0123456789abcdef" for c in withdraw)
    ):
        raise ValueError("Invalid withdrawal ID")
    from ..autonomy.supervisor import validate_sqlite_identifier

    for name, table in (("host", "cohort"), ("studies", "study")):
        t_safe = validate_sqlite_identifier(table, allowed=frozenset({"cohort", "study"}))
        path = storage(workspace, name)
        if not path.is_file():
            continue
        with writer(path) as db:
            db.execute("PRAGMA secure_delete=ON")
            where = "id=?" if withdraw else "closed<=?"
            keys = db.execute(
                f"SELECT id FROM {t_safe} WHERE {where}", (withdraw or time.time() - 30 * 86400,)
            ).fetchall()
            for row in keys:
                if name == "host":
                    db.execute(
                        "DELETE FROM delivery WHERE invocation IN (SELECT invocation FROM host_run WHERE cohort=?)",
                        row,
                    )
                    db.execute("DELETE FROM host_run WHERE cohort=?", row)
                else:
                    for child in ("verification", "exposure"):
                        c_safe = validate_sqlite_identifier(child, allowed=frozenset({"verification", "exposure"}))
                        db.execute(
                            f"DELETE FROM {c_safe} WHERE assignment IN (SELECT id FROM assignment WHERE study=?)",
                            row,
                        )
                    db.execute("DELETE FROM assignment WHERE study=?", row)
                    db.execute("DELETE FROM exclusion WHERE study=?", row)
                db.execute(f"DELETE FROM {t_safe} WHERE id=?", row)
                removed += 1
    return dict(authority=False, removed=removed)
