"""Read-only inspection of a single, explicitly selected workspace."""

from contextlib import closing, contextmanager
import json
import math
from pathlib import Path
import re
import sqlite3
import time

from .. import r30, r30_shadow as shadow, r31_stats, sdk


def _configured(path, event):
    """Inspect only this project's conventional files. Never execute configured commands."""
    try:
        if not path.is_file():
            return "absent"
        with path.open("rb") as stream:
            data = stream.read(262145)
        if len(data) > 262144:
            return "oversize"
        hooks = json.loads(data).get("hooks", {}).get(event, [])
        for group in hooks:
            for entry in group.get("hooks", [group]):
                if "aetheris_microbrains.hook" in entry.get("command", ""):
                    return "configured_async" if entry.get("async") else "configured"
        return "unregistered"
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        return "unreadable"


@contextmanager
def reader(path):
    # Opening even a mode=ro WAL database can create -shm and -wal files.
    with path.open("rb") as stream:
        header = stream.read(20)
    if len(header) < 20 or not header.startswith(b"SQLite format 3\x00"):
        raise sqlite3.DatabaseError("Invalid SQLite header")
    if 2 in header[18:20] or any(
        Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")
    ):
        raise sqlite3.OperationalError("busy")
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.05)
    ) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        yield db


def _page(db, scope, limit, cursor):
    after = (-1.0, "")
    if cursor is not None:
        parts = cursor.split(":")
        if (
            len(parts) != 3
            or parts[0] != r30.digest(scope[:3])
            or not re.fullmatch("[0-9a-f]{32}", parts[2])
        ):
            raise ValueError("Invalid trial cursor")
        try:
            after = (float(parts[1]), parts[2])
        except ValueError:
            raise ValueError("Invalid timestamp") from None
        if not scope[2] <= after[0] < scope[3]:
            raise ValueError("Invalid timestamp")
    rows = db.execute(
        f"""SELECT ts,event FROM shadow_observations WHERE {shadow.FIELD_SCOPE}
        AND session<>'' AND truth IS NULL AND (ts,event)>(?,?)
        ORDER BY ts,event LIMIT ?""",
        (*scope, *after, limit + 1),
    ).fetchall()
    if any(
        not isinstance(event, str) or not re.fullmatch("[0-9a-f]{32}", event) for ts, event in rows
    ):
        raise sqlite3.DatabaseError("corrupt event")
    token = None
    if len(rows) > limit:
        ts, event = rows[limit - 1]
        token = f"{r30.digest(scope[:3])}:{ts}:{event}"
    return dict(
        items=[dict(timestamp=ts, event=event) for ts, event in rows[:limit]], next_cursor=token
    )


def _counts(db, active, now):
    scope = shadow.field_scope(active, now)
    recorded, missing, waiting, reviewed, unreviewable, late = db.execute(
        f"""SELECT count(*),count(*) FILTER(WHERE coalesce(session,'')=''),
        count(*) FILTER(WHERE session<>'' AND truth IS NULL),
        count(*) FILTER(WHERE truth IS NOT NULL AND truth!='unreviewable' AND reviewed_at>=? AND reviewed_at<?),
        count(*) FILTER(WHERE truth='unreviewable' AND reviewed_at>=? AND reviewed_at<?),
        count(*) FILTER(WHERE truth IS NOT NULL AND (reviewed_at IS NULL OR reviewed_at<? OR reviewed_at>=?))
        FROM shadow_observations LEFT JOIN shadow_reviews USING(event) WHERE {shadow.FIELD_SCOPE}""",
        (*scope[2:] * 3, *scope),
    ).fetchone()
    expired = db.execute(
        "SELECT count(*) FROM shadow_observations WHERE revision=? AND trial_id=? AND (ts<? OR ts>=?)",
        (*scope[:3], active["trial"]["end"]),
    ).fetchone()[0]
    return dict(
        recorded=recorded,
        missing_session=missing,
        outside_window=expired,
        reviewed=reviewed,
        unreviewable=unreviewable,
        excluded_reviews=late,
        pending_linked=waiting,
        reviewable=waiting if scope[2] <= now < active["trial"]["end"] else 0,
    )


def _review_progress(summary, now):
    """Project only sample availability. The frozen field gate owns quality decisions."""
    trial = summary["window"]
    elapsed = max(0, min(now, trial["end"]) - trial["start"])
    duration = trial["end"] - trial["start"]
    metrics = summary["metrics"]
    observed = dict(
        sessions=summary["funnel"]["linked_sessions"],
        supported=metrics["supported"],
        negatives=metrics["samples"] - metrics["supported"],
    )
    required = dict(
        sessions=r31_stats.MIN_SESSIONS,
        supported=r31_stats.MIN_SUPPORTED,
        negatives=r31_stats.MIN_NEGATIVES,
    )
    return dict(
        observed=observed,
        remaining={k: max(0, n - observed[k]) for k, n in required.items()},
        elapsed_days=round(elapsed / 86400, 3),
        projected_at_current_rate={k: round(n * duration / elapsed, 1) for k, n in observed.items()}
        if elapsed >= 7 * 86400
        else None,
    )


def inspect_workspace(workspace, *, pending=False, cursor=None, limit=None):
    if limit is None:
        limit = 100
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100")
    report = dict(
        schema_version=1,
        authority=False,
        marker="absent",
        window="unknown",
        ledger="unchecked",
        workspace_binding="unconfirmed",
        host_delivery="unknown",
        recorded=None,
        reviewable=None,
        eligible_attempts=None,
        capture_fraction=None,
        next_action="check_workspace",
    )
    if pending:
        report.update(items=[], next_cursor=None)
    if not Path(workspace).is_dir():
        report["workspace_binding"] = "missing"
        return report
    root = Path(workspace)
    if not pending:
        report["project_hooks"] = dict(
            codex_post=_configured(root / ".codex/hooks.json", "PostToolUse"),
            claude_failure=_configured(root / ".claude/settings.json", "PostToolUseFailure"),
            claude_local_failure=_configured(
                root / ".claude/settings.local.json", "PostToolUseFailure"
            ),
        )
    try:
        active = shadow.status(workspace)
        if "trial" not in active:
            return report
        trial = active["trial"]
        if not trial:
            return dict(report, marker="incompatible", next_action="review_protocol")
        if any(
            type(trial[key]) not in (int, float) or not math.isfinite(trial[key])
            for key in ("start", "end")
        ):
            raise ValueError("Invalid trial time")
        now = time.time()
        window = "closed" if now >= trial["end"] else "future" if now < trial["start"] else "open"
        reference, source = shadow.baseline_identity()
        report.update(
            marker="matching", window=window, baseline_identity="source" if source else "fallback"
        )
        if not active["enabled"]:
            return dict(report, marker="retired", next_action="review_retirement")
        if trial.get("reference") != reference:
            return dict(report, marker="incompatible", next_action="review_protocol")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        return dict(report, marker="invalid", next_action="inspect_snapshot")
    path = sdk.ledger_path(workspace)
    if not pending:
        from .receipts import latest_capture
    try:
        with reader(path) as db:
            stats = _counts(db, active, now)
            if pending:
                if window == "open":
                    stats.update(_page(db, shadow.field_scope(active, now), limit, cursor))
            else:
                records = shadow.field_records(db, active, now)
                stats.update(latest_capture(workspace, active, now, db))
        if not pending:
            summary = shadow.field_summary(records, active, now)
            stats.update(
                status=summary["status"],
                failed_checks=summary["failed_checks"],
                reviewed=summary["reviewed"],
                funnel=summary["funnel"],
                review_progress=_review_progress(summary, now),
            )
        report.update(ledger="present", **stats)
    except FileNotFoundError:
        report["ledger"] = "absent"
    except sqlite3.OperationalError as exc:
        detail = str(exc).lower()
        report["ledger"] = (
            "busy"
            if "busy" in detail or "locked" in detail
            else "unsupported_schema"
            if "no such" in detail
            else "unavailable"
        )
    except (sqlite3.DatabaseError, TypeError, OverflowError):
        report["ledger"] = "corrupt"
    except OSError:
        report["ledger"] = "unavailable"
    if not pending and report["ledger"] != "present":
        report.update(latest_capture(workspace, active, now))
    report["next_action"] = (
        "check_workspace"
        if report["workspace_binding"] == "conflict"
        else "inspect_ledger"
        if report["ledger"] not in ("absent", "present")
        else "review_window"
        if window != "open"
        else "review_pending"
        if pending and report["reviewable"]
        else "verify_host_delivery"
        if report["capture_fraction"] is None
        else "reconcile_delivery"
        if report["capture_fraction"] < 1
        else "review_pending"
        if report["reviewable"]
        else "monitor"
    )
    return report
