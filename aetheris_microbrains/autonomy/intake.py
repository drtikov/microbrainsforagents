"""Trusted local producer spool. Publish one immutable JSON list by atomic rename."""

import json
import sqlite3
from .verification import digest
from .operations import publish
from ..core.runtime_paths import file_lock


def ingest(host, scope, origin, path):
    from ..blackbox.delivery import expected_children
    from .campaigns import SCOPES

    if (
        host.readonly
        or scope not in SCOPES
        or origin not in ("live", "replay", "synthetic")
    ):
        raise PermissionError("unsupported intake")

    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1048576:
        raise ValueError("unsupported file")
    with path.open("rb") as stream:
        raw = stream.read(1048577)
    if len(raw) > 1048576:
        raise ValueError("oversize")
    rows = json.loads(raw)
    epoch = path.stem
    if (
        not 0 < len(epoch) <= 128
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= 16
    ):
        raise ValueError("invalid batch")
    for row in rows:
        if type(row) is not dict or len(json.dumps(row, allow_nan=False)) > 65536:
            raise ValueError("invalid record")
        expected_children(scope, row)
    head = digest(rows)
    with host.registry.transaction(True) as db:
        db.execute(
            "INSERT OR IGNORE INTO v3_batches VALUES(?,?,?,?,?)",
            (scope, epoch, origin, len(rows), head),
        )
        prior = db.execute(
            "SELECT origin,size,head FROM v3_batches WHERE scope=? AND epoch=?",
            (scope, epoch),
        ).fetchone()
        if tuple(prior) != (origin, len(rows), head):
            from .deliveries import change

            for item in db.execute(
                """SELECT d.id FROM deliveries d JOIN v3_source s ON d.id=s.delivery
                WHERE s.epoch=? AND d.scope=?""",
                (epoch, scope),
            ).fetchall():
                change(db, item[0], "quarantined", "batch_conflict")
            publish(db, "batch_conflict", digest([scope, epoch]), scope=scope)
            return "conflict"
    for i, row in enumerate(rows):
        host.submit(scope, epoch, i, row, origin=origin, defer=True)
    return "accepted"


def discover(host):
    from .campaigns import SCOPES

    if host.readonly:
        raise PermissionError("offline host")
    counts = {}
    with file_lock(host.root / "intake", timeout_s=2):
        for scope in SCOPES:
            for origin in ("live", "replay", "synthetic"):
                folder = host.root / "inbox" / scope / origin
                folder.mkdir(parents=True, exist_ok=True)
                if folder.is_symlink() or not folder.resolve().is_relative_to(
                    host.root.resolve()
                ):
                    continue
                for path in sorted(folder.glob("*.json"))[:1]:
                    if not path.is_file() or path.is_symlink():
                        continue
                    try:
                        status = ingest(host, scope, origin, path)
                    except ImportError:
                        status = "unsupported"
                    except (ValueError, TypeError, RecursionError):
                        status = "invalid"
                    except (OSError, sqlite3.Error):
                        status = "retry"
                    counts[status] = counts.get(status, 0) + 1
                    if status not in ("retry", "unsupported"):
                        path.replace(path.with_suffix("." + status))
    return counts
