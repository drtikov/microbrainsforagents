"""Managed delivery bridge for the two bounded adapter profiles."""

import sqlite3
from .adapters.base import ReportBuilder
from .adapters.ouroboros import OuroborosAdapter
from .adapters.rsi import RSIAdapter
from .events import EventKind as K
from .recorder import Recorder
from .index_recovery import checkpoint


def expected_children(producer, row):
    if producer == "ouroboros" and row.get("type") == "task_eval":
        return [K.EVAL_RESULT]
    if producer == "rsi":
        if row.get("lifecycle") == "attempt_start":
            return [K.TOOL_CALL]
        if row.get("lifecycle") == "attempt_end":
            return [K.TOOL_RESULT]
        if row.keys() & {"evidence_id", "attempt_id", "task_id", "executed_route"}:
            children = [K.ACTION]
            if row.keys() & {
                "evidence_id",
                "disposition",
                "correctness",
                "failure_class",
            }:
                children.append(K.OBSERVATION)
            if row.get("correctness") is False or row.get("disposition") in (
                "failed",
                "error",
            ):
                children.append(K.FAILURE)
            return children
    raise ValueError("unsupported producer contract")


class Reserved:
    def __init__(self, sink, children):
        self.sink = sink
        self.remaining = children.copy()
        self.blob_text = sink.blob_text

    def record(self, kind, payload, **kwargs):
        event_id = self.remaining.pop(kind.value)
        try:
            return self.sink.record(kind, payload, reserved_id=event_id, **kwargs)
        except (OSError, sqlite3.Error):
            # Never repeat a possibly committed append. The closed-run reader settles it.
            return None


def emit_delivery(root, key, producer, row, children):
    root.mkdir(mode=0o700, exist_ok=False)
    report = ReportBuilder(producer, root)
    with Recorder.open(root, run_id=key, agent=producer) as sink:
        recorder = Reserved(sink, children)
        if producer == "ouroboros":
            OuroborosAdapter()._event_record(row, recorder, report)
        else:
            RSIAdapter()._map_evidence(row, recorder, report)
        if recorder.remaining:
            raise ValueError("incomplete fanout")
    return checkpoint(root)


def demo():
    """All deliberate faults are confined to disposable synthetic runs."""
    from tempfile import TemporaryDirectory
    from contextlib import closing
    from pathlib import Path
    from ..autonomy.deliveries import Host
    from ..autonomy.campaigns import cycle

    with TemporaryDirectory() as d:
        host = Host(Path(d))
        cycle(host)

        def offer(offset):
            return host.submit(
                "ouroboros",
                "fixture",
                offset,
                dict(type="task_eval", duration_sec=2),
                origin="synthetic",
                defer=True,
            )["id"]

        missing, conflict, lost = map(offer, range(3))
        before = checkpoint(host.directory(missing))
        for key, stmt in (
            (missing, "DELETE FROM events WHERE seq=1"),
            (conflict, "UPDATE events SET hash='conflict' WHERE seq=1"),
        ):
            with closing(sqlite3.connect(host.directory(key) / "index.db")) as db, db:
                db.execute(stmt)
        host.sweep()
        restored = host.status(missing)
        duplicate = offer(0)
        checks = dict(
            recovery=restored["state"] == "recovered",
            no_duplicate=duplicate == missing and host.status(missing) == restored,
            confirmed=host.status(lost)["state"] == "confirmed",
            quarantined=host.status(conflict)["state"] == "quarantined",
            unchanged=checkpoint(host.directory(missing)) == before,
            readback=host.replay(missing)["consistent"],
        )
        if not all(checks.values()):
            raise ValueError("demo invariant failed")
        return dict(
            checks=checks,
            deliveries=[host.status(k) for k in (missing, conflict, lost)],
            campaigns=cycle(host),
        )
