"""Deterministic durable execution with reauthorization on replay.

Event-history replay in the Temporal/DBOS style: activities are recorded, a
restarted workflow is re-executed against the recorded history, and completed
activities return their recorded result instead of running again. Two safety
rules are enforced:

* **non-determinism is fatal** - if the workflow asks for a different activity
  or arguments than the history recorded, replay raises instead of guessing;
* **replay is not a safe retry** - an activity that was scheduled but never
  completed (a crash window) is only re-executed if it is idempotent or an
  explicit ``reauthorize`` callback approves it.  Non-idempotent activities
  therefore cannot be silently duplicated after a crash.

The history is a hash chain, so tampering with recorded results is detected.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple


class NonDeterminismError(RuntimeError):
    """The workflow diverged from its recorded history (or the history is corrupt)."""


class ActivityRequiresReauthorization(PermissionError):
    """A non-idempotent activity would be retried after a restart without approval."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _digest(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj)).hexdigest()


@dataclass(frozen=True)
class Event:
    seq: int
    kind: str
    name: str
    payload_digest: str = ""
    result: Any = None
    timestamp_ns: int = 0
    prev_hash: str = ""
    event_hash: str = ""

    def body(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "kind": self.kind,
            "name": self.name,
            "payload_digest": self.payload_digest,
            "result": self.result,
            "timestamp_ns": self.timestamp_ns,
            "prev_hash": self.prev_hash,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {**self.body(), "event_hash": self.event_hash}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Event":
        return cls(
            seq=int(data["seq"]),
            kind=str(data["kind"]),
            name=str(data["name"]),
            payload_digest=str(data.get("payload_digest", "")),
            result=data.get("result"),
            timestamp_ns=int(data.get("timestamp_ns", 0)),
            prev_hash=str(data.get("prev_hash", "")),
            event_hash=str(data.get("event_hash", "")),
        )


class EventHistory:
    """Append-only, hash-chained history of workflow activity events."""

    def __init__(self, events: Optional[List[Event]] = None):
        self.events: List[Event] = list(events or [])

    def append(
        self,
        kind: str,
        name: str,
        *,
        payload_digest: str = "",
        result: Any = None,
        now_ns: Optional[int] = None,
    ) -> Event:
        seq = len(self.events)
        prev = self.events[-1].event_hash if self.events else ""
        draft = Event(
            seq=seq,
            kind=str(kind),
            name=str(name),
            payload_digest=str(payload_digest),
            result=result,
            timestamp_ns=int(time.time_ns() if now_ns is None else now_ns),
            prev_hash=prev,
        )
        event = Event(**{**draft.__dict__, "event_hash": _digest(draft.body())})
        self.events.append(event)
        return event

    def verify_chain(self) -> bool:
        prev = ""
        for idx, event in enumerate(self.events):
            if event.seq != idx or event.prev_hash != prev:
                return False
            if event.event_hash != _digest(event.body()):
                return False
            prev = event.event_hash
        return True

    def scheduled(self) -> List[Event]:
        return [e for e in self.events if e.kind == "ActivityScheduled"]

    def to_dicts(self) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in self.events]

    @classmethod
    def from_dicts(cls, data: List[Mapping[str, Any]]) -> "EventHistory":
        return cls([Event.from_dict(d) for d in data])


@dataclass(frozen=True)
class ActivitySpec:
    """An activity implementation plus whether replay may retry it."""

    fn: Callable[..., Any]
    idempotent: bool = True


class WorkflowContext:
    """Handle passed to the workflow function; only activities are allowed side effects."""

    def __init__(self, engine: "DurableEngine"):
        self._engine = engine

    def activity(self, name: str, *args: Any, **kwargs: Any) -> Any:
        return self._engine._activity(name, args, kwargs)


class DurableEngine:
    """Replay a workflow against an event history, executing only what is missing."""

    def __init__(
        self,
        history: EventHistory,
        activities: Mapping[str, ActivitySpec],
        *,
        reauthorize: Optional[Callable[[str, Tuple[Any, ...], Dict[str, Any]], bool]] = None,
    ):
        self.history = history
        self.activities = dict(activities)
        self.reauthorize = reauthorize
        self._cursor = 0
        self.replayed_activities = 0
        self.executed_activities = 0

    def run(self, workflow_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if not self.history.verify_chain():
            raise NonDeterminismError("event history hash chain is invalid")
        self._cursor = 0
        return workflow_fn(WorkflowContext(self), *args, **kwargs)

    def _next_scheduled(self) -> Optional[Tuple[int, Event]]:
        for idx in range(self._cursor, len(self.history.events)):
            if self.history.events[idx].kind == "ActivityScheduled":
                return idx, self.history.events[idx]
        return None

    def _completion_after(self, idx: int, name: str, digest: str) -> Optional[Event]:
        for event in self.history.events[idx + 1:]:
            if event.kind == "ActivityCompleted" and event.name == name and event.payload_digest == digest:
                return event
            if event.kind == "ActivityScheduled":
                break
        return None

    def _activity(self, name: str, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        spec = self.activities.get(name)
        if spec is None:
            raise KeyError(f"unknown activity {name!r}")
        digest = _digest({"args": list(args), "kwargs": kwargs})
        pending = self._next_scheduled()
        if pending is not None:
            idx, scheduled = pending
            if scheduled.name != name or scheduled.payload_digest != digest:
                raise NonDeterminismError(
                    f"workflow diverged: requested {name} {digest[:12]} but history has "
                    f"{scheduled.name} {scheduled.payload_digest[:12]}"
                )
            completed = self._completion_after(idx, name, digest)
            if completed is not None:
                self._cursor = idx + 1
                self.replayed_activities += 1
                return completed.result
            # Crash window: scheduled but never completed.
            if not spec.idempotent and not (
                self.reauthorize is not None and self.reauthorize(name, args, kwargs)
            ):
                raise ActivityRequiresReauthorization(
                    f"non-idempotent activity {name!r} requires reauthorization after restart"
                )
            out = spec.fn(*args, **kwargs)
            self.history.append("ActivityCompleted", name, payload_digest=digest, result=out)
            self._cursor = idx + 1
            self.executed_activities += 1
            return out
        self.history.append("ActivityScheduled", name, payload_digest=digest)
        out = spec.fn(*args, **kwargs)
        self.history.append("ActivityCompleted", name, payload_digest=digest, result=out)
        self._cursor = len(self.history.events)
        self.executed_activities += 1
        return out
