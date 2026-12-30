"""Event schema for Black Box runs.

Every observable thing an agent does becomes an Event. Events are appended to a
hash-chained log so a run can be replayed and audited, while large payloads live
in a content-addressed blob store and are referenced by hash.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import pydantic
from pydantic import BaseModel, Field

if int(str(getattr(pydantic, "__version__", "0")).split(".", 1)[0]) < 2:
    raise ImportError(
        f"aetheris_microbrains.blackbox requires pydantic>=2.6 (found {getattr(pydantic, '__version__', 'unknown')}); "
        "install with `pip install 'aetheris-microbrains[blackbox]'`"
    )

from ..evidence_snapshot import (
    Actor as Actor,
    EventKind as EventKind,
    SCHEMA_VERSION as SCHEMA_VERSION,
    canonical_json,
    sha256_text,
)


class Event(BaseModel):
    """One entry in a run's hash-chained log."""

    seq: int = Field(ge=0)
    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    run_id: str
    ts: float = Field(default_factory=time.time)
    kind: EventKind
    actor: Actor = Actor.AGENT
    payload: dict[str, Any] = Field(default_factory=dict)
    refs: list[str] = Field(default_factory=list)
    prev_hash: str | None = None
    hash: str | None = None
    schema_version: str = SCHEMA_VERSION

    def body(self) -> dict[str, Any]:
        """The signed part of the event: everything except its own hash."""
        return self.model_dump(mode="json", exclude={"hash"})

    def compute_hash(self) -> str:
        return sha256_text(canonical_json(self.body()))

    def sealed(self) -> Event:
        return self.model_copy(update={"hash": self.compute_hash()})

    def verify(self) -> bool:
        return self.hash is not None and self.hash == self.compute_hash()
