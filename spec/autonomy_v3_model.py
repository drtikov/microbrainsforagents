"""Finite abstraction of one private run with two workers and a read-only observer.

Run with Python 3.10+. Assumes atomic destination commits, a durable intent
and exclusive maintenance lock released on crash. The clock can expire once.
Identical redelivery and repeated observation are stuttering steps. Progress
assumes a worker eventually runs without crashing or the deadline expires and
the sweeper runs. This checks an abstract protocol, not the SQLite implementation.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Run:
    row: str
    phase: str = "pending"
    owner: int = 0
    attempts: int = 0
    reserved: bool = False
    writes: int = 0
    expired: bool = False


def successors(s):
    if s.phase in {"confirmed", "recovered", "isolated"}:
        return
    if not s.expired:
        yield replace(s, expired=True)
    if s.owner:
        yield replace(s, phase="pending", owner=0)  # process crash
    if s.expired or s.row == "conflict":
        yield replace(s, phase="isolated", owner=0)
        return
    # Conflicting redelivery revokes any in-flight permit.
    yield replace(s, phase="isolated", owner=0)
    if s.phase == "pending":
        if s.attempts == 3:
            return
        for worker in (1, 2):
            yield replace(s, phase="inspect", owner=worker, attempts=s.attempts + 1)
    elif s.phase == "inspect":
        if s.row == "present":
            yield replace(s, phase="confirmed", owner=0)
        elif not s.reserved:
            yield replace(s, phase="reserved", reserved=True)
    elif s.phase == "reserved":
        yield replace(s, phase="committed", row="present", writes=s.writes + 1)
    elif s.phase == "committed":
        yield replace(s, phase="recovered", owner=0)


def check():
    pending = [Run(row) for row in ("present", "missing", "conflict")]
    seen = set()
    outcomes = set()
    while pending:
        s = pending.pop()
        if s in seen:
            continue
        seen.add(s)
        assert s.attempts <= 3 and s.writes <= int(s.reserved)
        assert s.row != "conflict" or s.writes == 0
        if s.phase in {"confirmed", "recovered"}:
            assert s.row == "present"
            outcomes.add((s.phase, s.writes))
        following = list(successors(s))
        if not following:
            assert s.phase in {"confirmed", "recovered", "isolated"}
        for t in following:
            if t.writes > s.writes:
                assert s.owner == t.owner != 0 and not s.expired and s.row == "missing"
            assert not s.reserved or t.reserved
            pending.append(t)
    assert {("confirmed", 0), ("confirmed", 1), ("recovered", 1)} <= outcomes
    return len(seen)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    print(check(), "reachable states checked")
