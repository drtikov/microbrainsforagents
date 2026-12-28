"""Typed projection with independent SQLite recomputation."""

import sqlite3
from contextlib import closing

TOOL = "aggregate"
TARGET = "local/summary"
LABEL = "aggregate"


def rows(seed):
    return [(f"private-{i}", seed + i) for i in range(5)]


def propose(seed):
    return dict(total=sum(x for _, x in rows(seed)), count=5, base=seed)


def verify(payload, seed):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE sample(asset TEXT,value INTEGER)")
        db.executemany("INSERT INTO sample VALUES(?,?)", rows(seed))
        total, count = db.execute("SELECT SUM(value),COUNT(*) FROM sample").fetchone()
        return payload == dict(total=total, count=count, base=seed)
