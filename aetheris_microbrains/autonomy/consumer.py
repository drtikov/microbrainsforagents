"""Standalone, standard-library-only index consumer. No access to registry required."""

import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from contextlib import closing


def observe(root):
    path = root / "index.db"
    if root.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("invalid run")
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    ) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        rows = db.execute(
            "SELECT run_id,seq,kind,actor,ts,hash FROM events ORDER BY seq LIMIT 1001"
        ).fetchall()
        if not 3 <= len(rows) <= 1000 or any(
            r[:2] != (root.name, i) for i, r in enumerate(rows)
        ):
            raise ValueError("incomplete")
        for row in rows[1:-1]:
            if db.execute(
                "SELECT kind,actor,ts,hash FROM events WHERE run_id=? AND seq=?",
                row[:2],
            ).fetchall() != [row[2:]]:
                raise ValueError("lookup failed")
    return hashlib.sha256(
        json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


if __name__ == "__main__":
    print(observe(Path(sys.argv[1])))
