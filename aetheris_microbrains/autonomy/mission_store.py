"""Append-only mission streams. The last event hash fences stale workers."""

import json
from .verification import digest, encode


class Journal:
    def __init__(self, host, *, actor="supervisor-v6", guard=None):
        self.actor = actor
        self.guard = guard
        self.host = host
        if host.readonly:
            return
        with host.registry.transaction(True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS mission_events(
                stream TEXT, seq INTEGER, body TEXT NOT NULL, head TEXT NOT NULL,
                PRIMARY KEY(stream,seq))""")

    def read(self, key):
        with self.host.registry.transaction(False) as db:
            rows = db.execute(
                "SELECT * FROM mission_events WHERE stream=? ORDER BY seq", (key,)
            ).fetchall()
        events = []
        head = None
        for seq, row in enumerate(rows):
            event = json.loads(row["body"])
            head = digest([key, seq, head, event])
            if row["seq"] != seq or row["head"] != head:
                raise ValueError("invalid mission chain")
            events.append(event)
        return events, head

    def append(self, key, head, kind, **data):
        return self.append_batch((key, head, kind, data))[0]

    def append_batch_in_tx(self, db, *entries):
        """Append related stream entries inside an existing transaction (zero nested connections)."""
        if not db.in_transaction:
            raise RuntimeError("append_batch_in_tx requires an active transaction")
        heads = []
        if self.guard:
            self.guard(db)
        for key, head, kind, data in entries:
            event = dict(kind=kind, actor=self.actor, data=data)
            row = db.execute(
                "SELECT seq,head FROM mission_events WHERE stream=? ORDER BY seq DESC LIMIT 1",
                (key,),
            ).fetchone()
            if (row["head"] if row else None) != head:
                raise ValueError("stale mission generation")
            seq = row["seq"] + 1 if row else 0
            new = digest([key, seq, head, event])
            db.execute(
                "INSERT INTO mission_events VALUES(?,?,?,?)",
                (key, seq, encode(event), new),
            )
            heads.append(new)
        return heads

    def append_batch(self, *entries):
        """Commit related stream changes under one lease and one transaction."""
        with self.host.registry.transaction(True) as db:
            return self.append_batch_in_tx(db, *entries)

    def publish(self, kind, **data):
        key = digest([kind, data])
        if not self.read(key)[0]:
            self.append(key, None, kind, **data)
        return key

    def inventory(self, operation, asset, fault=None):
        # The disposable receiver enforces uniqueness even after a crash
        # between recording intent and sending the request.
        from .robot_transfer import receipt

        state = receipt(self.host, operation, asset, fault)
        if state == "unknown" and not fault:
            with self.host.registry.transaction(True) as db:
                db.execute(
                    "INSERT OR IGNORE INTO robot_received VALUES(?,?)",
                    (operation, asset),
                )
            state = receipt(self.host, operation, asset, None)
        return state
