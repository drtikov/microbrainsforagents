"""One local transaction for the grant debit, effect outbox and decision."""

import json
import time
from dataclasses import replace
from ..core.mission_authority import Grant, decide
from .verification import digest, encode
from .mission_store import Journal


class Effects:
    def __init__(self, host):
        self.host = host
        self.journal = Journal(host, actor="supervisor-v8")
        if host.readonly:
            return
        with host.registry.transaction(True) as db:
            for stmt in (
                "CREATE TABLE IF NOT EXISTS v8_grants(id TEXT PRIMARY KEY,mission TEXT,parent TEXT,body TEXT,uses INTEGER,bytes INTEGER,revoked INTEGER)",
                "CREATE TABLE IF NOT EXISTS v8_effects(id TEXT PRIMARY KEY,mission TEXT,grant_id TEXT,request TEXT,state TEXT,attempts INTEGER,receipt TEXT)",
                "CREATE TABLE IF NOT EXISTS v8_sources(id TEXT PRIMARY KEY,tenant TEXT,labels TEXT,expires REAL,revoked INTEGER)",
                "CREATE TABLE IF NOT EXISTS v8_log(mission TEXT,seq INTEGER,body TEXT,head TEXT,PRIMARY KEY(mission,seq))",
                "CREATE TABLE IF NOT EXISTS v8_hops(actor TEXT,nonce TEXT,binding TEXT,PRIMARY KEY(actor,nonce))",
            ):
                db.execute(stmt)

    def enroll(self, mission, grant, parent=None):
        key = "v8-" + digest([mission, parent, grant.record()])
        with self.host.registry.transaction(True) as db:
            if parent is not None:
                if not parent:
                    raise PermissionError("missing_parent")
                ancestor = list(self.chain(db, parent, mission))[0][1]
                if not ancestor.contains(grant):
                    raise PermissionError("delegation expansion")
            elif db.execute(
                "SELECT id FROM v8_grants WHERE mission=? AND parent IS NULL AND id!=?",
                (mission, key),
            ).fetchone():
                raise PermissionError("root already bound")
            db.execute(
                "INSERT OR IGNORE INTO v8_grants VALUES(?,?,?,?,?,?,0)",
                (
                    key,
                    mission,
                    parent,
                    encode(grant.record()),
                    grant.uses,
                    grant.byte_limit,
                ),
            )
        return key

    def delegate(self, mission, root, chain, trusted, principal):
        """Bind an authenticated workload chain to an existing host assignment."""
        proof = chain.verify(trusted)
        if not proof["ok"] or not chain.hops or proof["actors"][-1] != principal:
            raise PermissionError("invalid_workload")
        with self.host.registry.transaction(True) as db:
            lineage = list(self.chain(db, root, mission))
            if len(lineage) != 1 or lineage[0][1].subject != chain.root.spiffe_id:
                raise PermissionError("wrong_root")
            grant = lineage[0][1]
            parent = root
            for hop in chain.hops:
                binding = digest([mission, parent, hop.digest()])
                db.execute(
                    "INSERT OR IGNORE INTO v8_hops VALUES(?,?,?)",
                    (hop.actor, hop.nonce, binding),
                )
                if (
                    db.execute(
                        "SELECT binding FROM v8_hops WHERE actor=? AND nonce=?",
                        (hop.actor, hop.nonce),
                    ).fetchone()[0]
                    != binding
                ):
                    raise PermissionError("delegation_replay")
                tools = tuple(tool for tool in grant.tools if tool in hop.scope)
                if not tools or (hop.max_uses is not None and hop.max_uses < 1):
                    raise PermissionError("empty_scope")
                grant = replace(
                    grant,
                    subject=hop.actor,
                    tools=tools,
                    expiry=min(grant.expiry, hop.expires_at_s),
                    uses=min(grant.uses, hop.max_uses or grant.uses),
                )
                key = "v8-" + binding
                db.execute(
                    "INSERT OR IGNORE INTO v8_grants VALUES(?,?,?,?,?,?,0)",
                    (
                        key,
                        mission,
                        parent,
                        encode(grant.record()),
                        grant.uses,
                        grant.byte_limit,
                    ),
                )
                parent = key
            list(self.chain(db, parent, mission))
        return parent, grant

    def source(self, tenant, reference, labels, expiry, parents=()):
        with self.host.registry.transaction(True) as db:
            inherited = set(labels)
            for parent in parents:
                inherited.update(self.labels(db, tenant, [parent]))
            key = digest([tenant, reference, sorted(inherited), expiry, parents])
            db.execute(
                "INSERT OR IGNORE INTO v8_sources VALUES(?,?,?,?,0)",
                (key, tenant, encode([sorted(inherited), parents]), expiry),
            )
        return key

    def labels(self, db, tenant, refs):
        result = set()
        todo = list(refs)
        seen = set()
        while todo:
            key = todo.pop()
            if key in seen:
                continue
            seen.add(key)
            row = db.execute(
                "SELECT * FROM v8_sources WHERE id=? AND tenant=?", (key, tenant)
            ).fetchone()
            if not row or row["revoked"] or row["expires"] <= time.time():
                raise PermissionError("source_unavailable")
            labels, parents = json.loads(row["labels"])
            result.update(labels)
            todo.extend(parents)
        return sorted(result)

    def revoke(self, key):
        with self.host.registry.transaction(True) as db:
            db.execute("UPDATE v8_grants SET revoked=1 WHERE id=?", (key,))
            db.execute("UPDATE v8_sources SET revoked=1 WHERE id=?", (key,))

    def chain(self, db, key, mission):
        while key:
            row = db.execute(
                "SELECT * FROM v8_grants WHERE id=? AND mission=?", (key, mission)
            ).fetchone()
            if not row or row["revoked"]:
                raise PermissionError("grant_unavailable")
            grant = Grant(**json.loads(row["body"]))
            if time.time() >= grant.expiry:
                raise PermissionError("expired")
            yield row, grant
            key = row["parent"]

    def log(self, db, mission, kind, **data):
        last = db.execute(
            "SELECT seq,head FROM v8_log WHERE mission=? ORDER BY seq DESC LIMIT 1",
            (mission,),
        ).fetchone()
        seq = last["seq"] + 1 if last else 0
        body = encode(dict(kind=kind, **data))
        head = digest([mission, seq, last["head"] if last else None, body])
        db.execute("INSERT INTO v8_log VALUES(?,?,?,?)", (mission, seq, body, head))

    def _is_enrolled_op(self, db, op):
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_bindings'").fetchone():
            return False
        return (
            db.execute("SELECT 1 FROM effect_bindings WHERE legacy_operation=?", (op,)).fetchone()
            is not None
        )

    def project_enrolled_reserve_in_tx(self, db, mission, grant_id, op, request):
        """Update v8_effects compatibility projection inside an active coordinator transaction."""
        if not db.in_transaction:
            raise RuntimeError("project_enrolled_reserve_in_tx requires an active transaction")
        old = db.execute("SELECT * FROM v8_effects WHERE id=?", (op,)).fetchone()
        if old:
            return old["state"]
        db.execute(
            "INSERT INTO v8_effects VALUES(?,?,?,?,?,0,NULL)",
            (op, mission, grant_id, encode(request), "reserved"),
        )
        self.log(db, mission, "reserved", operation=op, request=request, grant=grant_id)
        return "reserved"

    def project_enrolled_transition_in_tx(self, db, op, after, receipt=None):
        """Mirror an enrolled coordinator transition into v8_effects inside the same transaction."""
        if not db.in_transaction:
            raise RuntimeError("project_enrolled_transition_in_tx requires an active transaction")
        row = db.execute("SELECT * FROM v8_effects WHERE id=?", (op,)).fetchone()
        if not row:
            return False
        db.execute(
            "UPDATE v8_effects SET state=?,attempts=attempts+?,receipt=? WHERE id=?",
            (after, int(after == "dispatched"), encode(receipt), op),
        )
        self.log(db, row["mission"], after, operation=op, receipt=receipt)
        return True

    def reserve(self, mission, grant_id, slot, request, preview=False):
        op = digest([mission, slot])
        with self.host.registry.transaction(True) as db:
            if not preview and self._is_enrolled_op(db, op):
                raise PermissionError("enrolled_effect_direct_write_forbidden")
            try:
                chain = list(self.chain(db, grant_id, mission))
                if not chain:
                    raise PermissionError("missing_grant")
                request = dict(
                    request,
                    labels=self.labels(db, request["tenant"], request["sources"]),
                    issued=time.time(),
                )
            except PermissionError as exc:
                if not preview:
                    self.log(
                        db,
                        mission,
                        "denied",
                        reason=str(exc),
                        operation=op,
                        request=digest(request),
                    )
                return op, str(exc)
            reason = decide(chain[0][1], request, time.time())
            old = db.execute("SELECT * FROM v8_effects WHERE id=?", (op,)).fetchone()
            if old:
                request["issued"] = json.loads(old["request"])["issued"]
                if old["request"] != encode(request) or old["grant_id"] != grant_id:
                    reason = "operation_conflict"
            elif any(r["uses"] < 1 or r["bytes"] < request["size"] for r, g in chain):
                reason = "budget_exhausted"
            if preview:
                return op, reason
            if reason != "allow":
                self.log(
                    db,
                    mission,
                    "denied",
                    reason=reason,
                    operation=op,
                    request=digest(request),
                )
                return op, reason
            if old:
                return op, old["state"]
            for row, _ in chain:
                db.execute(
                    "UPDATE v8_grants SET uses=uses-1,bytes=bytes-? WHERE id=?",
                    (request["size"], row["id"]),
                )
            db.execute(
                "INSERT INTO v8_effects VALUES(?,?,?,?,?,0,NULL)",
                (op, mission, grant_id, encode(request), "reserved"),
            )
            self.log(
                db, mission, "reserved", operation=op, request=request, grant=grant_id
            )
            return op, "reserved"

    def transition(self, op, before, after, receipt=None):
        if after not in {
            "reserved": {"dispatched"},
            "dispatched": {"unknown", "isolated", "settled"},
            "unknown": {"dispatched", "settled", "isolated"},
        }.get(before, ()):
            raise ValueError("invalid effect transition")
        with self.host.registry.transaction(True) as db:
            if self._is_enrolled_op(db, op):
                raise PermissionError("enrolled_effect_direct_write_forbidden")
            row = db.execute("SELECT * FROM v8_effects WHERE id=?", (op,)).fetchone()
            if not row or row["state"] != before:
                return False
            if after == "dispatched":
                list(self.chain(db, row["grant_id"], row["mission"]))
                req = json.loads(row["request"])
                self.labels(db, req["tenant"], req["sources"])
                if row["attempts"] >= 2:
                    return False
            db.execute(
                "UPDATE v8_effects SET state=?,attempts=attempts+?,receipt=? WHERE id=?",
                (after, int(after == "dispatched"), encode(receipt), op),
            )
            self.log(db, row["mission"], after, operation=op, receipt=receipt)
            return True

    def trace(self, mission):
        with self.host.registry.transaction() as db:
            rows = db.execute(
                "SELECT * FROM v8_log WHERE mission=? ORDER BY seq", (mission,)
            ).fetchall()
            budgets = [
                dict(r)
                for r in db.execute(
                    "SELECT id,uses,bytes,revoked FROM v8_grants WHERE mission=?",
                    (mission,),
                )
            ]
            states = {
                r["id"]: r["state"]
                for r in db.execute(
                    "SELECT id,state FROM v8_effects WHERE mission=?", (mission,)
                )
            }
        events = []
        head = None
        replay = {}
        expected = {}
        for seq, row in enumerate(rows):
            head = digest([mission, seq, head, row["body"]])
            if row["head"] != head or row["seq"] != seq:
                raise ValueError("invalid journal")
            event = json.loads(row["body"])
            if event["kind"] != "denied":
                op = event["operation"]
                if event["kind"] == "reserved":
                    with self.host.registry.transaction() as db:
                        grant = Grant(
                            **json.loads(
                                db.execute(
                                    "SELECT body FROM v8_grants WHERE id=?",
                                    (event["grant"],),
                                ).fetchone()[0]
                            )
                        )
                    if (
                        decide(grant, event["request"], event["request"]["issued"])
                        != "allow"
                    ):
                        raise ValueError("invalid reservation")
                    expected[op] = digest(
                        dict(
                            operation=op,
                            payload=event["request"]["payload"],
                            target=event["request"]["target"],
                        )
                    )
                elif op not in replay:
                    raise ValueError("missing reservation")
                if event["kind"] == "settled" and event["receipt"] != dict(
                    evidence=expected[op]
                ):
                    raise ValueError("unverified settlement")
                replay[op] = event["kind"]
            events.append(event)
        if not budgets or replay != states:
            raise ValueError("incomplete evidence")
        contract, _ = self.journal.read(mission)
        return dict(
            mission=mission,
            events=events,
            states=states,
            remaining=budgets,
            consistent=True,
            contract=contract,
        )
