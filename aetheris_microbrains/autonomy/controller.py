"""Bounded repair loop. Only the host registry can publish a candidate."""

import json
import subprocess
import time
from .. import r30
from . import machine, verification as v
from .store import Registry, LostLease, get, load, owned, snapshot, target, transition


class Halt(Exception):
    pass


def evidence(db, job, slot, subject, phase):
    rows = db.execute(
        """SELECT * FROM probes WHERE job=? AND slot=? AND phase=?
                      ORDER BY retry,ordinal""",
        (job["id"], slot, phase),
    ).fetchall()
    if not rows:
        return "invalid_evidence"
    retry = rows[-1]["retry"]
    if retry not in (0, 1) or (
        retry and not any(r["result"] == "timeout" for r in rows if not r["retry"])
    ):
        return "invalid_evidence"
    records = []
    for row in rows:
        if row["retry"] == retry:
            if row["result"] is None or row["result"] == "timeout":
                return "inconclusive"
            records.append(
                dict(
                    ordinal=row["ordinal"],
                    side=row["side"],
                    subject=row["subject"],
                    values=json.loads(row["result"]),
                )
            )
    return v.reduce_group(json.loads(job["plan"]), job["base"], subject, phase, records)


def admissible(db, job, slot, canary):
    plan = json.loads(job["plan"])
    t = target(db, job["target"])
    base = load(db, job["base"])
    attempt = db.execute(
        "SELECT * FROM attempts WHERE job=? AND slot=?", (job["id"], slot)
    ).fetchone()
    if (
        not attempt
        or not 1 <= slot <= plan["limit"]
        or attempt["verdict"] != "supported"
        or job["plan"] != t["plan"]
        or v.validate(plan, base) != job["profile"]
    ):
        return False
    subject = attempt["subject"]
    candidate = load(db, subject)
    if not v.permitted(plan, base, candidate):
        return False
    if (
        evidence(db, job, 0, job["base"], "reproduce") != "reproduced"
        or evidence(db, job, slot, subject, "pair") != "supported"
        or evidence(db, job, slot, subject, "integration") != "pass"
    ):
        return False
    return not canary or (
        t["candidate"] == job["candidate"] == subject
        and evidence(db, job, slot, subject, "canary") == "pass"
    )


class Controller:
    def __init__(self, registry=None, *, proposer=None, negative_control=False):
        self.registry = registry or Registry()
        # Trusted host transport only. Its response is untrusted subject text.
        self.proposer = proposer
        self.negative_control = negative_control

    def probe(self, job, slot, subject, phase):
        key = job["id"]
        plan = json.loads(job["plan"])
        inputs = [row[1] for row in v.cases(plan, phase)]
        order = {
            "pair": v.ORDER,
            "reproduce": ("base", "base"),
            "integration": ("candidate",),
            "canary": ("candidate",),
        }[phase]
        for retry in (0, 1):
            for i, side in enumerate(order):
                ident = key, slot, phase, retry, i
                sid = job["base"] if side == "base" else subject
                with self.registry.transaction(True) as db:
                    live = owned(db, key, job["owner"])
                    deadline = live["deadline"]
                    source = load(db, sid)
                    db.execute(
                        "INSERT INTO probes VALUES(?,?,?,?,?,?,?,NULL,NULL)",
                        (*ident, side, sid),
                    )
                start = time.monotonic()
                try:
                    result = v.encode(v.evaluate(source, inputs, deadline))
                except (TimeoutError, subprocess.SubprocessError, OSError):
                    result = "timeout"
                with self.registry.transaction(True) as db:
                    owned(db, key, job["owner"])
                    db.execute(
                        """UPDATE probes SET result=?,duration_ms=? WHERE job=? AND slot=?
                      AND phase=? AND retry=? AND ordinal=? AND result IS NULL""",
                        (result, int((time.monotonic() - start) * 1000), *ident),
                    )
                    if result == "timeout":
                        failures = db.execute(
                            "SELECT COUNT(*) FROM probes WHERE job=? AND result='timeout'",
                            (key,),
                        ).fetchone()[0]
                if result == "timeout":
                    if failures > 1 or phase == "canary":
                        raise Halt("inconclusive")
                    break
            else:
                with self.registry.transaction() as db:
                    return evidence(db, job, slot, subject, phase)
        raise Halt("inconclusive")

    def switch(self, job, slot, subject, *, final=False):
        key = job["id"]
        with self.registry.transaction(True) as db:
            live = owned(db, key, job["owner"])
            if live["state"] != ("canary" if final else "running"):
                raise LostLease
            if (
                not admissible(db, live, slot, final)
                or db.execute(
                    "SELECT subject FROM attempts WHERE job=? AND slot=?", (key, slot)
                ).fetchone()[0]
                != subject
            ):
                raise Halt("invalid_evidence")
            owned(db, key, job["owner"])
            if final:
                db.execute(
                    """UPDATE targets SET stable=candidate,candidate=NULL,generation=generation+1,
                           mode='stable',job=NULL,deadline=NULL WHERE job=?""",
                    (key,),
                )
                transition(db, key, "finalized")
            else:
                deadline = time.time() + 60
                db.execute(
                    """UPDATE targets SET candidate=?,generation=generation+1,
                            mode='canary',deadline=? WHERE job=?""",
                    (subject, deadline, key),
                )
                db.execute(
                    "UPDATE jobs SET deadline=?,candidate=? WHERE id=?",
                    (deadline, subject, key),
                )
                transition(db, key, "canary")

    def strategies(self, job, source, expected):
        """Learn only from identical base and contract. No success skips a check."""
        with self.registry.transaction() as db:
            prior = db.execute(
                """SELECT a.subject,a.verdict,j.state,j.candidate
               FROM attempts a JOIN jobs j ON a.job=j.id
               WHERE j.profile=? AND j.base=? AND j.id!=? AND j.state IN
               ('finalized','rolled_back','integration_failed','exhausted')""",
                (job["profile"], job["base"], job["id"]),
            ).fetchall()
        failed = {
            row["subject"]
            for row in prior
            if row["verdict"] in ("regression", "unresolved")
            or (row["verdict"] == "supported" and row["state"] != "finalized")
        }
        winners = {row["candidate"] for row in prior if row["state"] == "finalized"}
        choices = []
        for kind, source_text in machine.mutations(source, expected):
            # Every contract has a guard that rejects a constant target response.
            if kind == "constant" and not self.negative_control:
                continue
            sid = v.digest(source_text)
            if sid not in failed:
                choices.append((kind, source_text))
        # Python's stable sort preserves the default search order for unseen patches.
        yield from sorted(choices, key=lambda item: v.digest(item[1]) not in winners)

    def run(self, job):
        key = job["id"]
        plan = json.loads(job["plan"])
        with self.registry.transaction() as db:
            base = load(db, job["base"])
        if v.validate(plan, base) != job["profile"]:
            raise Halt("invalid_evidence")
        initial = self.probe(job, 0, job["base"], "reproduce")
        if initial != "reproduced":
            raise Halt(initial)
        strategies = self.strategies(job, base, plan["target"][0][2])
        seen = {job["base"]}
        last = "defect"
        for slot in range(1, plan["limit"] + 1):
            with self.registry.transaction(True) as db:
                owned(db, key, job["owner"])
                db.execute(
                    "INSERT INTO attempts VALUES(?,?,NULL,'reserved','pending')",
                    (key, slot),
                )
            if self.proposer:
                strategy = "host_agent"
                candidate = self.proposer(
                    source=base,
                    path=plan["path"],
                    failure=last,
                    deadline=job["deadline"],
                )
            else:
                try:
                    strategy, candidate = next(strategies)
                except StopIteration:
                    raise Halt("exhausted") from None
            try:
                machine.parse(candidate)
            except ValueError:
                raise Halt("denied") from None
            subject = v.digest(candidate)
            if subject not in seen and not v.permitted(plan, base, candidate):
                raise Halt("denied")
            with self.registry.transaction(True) as db:
                owned(db, key, job["owner"])
                snapshot(db, candidate)
                db.execute(
                    "UPDATE attempts SET subject=?,strategy=? WHERE job=? AND slot=?",
                    (subject, strategy, key, slot),
                )
            last = (
                "duplicate"
                if subject in seen
                else self.probe(job, slot, subject, "pair")
            )
            seen.add(subject)
            with self.registry.transaction(True) as db:
                owned(db, key, job["owner"])
                db.execute(
                    "UPDATE attempts SET verdict=? WHERE job=? AND slot=?",
                    (last, key, slot),
                )
            if last in ("regression", "unresolved", "duplicate"):
                continue
            if last != "supported":
                raise Halt(last)
            if self.probe(job, slot, subject, "integration") != "pass":
                raise Halt("integration_failed")
            self.switch(job, slot, subject)
            if self.probe(job, slot, subject, "canary") != "pass":
                raise Halt("canary_failed")
            self.switch(job, slot, subject, final=True)
            return
        raise Halt("exhausted")

    def consume(self, key=None, *, name=None):
        self.registry.watchdog()
        job = self.registry.claim(key, name)
        if not job:
            return self.registry.status(key) if key else None
        try:
            self.run(job)
        except LostLease:
            self.registry.watchdog()
        except Halt as e:
            self.registry.stop(job["id"], job["owner"], str(e))
        except (OSError, subprocess.SubprocessError):
            self.registry.stop(job["id"], job["owner"], "inconclusive")
        except (ValueError, TypeError, KeyError, IndexError):
            self.registry.stop(job["id"], job["owner"], "invalid_evidence")
        except Exception:
            self.registry.stop(job["id"], job["owner"], "inconclusive")
            raise
        return self.registry.status(job["id"])

    def on_verification(self, name, receipt, *, verifier, generation, base):
        """Forward a trusted host check after Verifier.execute. Ignore study/child runs."""
        if receipt.scope is not None or receipt.result != "fail":
            return None
        if receipt.verifier != verifier.identity() or receipt.collection != r30.digest(
            sorted(verifier.tests)
        ):
            raise ValueError("unbound host check")
        t, _ = self.registry.current(name)
        check = json.loads(t["plan"])["target"][0][0]
        if check not in verifier.tests:
            raise ValueError("unregistered host check")
        return self.registry.enqueue(
            name, receipt.invocation, generation=generation, base=base, check_id=check
        )

    def detect(self, name, invocation):
        """Observe the registered target. Never accept a caller's pass/fail flag."""
        t, source = self.registry.current(name)
        plan = json.loads(t["plan"])
        row = plan["target"][0]
        if t["mode"] in ("running", "canary"):
            return t["job"]
        if v.validate(plan, source) != t["profile"]:
            raise ValueError("profile changed")
        if t["generation"] > 0 and t["mode"] == "stable":
            with self.registry.transaction() as db:
                promoted = db.execute(
                    "SELECT id FROM jobs WHERE target=? AND candidate=? AND state='finalized'",
                    (name, t["stable"]),
                ).fetchone()
            if promoted:
                checks = sum((plan[group] for group in v.GROUPS), [])
                try:
                    actual = v.evaluate(
                        source, [entry[1] for entry in checks], time.time() + 30
                    )
                except (OSError, ValueError, TimeoutError, subprocess.SubprocessError):
                    actual = None
                if actual != [entry[2] for entry in checks]:
                    self.registry.late_failure(
                        name, t["generation"], t["stable"], "late_probe_failed"
                    )
                    return promoted[0]
                return None
        result = v.evaluate(source, [row[1]], time.time() + 30)
        if result == [row[2]]:
            return None
        existing = v.digest([name, t["stable"], t["profile"]])
        with self.registry.transaction() as db:
            if db.execute("SELECT 1 FROM jobs WHERE id=?", (existing,)).fetchone():
                return existing
        return self.registry.enqueue(
            name,
            invocation,
            generation=t["generation"],
            base=t["stable"],
            check_id=row[0],
        )

    def invoke(self, name, args):
        t, source = self.registry.current(name)
        if v.validate(json.loads(t["plan"]), source) != t["profile"]:
            raise ValueError("profile changed")
        values = v.evaluate(source, [args], time.time() + 30)
        if values is None:
            raise ValueError("unsupported inputs")
        return dict(snapshot=t["stable"], generation=t["generation"], result=values[0])

    def replay(self, key):
        """Offline replay of verdicts without importing a subject or moving a pointer."""
        with self.registry.transaction() as db:
            j = get(db, key)
            valid = (
                v.validate(json.loads(j["plan"]), load(db, j["base"])) == j["profile"]
            )
            groups = []
            for row in db.execute(
                "SELECT DISTINCT slot,phase FROM probes WHERE job=? ORDER BY slot,phase",
                (key,),
            ):
                slot, phase = row
                sid = (
                    j["base"]
                    if not slot
                    else db.execute(
                        "SELECT subject FROM attempts WHERE job=? AND slot=?",
                        (key, slot),
                    ).fetchone()[0]
                )
                load(db, sid)
                result = evidence(db, j, slot, sid, phase)
                groups.append(dict(slot=slot, phase=phase, result=result))
            outcomes = {(g["slot"], g["phase"]): g["result"] for g in groups}
            valid &= not any(g["result"] == "invalid_evidence" for g in groups)
            for attempt in db.execute("SELECT * FROM attempts WHERE job=?", (key,)):
                if attempt["verdict"] not in ("duplicate", "pending"):
                    valid &= (
                        outcomes.get((attempt["slot"], "pair")) == attempt["verdict"]
                    )
            if j["state"] == "finalized":
                winner = db.execute(
                    "SELECT slot FROM attempts WHERE job=? AND subject=? AND verdict='supported'",
                    (key, j["candidate"]),
                ).fetchone()
                valid &= bool(
                    winner
                    and outcomes.get((0, "reproduce")) == "reproduced"
                    and outcomes.get((winner[0], "pair")) == "supported"
                    and outcomes.get((winner[0], "integration")) == "pass"
                    and outcomes.get((winner[0], "canary")) == "pass"
                )
            return dict(
                incident=key,
                recorded=j["state"],
                groups=groups,
                consistent=bool(valid),
                authority=False,
            )
