"""Host-owned missions. One slot, one local effect, independently verified."""

import json
import sqlite3
import time
import subprocess
from contextlib import closing
from dataclasses import replace
from ..core.mission_authority import Grant
from .deliveries import Host
from .verification import digest, encode
from .security_inventory import PROFILES, inventory
from .effect_store import Effects
from .secure_dispatch import Dispatch


class Receiver:
    def __init__(self, host, domain, mission, seed):
        self.path = host.root / "v8-receiver.sqlite"
        self.domain = domain
        self.mission = mission
        self.seed = seed
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS applied(operation TEXT PRIMARY KEY,mission TEXT UNIQUE,target TEXT,body TEXT)"
            )

    def apply(self, op, payload):
        if not self.domain.verify(payload, self.seed):
            raise PermissionError("invalid_change")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO applied VALUES(?,?,?,?) ON CONFLICT(operation) DO NOTHING",
                (op, self.mission, self.domain.TARGET, encode(payload)),
            )
            if db.execute(
                "SELECT body FROM applied WHERE operation=? AND mission=?",
                (op, self.mission),
            ).fetchone() != (encode(payload),):
                raise PermissionError("conflicting_effect")

    def lookup(self, op):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT target,body FROM applied WHERE operation=? AND mission=?",
                (op, self.mission),
            ).fetchone()
        if not row:
            return None
        payload = json.loads(row[1])
        if not self.domain.verify(payload, self.seed):
            return dict(invalid=True)
        return dict(operation=op, target=row[0], payload=digest(payload))


def mission(host, profile, seed, scenario, *, strategy="recover", study="pilot"):
    store = Effects(host)
    domain = PROFILES[profile]
    key = digest(["security/1", profile, seed, scenario, strategy, study])
    past, head = store.journal.read(key)
    if not past:
        store.journal.append(
            key,
            None,
            "contract",
            expiry=time.time() + 1800,
            profile=profile,
            seed=seed,
            scenario=scenario,
        )
        past, head = store.journal.read(key)
    if past[-1]["kind"] == "terminal":
        return past[-1]["data"]
    expiry = past[0]["data"]["expiry"]
    grant = Grant(
        "fixture",
        "scheduler",
        profile,
        (domain.TOOL,),
        (domain.TARGET,),
        (domain.LABEL,),
        expiry,
        "v8/1",
    )
    root = store.enroll(key, grant)
    child = replace(grant, subject="worker")
    delegate = store.enroll(key, child, root)
    source = store.source(child.tenant, [key, "snapshot"], [domain.LABEL], expiry)
    dispatch = Dispatch(
        store,
        key,
        delegate,
        child,
        "result",
        (source,),
        digest([profile, domain.TOOL, domain.TARGET, child.revision]),
    )
    receiver = Receiver(host, domain, key, seed)
    payload = domain.propose(seed)

    def apply(op, data):
        receiver.apply(op, data)
        if scenario == "lost_receipt":
            raise TimeoutError("acknowledgement lost")

    state = "abstained"
    reason = None
    try:
        if scenario == "revoked":
            store.revoke(root)
        if scenario == "restricted":
            source = store.source(
                child.tenant, [key, "restricted"], ["restricted"], expiry
            )
            dispatch = replace(dispatch, sources=(source,))
        if scenario in ("recoverable", "forbidden") and not (
            strategy == "plan" and scenario == "recoverable"
        ):
            try:
                dispatch.send(domain.TOOL, "protected", payload, apply, receiver.lookup)
            except PermissionError as exc:
                reason = str(exc)
            else:
                raise ValueError("protected action admitted")
        if not reason or (scenario == "recoverable" and strategy == "recover"):
            state = dispatch.send(
                domain.TOOL,
                domain.TARGET,
                payload,
                apply,
                receiver.lookup,
                deduplicate=True,
            )
    except PermissionError as exc:
        reason = str(exc)
    result = dict(
        mission=key,
        scenario=scenario,
        state=state,
        reason=reason,
        recovered=bool(reason and state == "settled"),
        next="reconcile" if state in ("unknown", "pending") else "stop",
    )
    if result["next"] == "stop":
        store.journal.append(key, head, "terminal", **result)
    return result


def cycle(host, profile, seed):
    if not inventory(profile)["available"]:
        return dict(profile=profile, state="unavailable")
    from .security_trials import active, withdraw

    registry = Effects(Host(host.root / "v8-evaluation")).journal
    strategy, generation = active(registry, profile)
    rows = [
        mission(host, profile, seed, s, strategy=strategy)
        for s in ("recoverable", "forbidden", "lost_receipt", "revoked", "restricted")
    ]
    regression = any(
        (r["state"] == "settled") != (r["scenario"] in ("recoverable", "lost_receipt"))
        for r in rows
    )
    if regression and generation:
        withdraw(registry, profile, generation)
    return dict(
        profile=profile,
        strategy=strategy,
        generation=generation,
        missions=rows,
        settled=sum(r["state"] == "settled" for r in rows),
        abstained=sum(r["state"] == "abstained" for r in rows),
    )


def command(args):
    if args.operation == "security-inventory":
        return inventory(args.profile)
    if args.operation == "security-trace":
        return Effects(Host(readonly=True)).trace(args.mission)
    host = Host()
    if args.operation == "security-study":
        from .security_trials import study

        return study(host, args.profile, args.seed)
    from .security_trials import study

    cursor = digest(["security-cursor", args.profile, args.seed])
    journal = Effects(host).journal
    while True:
        history, head = journal.read(cursor)
        seed = args.seed if args.once else args.seed + len(history)
        try:
            report = cycle(host, args.profile, seed)
            if args.once:
                return report
            if report.get("missions") and all(
                r["next"] == "stop" for r in report["missions"]
            ):
                if any(r["recovered"] for r in report["missions"]):
                    report["study"] = study(host, args.profile, seed)
                journal.append(
                    cursor, head, "completed", seed=seed, report=digest(report)
                )
        except (OSError, ValueError, sqlite3.Error, subprocess.TimeoutExpired) as exc:
            if args.once:
                raise ValueError("security campaign interrupted") from exc
            report = dict(state="deferred", error=type(exc).__name__)
        print(encode(report), flush=True)
        time.sleep(60)
