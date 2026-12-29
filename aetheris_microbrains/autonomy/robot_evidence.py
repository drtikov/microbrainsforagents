"""Audit original inspection observations and receiver state without a simulator."""

import json
import sqlite3
import math
from contextlib import closing
from ..core.flight_recorder import FlightDataRecorder
from ..hosts.isaac_inspection import admit, fresh
from .verification import digest, encode
from .effect_store import Effects
from .mission_store import Journal

INSPECTION_VIEW_LIMIT = 3


def record(request, response):
    recorder = FlightDataRecorder(capacity=1)
    return recorder.record(
        tick=request["seq"],
        timestamp_ns=request["issued_ms"] * 1000000,
        state=response,
        u_nominal=request,
        u_filtered=response.get("applied"),
        min_barrier_slack=None,
        aci_q_hat=0,
        token_id=request["operation"],
        status="inspection",
    )


def supported(contract, rows):
    """Check contiguous applied feedback and intersect independently sourced intervals."""
    m = contract["deployment"]
    admit(contract["profile"], m)
    if not 1 <= len(rows) <= INSPECTION_VIEW_LIMIT:
        return False
    pose = "front"
    now = 1000
    used = set()
    for seq, row in enumerate(rows, 1):
        command = row["request"]
        action = command["action"]
        if action in used or action not in (
            ("front",) if seq == 1 else ("refresh", "left", "right")
        ):
            return False
        used.add(action)
        if action != "refresh":
            pose = action
        expected = dict(
            seq=seq,
            asset=contract["asset"],
            epoch=m["epoch"],
            issued_ms=now,
            expires_ms=now + 150,
            action=action,
            pose=pose,
            operation=digest([contract["mission"], seq]),
        )
        response = row["response"]
        if (
            encode(command) != encode(expected)
            or encode(response["admitted"]) != encode(expected)
            or row["flight"] != record(command, response)
        ):
            return False
        applied = response["applied"]
        if not applied or type(applied.get("applied_ms")) is not int:
            return False
        at = applied["applied_ms"]
        if encode(applied) != encode(
            dict(expected, applied_ms=at, producer=m["producer"])
        ):
            return False
        frame = response["frame"]
        end = response["now_ms"]
        if (
            type(end) is not int
            or frame["pose"] != pose
            or type(frame["seq"]) is not int
            or frame["seq"] != seq
            or not now <= at <= frame["acquired_ms"] <= end <= now + 150
            or frame["clock"] != m["clock"]
            or frame["device_ms"] + frame["offset_ms"] != frame["acquired_ms"]
            or frame["epoch"] != m["epoch"]
            or frame["calibration"] != m["calibration"]
            or frame["source"] != m["sensor"]
            or frame["asset"] not in (None, contract["asset"])
        ):
            return False
        now = end
    ref = response["reference"]
    if (
        m["reference"] == m["sensor"]
        or ref["source"] != m["reference"]
        or ref["calibration"] != m["reference_calibration"]
        or not ref["calibration"]
        or ref["calibration"] == m["calibration"]
    ):
        return False
    intervals = []
    for item in (frame, ref):
        if (
            item["asset"] != contract["asset"]
            or item["unit"] != "kPa"
            or not fresh(item, m, now)
            or type(item["value"]) is not int
            or type(item["radius"]) is not int
            or not 0 <= item["radius"] <= 2
        ):
            return False
        intervals.append(
            (item["value"] - item["radius"], item["value"] + item["radius"])
        )
    return max(a for a, b in intervals) <= min(b for a, b in intervals) and all(
        50 <= a <= b <= 150 for a, b in intervals
    )


def payload(contract, rows):
    return dict(
        asset=contract["asset"],
        expected_version=0,
        version=1,
        disposition="normal",
        evidence=digest(rows),
        mission=contract["mission"],
    )


class Orders:
    def __init__(self, host, key, asset):
        self.path = host.root / "v9-orders.sqlite"
        self.key = key
        self.asset = asset
        if not host.readonly:
            with closing(sqlite3.connect(self.path)) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS orders(mission TEXT PRIMARY KEY,operation TEXT UNIQUE,asset TEXT,version INTEGER,body TEXT)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS order_changes(id INTEGER PRIMARY KEY, mission TEXT, verb TEXT, operation TEXT, body TEXT)"
                )
                for verb, source in (
                    ("INSERT", "NEW"),
                    ("UPDATE", "OLD"),
                    ("DELETE", "OLD"),
                ):
                    db.execute(f"""CREATE TRIGGER IF NOT EXISTS track_order_{verb} AFTER {verb} ON orders
                        BEGIN INSERT INTO order_changes(mission,verb,operation,body)
                        VALUES({source}.mission,'{verb}',{source}.operation,{source}.body); END""")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS order_fences(intent TEXT PRIMARY KEY,execution TEXT,generation INTEGER)"
                )

    def fence(self, intent, generation):
        self.fencing = (intent, self.key, generation)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """INSERT INTO order_fences VALUES(?,?,?) ON CONFLICT(intent)
                DO UPDATE SET generation=excluded.generation WHERE execution=excluded.execution
                AND generation<excluded.generation""",
                self.fencing,
            )

    def history(self):
        if not self.path.exists():
            return None
        with closing(
            sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='order_changes'"
            ).fetchone():
                return None
            return db.execute(
                "SELECT verb,operation,body FROM order_changes WHERE mission=? ORDER BY id",
                (self.key,),
            ).fetchall()

    def apply(self, op, data):
        if data != dict(
            data, mission=self.key, asset=self.asset, expected_version=0, version=1
        ):
            raise PermissionError("order mismatch")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if (
                hasattr(self, "fencing")
                and not db.execute(
                    "SELECT 1 FROM order_fences WHERE intent=? AND execution=? AND generation=?",
                    self.fencing,
                ).fetchone()
            ):
                raise PermissionError("stale worker")
            db.execute(
                "INSERT OR IGNORE INTO orders VALUES(?,?,?,1,?)",
                (self.key, op, self.asset, encode(data)),
            )

    def lookup(self, op):
        with closing(
            sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            row = db.execute(
                "SELECT operation,asset,version,body FROM orders WHERE mission=?",
                (self.key,),
            ).fetchone()
        if row is None:
            return None
        if row[:3] != (op, self.asset, 1):
            return dict(invalid=True)
        return dict(operation=op, target=self.asset, payload=digest(json.loads(row[3])))


def trace(host, key):
    events, _ = Journal(host).read(key)
    if (
        not events
        or events[0]["kind"] != "inspection"
        or events[-1]["kind"] != "terminal"
    ):
        raise ValueError("incomplete inspection")
    c = events[0]["data"]
    result = events[-1]["data"]
    rows = []
    pending = None
    for event in events[1:-1]:
        if event["kind"] == "request" and pending is None:
            pending = event["data"]
        elif (
            event["kind"] == "observation"
            and pending
            and event["data"]["request"] == pending
        ):
            rows.append(event["data"])
            pending = None
        else:
            raise ValueError("invalid observation order")
    ok = (
        result["mission"] == key == c["mission"]
        and digest(rows) == result["evidence"]
        and all(
            row["flight"] == record(row["request"], row["response"]) for row in rows
        )
        and result["views"] == [row["request"]["action"] for row in rows]
        and result["asset"] == c["asset"]
        and (not pending or result["state"] == "isolated")
    )
    if result["state"] == "verified":
        ledger = Effects(host).trace(key)
        expected = payload(c, rows)
        receiver = Orders(host, key, c["asset"])
        states = ledger["states"]
        requests = [e["request"] for e in ledger["events"] if e["kind"] == "reserved"]
        ok = (
            ok
            and supported(c, rows)
            and len(states) == len(requests) == 1
            and requests[0]["payload"] == digest(expected)
            and all(
                state == "settled"
                and receiver.lookup(op)
                == dict(operation=op, target=c["asset"], payload=digest(expected))
                for op, state in states.items()
            )
        )
    elif result["state"] in ("abstained", "isolated"):
        if (host.root / "v9-orders.sqlite").is_file():
            receiver = Orders(host, key, c["asset"])
            ok = ok and receiver.lookup(digest([key, "result"])) is None
    else:
        ok = False
    history = Orders(host, key, c["asset"]).history()
    observed = None
    if c.get("intent") and history is not None:
        want = (
            [("INSERT", digest([key, "result"]), encode(payload(c, rows)))]
            if result["state"] == "verified"
            else []
        )
        observed = history == want
        ok = ok and observed
    elif c.get("intent") and result["state"] == "verified":
        ok = False
    return dict(
        receiver_history=observed,
        consistent=bool(ok),
        result=result,
        deployment=c["deployment"],
        observations=rows,
        pending=pending,
    )


def export_bundle(host, key):
    """Snapshot the original evidence. The caller retains the pin separately."""
    audit = trace(host, key)
    if not audit["consistent"] or audit["result"]["state"] != "verified":
        raise ValueError("verified outcome required")
    events, head = Journal(host).read(key)
    contract = events[0]["data"]
    ledger = Effects(host).trace(key)
    receiver = Orders(host, key, contract["asset"])
    return dict(
        schema="inspection-receipt/1",
        mission=key,
        events=events,
        head=head,
        effects=ledger["events"],
        history=receiver.history(),
        receipt=receiver.lookup(digest([key, "result"])),
    )


def verify_bundle(bundle, pin, *, expected_issuer="fixture", expected_subject="observer"):
    """Reconstruct a verified receipt from a frozen, independently pinned export."""
    try:
        return _verify_bundle(
            bundle,
            pin,
            expected_issuer=expected_issuer,
            expected_subject=expected_subject,
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return False


def _verify_bundle(bundle, pin, *, expected_issuer="fixture", expected_subject="observer"):
    if (
        not isinstance(expected_issuer, str)
        or not expected_issuer.strip()
        or not isinstance(expected_subject, str)
        or not expected_subject.strip()
    ):
        return False
    if digest(bundle) != pin or bundle["schema"] != "inspection-receipt/1":
        return False
    key = bundle["mission"]
    events = bundle["events"]
    head = None
    for seq, event in enumerate(events):
        head = digest([key, seq, head, event])
    if head != bundle["head"] or not events:
        return False
    if events[0]["kind"] != "inspection" or events[-1]["kind"] != "terminal":
        return False
    c = events[0]["data"]
    result = events[-1]["data"]
    rows = []
    if (len(events) - 2) % 2:
        return False
    for request, observation in zip(events[1:-1:2], events[2:-1:2]):
        if request["kind"] != "request" or observation["kind"] != "observation":
            return False
        row = observation["data"]
        if encode(request["data"]) != encode(row["request"]):
            return False
        rows.append(row)
    op = digest([key, "result"])
    body = payload(c, rows)
    expected = dict(operation=op, target=c["asset"], payload=digest(body))
    effects = bundle["effects"]
    if not effects or any(e.get("operation") != op for e in effects):
        return False
    if sum(event["kind"] == "dispatched" for event in effects) > 2:
        return False
    previous = None
    transitions = {
        None: ("reserved",),
        "reserved": ("dispatched",),
        "dispatched": ("unknown", "settled"),
        "unknown": ("dispatched", "settled"),
    }
    for event in effects:
        if event["kind"] not in transitions.get(previous, ()):
            return False
        previous = event["kind"]
    request = effects[0]["request"]
    # Verification commits to the caller-pinned expected_issuer / expected_subject
    # without treating the bundle as source attestation.
    from ..core.mission_authority import Grant, decide

    grant = Grant(
        expected_issuer,
        expected_subject,
        c["profile"],
        ("close",),
        (c["asset"],),
        ("internal",),
        c["expiry"],
        "v9/1",
    )
    grant_id = "v8-" + digest([key, None, grant.record()])
    issued = request["issued"]
    if (
        type(issued) not in (int, float)
        or not math.isfinite(issued)
        or effects[0]["grant"] != grant_id
        or decide(grant, request, issued) != "allow"
        or request["size"] != len(encode(body).encode())
        or request["pin"] != digest([c["asset"], c["deployment"]])
    ):
        return False
    return (
        key == c["mission"] == result["mission"]
        and result["asset"] == c["asset"]
        and result["state"] == "verified"
        and result["evidence"] == digest(rows)
        and result["views"] == [row["request"]["action"] for row in rows]
        and supported(c, rows)
        and previous == "settled"
        and request["tool"] == "close"
        and request["target"] == c["asset"]
        and request["payload"] == digest(body)
        and bundle["receipt"] == expected
        and effects[-1]["receipt"] == dict(evidence=digest(expected))
        and encode(bundle["history"]) == encode([["INSERT", op, encode(body)]])
    )
