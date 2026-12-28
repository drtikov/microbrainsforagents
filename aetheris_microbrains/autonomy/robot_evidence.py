"""Audit original inspection observations and receiver state without a simulator."""

import json
import sqlite3
from contextlib import closing
from ..core.flight_recorder import FlightDataRecorder
from ..hosts.isaac_inspection import admit, fresh
from .verification import digest, encode
from .effect_store import Effects
from .mission_store import Journal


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
    if not 1 <= len(rows) <= 3:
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

    def apply(self, op, data):
        if data != dict(
            data, mission=self.key, asset=self.asset, expected_version=0, version=1
        ):
            raise PermissionError("order mismatch")
        with closing(sqlite3.connect(self.path)) as db, db:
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
    return dict(
        consistent=bool(ok),
        result=result,
        deployment=c["deployment"],
        observations=rows,
        pending=pending,
    )
