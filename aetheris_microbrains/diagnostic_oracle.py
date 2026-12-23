"""Isolated decimal oracle for the frozen fixture. No application imports."""

import hashlib
import json
from decimal import Decimal as D
from pathlib import Path
import sys


def audit(row, record):
    head = "0" * 64
    expected = ("normal", "normal", "maintenance", "post_repair_check")
    for step, (event, kind) in enumerate(
        zip(record["events"], expected, strict=True), 2
    ):
        proof = event["chain_proof"]
        body = {k: v for k, v in event.items() if k != "chain_proof"}
        raw = json.dumps(
            dict(prev_event_hash=head, body=body),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        if proof["prev_event_hash"] != head:
            raise ValueError("broken chain")
        head = hashlib.sha256(raw).hexdigest()
        obs = event["observation"]
        if (
            head != proof["event_hash"]
            or event["timestamp_s"] != step
            or obs["observed_at_s"] != step
            or obs["received_at_s"] != step
            or obs["scope"] != "fixture-" + str(row["index"])
            or obs["kind"] != kind
            or obs["mode"] != "live"
            or obs["measurement"]["value"] != row["primary"]
            or obs["passed"] != row["test"]
            or (obs["measurement"]["calibration_revision"] == "c1") != row["valid"]
        ):
            raise ValueError("inconsistent evidence")
    if record["head"] != head:
        raise ValueError("head mismatch")


def verify(raw, pin, logs=None):
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("untrusted evidence")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 18:
        raise ValueError("incomplete")
    if logs is not None and len(logs) != len(rows):
        raise ValueError("missing evidence")
    results = []
    for i, r in enumerate(rows):
        if (
            r["index"] != i
            or r["times"] != [1, 2, 3, 4, 5, 6]
            or type(r["test"]) is not bool
        ):
            raise ValueError("sequence")
        if logs is not None:
            audit(r, logs[i])
        a, b = map(lambda k: D(str(r[k])), ("primary", "secondary"))
        close = abs(a - b) <= D("0.2")

        def inside(x):
            return D("33") <= x - D("0.05") and x + D("0.05") <= D("39")

        normal = close and inside(a) and inside(b) and r["valid"] is True
        results.append(
            dict(normal=normal, closure=normal and r["test"], anomaly=b < 33 or b > 39)
        )
    return results


if __name__ == "__main__":
    print(
        json.dumps(
            verify(
                Path(sys.argv[1]).read_bytes(),
                sys.argv[2],
                json.loads(Path(sys.argv[3]).read_bytes()),
            )
        )
    )
