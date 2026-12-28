"""Disposable simulation worker and separately committed inventory receiver."""

import json
import sqlite3
import sys
import subprocess
from contextlib import closing
from .verification import digest, encode


def receive(path, request):
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS generations(scope TEXT PRIMARY KEY,generation INTEGER)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS inventory(operation TEXT PRIMARY KEY,asset TEXT UNIQUE)"
        )
        scope, generation = request["scope"], request["generation"]
        if request["kind"] == "fence":
            db.execute(
                "INSERT INTO generations VALUES(?,?) ON CONFLICT(scope) DO UPDATE SET generation=max(generation,excluded.generation)",
                (scope, generation),
            )
        if db.execute(
            "SELECT generation FROM generations WHERE scope=?", (scope,)
        ).fetchone() != (generation,):
            raise ValueError("expired generation")
        if request["kind"] == "fence":
            return dict(generation=generation)
        op, asset = request["operation"], request["asset"]
        if request["kind"] == "apply":
            db.execute(
                "INSERT INTO inventory VALUES(?,?) ON CONFLICT(operation) DO NOTHING",
                (op, asset),
            )
        row = db.execute(
            "SELECT asset FROM inventory WHERE operation=?", (op,)
        ).fetchone()
        if row and row != (asset,):
            raise ValueError("conflicting payload")
        return dict(operation=op, asset=asset, confirmed=bool(row))


def invoke(request):
    result = subprocess.run(
        [sys.executable, "-m", __spec__.name],
        input=encode(request),
        text=True,
        capture_output=True,
        timeout=40,
    )
    if result.returncode:
        raise ValueError("worker failed: " + result.stderr[-300:])
    return json.loads(result.stdout)


def commit_inventory(
    journal, key, asset, scope, generation, checkpoint=lambda phase: None
):
    events, head = journal.read(key)
    intent = dict(operation=digest([scope, key, asset]), asset=asset)
    if events and events[0]["data"] != intent:
        raise ValueError("intent changed")
    if len(events) == 2:
        return events[-1]["data"]
    if not events:
        head = journal.append(key, None, "intent", **intent)
    checkpoint("before_send")
    request = dict(
        path=str(journal.host.root / "v7-receiver.sqlite"),
        scope=scope,
        generation=generation,
    )
    invoke(dict(request, kind="fence"))
    receipt = invoke(dict(request, kind="query", **intent))
    if not receipt["confirmed"]:
        receipt = invoke(dict(request, kind="apply", **intent))
    checkpoint("before_persist")
    if receipt != dict(intent, confirmed=True):
        raise ValueError("unconfirmed inventory")
    journal.append(key, head, "receipt", **receipt)
    return receipt


def handle(request):
    if request["kind"] == "fork":
        from .adaptive_skills import simulate, audit

        scene = request["scene"]
        result = {
            arm: audit(scene, simulate(scene, graph, request["pose"]))
            for arm, graph in request["graphs"].items()
        }
    elif request["kind"] == "simulate":
        from .adaptive_skills import simulate

        result = simulate(**request["inputs"])
    else:
        result = receive(request["path"], request)
    print(encode(result), flush=True)


if __name__ == "__main__":
    for line in sys.stdin:
        handle(json.loads(line))
