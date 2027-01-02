"""Learn inspection cost by fan-out. Only reorder non-urgent work within a scope."""

import json
import statistics
import time
from .verification import encode


def fit(rows):
    # Freeze a chronological 100/100 split and compare equal-work queue replays.
    if len(rows) < 200:
        return dict(enabled=False, samples=len(rows))
    train, test = rows[:100], rows[100:200]
    costs = {
        str(n): statistics.median(r["elapsed"] for r in train if r["width"] == n)
        for n in {r["width"] for r in train}
    }

    def score(batch):
        return sum((len(batch) - i) * r["elapsed"] for i, r in enumerate(batch))

    def predict(r):
        return costs.get(str(r["width"]), 30)

    ratios = []
    for i in range(0, 100, 10):
        batch = test[i : i + 10]
        baseline = score(batch)
        ratios.append(score(sorted(batch, key=predict)) / baseline if baseline else 1)
    gain = 1 - statistics.median(ratios)
    return dict(
        enabled=gain >= 0.2 and max(ratios) <= 1.05, costs=costs, gain=gain, samples=200
    )


def qualify(db, key):
    existing = db.execute(
        "SELECT body FROM v3_models WHERE campaign=?", (key,)
    ).fetchone()
    if existing:
        return json.loads(existing[0])
    rows = db.execute(
        """SELECT c.elapsed,(SELECT COUNT(*) FROM effects WHERE delivery=d.id) width
       FROM v3_members m JOIN deliveries d ON d.id=m.delivery JOIN v3_costs c ON c.delivery=d.id
       WHERE m.campaign=? AND d.receipt IS NOT NULL AND d.attempts=1 AND d.origin!='live'
       AND c.outcome=d.state GROUP BY d.fingerprint HAVING count(*)=1 ORDER BY d.created,d.id LIMIT 200""",
        (key,),
    ).fetchall()
    result = fit(rows)
    if result["samples"] == 200:
        db.execute("INSERT INTO v3_models VALUES(?,?)", (key, encode(result)))
    return result


def schedule(db, limit):
    if type(limit) is not int or not 1 <= limit <= 128:
        raise ValueError("invalid sweep size")
    now = time.time()
    queues = []
    for route in db.execute("SELECT * FROM routes ORDER BY scope"):
        rows = db.execute(
            """SELECT d.*,(SELECT COUNT(*) FROM effects WHERE delivery=d.id) width
           FROM deliveries d WHERE scope=? AND (state IN ('pending','inspecting','repairing')
           OR (state='recording' AND (deadline<=? OR created>?)))
           ORDER BY (state IN ('inspecting','repairing') OR deadline<=?) DESC,
           (origin='live') DESC,created,id LIMIT ?""",
            (route["scope"], now, now, now + 5, limit),
        ).fetchall()
        model = db.execute(
            "SELECT body FROM v3_models WHERE campaign=?", (route["campaign"],)
        ).fetchone()
        costs = {}
        if model and route["mode"] == "expanded":
            try:
                result = json.loads(model[0])
                if result["enabled"] and all(
                    0 <= v <= 30 for v in result["costs"].values()
                ):
                    costs = result["costs"]
            except (ValueError, TypeError, KeyError, AttributeError):
                pass

        def priority(r, _costs=costs):
            urgent = r["state"] != "pending" or r["deadline"] <= now + 5
            return (
                not urgent,
                r["origin"] != "live",
                0 if urgent else _costs.get(str(r["width"]), 30),
                r["created"],
            )

        queues.append(sorted(rows, key=priority))
    merged = [row for i in range(limit) for q in queues for row in q[i : i + 1]]
    return [
        r["id"]
        for r in sorted(
            merged, key=lambda r: r["state"] not in ("repairing", "inspecting")
        )[:limit]
    ]
