"""Transactions for evaluating a scoped simulator revision on fresh challenges."""

import json
from .verification import digest
from . import curriculum, task_recovery


def evaluate_active(host, scope, cases, actor_factory):
    with host.registry.transaction() as db:
        route = db.execute(
            """SELECT r.*,m.artifact FROM v5_routes r JOIN v5_models m ON r.model=m.id
            WHERE scope=? AND stage IN ('canary','trial','followup','serving')""",
            (scope,),
        ).fetchone()
    if not route:
        return []
    try:
        artifact = json.loads(route["artifact"])
        valid = digest(artifact) == route["model"] and artifact["scope"] == scope
    except (ValueError, TypeError, KeyError):
        valid = False
    rows = []
    if valid:
        for case in cases:
            row = task_recovery.exercise(
                case, actor_factory(), "K", artifact["weights"]
            )
            rows.append(row)
            if not row["result"]["execution"] or route["stage"] == "canary":
                break
    with host.registry.transaction(True) as db:
        current = db.execute(
            "SELECT generation FROM v5_routes WHERE scope=?", (scope,)
        ).fetchone()
        if current and current[0] == route["generation"]:
            curriculum.watchdog(db, scope, rows)
    return rows
