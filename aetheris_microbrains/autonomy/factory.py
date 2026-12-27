"""Offline numeric fitting and chronological queue replay. Accepts sealed JSON only."""

import json
import math
import statistics
import sys
from pathlib import Path

if __package__:
    from .prevention import bucket, propose, OBJECTIVE
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prevention import bucket, propose, OBJECTIVE


def misses(jobs, swap):
    order = list(jobs)
    if swap is not None:
        order[swap], order[swap + 1] = order[swap + 1], order[swap]
    elapsed = 0
    count = 0
    for item in order:
        elapsed += item["service"]
        count += elapsed + item["age"] >= OBJECTIVE
    return count


def logistic_table(bins):
    """Regularized logistic regression on aggregated sufficient statistics."""
    features = {}
    for key in bins:
        width, age, position = map(int, key.split("/"))
        features[key] = (1, width / 3, age / 4, position / 4)
    weights = [0.0] * 4
    counts = {k: (len(v), sum(v)) for k, v in bins.items()}
    total = sum(n for n, _ in counts.values())

    def predict(x):
        linear = sum(w * f for w, f in zip(weights, x))
        return 1 / (1 + math.exp(-linear))

    for _ in range(100):
        gradient = [0.0] + [0.01 * w for w in weights[1:]]
        for key, x in features.items():
            n, hits = counts[key]
            residual = (n * predict(x) - hits) / total
            for i, f in enumerate(x):
                gradient[i] += residual * f
        weights = [w - g for w, g in zip(weights, gradient)]
    return {key: predict(x) for key, x in features.items() if counts[key][0] >= 5}


def fit(rows):
    train, calibration, test = (
        rows[: len(rows) // 2],
        rows[len(rows) // 2 : 3 * len(rows) // 4],
        rows[3 * len(rows) // 4 :],
    )
    timings = {}
    bins = {}
    for jobs in train:
        for i, j in enumerate(jobs):
            timings.setdefault(str(j["width"]), []).append(j["service"])
            bins.setdefault(bucket(j, i), []).append(j["late"])
    costs = {k: statistics.median(v) for k, v in timings.items()}
    risk = {k: (1 + sum(v)) / (2 + len(v)) for k, v in bins.items() if len(v) >= 5}
    base = statistics.mean(j["late"] for jobs in train for j in jobs)

    def loss(model, episodes):
        return sum(
            misses(jobs, propose(jobs, model, bounded=False)) for jobs in episodes
        )

    def brier(episodes, table):
        errors = [
            (table.get(bucket(j, i), base) - j["late"]) ** 2 - (base - j["late"]) ** 2
            for jobs in episodes
            for i, j in enumerate(jobs)
        ]
        return statistics.mean(errors)

    candidates = [dict(kind=k, cost=costs, risk={}) for k in ("deadline", "shortest")]
    best = min(candidates, key=lambda m: loss(m, calibration))
    for template, table in [("frequency", risk), ("logistic", logistic_table(bins))]:
        specialist = dict(kind="risk", cost=costs, risk=table, template=template)
        if brier(calibration, table) < 0 and loss(specialist, calibration) < loss(
            best, calibration
        ):
            best = specialist
    # Freeze the selection before opening the chronological holdout.
    original = sum(misses(row, None) for row in test)
    improved = loss(best, test)
    delta = brier(test, best["risk"])
    qualifies = improved < original
    if best["kind"] == "risk":
        qualifies = (
            qualifies
            and delta < 0
            and improved < min(loss(m, test) for m in candidates)
        )
    return dict(
        model=best if qualifies else None,
        baseline=original,
        candidate=improved,
        brier_delta=delta,
        holdout=len(test),
    )


if __name__ == "__main__":
    print(json.dumps(fit(json.load(sys.stdin)), allow_nan=False))
