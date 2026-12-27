"""Episode-level evaluation with fixed endpoints and deterministic resampling."""

import json
import random
import statistics
import sys
import math

MIN_EPISODES = 100


def required(rows):
    rates = [sum(j["late"] for j in row) / len(row) for row in rows]
    effect = max(0.005, 0.1 * statistics.mean(rates))
    return max(
        MIN_EPISODES,
        math.ceil(2 * statistics.variance(rates) * (1.645 + 0.84) ** 2 / effect**2),
    )


def rate(rows):
    return sum(a for a, b in rows) / sum(b for a, b in rows)


def evaluate(arms):
    def stats(rows):
        jobs = [job for row in rows for job in row]
        times = sorted(j["latency"] for j in jobs)
        return (
            [(sum(j["late"] for j in row), len(row)) for row in rows],
            times[math.ceil(0.95 * len(times)) - 1],
            statistics.mean(j["service"] for j in jobs),
        )

    a, p, c = stats(arms["baseline"])
    b, q, d = stats(arms["candidate"])
    gain = rate(a) - rate(b)
    rng = random.Random(741)
    samples = sorted(
        rate(rng.choices(a, k=len(a))) - rate(rng.choices(b, k=len(b)))
        for _ in range(2000)
    )
    return dict(
        passed=gain >= max(0.005, 0.1 * rate(a))
        and samples[99] > 0
        and q <= 1.05 * p
        and d <= 1.05 * c,
        gain=gain,
        lower=samples[99],
        baseline_p95=p,
        candidate_p95=q,
    )


if __name__ == "__main__":
    print(json.dumps(evaluate(json.load(sys.stdin)), allow_nan=False))
