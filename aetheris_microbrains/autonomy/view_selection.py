"""Dependency-free ranking of affordable observations from matched discovery outcomes."""

from collections import defaultdict
from math import sqrt

VIEWS = ("refresh", "left", "right")


def fit(rows):
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        key = row["cue"] + "/" + row["view"]
        counts[key][0] += int(row["resolved"])
        counts[key][1] += 1
    return dict(counts)


def choose(cue, available, model, advice=None):
    ranked = []
    for view in available:
        support = model.get(cue + "/" + view)
        if not support:
            continue
        hits, n = support
        p = (hits + 1) / (n + 2)
        lower = max(0, p - sqrt(p * (1 - p) / (n + 2)))
        cost = 0.02 if view == "refresh" else 0.08
        benefit = lower - cost + (0.05 if advice == view else 0)
        if benefit > 0:
            ranked.append((benefit, view))
    return max(ranked)[1] if ranked else None
