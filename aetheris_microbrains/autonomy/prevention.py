"""Bounded numeric inference for a single adjacent queue exchange."""

import math
import time

OBJECTIVE = 5.0
LIMIT = 0.002


def bucket(job, index):
    return f"{job['width']}/{min(4, int(job['age']))}/{min(index, 4)}"


def valid(model):
    try:
        if (
            model["kind"] not in ("deadline", "shortest", "risk")
            or len(model["risk"]) > 75
        ):
            return False
        return (
            all(
                type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1
                for x in model["risk"].values()
            )
            and all(
                type(x) in (float, int) and 0 < x <= 30 for x in model["cost"].values()
            )
            and set(model["cost"]) <= {"1", "2", "3"}
        )
    except (AttributeError, TypeError, KeyError):
        return False


def propose(jobs, model, *, bounded=True):
    start = time.perf_counter()
    if not valid(model):
        return None
    elapsed = 0
    for i, (a, b) in enumerate(zip(jobs, jobs[1:])):
        left = model["cost"].get(str(a["width"]))
        right = model["cost"].get(str(b["width"]))
        if left is None or right is None:
            return None
        total = elapsed + left + right
        if a["age"] + total < OBJECTIVE and b["age"] + elapsed + right < OBJECTIVE:
            if model["kind"] == "risk":
                x = model["risk"].get(bucket(a, i))
                y = model["risk"].get(bucket(b, i + 1))
                swap = x is not None and y is not None and y - x >= 0.2
            elif model["kind"] == "deadline":
                swap = b["age"] > a["age"]
            else:
                swap = right < left
            if swap:
                if bounded and time.perf_counter() - start > LIMIT:
                    return None
                return i
        elapsed += left
    return None
