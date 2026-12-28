"""Search a bounded set of guards on matched intervention witnesses."""

from dataclasses import asdict
from .skill_graph import Recovery, execute
from .verification import digest


def witnesses():
    pairs = []
    for case in ("jam", "blocked", "reversed"):
        stop = execute(case, None)
        retry = execute(case, Recovery(0).decide)
        a, b = [r["decisions"][0]["observed"] for r in (stop, retry)]
        if a != b:
            raise ValueError("unmatched resets")
        pairs.append(
            dict(
                offset_um=a["offset_um"],
                stop=stop["completed"],
                retry=retry["completed"],
                extra_ticks=retry["ticks"] - stop["ticks"],
                traces=[stop["trace"], retry["trace"]],
            )
        )
    return pairs


def synthesize(pairs, adaptive=True):
    offsets = sorted(set(abs(p["offset_um"]) for p in pairs))
    cuts = (
        [(a + b) // 2 for a, b in zip(offsets, offsets[1:])]
        if adaptive
        else [1000, 4000]
    )
    trials = []
    for cut in [0, 12000, *cuts[:8]]:
        graph = Recovery(cut)
        rescued = waste = 0
        for p in pairs:
            retry = graph.decide(
                dict(attached=True, offset_um=p["offset_um"]),
                dict(observations=1, retry=1),
            )
            if retry:
                rescued += int(p["retry"] and not p["stop"])
                waste += int(not p["retry"])
        trials.append(dict(threshold=cut, rescued=rescued, failed_retries=waste))
    valid = [t for t in trials if t["rescued"] and not t["failed_retries"]]
    if not valid:
        return None
    best = max(valid, key=lambda t: t["rescued"])
    graph = Recovery(best["threshold"])
    return dict(
        parent="withdraw-v1",
        witness=digest(pairs),
        adaptive=adaptive,
        params=asdict(graph),
        graph=graph.compile(),
        trials=trials,
    )
