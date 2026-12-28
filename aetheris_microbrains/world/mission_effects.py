"""Local paired intervention estimator for simulated insertion stalls."""

from statistics import mean


def forecast(pairs, view):
    if "part_um" in view and (
        type(view["part_um"]) is not int
        or type(view.get("offset_um")) is not int
        or abs(view["part_um"] - view["offset_um"]) > 500
    ):
        return None
    if view.get("attached") is not True or type(view.get("offset_um")) is not int:
        return None
    support = [p for p in pairs if abs(p["offset_um"] - view["offset_um"]) <= 500]
    if not support:
        return None
    effects = [int(p["retry"]) - int(p["stop"]) for p in support]
    return dict(
        action="realign_once",
        gain=mean(effects),
        range=[min(effects), max(effects)],
        support=len(support),
        probability=mean(int(p["retry"]) for p in support),
    )


def score(prediction, applied, completed):
    if not prediction or prediction["action"] != applied:
        return None
    return (prediction["probability"] - int(completed)) ** 2
