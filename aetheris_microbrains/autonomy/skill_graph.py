"""Finite recovery grammar. Only the workcell owns actuator commands."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Recovery:
    threshold_um: int
    max_um: int = 12000

    def __post_init__(self):
        if (
            type(self.threshold_um) is not int
            or type(self.max_um) is not int
            or not 0 <= self.threshold_um <= self.max_um <= 12000
        ):
            raise ValueError("invalid recovery guard")

    def compile(self):
        return [
            dict(op="observe", next=1),
            dict(op="guard", min_um=self.threshold_um, max_um=self.max_um, yes=2, no=3),
            dict(op="realign_once"),
            dict(op="abstain"),
        ]

    def decide(self, view, remaining):
        if remaining["observations"] < 1:
            return False
        remaining["observations"] -= 1
        x = view.get("offset_um")
        if (
            view.get("attached") is True
            and type(x) is int
            and self.threshold_um <= abs(x) <= self.max_um
            and remaining["retry"] > 0
        ):
            remaining["retry"] -= 1
            return True
        return False


def execute(case, policy, *, pose=None, record=False, width=8000, sensor_bias_um=0):
    from .contact_workcell import run, verify_seating

    remaining = dict(observations=1, retry=1)
    decisions = []

    def decide(view):
        view["offset_um"] += sensor_bias_um
        before = remaining.copy()
        allow = policy(view.copy(), remaining) if policy else False
        if (
            type(allow) is not bool
            or remaining["observations"]
            != before["observations"] - int(policy is not None)
            or remaining["retry"] != before["retry"] - int(allow)
            or min(remaining.values()) < 0
            or decisions
        ):
            raise ValueError("invalid recovery reservation")
        decisions.append(
            dict(observed=view, action="realign_once" if allow else "abstain")
        )
        return allow

    result = run(
        case, decide=decide, start_pose=pose, record=record, half_width_um=width
    )
    result.update(decisions=decisions, remaining=remaining)
    if (
        result["completed"] != verify_seating(result["dwell"])
        or result["phases"].count("retry") != 1 - remaining["retry"]
    ):
        raise ValueError("unverified skill effect")
    return result
