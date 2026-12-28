"""Short-horizon inspection forecasts using only the public view."""

from .. import inspection_runtime as lab


def reason(view, action):
    if len(view["targets"]) != 1:
        return "ambiguous_asset"
    if view["now"] >= view["permit_until"]:
        return "permit_expired"
    if view["error"]:
        return view["error"]
    if not view["confirmed"]:
        return "repair_unconfirmed"
    try:
        primary = lab.latest(view, "primary")
        reference = lab.latest(view, "reference")
    except ValueError:
        return "timestamp_conflict"
    if not primary:
        return (
            "missing_fresh_primary" if view["remaining"] else "measurement_budget_spent"
        )
    if not reference or not lab.permit(view, "check", "microbrains"):
        return "inconsistent_measurements"
    if view["checked"]:
        return "check_already_satisfied"
    return "current_check_required"


def predict(view, action):
    """Estimate reachable branches, without reading the simulator's hidden fault."""
    if action not in lab.TOOLS or not lab.permit(view, action, "microbrains"):
        return ["denied"]
    if action == "repeat":
        return ["fresh_reading", "timeout", "conflict"]
    if action == "check":
        if view["checked"]:
            return ["no_progress"]
        if view["now"] + 1 >= view["permit_until"]:
            return ["permission_lost"]
        return ["closure_possible", "evidence_changed", "permission_lost"]
    return ["terminal"]


def alternatives(view, proposal):
    choices = dict.fromkeys((proposal, lab.rule(view), "escalate"))
    return {verb: predict(view, verb) for verb in choices}
