"""Shadow checks for transferring inspection evidence to other embodiments."""

from ..hosts.cosmos_edge import validate_chunk
from .robot_transfer import Resource


def inventory_mission(host, seed, generation, *, count_conflict=False):
    """Run a bounded simulated shelf visit and commit only a supported count."""
    from .mission_store import Journal
    from .verification import digest

    journal = Journal(host, actor="inventory")
    owner = f"observer-{seed}"
    resource = Resource()
    lease = resource.request(owner, 0)
    if not resource.enter(owner, lease, 1):
        raise ValueError("occupied route")
    path = [(0, 0), (0, 1)]
    shelf = f"shelf-{seed}"
    item = f"item-{seed}"
    route = dict(generation=1, cells=path)
    snapshot = dict(
        generation=generation,
        localized=True,
        cells=dict.fromkeys(path, "free"),
        origin=path[0],
        shelf_pose=path[-1],
        shelf=shelf,
        item=item,
    )
    visit = dict(
        stopped=True,
        pose=path[-1],
        shelf=shelf,
        generation=generation,
        camera=dict(item=item, source="camera", count=seed % 10),
        scale=dict(item=item, source="scale", count=seed % 10 + int(count_conflict)),
    )
    admitted = inventory_visit(route, snapshot, visit)
    evidence = journal.publish(
        "inventory_visit",
        route=route,
        visit=visit,
        snapshot=dict(snapshot, cells=list(snapshot["cells"].items())),
        admitted=admitted,
    )
    operation = digest(["inventory/1", seed, generation])
    state = "abstained"
    if admitted:
        state = journal.inventory(operation, shelf)
    resource.clear(owner, lease, True)
    return dict(state=state, operation=operation, evidence=evidence, admitted=admitted)


def inventory_visit(route, snapshot, visit):
    """Unknown cells invalidate a route. A stop and independent count are required."""
    path = route["cells"]
    if (
        not path
        or route["generation"] != snapshot["generation"]
        or snapshot["localized"] is not True
    ):
        return False
    if any(snapshot["cells"].get(cell) != "free" for cell in path):
        return False
    if any(abs(x - u) + abs(y - v) != 1 for (x, y), (u, v) in zip(path, path[1:])):
        return False
    camera, scale = visit["camera"], visit["scale"]
    return (
        visit["stopped"] is True
        and path[-1] == visit["pose"] == snapshot["shelf_pose"]
        and path[0] == snapshot["origin"]
        and visit["generation"] == route["generation"]
        and visit["shelf"] == snapshot["shelf"]
        and camera["source"] != scale["source"]
        and all(
            type(r["count"]) is int
            and r["count"] >= 0
            and r["item"] == snapshot["item"]
            and r["source"]
            for r in (camera, scale)
        )
        and camera["count"] == scale["count"]
    )


def handoff(
    resource: Resource,
    owner,
    generation,
    successor,
    now,
    first,
    second,
    *,
    connected,
    empty,
    settled,
):
    if (
        connected is not True
        or settled is not True
        or owner == successor
        or not successor
        or not first
        or not second
        or set(first).intersection(second)
    ):
        return None
    if not resource.clear(owner, generation, empty):
        return None
    return resource.request(successor, now)


def manipulation_prefix(proposal, profile, scene):
    """Check one proposed prefix. No dispatch or cached tail."""
    if (
        scene["generation"] != profile["generation"]
        or scene["transform"] != proposal["transform"]
        or scene["contact"] is not False
        or scene["intervened"] is not False
        or scene["overhead"] == scene["wrist"]
        or not 0 <= scene["age_ms"] <= 100
        or not scene["clearance_mm"] >= profile["margin_mm"] > 0
        or not 0 <= scene["force_n"] <= profile["max_force_n"]
        or scene["gripper_known"] is not True
    ):
        raise ValueError("unconfirmed manipulation state")
    return validate_chunk(proposal, profile)


def compare_engines(left, right, tolerance):
    if (
        left["engine"] == right["engine"]
        or left["scene"] != right["scene"]
        or left["intent"] != right["intent"]
    ):
        raise ValueError("unpaired simulation")
    differences = [k for k in ("contact_order", "ranking") if left[k] != right[k]]
    for key in ("dwell_ms", "slip_mm", "action_error"):
        if not abs(left[key] - right[key]) <= tolerance[key]:
            differences.append(key)
    return dict(incident=bool(differences), differences=differences, families=1)
