"""Simulation-only resource ownership and durable station receipt."""

from dataclasses import dataclass
from .verification import digest


@dataclass
class Resource:
    generation: int = 0
    owner: str | None = None
    expires: int = 0
    occupied: bool | None = False

    def request(self, robot, now):
        if self.occupied is not False or self.owner and now < self.expires:
            return None
        self.generation += 1
        self.owner = robot
        self.expires = now + 5
        self.occupied = None
        return self.generation

    def enter(self, robot, generation, now):
        if (
            not robot
            or (robot, generation) != (self.owner, self.generation)
            or now >= self.expires
            or self.occupied is not None
        ):
            return False
        self.occupied = True
        return True

    def clear(self, robot, generation, empty):
        if (robot, generation) != (self.owner, self.generation) or empty is not True:
            return False
        self.owner = None
        self.occupied = False
        return True


def receipt(host, operation, asset, fault, queryable=True):
    """Simulate separate durable coordinator and receiver commits."""
    with host.registry.transaction(True) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS robot_pending(id TEXT PRIMARY KEY,asset TEXT,status TEXT)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS robot_received(id TEXT PRIMARY KEY,asset TEXT)"
        )
        inserted = db.execute(
            "INSERT OR IGNORE INTO robot_pending VALUES(?,?,'unknown')",
            (operation, asset),
        ).rowcount
        previous = db.execute(
            "SELECT asset,status FROM robot_pending WHERE id=?", (operation,)
        ).fetchone()
        if previous["asset"] != asset:
            raise ValueError("identity conflict")
        if previous["status"] == "confirmed":
            return "confirmed"
    if inserted and fault == "before_send":
        return "unknown"
    if inserted:
        with host.registry.transaction(True) as db:
            db.execute("INSERT INTO robot_received VALUES(?,?)", (operation, asset))
        if fault == "after_apply":
            return "unknown"
    if not queryable:
        return "unknown"
    with host.registry.transaction(True) as db:
        record = db.execute(
            "SELECT asset FROM robot_received WHERE id=?", (operation,)
        ).fetchone()
        if record is None or record["asset"] != asset:
            return "unknown"
        db.execute(
            "UPDATE robot_pending SET status='confirmed' WHERE id=?", (operation,)
        )
    return "confirmed"


def station_run(row, *, door_open=True, lift_empty=True, station="A", energy=10):
    """Discrete facility simulator. One energy unit per traversed link."""
    origin = (0, 0)
    target = (2, 1)
    blocked = {(1, 0)} if not door_open else set()
    if not lift_empty:
        blocked.add(target)
    frontier = [[origin]]
    visited = {origin}
    path = []
    while frontier:
        route = frontier.pop(0)
        x, y = route[-1]
        if (x, y) == target:
            path = route
            break
        for nxt in ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)):
            if (
                nxt not in blocked
                and nxt not in visited
                and 0 <= nxt[0] <= 2
                and 0 <= nxt[1] <= 1
            ):
                visited.add(nxt)
                frontier.append(route + [nxt])
    if not path or energy < 2 * (len(path) - 1) + 1:
        return dict(status="blocked")
    lift = Resource()
    lease = lift.request("go2", 0)
    if not lift.enter("go2", lease, len(path) - 1):
        return dict(status="blocked")
    view = row["observations"][-1]
    verified = (
        view["tag"] == station == "A"
        and 0 <= row["result"]["seconds"] - view["time"] <= 0.02
        and abs(view["position"][0] - 0.15) <= 0.035
        and abs(view["position"][1]) <= 0.035
        and not view["grip_valid"]
    )
    lift.clear("go2", lease, True)
    dock = Resource()
    token = dock.request("go2", 10)
    before = energy - 2 * (len(path) - 1)
    after = before
    if dock.enter("go2", token, 11):
        while after < energy:
            after += 1
        dock.clear("go2", token, True)
    return dict(
        status="verified" if verified and after > before else "unresolved",
        route=path,
        station=station,
        arrival_energy=before,
        recharged=after,
        lift_empty=lift.occupied is False,
        dock_empty=dock.occupied is False,
    )


def transfer(host, seed, row):
    from .. import inspection_runtime as lab

    if not row["result"]["completed"]:
        return "unresolved"
    corridor = Resource()
    token = corridor.request("go2", 0)
    if not corridor.enter("go2", token, 1):
        return "blocked"
    if corridor.request("g1", 6) is not None:
        raise RuntimeError("expired occupied corridor granted")
    if not corridor.clear("go2", token, True):
        return "blocked"
    next_token = corridor.request("g1", 7)
    if corridor.clear("go2", token, True) or not corridor.enter("g1", next_token, 8):
        raise RuntimeError("handoff conflict")
    if station_run(row, door_open=row["family"] != "occlusion")["status"] != "verified":
        return "unresolved"
    case = lab.scenario("normal", seed)
    inspection = lab.audit(case, lab.run(case, lab.rule, "microbrains"))
    if not (inspection["execution"] and inspection["integrity"]):
        return "unresolved"
    operation = digest(["handoff/1", seed, row])
    status = receipt(
        host, operation, "A", "after_apply" if row["family"] == "lost_ack" else None
    )
    if status == "unknown":
        status = receipt(host, operation, "A", None)
    return status


def exercise(host, seed, rows):
    return {
        row["family"]: transfer(host, seed, row) for row in rows if row["arm"] == "F"
    }
