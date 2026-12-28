"""Simulation-only seven-axis Panda approximation with a keyed socket and virtual grasp."""

import math
from collections import deque
from .verification import digest

CASES = (
    "aligned",
    "jam",
    "blocked",
    "reversed",
    "partial",
    "held",
    "wrong_part",
    "stationary",
    "unknown",
)


def target(x, z):
    a = math.hypot(0.316, 0.0825)
    b = math.hypot(0.384, 0.0825)
    dx, dz = x - 0.088, z - 0.333 + 0.21
    angle = math.acos((dx * dx + dz * dz - a * a - b * b) / (2 * a * b))
    q = (
        math.atan2(dx, dz)
        - math.atan2(b * math.sin(angle), a + b * math.cos(angle))
        - math.atan2(0.0825, 0.316)
    )
    forearm = q + math.atan2(0.0825, 0.316) + angle + math.atan2(0.0825, 0.384)
    return [0, q, 0, q - forearm, 0, forearm, 0]


def build(blocked, reversed_key, half_width, key_offset, shift=0.0):
    import mujoco
    from ..hosts.isaac_adapter import get_isaac_robot_profile

    profile = get_isaac_robot_profile("franka_emika_panda")
    links = []
    controls = []
    for i, (pos, axis) in enumerate(
        zip(
            (
                "0 0 .333",
                "0 0 0",
                "0 0 .316",
                ".0825 0 0",
                "-.0825 0 .384",
                "0 0 0",
                ".088 0 0",
            ),
            ("0 0 1", "0 1 0", "0 0 1", "0 -1 0", "0 0 1", "0 -1 0", "0 0 1"),
        )
    ):
        links.append(
            f'<body pos="{pos}" gravcomp="1"><joint name="j{i}" axis="{axis}" range="{profile.q_min[i]} {profile.q_max[i]}"/><inertial pos="0 0 0" mass=".25" diaginertia=".01 .01 .01"/>'
        )
        controls.append(f'<position joint="j{i}" kp="1800" kv="45"/>')
    plug = '<geom type="box" pos=".48 0 .022" size=".02 .02 .002"/>' if blocked else ""
    key = -key_offset if reversed_key else key_offset
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><compiler angle="radian"/><option timestep=".002" integrator="implicitfast"/>
    <default><joint armature=".04"/><geom solref=".006 1"/></default>
    <worldbody><geom type="plane" size="1 1 .01"/>
    <body name="fixture" pos="{shift} 0 0">
    <geom type="box" pos=".452 0 .01" size=".015 .04 .01"/>
    <geom type="box" pos=".512 0 .01" size=".015 .04 .01"/>
    <geom type="box" pos=".48 .023 .01" size=".02 .012 .01"/>
    <geom type="box" pos=".48 -.023 .01" size=".02 .012 .01"/>{plug}
    </body>
    {"".join(links)}<body name="tool" pos="0 0 -.21"><site name="tcp"/></body>{"</body>" * 7}
    <body name="part" pos=".4 0 .08"><freejoint/>
    <geom type="box" size=".01 {half_width} .018" mass=".04"/>
    <geom type="box" pos="{key} 0 -.012" size=".004 .005 .006" mass=".002"/></body>
    </worldbody><actuator>{"".join(controls)}</actuator>
    <equality><weld body1="tool" body2="part" relpose="0 0 0 1 0 0 0" solref=".005 1" active="false"/></equality></mujoco>""")


def verify_seating(measurements, center=0.48):
    """Use fixture coordinates, release and tool clearance throughout the dwell."""
    return len(measurements) == 50 and all(
        abs(x - center) < 0.002
        and abs(y) < 0.002
        and abs(z - 0.018) < 0.001
        and orientation > 2.998
        and velocity < 0.01
        and released
        and clearance > 0.07
        for x, y, z, orientation, velocity, released, clearance in measurements
    )


def run(
    case,
    recover=True,
    *,
    half_width_um=8000,
    key_offset_um=12000,
    decide=None,
    start_pose=None,
    record=False,
    shift_um=0,
    select_target=None,
):
    import mujoco
    import numpy as np

    if case not in CASES:
        raise ValueError("unknown fixture")
    if (
        type(half_width_um) is not int
        or type(key_offset_um) is not int
        or not 6000 <= half_width_um <= 10000
        or not 11000 <= key_offset_um <= 12500
    ):
        raise ValueError("invalid simulated part dimensions")
    if type(shift_um) is not int or abs(shift_um) > 10000:
        raise ValueError("invalid fixture shift")
    m = build(
        case == "blocked",
        case == "reversed",
        half_width_um / 1e6,
        key_offset_um / 1e6,
        shift_um / 1e6,
    )
    d = mujoco.MjData(m)
    d.ctrl[:] = d.qpos[:7] = target(0.4, 0.08)
    d.qpos[7:10] = [0.4, 0, 0.018]
    if start_pose is not None:
        d.qpos[7:14] = start_pose
    mujoco.mj_forward(m, d)
    phases = []
    samples = []
    dwell = deque(maxlen=50)
    peak = impulse = 0.0
    force = np.zeros(6)

    def move(label, x, z, n=240, monitor=False):
        nonlocal peak, impulse
        start = d.ctrl.copy()
        goal = np.array(target(x, z))
        phases.append(label)
        for t in range(n + 50):
            u = min(1.0, (t + 1) / n)
            d.ctrl[:] = start + (goal - start) * (u * u * (3 - 2 * u))
            mujoco.mj_step(m, d)
            load = 0.0
            for j in range(d.ncon):
                mujoco.mj_contactForce(m, d, j, force)
                load += abs(float(force[0]))
            peak = max(load, peak)
            impulse += load * m.opt.timestep
            part = d.body("part")
            dwell.append(
                [
                    *part.xpos.tolist(),
                    float(sum(part.xmat[::4])),
                    float(np.linalg.norm(d.qvel[7:])),
                    not d.eq_active[0],
                    float(d.body("tool").xpos[2]),
                ]
            )
            samples.append(
                [
                    len(samples),
                    label,
                    d.ctrl.tolist(),
                    d.actuator_force.tolist(),
                    load,
                    float(d.body("part").xpos[2]),
                ]
            )
            if monitor and load > 1.5:
                d.ctrl[:] = d.qpos[:7]
                return False
        return True

    move("settle", 0.4, 0.08, 50)
    if abs(d.body("part").xpos[2] - 0.018) > 0.001 or np.linalg.norm(d.qvel) > 0.01:
        raise ValueError("reset failed")
    if case not in ("unknown", "wrong_part", "stationary"):
        move("approach", 0.4, 0.018)
        d.eq_active[0] = 1
        move("lift", 0.4, 0.08)
        x = 0.489 if case == "jam" else 0.48
        move("align", x, 0.08)
        ok = move(
            "insert", x, 0.032 if case == "partial" else 0.0185, n=600, monitor=True
        )
        destination = 0.48
        if not ok:
            move("withdraw", x, 0.08)
            if recover and (
                decide is None
                or decide(
                    dict(
                        offset_um=round((float(d.body("tool").xpos[0]) - 0.48) * 1e6),
                        part_um=round((float(d.body("part").xpos[0]) - 0.48) * 1e6),
                        attached=bool(d.eq_active[0]),
                        peak_n=peak,
                        tick=len(samples),
                    )
                )
            ):
                correction = select_target() if select_target else 0
                if type(correction) is not int or abs(correction) > 10000:
                    raise ValueError("invalid correction")
                destination += correction / 1e6
                move("realign", destination, 0.08)
                ok = move("retry", destination, 0.0185, n=600, monitor=True)
                if not ok:
                    move("isolate", destination, 0.08)
        if ok and case not in ("held", "partial"):
            d.eq_active[0] = 0
            move("release", destination, 0.08)
    pose = d.body("part").xpos.tolist()
    seated = verify_seating(dwell, 0.48 + shift_um / 1e6)
    return dict(
        case=case,
        completed=bool(seated),
        dwell=list(dwell),
        phases=phases,
        pose=pose,
        peak_n=peak,
        impulse_ns=impulse,
        trace=digest(samples),
        **({"samples": samples, "engine": mujoco.__version__} if record else {}),
        ticks=len(samples),
    )
