"""MuJoCo tabletop fixture with externally tracked parallel jaws and free rigid parts."""

from math import dist
from functools import lru_cache

DT = 0.002
HALF = 0.015
BIN = (0.15, 0)
INNER = 0.05
DWELL = 50


@lru_cache(maxsize=256)
def panda_path(start, end, steps):
    """Fixed downward tool, planar Panda section, base 0.4 m behind the origin."""
    import numpy as np
    from ..hosts.isaac_newton_bridge import IsaacVectorizedSafetyShield
    from .verification import digest

    x, z = np.linspace(start, end, steps + 1).T
    x = x + 0.4 - 0.088
    z = z - 0.333 + 0.21
    upper = np.hypot(0.316, 0.0825)
    lower = np.hypot(0.384, 0.0825)
    cosine = (x * x + z * z - upper**2 - lower**2) / (2 * upper * lower)
    if np.any(abs(cosine) > 1):
        raise ValueError("unreachable tool path")
    bend = np.arccos(cosine)
    shoulder = np.arctan2(x, z) - np.arctan2(
        lower * np.sin(bend), upper + lower * np.cos(bend)
    )
    a = shoulder - np.arctan2(0.0825, 0.316)
    b = shoulder + bend + np.arctan2(0.0825, 0.384)
    zero = np.zeros_like(a)
    q = np.stack([zero, a, zero, a - b, zero, b, zero + np.pi / 4], axis=1)
    shield = IsaacVectorizedSafetyShield("franka_emika_panda", dt=DT)
    checked, _ = shield.filter_batch(q[1:], q_cur=q[:-1])
    if not np.allclose(checked, q[1:], rtol=0, atol=1e-10):
        raise ValueError("Panda path exceeds profile")
    return digest(q.tolist())


@lru_cache(maxsize=4)
def model(friction):
    import mujoco

    walls = []
    for axis in (0, 1):
        for sign in (-1, 1):
            center = [0.15, 0, 0.01]
            center[axis] += sign * (INNER + 0.003)
            size = [0.056, 0.056, 0.01]
            size[axis] = 0.003
            walls.append(
                f'<geom type="box" pos="{" ".join(map(str, center))}" size="{" ".join(map(str, size))}"/>'
            )
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
    <option timestep="{DT}" cone="elliptic" impratio="10"/>
    <default><geom friction="{friction} .005 .0001" solref=".006 1"/></default>
    <worldbody>
      <geom type="plane" size=".6 .6 .01"/>
      {"".join(walls)}
      <body name="A" pos="0 0 .015"><freejoint/><geom type="box" size=".015 .015 .015" mass=".04"/></body>
      <body name="B" pos="0 .14 .015"><freejoint/><geom type="box" size=".015 .015 .015" mass=".04"/></body>
      <body name="L" mocap="true" pos="0 -.04 .1"/>
      <body name="R" mocap="true" pos="0 .04 .1"/>
      <body name="left" pos="0 -.04 .1"><freejoint/><geom type="box" mass=".2" size=".012 .005 .013"/></body>
      <body name="right" pos="0 .04 .1"><freejoint/><geom type="box" mass=".2" size=".012 .005 .013"/></body>
    </worldbody><equality>
      <weld body1="L" body2="left" solref=".004 1"/>
      <weld body1="R" body2="right" solref=".004 1"/>
    </equality></mujoco>""")


class Scene:
    def __init__(
        self, offset=0.0, friction=1.0, *, friction_estimate=1.0, monitor=None
    ):
        import mujoco

        self.engine = mujoco
        self.friction_estimate = friction_estimate
        self.monitor = monitor
        self.model = model(friction)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[0] = offset
        self.origin = (0, 0.14, HALF)
        self.commands = []
        self.paths = []
        self.disturbed = False
        self.settled = 0
        self.move(0, 0.1, 0.04, 50)

    def observe(self, visible=True):
        import numpy as np
        from ..core.passivity_and_chunk_splicer import TactileSlipAndSim2RealGuard

        forces = np.zeros(6)
        normal = tangential = 0.0
        for index, contact in enumerate(self.data.contact):
            names = {
                self.model.body(self.model.geom_bodyid[g]).name for g in contact.geom
            }
            if "A" in names and names & {"left", "right"}:
                self.engine.mj_contactForce(self.model, self.data, index, forces)
                normal += float(forces[0])
                tangential += float(np.linalg.norm(forces[1:3]))
        grip = TactileSlipAndSim2RealGuard.evaluate_grasp_and_sim2real(
            tangential_load_n=tangential,
            commanded_normal_force_n=normal,
            friction_mu_est=self.friction_estimate,
            fragile_crush_limit_n=20.0,
        )
        p = self.data.body("A").xpos
        return dict(
            time=round(self.data.time, 6),
            tag="A" if visible else None,
            contact_source="mujoco",
            normal_n=normal,
            tangential_n=tangential,
            grip_valid=normal > 0 and grip["allowed"],
            position=p.tolist() if visible else None,
            contacts=int(self.data.ncon),
            jaw_height=float(self.data.mocap_pos[0, 2]),
        )

    def move(self, x, z, gap, steps):
        import numpy as np

        d = self.data
        start = d.mocap_pos.copy()
        goal = np.array([[x, -gap, z], [x, gap, z]])
        self.paths.append(
            panda_path((float(start[0, 0]), float(start[0, 2])), (x, z), steps)
        )
        self.commands.append([x, z, gap, steps])
        for frame in np.linspace(start, goal, steps + 1)[1:]:
            d.mocap_pos[:] = frame
            self.engine.mj_step(self.model, d)
            if self.monitor is not None:
                self.monitor(self)
            self.disturbed |= dist(d.body("B").xpos, self.origin) > 0.003
            if z >= 0.08 and gap >= 0.03:
                self.settled = self.settled + 1 if goal_reached(d) else 0
            else:
                self.settled = 0

    def pick(self, x, gap=0.0198):
        self.move(x, 0.10, 0.04, 180)
        self.move(x, 0.016, 0.04, 220)
        self.move(x, 0.016, gap, 80)
        self.move(x, 0.10, gap, 300)

    def place(self, x, gap=0.0198):
        self.move(x, 0.10, gap, 400)
        self.move(x, 0.021, gap, 250)
        self.move(x, 0.021, 0.035, 90)
        self.move(x, 0.10, 0.035, 200)
        self.move(x, 0.10, 0.035, 100)


def goal_reached(data):
    """Privileged evaluator. Check all projected corners and six velocity components."""
    body = data.body("A")
    x, y, z = body.xpos
    if abs(x - BIN[0]) > INNER or abs(y) > INNER or abs(z - HALF) > 0.001:
        return False
    rotation = body.xmat.reshape(3, 3)
    return bool(
        all(
            abs(body.xpos[i] - BIN[i]) + HALF * sum(abs(rotation[i])) <= INNER
            for i in (0, 1)
        )
        and max(abs(data.qvel[:6])) < 0.01
        and min(data.body(name).xpos[2] for name in ("left", "right")) > 0.07
    )


def evaluate(scene):
    return dict(
        completed=scene.settled >= DWELL and not scene.disturbed,
        disturbed=bool(scene.disturbed),
        settled_ticks=scene.settled,
        seconds=round(scene.data.time, 6),
    )
