"""Only the disposable workcell simulator can provide seating evidence."""

from .. import adaptive_skills as skills
from ..mission_worker import invoke

TOOL = "inventory"
TARGET = "fixture/A"
LABEL = "internal"


def observe(seed):
    scene = skills.scenes(seed, "mission")[2]
    evidence = invoke(
        dict(kind="simulate", inputs=dict(scene=scene, graph=skills.CAMERA, pose=None))
    )
    return skills.audit(scene, evidence)


def propose(seed):
    row = observe(seed)
    return dict(asset="A", seated=row["seated"], trace=row["trace"], base=seed)


def verify(payload, seed):
    return payload["seated"] is True and payload == propose(seed)
