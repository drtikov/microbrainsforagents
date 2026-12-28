"""Opt-in headless Isaac Sim stage with a geometric occlusion probe.

Only the view and visibility come from USD. Measurements, timing and injected
faults are the replay fixtures. This is a geometry integration experiment.
"""

import atexit
import platform
from importlib.metadata import version
from .isaac_inspection import Replay
from ..autonomy.verification import digest

_app = None


def simulation():
    global _app
    if _app is None:
        from isaacsim import SimulationApp

        _app = SimulationApp({"headless": True})
        atexit.register(_app.close)
    return _app


def visible(x, blocker, width):
    # The gauge lies at (0,0,0), halfway along z is the opaque screen.
    return abs(x / 2 - blocker) > width / 2


class IsaacInspection(Replay):
    def __init__(self, seed, case):
        super().__init__(seed, case)
        self.app = simulation()
        import omni.usd
        from pxr import UsdGeom

        context = omni.usd.get_context()
        context.new_stage()
        self.stage = context.get_stage()
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.y)
        for i in range(2):
            pump = UsdGeom.Cylinder.Define(self.stage, f"/Pump{i}")
            pump.GetRadiusAttr().Set(0.15)
            pump.GetHeightAttr().Set(0.3)
            pump.AddTranslateOp().Set((i * 0.8, 0, -0.15))
        self.camera = UsdGeom.Camera.Define(self.stage, "/Head")
        self.translation = self.camera.AddTranslateOp()
        self.translation.Set((0, 0, 2))
        self.screen = UsdGeom.Cube.Define(self.stage, "/Screen")
        self.screen.GetSizeAttr().Set(1.0)
        self.center = self.screen.AddTranslateOp()
        self.scale = self.screen.AddScaleOp()
        self.center.Set((0, 0, 1))
        self.scale.Set((0.4, 0.4, 0.01))
        self.app.update()
        if self.translation.Get()[2] != 2:
            raise ValueError("stage did not initialize")
        stage_hash = digest(self.stage.GetRootLayer().ExportToString())
        self.manifest.update(
            profile="isaac-inspection",
            engine="isaacsim",
            scene_hash=stage_hash,
            runtime=version("isaacsim"),
            transport="in-process",
            device=platform.machine(),
            power_profile="unmeasured",
            conformance_hash=digest([stage_hash, "head", 2]),
            sensor_mode="USD geometry with synthetic readings",
            model="none",
        )

    def observe(self, request):
        packet = super().observe(request)
        x = {"front": 0, "left": -1, "right": 1}[request["pose"]]
        self.translation.Set((x, 0, 2))
        # Face the gauge from either lateral pose.
        from pxr import UsdGeom
        import math

        if not hasattr(self, "rotation"):
            self.rotation = UsdGeom.Xformable(self.camera.GetPrim()).AddRotateYOp()
        self.rotation.Set(math.degrees(math.atan2(x, 2)))
        clear = self.case in (
            "clear",
            "conflict",
            "lost_ack",
            "shared_drift",
            "revoked",
            "stale",
        )
        self.center.Set(
            (2 if clear else (0.24 if self.side == "left" else -0.24), 0, 1)
        )
        self.scale.Set((2 if self.case == "ambiguous" else 0.58, 0.4, 0.01))
        self.app.update()
        measured = self.translation.Get()[0]
        if measured != x:
            raise ValueError("unconfirmed camera transform")
        seen = visible(measured, self.center.Get()[0], self.scale.Get()[0])
        packet["frame"].update(
            asset=request["asset"] if seen else None, value=self.value if seen else None
        )
        packet.update(hint=None, energy_mj=None, health=None)
        return packet
