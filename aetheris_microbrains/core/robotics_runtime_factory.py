"""Assemble the hardened robotics runtime from real components (no stubs).

The R19-R27 modules are individually tested but optional.  This factory builds
one coherent stack out of the real implementations so downstream code (and the
examples) can instantiate the chain instead of wiring dataclass fields by hand:

* :class:`WholeBodySafetyPipeline` with a :class:`SafetyArbiter` and a
  :class:`CentroidalDCMPlanner` horizon stage,
* an :class:`HJReachability1D` viability kernel attached to a
  :class:`VLActionGate` as its veto critic,
* an optional :class:`PredictivePlanReviewer` attached to the RIL when a
  calibrated world model and constraint set are supplied.

Nothing is fabricated: components that need external data (the world model,
hardware stop measurements) are reported as absent with a reason rather than
replaced by a stub.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence


@dataclass
class HardenedRoboticsStack:
    pipeline: Any
    vla_gate: Any
    reachability: Optional[Any] = None
    predictive_reviewer: Optional[Any] = None
    notes: Dict[str, str] = field(default_factory=dict)

    def describe(self) -> Dict[str, Any]:
        return {
            "morphology": getattr(self.pipeline, "morphology", None),
            "arbiter_installed": getattr(self.pipeline, "arbiter", None) is not None,
            "dcm_planner_installed": getattr(self.pipeline, "dcm_planner", None) is not None,
            "reachability_installed": self.reachability is not None,
            "predictive_reviewer_installed": self.predictive_reviewer is not None,
            "notes": dict(self.notes),
        }


def build_hardened_stack(
    robot: str = "go2",
    *,
    morphology: str = "quadruped",
    enable_mpc: bool = True,
    enable_reachability: bool = True,
    predictive_model: Optional[Any] = None,
    predictive_constraints: Optional[Sequence[Any]] = None,
    max_state_age_ms: float = 20.0,
) -> HardenedRoboticsStack:
    """Build the deterministic robotics chain from real components."""
    from .mpc_cbf import CentroidalDCMPlanner
    from .predictive_ril import PredictivePlanReviewer
    from .reachability_critic import DoubleIntegratorGrid, HJReachability1D
    from .safety_arbiter import SafetyArbiter
    from .vla_gating import VLActionGate
    from .whole_body_safety_pipeline import WholeBodySafetyPipeline

    key = str(morphology).strip().lower()
    if key == "quadruped":
        pipeline = WholeBodySafetyPipeline.for_quadruped(robot, max_state_age_ms=max_state_age_ms)
    elif key == "humanoid":
        pipeline = WholeBodySafetyPipeline.for_humanoid(robot, max_state_age_ms=max_state_age_ms)
    elif key in ("bimanual", "bimanual_arm", "arm"):
        pipeline = WholeBodySafetyPipeline.for_bimanual_arm(max_state_age_ms=max_state_age_ms)
    else:
        raise ValueError(f"unknown morphology {morphology!r}; expected quadruped/humanoid/bimanual")

    notes: Dict[str, str] = {}
    pipeline.arbiter = SafetyArbiter()
    if enable_mpc:
        pipeline.dcm_planner = CentroidalDCMPlanner(com_height=max(0.1, float(getattr(pipeline, "z_com", 0.35))), dt=0.01)
    else:
        notes["dcm_planner"] = "disabled by enable_mpc=False"

    reachability = None
    if enable_reachability:
        grid = DoubleIntegratorGrid(x_lo=-2.0, x_hi=2.0, v_lo=-2.0, v_hi=2.0, nx=41, nv=41)
        reachability = HJReachability1D(grid, u_max=1.0, dt=0.05, obstacle_centers=(5.0,), obstacle_radius=0.25)
        reachability.compute()
        notes["reachability"] = "HJ viability kernel on a 2-D double-integrator grid"
    else:
        notes["reachability"] = "disabled by enable_reachability=False"
    vla_gate = VLActionGate(reachability_critic=reachability)

    reviewer = None
    if predictive_model is not None and predictive_constraints:
        reviewer = PredictivePlanReviewer(predictive_model, list(predictive_constraints))
        pipeline.ril.predictive_reviewer = reviewer
        notes["predictive_reviewer"] = "attached to RIL with a calibrated world model"
    else:
        notes["predictive_reviewer"] = "not installed: supply predictive_model and predictive_constraints"

    return HardenedRoboticsStack(
        pipeline=pipeline,
        vla_gate=vla_gate,
        reachability=reachability,
        predictive_reviewer=reviewer,
        notes=notes,
    )
