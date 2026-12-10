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

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence


@dataclass
class HardenedRoboticsStack:
    pipeline: Any
    vla_gate: Any
    reachability: Optional[Any] = None
    predictive_reviewer: Optional[Any] = None
    notes: Dict[str, str] = field(default_factory=dict)
    contracts: Dict[str, Any] = field(default_factory=dict)

    def describe(self) -> Dict[str, Any]:
        return {
            "morphology": getattr(self.pipeline, "morphology", None),
            "arbiter_installed": getattr(self.pipeline, "arbiter", None) is not None,
            "dcm_planner_installed": getattr(self.pipeline, "dcm_planner", None) is not None,
            "reachability_installed": self.reachability is not None,
            "predictive_reviewer_installed": self.predictive_reviewer is not None,
            "contracts_ok": bool(self.contracts.get("ok", False)),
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
    reachability_obstacle_centers: Sequence[float] = (1.5,),
    reachability_obstacle_radius: float = 0.25,
) -> HardenedRoboticsStack:
    """Build the deterministic robotics chain from real components."""
    from .component_contract import Contract, ContractBook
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
    # Safety deployment: an empty constraint set must escalate, not admit.
    pipeline.ril.require_constraints = True
    if enable_mpc:
        pipeline.dcm_planner = CentroidalDCMPlanner(com_height=max(0.1, float(getattr(pipeline, "z_com", 0.35))), dt=0.01)
    else:
        notes["dcm_planner"] = "disabled by enable_mpc=False"

    reachability = None
    if enable_reachability:
        grid = DoubleIntegratorGrid(x_lo=-2.0, x_hi=2.0, v_lo=-2.0, v_hi=2.0, nx=41, nv=41)
        centers = tuple(float(c) for c in reachability_obstacle_centers)
        if not centers:
            raise ValueError("reachability_obstacle_centers must not be empty")
        if not (math.isfinite(reachability_obstacle_radius) and reachability_obstacle_radius > 0.0):
            raise ValueError("reachability_obstacle_radius must be finite and positive")
        if not any(grid.x_lo <= c <= grid.x_hi for c in centers):
            raise ValueError("at least one reachability obstacle must lie inside the grid x-range")
        reachability = HJReachability1D(
            grid, u_max=1.0, dt=0.05,
            obstacle_centers=centers, obstacle_radius=reachability_obstacle_radius,
        )
        reachability.compute()
        notes["reachability"] = (
            f"HJ viability kernel on a 2-D double-integrator grid, obstacles={centers}, radius={reachability_obstacle_radius}"
        )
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

    # Assume/guarantee composition: refuse to assemble a stack whose
    # contracts do not discharge each other's assumptions.
    book = ContractBook(environment={"sensor_state", "task_plan", "guard_verdicts", "bounded_state_2d"})
    book.register(Contract("ril", assumptions=frozenset({"sensor_state", "task_plan"}),
                           guarantees=frozenset({"plan_reviewed"})))
    gate_assumptions = {"plan_reviewed"}
    if reachability is not None:
        book.register(Contract("reachability", assumptions=frozenset({"bounded_state_2d"}),
                               guarantees=frozenset({"reachability_margin"})))
        gate_assumptions.add("reachability_margin")
    book.register(Contract("vla_gate", assumptions=frozenset(gate_assumptions),
                           guarantees=frozenset({"gate_decision"})))
    balance_assumptions = set()
    if enable_mpc:
        book.register(Contract("dcm_planner", assumptions=frozenset({"bounded_state_2d"}),
                               guarantees=frozenset({"zmp_horizon"})))
        balance_assumptions.add("zmp_horizon")
    book.register(Contract("balance_cbf", assumptions=frozenset(balance_assumptions),
                           guarantees=frozenset({"safe_zmp"})))
    book.register(Contract("arbiter", assumptions=frozenset({"gate_decision", "safe_zmp", "guard_verdicts"}),
                           guarantees=frozenset({"arbitrated_action"})))
    book.require_composed()

    return HardenedRoboticsStack(
        pipeline=pipeline,
        vla_gate=vla_gate,
        reachability=reachability,
        predictive_reviewer=reviewer,
        notes=notes,
        contracts=book.to_dict(),
    )
