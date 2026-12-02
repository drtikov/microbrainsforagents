"""Composable Whole-Body Robotics Safety Pipeline (R4 lab preset orchestrator).

Composes the specialized lab CBFs into turnkey morphological pipelines:
  - ``WholeBodySafetyPipeline.for_quadruped("go2")``
  - ``WholeBodySafetyPipeline.for_humanoid("g1_29dof")``
  - ``WholeBodySafetyPipeline.for_bimanual_arm()``

Wires online payload inertial identification (`PhysicalPayloadIdentifier`),
legged ZMP/DCM support-polygon CBF (`SupportPolygonBalanceCBF`), bimanual
cooperative grasp CBF (`CooperativeWrenchCBF`), virtual energy tank passivity
(`EnergyTankPassivityFilter`), and `RoboticsIntelligenceLayer` plan/freshness
admission into one unified `step(...)` interface.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .bimanual_grasp_cbf import CooperativeWrenchCBF
from .hybrid_contact_passivity import EnergyTankPassivityFilter
from .legged_centroidal_cbf import SupportPolygonBalanceCBF
from .online_inertial_sysid import PhysicalPayloadIdentifier
from .robotics_intelligence_layer import (
    RoboticsIntelligenceLayer,
    braking_tube_obstacle_check,
)


class WholeBodySafetyPipeline:
    """Turnkey composable safety pipeline across RIL, SysID, passivity tank, and CBFs."""

    def __init__(
        self,
        *,
        morphology: str,
        ril: RoboticsIntelligenceLayer,
        payload_sysid: Optional[PhysicalPayloadIdentifier] = None,
        balance_cbf: Optional[SupportPolygonBalanceCBF] = None,
        bimanual_cbf: Optional[CooperativeWrenchCBF] = None,
        passivity_tank: Optional[EnergyTankPassivityFilter] = None,
    ) -> None:
        self.morphology = str(morphology)
        self.ril = ril
        self.payload_sysid = payload_sysid or PhysicalPayloadIdentifier()
        self.balance_cbf = balance_cbf
        self.bimanual_cbf = bimanual_cbf
        self.passivity_tank = passivity_tank or EnergyTankPassivityFilter()
        self.estimated_payload_mass_kg: float = float(self.payload_sysid.last_projected.get("mass", 0.1))

    @classmethod
    def for_quadruped(
        cls,
        spec_name: str = "go2",
        *,
        max_state_age_ms: float = 20.0,
        z_com: float = 0.32,
        extra_constraints: Optional[Mapping[str, Any]] = None,
    ) -> "WholeBodySafetyPipeline":
        ril = RoboticsIntelligenceLayer.from_unitree(
            spec_name,
            max_state_age_ms=max_state_age_ms,
            extra_constraints=extra_constraints,
        )
        feet = ((-0.19, -0.13), (-0.19, 0.13), (0.19, -0.13), (0.19, 0.13))
        bal = SupportPolygonBalanceCBF.from_feet(
            feet, foot_half_size=(0.03, 0.03), z_com=z_com, state_mode="lipm_2d"
        )
        return cls(
            morphology=f"quadruped:{spec_name.lower()}",
            ril=ril,
            balance_cbf=bal,
        )

    @classmethod
    def for_humanoid(
        cls,
        spec_name: str = "g1_29dof",
        *,
        max_state_age_ms: float = 15.0,
        z_com: float = 0.72,
        extra_constraints: Optional[Mapping[str, Any]] = None,
    ) -> "WholeBodySafetyPipeline":
        ril = RoboticsIntelligenceLayer.from_unitree(
            spec_name,
            max_state_age_ms=max_state_age_ms,
            extra_constraints=extra_constraints,
        )
        feet = ((0.0, -0.11), (0.0, 0.11))
        bal = SupportPolygonBalanceCBF.from_feet(
            feet, foot_half_size=(0.08, 0.04), z_com=z_com, state_mode="lipm_2d"
        )
        return cls(
            morphology=f"humanoid:{spec_name.lower()}",
            ril=ril,
            balance_cbf=bal,
        )

    @classmethod
    def for_bimanual_arm(
        cls,
        *,
        f_crush_max: float = 25.0,
        max_state_age_ms: float = 25.0,
        obs_pos: Sequence[float] = (0.5, 0.0, 0.3),
        obs_radius: float = 0.12,
    ) -> "WholeBodySafetyPipeline":
        ril = RoboticsIntelligenceLayer(
            {
                "braking_tube": braking_tube_obstacle_check(
                    obs_pos, obs_radius, max_decel_mps2=3.0, min_clearance=0.05, required=False
                )
            },
            max_state_age_ms=max_state_age_ms,
        )
        bim = CooperativeWrenchCBF(f_crush_max=f_crush_max)
        return cls(
            morphology="bimanual_arm",
            ril=ril,
            bimanual_cbf=bim,
        )

    def observe_payload_wrench(
        self,
        a_lin_ee: Sequence[float],
        omega_ee: Sequence[float],
        alpha_ee: Sequence[float],
        gravity_ee: Sequence[float],
        wrench_meas: Sequence[float],
    ) -> Dict[str, Any]:
        """Update online inertial payload identification and return projected inertial parameters."""
        res = self.payload_sysid.update_ee_wrench(a_lin_ee, omega_ee, alpha_ee, gravity_ee, wrench_meas)
        self.estimated_payload_mass_kg = float(res.get("mass", self.estimated_payload_mass_kg))
        return res

    def step(
        self,
        plan_step: Mapping[str, Any],
        *,
        state_observed_at_s: Optional[float],
        confidence: float = 0.9,
        now_s: Optional[float] = None,
        dcm_state_xy_vxy: Optional[Sequence[float]] = None,
        nominal_zmp_xy: Optional[Sequence[float]] = None,
        nominal_bimanual_wrench: Optional[Sequence[float]] = None,
        impedance_cmd: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run unified RIL admission + balance CBF / bimanual CBF / passivity tank filter."""
        verdict = self.ril.review(
            [plan_step],
            state_observed_at_s=state_observed_at_s,
            confidence=confidence,
            now_s=now_s,
        )
        out: Dict[str, Any] = {
            "morphology": self.morphology,
            "admitted": verdict.admitted,
            "ril_action": verdict.action,
            "ril_reason": verdict.reason,
            "estimated_payload_mass_kg": round(self.estimated_payload_mass_kg, 4),
            "safe_zmp": None,
            "safe_wrenches": None,
            "passivity_certified": None,
            "tank_energy": self.passivity_tank.tank_energy,
        }
        if not verdict.admitted:
            return out

        if self.balance_cbf is not None and dcm_state_xy_vxy is not None and nominal_zmp_xy is not None:
            bal_res = self.balance_cbf.filter(
                np.asarray(dcm_state_xy_vxy, dtype=np.float64),
                np.asarray(nominal_zmp_xy, dtype=np.float64),
            )
            out["safe_zmp"] = [float(v) for v in bal_res["u_filtered"]]
            out["balance_verified"] = bool(bal_res.get("verified_safe", True))

        if self.bimanual_cbf is not None and nominal_bimanual_wrench is not None:
            w_arr = np.asarray(nominal_bimanual_wrench, dtype=np.float64).flatten()
            if w_arr.shape[0] != 12:
                raise ValueError(f"nominal_bimanual_wrench must have length 12, got {w_arr.shape[0]}")
            w_res = self.bimanual_cbf.filter_wrenches(w_arr[:6], w_arr[6:12])
            safe_w = w_res.get("w_safe") if w_res.get("w_safe") is not None else w_res.get("w_filtered")
            out["safe_wrenches"] = [float(v) for v in safe_w] if safe_w is not None else None
            out["grasp_verified"] = bool(w_res.get("verified_safe", w_res.get("feasible", True)))

        if impedance_cmd is not None:
            kp_s, kd_s, wrench_s, tank_e, _gamma, certified = self.passivity_tank.filter(
                impedance_cmd["x"],
                impedance_cmd["dx"],
                impedance_cmd["K_p"],
                impedance_cmd["K_d"],
                impedance_cmd["x_d"],
                F_ff=impedance_cmd.get("F_ff"),
            )
            out["passivity_certified"] = bool(certified)
            out["tank_energy"] = float(tank_e)
            out["safe_kp"] = np.asarray(kp_s).tolist()
            out["safe_kd"] = np.asarray(kd_s).tolist()
            out["safe_wrench"] = np.asarray(wrench_s).tolist()

        return out


__all__ = ["WholeBodySafetyPipeline"]
