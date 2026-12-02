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

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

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
        foothold_projector: Optional[Any] = None,
        dexterous_cbf: Optional[Any] = None,
        loco_manip_cbf: Optional[Any] = None,
        nominal_mass_kg: float = 15.0,
        z_com: float = 0.35,
        foot_half_size: Tuple[float, float] = (0.04, 0.04),
    ) -> None:
        self.morphology = str(morphology)
        self.ril = ril
        self.payload_sysid = payload_sysid or PhysicalPayloadIdentifier()
        self.balance_cbf = balance_cbf
        self.bimanual_cbf = bimanual_cbf
        self.passivity_tank = passivity_tank or EnergyTankPassivityFilter()
        self.foothold_projector = foothold_projector
        self.dexterous_cbf = dexterous_cbf
        self.loco_manip_cbf = loco_manip_cbf
        self.nominal_mass_kg = max(1e-3, float(nominal_mass_kg))
        self.z_com = max(0.1, float(z_com))
        self.foot_half_size = foot_half_size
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
            nominal_mass_kg=15.0,
            z_com=z_com,
            foot_half_size=(0.03, 0.03),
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
            nominal_mass_kg=35.0,
            z_com=z_com,
            foot_half_size=(0.08, 0.04),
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
            nominal_mass_kg=8.0,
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
        active_feet: Optional[Sequence[Sequence[float]]] = None,
        swing_foot_target_xy: Optional[Sequence[float]] = None,
        tactile_cmd: Optional[Mapping[str, Any]] = None,
        arm_q: Optional[Sequence[float]] = None,
        arm_v: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Run unified RIL + closed-loop payload/contact/balance CBF + bimanual + dexterous + passivity."""
        verdict = self.ril.review(
            [plan_step],
            state_observed_at_s=state_observed_at_s,
            confidence=confidence,
            now_s=now_s,
        )
        mass_ratio = self.nominal_mass_kg / (self.nominal_mass_kg + max(0.0, self.estimated_payload_mass_kg))
        out: Dict[str, Any] = {
            "morphology": self.morphology,
            "admitted": verdict.admitted,
            "ril_action": verdict.action,
            "ril_reason": verdict.reason,
            "estimated_payload_mass_kg": round(self.estimated_payload_mass_kg, 4),
            "payload_accel_scale": round(mass_ratio, 4),
            "safe_zmp": None,
            "safe_wrenches": None,
            "safe_foothold": None,
            "safe_hand_tau": None,
            "arm_balance_halfspaces": None,
            "passivity_certified": None,
            "tank_energy": self.passivity_tank.tank_energy,
        }
        if not verdict.admitted:
            return out

        # R7: dynamically update support polygon when swing/stance foot contacts change
        if active_feet is not None and len(active_feet) >= 1 and self.balance_cbf is not None:
            pts = [tuple(float(v) for v in fp[:2]) for fp in active_feet]
            self.balance_cbf = SupportPolygonBalanceCBF.from_feet(
                pts,
                foot_half_size=self.foot_half_size,
                z_com=self.z_com,
                state_mode="lipm_2d",
                conformal_margin=max(0.0, 0.02 * (1.0 - mass_ratio)),
            )

        if self.foothold_projector is not None and swing_foot_target_xy is not None:
            out["safe_foothold"] = self.foothold_projector.project(swing_foot_target_xy)

        if self.loco_manip_cbf is not None and arm_q is not None and arm_v is not None:
            A_arm, b_arm = self.loco_manip_cbf.arm_balance_halfspaces(arm_q, arm_v)
            out["arm_balance_halfspaces"] = {"A": A_arm.tolist(), "b": b_arm.tolist()}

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
            # Adjust bimanual internal squeeze/crush budget when payload mass changes
            payload_gravity_n = max(0.0, self.estimated_payload_mass_kg) * 9.81
            eff_w1 = w_arr[:6].copy()
            eff_w2 = w_arr[6:12].copy()
            eff_w1[2] += 0.5 * payload_gravity_n
            eff_w2[2] += 0.5 * payload_gravity_n
            w_res = self.bimanual_cbf.filter_wrenches(eff_w1, eff_w2)
            safe_w = w_res.get("w_safe") if w_res.get("w_safe") is not None else w_res.get("w_filtered")
            out["safe_wrenches"] = [float(v) for v in safe_w] if safe_w is not None else None
            out["grasp_verified"] = bool(w_res.get("verified_safe", w_res.get("feasible", True)))

        if self.dexterous_cbf is not None and tactile_cmd is not None:
            t_res = self.dexterous_cbf.step_tactile_and_thermal(
                tactile_cmd["tau_nom"],
                tactile_cmd["f_normal"],
                tactile_cmd["f_tan"],
                dt=float(tactile_cmd.get("dt", 0.002)),
            )
            out["safe_hand_tau"] = t_res["tau_safe"]
            out["tactile_thermal_derated"] = bool(t_res.get("thermal_derated", False))

        if impedance_cmd is not None:
            # Payload-aware stiffness scaling prevents heavy payloads from saturating passive tank
            kp_arr = np.asarray(impedance_cmd["K_p"], dtype=np.float64) * max(0.4, mass_ratio)
            kp_s, kd_s, wrench_s, tank_e, _gamma, certified = self.passivity_tank.filter(
                impedance_cmd["x"],
                impedance_cmd["dx"],
                kp_arr,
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
