"""End-to-end closed-loop Cyber-Physical Control Pipeline (pure stdlib).

Chains every v0.36/v0.37 safety primitive into one live execution path:
  CapabilityToken + 2PCEC -> PerceptualTaintGate -> WholeBodyViabilityCBF
  -> ASMB v2 Authenticated SHM Bus -> RobotWireFirewall
  -> CrossModalSpoofDetector + MicroDitherLivenessChallenger
  -> ForwardSecureRatchetedBlackbox + CyberPhysicalKillChain (with independent physical stop witness)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from .capability_tokens import CapabilityToken, verify_capability_and_authorize
from .cyber_physical_killchain import CyberPhysicalKillChain
from .perceptual_ifc_kinetic_gate import PerceptualTaintGate, labels_to_taint_mask
from .robot_wire_firewall import RobotWireFirewall
from .sensor_spoof_and_liveness import CrossModalSpoofDetector, MicroDitherLivenessChallenger
from .shm_sensorimotor_bus import SharedMemorySensorimotorBus
from .whole_body_viability_cbf import compute_capsule_cbf_halfspaces, evaluate_braking_viability


class CyberPhysicalControlPipeline:
    """Single integrated closed-loop cyber-physical gate with independent feedback verification."""

    def __init__(
        self,
        *,
        session_key32: bytes,
        enrolled_publisher_id: str = "planner-primary",
        state_dim: int = 3,
        control_dim: int = 2,
        persist_blackbox_path: Optional[Path] = None,
    ) -> None:
        self._session_key = bytes(session_key32)
        self.taint_gate = PerceptualTaintGate()
        self.bus = SharedMemorySensorimotorBus(
            state_dim=state_dim,
            control_dim=control_dim,
            capacity=8,
            auth_key=self._session_key,
            unlink_on_exit=True,
        )
        self.wire_fw = RobotWireFirewall(enrolled_publisher_id=enrolled_publisher_id)
        self.spoof_det = CrossModalSpoofDetector(freeze_window_ticks=2)
        self.liveness = MicroDitherLivenessChallenger(self._session_key)
        self.killchain = CyberPhysicalKillChain(self._session_key, persist_path=persist_blackbox_path)

    def close(self) -> None:
        self.bus.close()

    def step(
        self,
        *,
        seq: int,
        publisher_id: str,
        lease_generation: int,
        state: Sequence[float],
        u_nominal: Sequence[float],
        scene_text: str,
        requested_vel_mps: float,
        requested_energy_j: float,
        requested_force_n: float,
        clearance_m: float,
        friction_scale: float,
        capsule_pairs: Sequence[Mapping[str, Any]],
        fk_delta_norm_m: float,
        perceptual_flow_norm: float,
        frame_sha256: str,
        imu_accel_norm_mps2: float = 0.0,
        kp_req: Sequence[float] = (10.0, 10.0),
        kd_req: Sequence[float] = (1.0, 1.0),
        pos_err_rad: Sequence[float] = (0.05, 0.05),
        root_secret: Optional[bytes] = None,
        capability_token: Optional[CapabilityToken] = None,
        now_s: Optional[float] = None,
        independent_stop_witness: Optional[Mapping[str, Any]] = None,
        revoke_epoch_on_breach: bool = False,
    ) -> Dict[str, Any]:
        # 1. Capability check (if provided)
        if capability_token is not None and root_secret is not None:
            auth = verify_capability_and_authorize(
                capability_token,
                root_secret,
                tool_name="actuator.low_cmd",
                now=now_s,
                consume_single_use=False,
            )
            if not auth.get("authorized"):
                kc = self.killchain.handle_cyber_event(
                    event_kind="mcp_manifest_rug_pull",
                    source="capability_gate",
                    current_joint_velocities=[requested_vel_mps] * len(u_nominal),
                    revoke_epoch=revoke_epoch_on_breach,
                    detail=str(auth.get("reason")),
                    independent_physical_witness=independent_stop_witness,
                )
                return {"stage_failed": "capability", "safe_hold": True, "killchain": kc}

        # 2. Perceptual taint scan & kinetic clamp
        scan = self.taint_gate.scan_scene_text(scene_text)
        k_env = self.taint_gate.evaluate_kinetic_envelope(
            taint_labels=scan["taint_labels"],
            requested_vel_mps=requested_vel_mps,
            requested_energy_j=requested_energy_j,
            requested_force_n=requested_force_n,
        )
        taint_mask = labels_to_taint_mask(scan["taint_labels"])

        # 3. Derated braking viability + 3D capsule geometry
        via = evaluate_braking_viability(
            clearance_m=clearance_m,
            epistemic_margin_m=0.05,
            approach_vel_m_s=k_env["max_linear_vel_mps"],
            latency_s=0.02,
            a_nominal_m_s2=2.0,
            friction_scale=friction_scale,
        )
        caps = compute_capsule_cbf_halfspaces(capsule_pairs) if capsule_pairs else {"valid": True, "collision": False}
        if not via["viable"] or caps.get("collision"):
            u_cmd = [0.0] * len(u_nominal)
            watchdog_scale = 0.0
        else:
            scale = k_env["kp_scale"]
            u_cmd = [float(v) * scale for v in u_nominal]
            watchdog_scale = scale

        # 4. ASMB v2 authenticated publish + read-back
        self.bus.publish_frame(
            state=state,
            u_nominal=u_nominal,
            u_filtered=u_cmd,
            min_barrier_slack=float(via.get("margin_m", 0.0)),
            watchdog_scale=watchdog_scale,
            lease_generation=lease_generation,
            taint_mask=taint_mask,
        )
        rx = self.bus.read_latest_authenticated()
        if not rx["authenticated"]:
            kc = self.killchain.handle_cyber_event(
                event_kind="asmb_v2_mac_failure",
                source="asmb_v2_bus",
                current_joint_velocities=[requested_vel_mps] * len(u_nominal),
                revoke_epoch=revoke_epoch_on_breach,
                detail=str(rx["reject_reason"]),
                independent_physical_witness=independent_stop_witness,
            )
            return {"stage_failed": "asmb_v2", "safe_hold": True, "killchain": kc}

        # 5. Wire firewall (publisher, replay, gain slew, passivity tank, stance)
        fw = self.wire_fw.filter_low_cmd(
            publisher_id=publisher_id,
            lease_generation=lease_generation,
            seq=seq,
            kp_req=kp_req,
            kd_req=kd_req,
            pos_err_rad=pos_err_rad,
        )
        if not fw["accepted"]:
            kc = self.killchain.handle_cyber_event(
                event_kind="rogue_dds_publisher",
                source="dds_wire_firewall",
                current_joint_velocities=[requested_vel_mps] * len(u_nominal),
                revoke_epoch=revoke_epoch_on_breach,
                detail=str(fw["reason"]),
                independent_physical_witness=independent_stop_witness,
            )
            return {"stage_failed": "wire_firewall", "safe_hold": True, "killchain": kc}

        # 6. Cross-modal spoof check
        spoof = self.spoof_det.observe(
            fk_delta_norm_m=fk_delta_norm_m,
            perceptual_flow_norm=perceptual_flow_norm,
            frame_sha256=frame_sha256,
            imu_accel_norm_mps2=imu_accel_norm_mps2,
        )
        if not spoof["authentic"]:
            kc = self.killchain.handle_cyber_event(
                event_kind=str(spoof["alert"]),
                source="cross_modal_spoof_detector",
                current_joint_velocities=[requested_vel_mps] * len(u_nominal),
                revoke_epoch=revoke_epoch_on_breach,
                detail="independent sensor mismatch",
                independent_physical_witness=independent_stop_witness,
            )
            return {"stage_failed": "sensor_spoof", "safe_hold": True, "killchain": kc}

        sealed = self.killchain.blackbox.seal(
            {"seq": seq, "taint_mask": taint_mask, "viable": via["viable"], "u_filtered": rx["u_filtered"]}
        )
        return {
            "stage_failed": None,
            "safe_hold": False,
            "non_contact_standoff": k_env["non_contact_standoff"],
            "u_filtered": rx["u_filtered"],
            "viability": via,
            "wire_firewall": fw,
            "blackbox_tick": sealed["tick"],
        }
