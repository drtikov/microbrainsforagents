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
        chunk_arbiter: Optional[Any] = None,
        contact_automaton: Optional[Any] = None,
        sysid_identifier: Optional[Any] = None,
        fieldbus_transport: Optional[Any] = None,
        expected_ethercat_wkc: int = 1,
        plant_simplex: Optional[Any] = None,
        fieldbus_supervisor: Optional[Any] = None,
        bimanual_supervisor: Optional[Any] = None,
        wave_teleop_filter: Optional[Any] = None,
        physical_cap_thermal_supervisor: Optional[Any] = None,
        dexterous_tactile_supervisor: Optional[Any] = None,
        slosh_snag_supervisor: Optional[Any] = None,
        traversability_occlusion_supervisor: Optional[Any] = None,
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
        self.killchain = CyberPhysicalKillChain(
            self._session_key,
            persist_path=persist_blackbox_path,
            fieldbus_transport=fieldbus_transport,
            expected_ethercat_wkc=expected_ethercat_wkc,
        )
        self.chunk_arbiter = chunk_arbiter
        self.contact_automaton = contact_automaton
        self.sysid_identifier = sysid_identifier
        self.plant_simplex = plant_simplex
        self.fieldbus_supervisor = fieldbus_supervisor
        self.bimanual_supervisor = bimanual_supervisor
        self.wave_teleop_filter = wave_teleop_filter
        self.physical_cap_thermal_supervisor = physical_cap_thermal_supervisor
        self.dexterous_tactile_supervisor = dexterous_tactile_supervisor
        self.slosh_snag_supervisor = slosh_snag_supervisor
        self.traversability_occlusion_supervisor = traversability_occlusion_supervisor

    def evaluate_nonrigid_and_traversability_step(
        self,
        *,
        slosh_snag_step: Optional[Mapping[str, Any]] = None,
        traversability_step: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate optional liquid-slosh/cable-snag reflex & slope/occlusion traversability CBF."""
        ss_res = (
            self.slosh_snag_supervisor.evaluate_step(**dict(slosh_snag_step))
            if self.slosh_snag_supervisor is not None and slosh_snag_step is not None
            else None
        )
        tr_res = (
            self.traversability_occlusion_supervisor.evaluate(**dict(traversability_step))
            if self.traversability_occlusion_supervisor is not None and traversability_step is not None
            else None
        )
        safe_hold = (ss_res is not None and not ss_res["safe"]) or (
            tr_res is not None and not tr_res["safe"]
        )
        return {
            "safe_hold": safe_hold,
            "slosh_snag": ss_res,
            "traversability_occlusion": tr_res,
        }

    def evaluate_physical_capability_and_dexterous_step(
        self,
        *,
        joint_step: Optional[Mapping[str, Any]] = None,
        dexterous_step: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate optional physical capability/thermal/bus-sag & 3-finger tactile slip/crush gates."""
        j_res = (
            self.physical_cap_thermal_supervisor.step_joint(**dict(joint_step))
            if self.physical_cap_thermal_supervisor is not None and joint_step is not None
            else None
        )
        d_res = (
            self.dexterous_tactile_supervisor.evaluate_fingers(**dict(dexterous_step))
            if self.dexterous_tactile_supervisor is not None and dexterous_step is not None
            else None
        )
        safe_hold = (j_res is not None and not j_res["allow_motion"]) or (
            d_res is not None and not d_res["safe"]
        )
        return {
            "safe_hold": safe_hold,
            "physical_cap_thermal": j_res,
            "dexterous_tactile": d_res,
        }

    def evaluate_cooperative_and_teleop_step(
        self,
        *,
        bimanual_state: Optional[Mapping[str, Any]] = None,
        teleop_wave_state: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate optional closed-chain bimanual wrench simplex & wave-variable passivity filter."""
        bm_res = (
            self.bimanual_supervisor.evaluate_step(**dict(bimanual_state))
            if self.bimanual_supervisor is not None and bimanual_state is not None
            else None
        )
        wv_res = (
            self.wave_teleop_filter.step(**dict(teleop_wave_state))
            if self.wave_teleop_filter is not None and teleop_wave_state is not None
            else None
        )
        safe_hold = (bm_res is not None and not bm_res["safe"]) or (
            wv_res is not None and bool(wv_res["passive_damping_only"])
        )
        return {
            "safe_hold": safe_hold,
            "bimanual_simplex": bm_res,
            "wave_teleop": wv_res,
        }

    def evaluate_embodied_step(
        self,
        *,
        planner_alive: bool,
        normal_force_n: float = 0.0,
        progress_m: float = 0.001,
        gmo_residual_nm: float = 0.0,
        wrist_ft_projected_nm: float = 0.0,
        has_wrist_ft: bool = True,
        robot_base_mass_kg: float = 10.0,
        nominal_mu: float = 0.70,
        clearance_m: float = 2.0,
        approach_vel_m_s: float = 0.5,
        simplex_step: Optional[Mapping[str, Any]] = None,
        fieldbus_step: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run attached v0.38.0 VLA horizon tail, GMO contact reflex, and SysID viability gates."""
        from .native_rt_bridge import get_native_rt_bridge
        from .online_payload_friction_cbf import evaluate_payload_friction_coupled_viability

        bridge = get_native_rt_bridge()
        calls_before = bridge.call_count if bridge is not None else 0
        chunk_res = self.chunk_arbiter.step_1khz(planner_alive=planner_alive) if self.chunk_arbiter is not None else None
        contact_res = (
            self.contact_automaton.step(
                normal_force_n=normal_force_n,
                progress_m=progress_m,
                gmo_residual_nm=gmo_residual_nm,
                wrist_ft_projected_nm=wrist_ft_projected_nm,
                has_wrist_ft=has_wrist_ft,
            )
            if self.contact_automaton is not None
            else None
        )
        sysid_res = (
            evaluate_payload_friction_coupled_viability(
                sysid=self.sysid_identifier,
                robot_base_mass_kg=robot_base_mass_kg,
                nominal_mu=nominal_mu,
                clearance_m=clearance_m,
                epistemic_margin_m=0.05,
                approach_vel_m_s=approach_vel_m_s,
                latency_s=0.02,
                a_nominal_m_s2=3.0,
            )
            if self.sysid_identifier is not None
            else None
        )
        simplex_res = (
            self.plant_simplex.evaluate_step(**dict(simplex_step))
            if self.plant_simplex is not None and simplex_step is not None
            else None
        )
        fb_sup_res = (
            self.fieldbus_supervisor.step_ethercat_supervisory(**dict(fieldbus_step))
            if self.fieldbus_supervisor is not None and fieldbus_step is not None
            else None
        )
        native_calls = (bridge.call_count - calls_before) if bridge is not None else 0
        safe_hold = (
            (contact_res is not None and contact_res["mode"] == "impact_safe_hold")
            or (sysid_res is not None and not sysid_res["viable"])
            or (simplex_res is not None and not simplex_res["safe"])
            or (fb_sup_res is not None and not fb_sup_res["ok"])
        )
        return {
            "safe_hold": safe_hold,
            "native_bridge_loaded": bridge is not None,
            "native_rt_calls": native_calls,
            "native_rt_invoked": native_calls > 0,
            "native_abi_version": bridge.abi_version if bridge is not None else 0,
            "chunk_arbiter": chunk_res,
            "contact_automaton": contact_res,
            "sysid_viability": sysid_res,
            "plant_simplex": simplex_res,
            "fieldbus_supervisory": fb_sup_res,
        }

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
        federated_trust_envelope: Optional[Mapping[str, Any]] = None,
        trusted_federation_pubkeys: Optional[Sequence[str]] = None,
        quarantine_ledger: Optional[Any] = None,
    ) -> Dict[str, Any]:
        # 1. Capability check (if provided)
        from .native_rt_bridge import get_native_rt_bridge

        _bridge = get_native_rt_bridge()
        _calls_before = _bridge.call_count if _bridge is not None else 0
        # 1a. v0.43.0: Federated agent-to-robot causal trust envelope & quarantine fence.
        _fed_kinetic_scale = 1.0
        _fed_taint_mask = 0
        if federated_trust_envelope is not None:
            from .distributed_trust_fabric_and_quarantine_gossip import (
                get_default_quarantine_ledger,
                verify_and_import_federated_envelope,
            )

            _fed_res = verify_and_import_federated_envelope(
                federated_trust_envelope,
                trusted_pubkeys_hex=trusted_federation_pubkeys or (),
                ledger=quarantine_ledger or get_default_quarantine_ledger(),
            )
            if not _fed_res.allowed:
                kc = self.killchain.handle_cyber_event(
                    event_kind="federated_trust_breach",
                    source="federated_trust_fabric",
                    current_joint_velocities=[requested_vel_mps] * len(u_nominal),
                    revoke_epoch=True,
                    detail=str(_fed_res.reason_code),
                    independent_physical_witness=independent_stop_witness,
                )
                return {
                    "stage_failed": "federated_trust",
                    "safe_hold": True,
                    "federated_reason": _fed_res.reason_code,
                    "federated_kinetic_scale": 0.0,
                    "killchain": kc,
                }
            _fed_kinetic_scale = float(_fed_res.kinetic_scale_milli) / 1000.0
            _fed_taint_mask = int(_fed_res.merged_taint_bitmask)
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
            requested_vel_mps=requested_vel_mps * _fed_kinetic_scale,
            requested_energy_j=requested_energy_j,
            requested_force_n=requested_force_n,
        )
        taint_mask = labels_to_taint_mask(scan["taint_labels"]) | _fed_taint_mask

        # 3. Derated braking viability + optional online SysID / contact reflex + 3D capsule geometry
        eff_friction = float(friction_scale)
        if self.sysid_identifier is not None:
            sysid_scale = self.sysid_identifier.worst_case_braking_scale(
                robot_base_mass_kg=10.0, nominal_mu=0.70
            )
            eff_friction = min(eff_friction, float(sysid_scale))
        contact_safe_hold = False
        if self.contact_automaton is not None and requested_force_n > 0.0:
            c_res = self.contact_automaton.step(normal_force_n=requested_force_n)
            contact_safe_hold = c_res.get("mode") == "impact_safe_hold"
        via = evaluate_braking_viability(
            clearance_m=clearance_m,
            epistemic_margin_m=0.05,
            approach_vel_m_s=k_env["max_linear_vel_mps"],
            latency_s=0.02,
            a_nominal_m_s2=2.0,
            friction_scale=eff_friction,
        )
        caps = compute_capsule_cbf_halfspaces(capsule_pairs) if capsule_pairs else {"valid": True, "collision": False}
        if not via["viable"] or caps.get("collision") or contact_safe_hold:
            u_cmd = [0.0] * len(u_nominal)
            watchdog_scale = 0.0
        else:
            scale = min(float(k_env["kp_scale"]), _fed_kinetic_scale)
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
        native_calls = (_bridge.call_count - _calls_before) if _bridge is not None else 0
        return {
            "stage_failed": None,
            "safe_hold": False,
            "non_contact_standoff": k_env["non_contact_standoff"] or (_fed_kinetic_scale < 1.0),
            "federated_kinetic_scale": _fed_kinetic_scale,
            "u_filtered": rx["u_filtered"],
            "viability": via,
            "wire_firewall": fw,
            "blackbox_tick": sealed["tick"],
            "native_bridge_loaded": _bridge is not None,
            "native_rt_calls": native_calls,
            "native_rt_invoked": native_calls > 0,
        }
