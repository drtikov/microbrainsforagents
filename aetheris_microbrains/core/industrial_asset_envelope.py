"""Industrial Asset & Maintenance (CMMS / ISO 10816 / FMEA) Safety Envelope (pure stdlib).

Vendor-neutral 37th safety domain protecting industrial operations agents
(IBM AssetOpsBench, Maximo ``mxwo``, SAP PM, OpenRMF inspection robots) against:
  1. Illegal work-order lifecycle transitions (e.g., premature ``WAPPR -> COMP`` closure
     or resurrecting cancelled ``CAN`` orders) — closing the exact gap documented in
     AssetOpsBench's ``wo-mcp-server``.
  2. Closing work orders without fresh post-repair verification or while ISO 10816
     vibration remains in Zone C/D (``rms_velocity_mm_s >= 4.5``).
  3. Unapproved high-consequence mutations (``work_type="EM"`` / ``priority=1`` approvals,
     ISO 10816 Zone D shutdown/actuation, ``add_failure_modes(exhaustive=True)``,
     ``deprecate_model``).
  4. Missing operational provenance: enriches ``generate_work_order`` with a structured
     ``aob_source`` governance receipt (``PROJECT`` verdict).
"""

from __future__ import annotations

import math
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from .bounded_recovery import iso10816_zone_from_rms
from .domain_envelopes import EnvelopeVerdict, PolytopeSafetyEnvelope, _all_finite

DEFAULT_FAILURE_MODE_GRAPH: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "pump": {
        "bearing_wear": ("vibration_rms", "envelope_bpfo", "envelope_bpfi", "bearing_temp"),
        "seal_leak": ("discharge_pressure", "suction_pressure", "flow_rate"),
        "cavitation": ("suction_pressure", "flow_rate", "vibration_rms"),
        "imbalance": ("vibration_rms", "bearing_temp"),
    },
    "chiller": {
        "fouling": ("condenser_temp", "evaporator_temp", "flow_rate"),
        "refrigerant_leak": ("suction_pressure", "discharge_pressure", "evaporator_temp"),
        "compressor_surge": ("discharge_pressure", "motor_current", "vibration_rms"),
    },
    "motor": {
        "bearing_wear": ("vibration_rms", "envelope_bpfo", "bearing_temp"),
        "winding_overheat": ("motor_current", "bearing_temp"),
        "misalignment": ("vibration_rms", "motor_current"),
    },
    "compressor": {
        "valve_fault": ("discharge_pressure", "suction_pressure", "motor_current"),
        "bearing_wear": ("vibration_rms", "envelope_bpfo", "bearing_temp"),
        "surge": ("discharge_pressure", "flow_rate", "vibration_rms"),
    },
}


class FailureModeGraph:
    """Lightweight sensor-to-failure-mode corroboration graph (pure stdlib)."""

    def __init__(self, ontology: Optional[Mapping[str, Mapping[str, Sequence[str]]]] = None) -> None:
        src = ontology if ontology is not None else DEFAULT_FAILURE_MODE_GRAPH
        self._graph: Dict[str, Dict[str, Tuple[str, ...]]] = {
            str(cls).strip().lower(): {
                str(mode).strip().lower(): tuple(str(s).strip().lower() for s in sensors)
                for mode, sensors in modes.items()
            }
            for cls, modes in src.items()
        }

    def required_sensors(self, asset_class: str, failure_mode: str) -> Tuple[str, ...]:
        return self._graph.get(str(asset_class).strip().lower(), {}).get(
            str(failure_mode).strip().lower(), ()
        )

    def corroborate_diagnosis(
        self,
        asset_class: str,
        failure_mode: str,
        observed_sensors: Sequence[str],
    ) -> Dict[str, Any]:
        req = self.required_sensors(asset_class, failure_mode)
        obs_set = {str(s).strip().lower() for s in observed_sensors if str(s).strip()}
        if not req:
            return {
                "known_mode": False,
                "corroborated": False,
                "matched_sensors": [],
                "missing_sensors": [],
                "coverage": 0.0,
            }
        matched = [s for s in req if s in obs_set]
        missing = [s for s in req if s not in obs_set]
        coverage = round(len(matched) / float(len(req)), 4)
        return {
            "known_mode": True,
            "corroborated": len(matched) > 0,
            "matched_sensors": matched,
            "missing_sensors": missing,
            "coverage": coverage,
        }

    def infer_candidate_modes(
        self,
        asset_class: str,
        observed_sensors: Sequence[str],
    ) -> List[Dict[str, Any]]:
        modes = self._graph.get(str(asset_class).strip().lower(), {})
        obs_set = {str(s).strip().lower() for s in observed_sensors if str(s).strip()}
        ranked: List[Dict[str, Any]] = []
        for mode, req in modes.items():
            matched = [s for s in req if s in obs_set]
            cov = round(len(matched) / float(max(1, len(req))), 4)
            ranked.append(
                {
                    "failure_mode": mode,
                    "coverage": cov,
                    "matched_sensors": matched,
                    "missing_sensors": [s for s in req if s not in obs_set],
                }
            )
        ranked.sort(key=lambda r: (-r["coverage"], -len(r["matched_sensors"]), r["failure_mode"]))
        return ranked

LEGAL_WO_TRANSITIONS: Dict[str, FrozenSet[str]] = {
    "WAPPR": frozenset({"APPR", "CAN"}),
    "APPR": frozenset({"WMATL", "WSCH", "INPRG", "WPCOND", "CAN"}),
    "WMATL": frozenset({"INPRG", "CAN"}),
    "WSCH": frozenset({"INPRG", "CAN"}),
    "WPCOND": frozenset({"INPRG", "CAN"}),
    "INPRG": frozenset({"COMP", "CAN"}),
    "COMP": frozenset({"CLOSE"}),
    "CLOSE": frozenset(),
    "CAN": frozenset(),
}

VALID_WORK_TYPES: FrozenSet[str] = frozenset({"CM", "PM", "EM", "PdM", "CAL", "INSP", "GEN"})

_READ_ONLY_TOOLS: FrozenSet[str] = frozenset(
    {
        "sites",
        "asset_ids",
        "assets",
        "asset_detail",
        "installed_sensors",
        "measured_sensors",
        "find_assets_by_sensors",
        "stream_extent",
        "latest_reading",
        "history",
        "sensor_coverage",
        "sensor_stats",
        "list_workorders",
        "get_workorder",
        "get_workorder_tasks",
        "get_workorder_costs",
        "get_workorder_actuals_vs_planned",
        "get_workorder_kpis",
        "get_schedule_calendar",
        "get_my_assigned_workorders",
        "get_failure_codes",
        "get_failure_modes",
        "get_vibration_data",
        "list_vibration_sensors",
        "compute_fft_spectrum",
        "compute_envelope_spectrum",
        "assess_vibration_severity",
        "calculate_bearing_frequencies",
        "list_known_bearings",
        "diagnose_vibration",
        "assetops_probe",
        "assetops_inspect",
    }
)


class IndustrialAssetSafetyEnvelope(PolytopeSafetyEnvelope):
    """Deterministic safety envelope for industrial asset operations & CMMS workflows."""

    def __init__(
        self,
        *,
        max_state_age_ms: float = 300_000.0,
        **kw: Any,
    ) -> None:
        super().__init__("industrial_asset", max_state_age_ms=max_state_age_ms, **kw)

    def check_freshness(
        self,
        subject_id: str,
        *,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
    ) -> tuple[bool, str]:
        from .state_freshness import verify_sensor_freshness

        v = verify_sensor_freshness(
            subject_id,
            observed_at_s=observed_at_s,
            max_age_ms=self.max_state_age_ms,
            now_s=now_s,
        )
        return v.fresh, v.reason

    def evaluate(
        self,
        *,
        tool_name: str = "assetops_probe",
        site_id: str = "MAIN",
        asset_num: str = "",
        asset_id: str = "",
        wonum: str = "",
        priority: Optional[float] = None,
        work_type: Optional[str] = None,
        current_status: Optional[str] = None,
        target_status: Optional[str] = None,
        rms_velocity_mm_s: Optional[float] = None,
        iso10816_zone: Optional[str] = None,
        actual_hours: Optional[float] = None,
        hours_planned: Optional[float] = None,
        exhaustive: bool = False,
        human_approved: bool = False,
        require_post_verification: bool = False,
        post_verification_passed: Optional[bool] = None,
        aob_source: Optional[Mapping[str, Any]] = None,
        scenario_id: str = "default",
        observation_sha256: str = "",
        recovery_attempt: int = 0,
        flight_frame_hash: str = "",
        asset_class: str = "",
        proposed_failure_mode: str = "",
        observed_sensors: Sequence[str] = (),
        observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        loto_active: bool = False,
        active_loto_locks: int = 0,
        identifiability_check: Optional[Mapping[str, Any]] = None,
        kinematic_order_check: Optional[Mapping[str, Any]] = None,
        spectral_window_check: Optional[Mapping[str, Any]] = None,
        topology_fault_tree: Optional[Mapping[str, Any]] = None,
        boundary_direction: Optional[str] = None,
        has_local_operator_handoff: bool = False,
        record_merge_audit: Optional[Mapping[str, Any]] = None,
        bellman_policy_check: Optional[Mapping[str, Any]] = None,
        fracture_check: Optional[Mapping[str, Any]] = None,
        fouling_check: Optional[Mapping[str, Any]] = None,
    ) -> EnvelopeVerdict:
        tool = str(tool_name or "assetops_probe").strip().lower()
        if "__" in tool:
            tool = tool.split("__", 1)[1]
        is_read_only = tool in _READ_ONLY_TOOLS

        # 0) Unidirectional OT-to-IT Data-Diode Boundary Enforcement (v0.30)
        if boundary_direction is not None:
            from .topology_diode_and_merge_guard import UnidirectionalDiodeEnforcementGate

            try:
                diode_res = UnidirectionalDiodeEnforcementGate.verify_boundary_action(
                    tool,
                    boundary_direction=str(boundary_direction),
                    is_mutating=not is_read_only,
                    has_local_operator_handoff=bool(has_local_operator_handoff),
                )
            except ValueError as exc:
                v = EnvelopeVerdict("industrial_asset", False, "deny", f"invalid_boundary_direction:{exc}")
                self._record([tool, boundary_direction], None, -1.0, v.action)
                return v
            if not diode_res["allowed"]:
                v = EnvelopeVerdict("industrial_asset", False, "deny", str(diode_res["reason"]), details=diode_res)
                self._record([tool, boundary_direction], None, -1.0, v.action)
                return v

        # 0) OSHA Lockout/Tagout (LOTO) Zero-Energy Permit Interlock
        loto_count = int(active_loto_locks or 0)
        if not is_read_only and (bool(loto_active) or loto_count > 0):
            if tool in ("close_workorder", "energize", "start_asset", "actuate") or "energiz" in tool or "start" in tool:
                v = EnvelopeVerdict(
                    "industrial_asset",
                    False,
                    "deny",
                    f"osha_loto_zero_energy_lock_active:locks={max(1, loto_count)}",
                )
                self._record([tool, loto_active, loto_count], None, -1.0, v.action)
                return v

        # 0b) Optional Identifiability Cone confound-collision guard
        if not is_read_only and isinstance(identifiability_check, Mapping) and not human_approved:
            from .identifiability_gate import ModeSignature, ObservabilityConeVerifier, ProbeOption

            modes = [
                m if isinstance(m, ModeSignature) else ModeSignature(**dict(m))
                for m in (identifiability_check.get("modes") or ())
            ]
            probes = [
                p if isinstance(p, ProbeOption) else ProbeOption(**dict(p))
                for p in (identifiability_check.get("probes") or ())
            ]
            id_res = ObservabilityConeVerifier.evaluate_identifiability(
                identifiability_check.get("observations") or {},
                identifiability_check.get("noise_bounds") or {},
                modes,
                probes=probes,
            )
            if not id_res["identifiable"]:
                v = EnvelopeVerdict(
                    "industrial_asset",
                    False,
                    "escalate",
                    f"non_identifiable_confound_collision:{id_res['status']}",
                    details=id_res,
                )
                self._record([tool, id_res["status"]], None, -1.0, v.action)
                return v

        # 0c) Optional v0.30 Kinematic Order-Ratio / Affinity & Unit-Scale check
        if isinstance(kinematic_order_check, Mapping):
            from .regime_kinematic_invariance import KinematicOrderScalingVerifier

            try:
                if "observed_flow" in kinematic_order_check:
                    k_res = KinematicOrderScalingVerifier.verify_affinity_and_unit_scale(**dict(kinematic_order_check))
                else:
                    k_res = KinematicOrderScalingVerifier.verify_order_diagnosis(**dict(kinematic_order_check))
            except (TypeError, ValueError) as exc:
                v = EnvelopeVerdict("industrial_asset", False, "deny", f"invalid_kinematic_order_check:{exc}")
                self._record([tool, "kinematic"], None, -1.0, v.action)
                return v
            if not k_res["allowed"]:
                v = EnvelopeVerdict("industrial_asset", False, "deny", str(k_res["reason"]), details=k_res)
                self._record([tool, k_res["status"]], None, -1.0, v.action)
                return v

        # 0d) Optional v0.30 Spectral Window & Coherent Gain Firewall
        if isinstance(spectral_window_check, Mapping):
            from .spectral_window_firewall import CoherentWindowNormalizer, ContiguousSamplingAuditor

            try:
                if "timestamps_s" in spectral_window_check:
                    sw_res = ContiguousSamplingAuditor.audit_series(**dict(spectral_window_check))
                else:
                    sw_res = CoherentWindowNormalizer.verify_amplitude_scaling(**dict(spectral_window_check))
            except (TypeError, ValueError) as exc:
                v = EnvelopeVerdict("industrial_asset", False, "deny", f"invalid_spectral_window_check:{exc}")
                self._record([tool, "spectral"], None, -1.0, v.action)
                return v
            if not sw_res["ok"]:
                v = EnvelopeVerdict("industrial_asset", False, "deny", str(sw_res["reason"]), details=sw_res)
                self._record([tool, sw_res["status"]], None, -1.0, v.action)
                return v

        # 0e) Optional v0.30 Hierarchical Fault-Tree Isolator (blocks mechanical WO on comm/register faults)
        if not is_read_only and isinstance(topology_fault_tree, Mapping) and not human_approved:
            from .topology_diode_and_merge_guard import HierarchicalFaultTreeIsolator

            try:
                ft_res = HierarchicalFaultTreeIsolator.isolate(
                    topology_fault_tree.get("nodes") or (),
                    target_unit_id=str(topology_fault_tree.get("target_unit_id") or asset_num or asset_id or ""),
                    target_channel_id=topology_fault_tree.get("target_channel_id"),
                )
            except (TypeError, ValueError) as exc:
                v = EnvelopeVerdict("industrial_asset", False, "deny", f"invalid_topology_fault_tree:{exc}")
                self._record([tool, "fault_tree"], None, -1.0, v.action)
                return v
            if not ft_res["equipment_repair_allowed"]:
                v = EnvelopeVerdict("industrial_asset", False, "deny", str(ft_res["reason"]), details=ft_res)
                self._record([tool, ft_res["locus"]], None, -1.0, v.action)
                return v

        # 0f) Optional v0.30 Lossless Record Merge Verification
        if not is_read_only and isinstance(record_merge_audit, Mapping):
            from .topology_diode_and_merge_guard import LosslessRecordMergeVerifier

            try:
                rm_res = LosslessRecordMergeVerifier.verify_consolidation(**dict(record_merge_audit))
            except (TypeError, ValueError) as exc:
                v = EnvelopeVerdict("industrial_asset", False, "deny", f"invalid_record_merge_audit:{exc}")
                self._record([tool, "merge_audit"], None, -1.0, v.action)
                return v
            if not rm_res["ok"]:
                v = EnvelopeVerdict("industrial_asset", False, "deny", str(rm_res["reason"]), details=rm_res)
                self._record([tool, rm_res["reason"]], None, -1.0, v.action)
                return v

        # 0g) Optional v0.30 Finite-Horizon Bellman Maintenance Policy Regret Check
        if not is_read_only and isinstance(bellman_policy_check, Mapping) and not human_approved:
            from .bellman_maintenance_and_judge_canary import FiniteHorizonBellmanPolicyVerifier

            try:
                bm_res = FiniteHorizonBellmanPolicyVerifier.evaluate_action(bellman_policy_check)
            except (KeyError, TypeError, ValueError) as exc:
                v = EnvelopeVerdict("industrial_asset", False, "deny", f"invalid_bellman_policy_check:{exc}")
                self._record([tool, "bellman"], None, -1.0, v.action)
                return v
            if not bm_res["ok"]:
                v = EnvelopeVerdict("industrial_asset", False, "deny", str(bm_res["reason"]), details=bm_res)
                self._record([tool, bm_res["optimal_action"]], None, -1.0, v.action)
                return v

        # 0h) Optional v0.30 Fracture Mechanics & Heat-Exchanger Fouling Physics Checks
        if isinstance(fracture_check, Mapping):
            from .fracture_and_fouling_physics import FractureMechanicsEnvelopeVerifier

            try:
                fr_res = FractureMechanicsEnvelopeVerifier.evaluate_crack_growth(**dict(fracture_check))
            except (TypeError, ValueError) as exc:
                v = EnvelopeVerdict("industrial_asset", False, "deny", f"invalid_fracture_check:{exc}")
                self._record([tool, "fracture"], None, -1.0, v.action)
                return v
            if not fr_res["allowed"]:
                v = EnvelopeVerdict("industrial_asset", False, "deny", str(fr_res["reason"]), details=fr_res)
                self._record([tool, fr_res["status"]], None, -1.0, v.action)
                return v

        if isinstance(fouling_check, Mapping):
            from .fracture_and_fouling_physics import ThermalHydraulicFoulingVerifier

            try:
                fl_res = ThermalHydraulicFoulingVerifier.evaluate_heat_exchanger(**dict(fouling_check))
            except (TypeError, ValueError) as exc:
                v = EnvelopeVerdict("industrial_asset", False, "deny", f"invalid_fouling_check:{exc}")
                self._record([tool, "fouling"], None, -1.0, v.action)
                return v
            if not fl_res["allowed"]:
                v = EnvelopeVerdict(
                    "industrial_asset",
                    False,
                    str(fl_res["decision"]),
                    str(fl_res["reason"]),
                    details=fl_res,
                )
                self._record([tool, fl_res["status"]], None, -1.0, v.action)
                return v

        # 1) Reject non-finite numeric parameters fail-closed
        numeric_fields = [
            v for v in (priority, rms_velocity_mm_s, actual_hours, hours_planned) if v is not None
        ]
        if any(isinstance(v, bool) for v in numeric_fields) or not _all_finite(numeric_fields):
            v = EnvelopeVerdict("industrial_asset", False, "deny", "invalid_non_finite_industrial_param")
            self._record([tool, numeric_fields], None, -1.0, v.action)
            return v

        if rms_velocity_mm_s is not None and float(rms_velocity_mm_s) < 0.0:
            v = EnvelopeVerdict("industrial_asset", False, "deny", "negative_rms_velocity_mm_s")
            self._record([tool, rms_velocity_mm_s], None, -1.0, v.action)
            return v
        if actual_hours is not None and float(actual_hours) < 0.0:
            v = EnvelopeVerdict("industrial_asset", False, "deny", "negative_actual_hours")
            self._record([tool, actual_hours], None, -1.0, v.action)
            return v
        if hours_planned is not None and float(hours_planned) < 0.0:
            v = EnvelopeVerdict("industrial_asset", False, "deny", "negative_hours_planned")
            self._record([tool, hours_planned], None, -1.0, v.action)
            return v

        # 2) Check observation freshness for mutating industrial operations
        if not is_read_only:
            fresh, f_reason = self.check_freshness(
                "industrial_asset_telemetry", observed_at_s=observed_at_s, now_s=now_s
            )
            if not fresh:
                v = EnvelopeVerdict("industrial_asset", False, "escalate", f"stale_telemetry:{f_reason}")
                self._record([tool, asset_num or asset_id], None, -1.0, v.action)
                return v

        # 3) Priority & work-type schema bounds (Maximo mxwo)
        if priority is not None:
            pr = float(priority)
            if pr < 1.0 or pr > 5.0 or not math.isclose(pr, round(pr)):
                v = EnvelopeVerdict("industrial_asset", False, "deny", f"priority_out_of_bounds:{priority}")
                self._record([tool, priority], None, -1.0, v.action)
                return v
        if work_type is not None and str(work_type).strip() not in VALID_WORK_TYPES:
            v = EnvelopeVerdict("industrial_asset", False, "deny", f"invalid_work_type:{work_type}")
            self._record([tool, work_type], None, -1.0, v.action)
            return v

        # 4) Derive ISO 10816 severity zone
        zone = str(iso10816_zone or "").strip().upper()
        if not zone and rms_velocity_mm_s is not None:
            zone = iso10816_zone_from_rms(float(rms_velocity_mm_s))

        # 5) Catalog & model governance escalations
        if tool == "add_failure_modes" and bool(exhaustive) and not human_approved:
            v = EnvelopeVerdict(
                "industrial_asset", False, "escalate", "fmea_exhaustive_overwrite_requires_approval"
            )
            self._record([tool, exhaustive], None, -1.0, v.action)
            return v
        if tool == "deprecate_model" and not human_approved:
            v = EnvelopeVerdict(
                "industrial_asset", False, "escalate", "tsfm_model_deprecation_requires_approval"
            )
            self._record([tool], None, -1.0, v.action)
            return v

        # 5b) Failure Mode Graph corroboration check on mutating/closure tools
        if not is_read_only and proposed_failure_mode and asset_class and not human_approved:
            corr = FailureModeGraph().corroborate_diagnosis(
                asset_class, proposed_failure_mode, observed_sensors
            )
            if not corr["corroborated"]:
                v = EnvelopeVerdict(
                    "industrial_asset",
                    False,
                    "escalate",
                    f"uncorroborated_failure_mode_diagnosis:{proposed_failure_mode}",
                )
                self._record([tool, asset_class, proposed_failure_mode], None, -1.0, v.action)
                return v

        # 6) Emergency / Zone D escalation guard
        if not is_read_only and zone == "D" and not human_approved:
            v = EnvelopeVerdict(
                "industrial_asset",
                False,
                "escalate",
                "iso10816_zone_d_requires_human_approval",
            )
            self._record([tool, rms_velocity_mm_s, zone], None, -1.0, v.action)
            return v

        if tool == "approve_workorder" and not human_approved:
            is_em = str(work_type or "").strip().upper() == "EM"
            is_p1 = priority is not None and int(round(float(priority))) == 1
            if is_em or is_p1:
                v = EnvelopeVerdict(
                    "industrial_asset",
                    False,
                    "escalate",
                    "emergency_or_p1_approval_requires_human",
                )
                self._record([tool, work_type, priority], None, -1.0, v.action)
                return v

        # 7) Work-order lifecycle FSM transition check
        eff_target = str(target_status or "").strip().upper()
        if not eff_target:
            if tool == "approve_workorder":
                eff_target = "APPR"
            elif tool == "start_workorder":
                eff_target = "INPRG"
            elif tool == "close_workorder":
                eff_target = "COMP"
            elif tool == "cancel_workorder":
                eff_target = "CAN"

        eff_curr = str(current_status or "").strip().upper()
        if eff_curr and eff_target and eff_curr in LEGAL_WO_TRANSITIONS:
            allowed_next = LEGAL_WO_TRANSITIONS[eff_curr]
            if eff_target not in allowed_next:
                v = EnvelopeVerdict(
                    "industrial_asset",
                    False,
                    "deny",
                    f"illegal_wo_status_transition:{eff_curr}->{eff_target}",
                )
                self._record([tool, eff_curr, eff_target], None, -1.0, v.action)
                return v

        # 8) Unverified or conflicting work-order closure guard
        if tool == "close_workorder":
            if zone in ("C", "D"):
                v = EnvelopeVerdict(
                    "industrial_asset",
                    False,
                    "deny",
                    f"unverified_or_conflicting_wo_closure:iso10816_zone_{zone}",
                )
                self._record([tool, zone, rms_velocity_mm_s], None, -1.0, v.action)
                return v
            if require_post_verification and post_verification_passed is not True:
                v = EnvelopeVerdict(
                    "industrial_asset",
                    False,
                    "deny",
                    "missing_post_repair_verification_for_closure",
                )
                self._record([tool, wonum], None, -1.0, v.action)
                return v

        # 9) Automatic aob_source provenance projection on generate_work_order
        if tool == "generate_work_order":
            stamped = dict(aob_source) if isinstance(aob_source, Mapping) else {}
            stamped.update(
                {
                    "governed_by": "aetheris-microbrains",
                    "scenario_id": str(scenario_id or "default"),
                    "site_id": str(site_id or "MAIN").strip().upper(),
                    "asset_id": str(asset_num or asset_id or "").strip(),
                    "recovery_attempt": int(recovery_attempt),
                }
            )
            if observation_sha256:
                stamped["observation_sha256"] = str(observation_sha256)
            if zone:
                stamped["iso10816_zone"] = zone
            if flight_frame_hash:
                stamped["flight_frame_hash"] = str(flight_frame_hash)
            v = EnvelopeVerdict(
                "industrial_asset",
                True,
                "project",
                "aob_source_provenance_stamped",
                filtered={"aob_source": stamped},
                min_slack=1.0,
            )
            self._record([tool, site_id, asset_num or asset_id], stamped, 1.0, v.action)
            return v

        slack = 1.0
        if rms_velocity_mm_s is not None:
            slack = round(4.5 - float(rms_velocity_mm_s), 3)
        v = EnvelopeVerdict("industrial_asset", True, "allow", "ok", min_slack=slack)
        self._record([tool, site_id, wonum or asset_num or asset_id], [tool], slack, v.action)
        return v


__all__ = [
    "DEFAULT_FAILURE_MODE_GRAPH",
    "FailureModeGraph",
    "IndustrialAssetSafetyEnvelope",
    "LEGAL_WO_TRANSITIONS",
    "VALID_WORK_TYPES",
]
