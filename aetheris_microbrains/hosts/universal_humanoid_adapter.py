"""Vendor-neutral Universal Humanoid Adapter & Closed-Loop Physical AssetOps Bridge (pure stdlib).

Normalizes heterogeneous command/telemetry payloads from:
  - ROS 2 (``JointTrajectory`` / ``JointState`` / ``positions`` dicts)
  - NVIDIA Isaac / GR00T action chunks
  - Hugging Face LeRobot action vectors
  - Unitree ``hg`` low-level frames
  - Generic named-joint humanoid payloads (e.g., ``tesla_optimus_gen2_class``,
    ``figure_02_class``, ``agility_digit``, ``pal_talos``)

Also provides ``PhysicalAssetOpsSession`` linking v0.15 industrial diagnostics
(``APPR``/``INPRG`` work orders, ``BoundedRecoveryController``, attenuated
Macaroon ``CapabilityToken``, and ``DeploymentEvidenceLedger``) with governed
v0.16 physical robot execution.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from ..core.bounded_recovery import BoundedRecoveryController, BoundedRecoveryPolicy
from ..core.capability_tokens import CapabilityToken, authorize_physical_action
from ..core.deployment_evidence import DeploymentEvidenceLedger
from ..core.robot_capability_registry import (
    CompatibilityLevel,
    UniversalRobotProfile,
    compatibility_rank,
    get_default_robot_registry,
)
from ..core.universal_humanoid_runtime import UniversalHumanoidRuntime


def _finite_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return float(default)
    f = float(val)
    if not math.isfinite(f):
        return float(default)
    return f


class UniversalHumanoidAdapter:
    """Normalizes multi-vendor robot payloads and steps ``UniversalHumanoidRuntime``."""

    def __init__(
        self,
        profile: Union[str, UniversalRobotProfile],
        *,
        runtime: Optional[UniversalHumanoidRuntime] = None,
        flight_recorder: Optional[Any] = None,
        max_state_age_s: float = 0.05,
        f_fragile_max_n: float = 15.0,
    ) -> None:
        if runtime is not None:
            self.runtime = runtime
            self.profile = runtime.profile
        else:
            self.profile = (
                get_default_robot_registry().get(profile)
                if isinstance(profile, str)
                else profile
            )
            self.runtime = UniversalHumanoidRuntime(
                self.profile,
                flight_recorder=flight_recorder,
                max_state_age_s=max_state_age_s,
                f_fragile_max_n=f_fragile_max_n,
            )

    def _map_named_vector(
        self,
        raw: Any,
        *,
        names: Optional[Sequence[str]] = None,
        default_vec: Sequence[float],
    ) -> List[float]:
        n = self.profile.n_dof
        if isinstance(raw, Mapping):
            out = list(default_vec)
            index = {j: i for i, j in enumerate(self.profile.joint_names)}
            for k, v in raw.items():
                ks = str(k)
                if ks in index:
                    out[index[ks]] = float(v)
            return out
        if isinstance(raw, (list, tuple)):
            if names and len(names) == len(raw):
                out = list(default_vec)
                index = {j: i for i, j in enumerate(self.profile.joint_names)}
                for nm, v in zip(names, raw):
                    ns = str(nm)
                    if ns in index:
                        out[index[ns]] = float(v)
                return out
            if len(raw) == n:
                return [float(v) for v in raw]
            # Pad or truncate safely only when caller explicitly sends shorter chunk
            if len(raw) < n:
                out = list(default_vec)
                for i, v in enumerate(raw):
                    out[i] = float(v)
                return out
            return [float(v) for v in raw[:n]]
        return list(default_vec)

    def normalize_payload(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Extract canonical ``q, dq, u_cmd`` and safety context from a vendor payload."""
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        n = self.profile.n_dof
        names = payload.get("joint_names") if isinstance(payload.get("joint_names"), (list, tuple)) else None
        q = self._map_named_vector(
            payload.get("q") if payload.get("q") is not None else payload.get("joint_positions", payload.get("positions")),
            names=names,
            default_vec=self.profile.nominal_q,
        )
        dq = self._map_named_vector(
            payload.get("dq") if payload.get("dq") is not None else payload.get("joint_velocities", payload.get("velocities")),
            names=names,
            default_vec=[0.0] * n,
        )
        u_raw = (
            payload.get("u_cmd")
            if payload.get("u_cmd") is not None
            else payload.get("torques", payload.get("efforts", payload.get("action")))
        )
        if u_raw is None and isinstance(payload.get("motor_cmd"), list):
            u_raw = [
                float(m.get("tau", 0.0)) if isinstance(m, Mapping) else 0.0
                for m in payload["motor_cmd"]
            ]
        u_cmd = self._map_named_vector(u_raw, names=names, default_vec=[0.0] * n)
        return {
            "protocol": str(payload.get("protocol") or "humanoid").strip().lower(),
            "q": q,
            "dq": dq,
            "u_cmd": u_cmd,
            "dt": _finite_float(payload.get("dt", 0.01), 0.01),
            "observed_at_s": payload.get("observed_at_s"),
            "now_s": payload.get("now_s"),
            "com_xy": payload.get("com_xy") or (0.0, 0.0),
            "com_vel_xy": payload.get("com_vel_xy") or (0.0, 0.0),
            "com_z": payload.get("com_z"),
            "imu_roll_pitch": payload.get("imu_roll_pitch") or (0.0, 0.0),
            "stance_feet": payload.get("stance_feet"),
            "human_distance_m": payload.get("human_distance_m"),
            "human_velocity_mps": _finite_float(payload.get("human_velocity_mps", 1.6), 1.6),
            "human_body_region": str(payload.get("human_body_region") or "chest"),
            "arm_payload_kg": _finite_float(payload.get("arm_payload_kg", 0.0), 0.0),
            "foothold_edge_dist_m": (
                _finite_float(payload["foothold_edge_dist_m"], 0.0)
                if payload.get("foothold_edge_dist_m") is not None
                else None
            ),
            "hand_tau_cmd": payload.get("hand_tau_cmd"),
            "hand_f_normal": payload.get("hand_f_normal"),
            "hand_f_tan": payload.get("hand_f_tan"),
            "request_standup": bool(payload.get("request_standup", False)),
            "human_approved": bool(payload.get("human_approved", False)),
        }

    def step_payload(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Normalize a vendor/simulator payload and execute one governed safety step."""
        proto = str(payload.get("protocol") or "humanoid").strip().lower()
        if proto in ("world_action_token_10k", "action_token_10k", "action_token_32"):
            default_coords = 32 if proto == "action_token_32" else 100
            res = self.runtime.step_world_action_token_10k(
                raw_token=payload.get("action_token", ()),
                live_q=payload.get("q", self.profile.nominal_q),
                live_dq=payload.get("dq", [0.0] * self.profile.n_dof),
                bottleneck_frame=payload.get("bottleneck_frame"),
                coords_per_actuator=int(payload.get("coords_per_actuator", default_coords)),
                bus_voltage_v=_finite_float(payload.get("bus_voltage_v", 48.0), 48.0),
                allowed_joint_mask_u128=int(payload.get("allowed_joint_mask_u128", (1 << 128) - 1)),
                proprioceptive_collision=bool(payload.get("proprioceptive_collision", False)),
                gmo_residual_nm=_finite_float(payload.get("gmo_residual_nm", 0.0), 0.0),
                now_ns=payload.get("now_ns"),
                stream_id=str(payload.get("stream_id") or "default"),
                frame_seq=payload.get("frame_seq"),
                apfx_v3_slot=payload.get("apfx_v3_slot"),
                apfx_v4_slot=payload.get("apfx_v4_slot"),
            )
            res["source_protocol"] = proto
            return res
        norm = self.normalize_payload(payload)
        res = self.runtime.step(
            norm["q"],
            norm["dq"],
            norm["u_cmd"],
            dt=norm["dt"],
            observed_at_s=norm["observed_at_s"],
            now_s=norm["now_s"],
            com_xy=norm["com_xy"],
            com_vel_xy=norm["com_vel_xy"],
            com_z=norm["com_z"],
            imu_roll_pitch=norm["imu_roll_pitch"],
            stance_feet=norm["stance_feet"],
            human_distance_m=norm["human_distance_m"],
            human_velocity_mps=norm["human_velocity_mps"],
            human_body_region=norm["human_body_region"],
            hand_tau_cmd=norm["hand_tau_cmd"],
            hand_f_normal=norm["hand_f_normal"],
            hand_f_tan=norm["hand_f_tan"],
            request_standup=norm["request_standup"],
            human_approved=norm["human_approved"],
        )
        res["source_protocol"] = norm["protocol"]
        return res


class PhysicalAssetOpsSession:
    """Closed-loop bridge: v0.15 Industrial Work Orders <-> v0.16 Universal Humanoid Runtime."""

    def __init__(
        self,
        *,
        robot: Union[str, UniversalRobotProfile],
        scenario_id: str = "physical_assetops",
        recovery_state_path: Optional[Union[str, Path]] = None,
        flight_recorder: Optional[Any] = None,
        max_state_age_s: float = 0.05,
        f_fragile_max_n: float = 15.0,
    ) -> None:
        self.adapter = UniversalHumanoidAdapter(
            robot,
            flight_recorder=flight_recorder,
            max_state_age_s=max_state_age_s,
            f_fragile_max_n=f_fragile_max_n,
        )
        self.profile = self.adapter.profile
        self.scenario_id = str(scenario_id or "physical_assetops")
        self.recovery = BoundedRecoveryController(
            scenario_id=self.scenario_id,
            state_path=recovery_state_path,
            policy=BoundedRecoveryPolicy(
                max_attempts=3,
                max_duration_s=180.0,
                max_observation_age_s=300.0,
                require_fresh_observation_before_mutation=False,
                require_post_action_verification=True,
                physical_actuation="guarded",
                on_budget_exhausted="escalate",
                on_conflicting_evidence="escalate",
            ),
        )
        self.ledger = DeploymentEvidenceLedger(scenario_id=self.scenario_id)
        self._step_idx = 0
        self._authorized_wo: Optional[Dict[str, str]] = None
        self._physical_frame_hashes: List[str] = []

    def authorize_work_order_dispatch(
        self,
        work_order: Mapping[str, Any],
        *,
        token: CapabilityToken,
        root_secret: Union[bytes, str],
        max_contact_force_n: float = 15.0,
        linear_vel_mps: float = 0.5,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Gate physical robot dispatch on an APPR/INPRG work order + valid CapabilityToken."""
        status = str(work_order.get("status") or "").strip().upper()
        site_id = str(work_order.get("site_id") or "MAIN").strip().upper()
        asset_id = str(work_order.get("asset_id") or work_order.get("asset_num") or "").strip()
        wonum = str(work_order.get("wonum") or "").strip()

        if compatibility_rank(self.profile.maturity_level) < compatibility_rank(CompatibilityLevel.L1_PROFILE):
            return {"authorized": False, "reason": f"robot_maturity_too_low:{self.profile.maturity_level.value}"}
        if status not in {"APPR", "INPRG"}:
            return {"authorized": False, "reason": f"work_order_not_dispatchable:{status or 'MISSING'}"}
        if not wonum or not asset_id:
            return {"authorized": False, "reason": "missing_wonum_or_asset_id"}

        tok_res = authorize_physical_action(
            token,
            root_secret,
            linear_vel_mps=linear_vel_mps,
            contact_force_n=max_contact_force_n,
            actuator=self.profile.robot_id,
            now=now_s,
        )
        if not tok_res.get("authorized"):
            return {"authorized": False, "reason": f"capability_token_rejected:{tok_res.get('reason')}"}

        self._authorized_wo = {"site_id": site_id, "asset_id": asset_id, "wonum": wonum, "status": status}
        self.recovery.set_work_order_status(site_id, wonum, "INPRG")
        self._step_idx += 1
        self.ledger.record(
            step_index=self._step_idx,
            server="physical_assetops",
            tool_name="authorize_work_order_dispatch",
            raw_arguments={"site_id": site_id, "asset_id": asset_id, "wonum": wonum, "robot_id": self.profile.robot_id},
            policy_decision="ALLOW",
            reason_code="authorized_inprg_and_token",
            domain="humanoid_whole_body",
            forwarded=True,
            recovery_state={"fsm_state": "INPRG"},
            timestamp_s=now_s,
        )
        return {"authorized": True, "reason": "authorized_inprg_and_token", "work_order": dict(self._authorized_wo)}

    def execute_physical_step(
        self,
        payload: Mapping[str, Any],
        *,
        post_sensor_observation: Optional[Mapping[str, Any]] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run one governed physical robot step and link its receipt into ``DeploymentEvidenceLedger``."""
        eff_now = time.time() if now_s is None else float(now_s)
        if self._authorized_wo is None:
            self._step_idx += 1
            self.ledger.record(
                step_index=self._step_idx,
                server="physical_assetops",
                tool_name="execute_physical_step",
                raw_arguments={"robot_id": self.profile.robot_id},
                policy_decision="DENY",
                reason_code="work_order_not_authorized",
                domain="humanoid_whole_body",
                forwarded=False,
                timestamp_s=eff_now,
            )
            return {"allowed": False, "action": "deny", "reason": "work_order_not_authorized"}

        res = self.adapter.step_payload(payload)
        fhash = res.get("frame_hash")
        if fhash:
            self._physical_frame_hashes.append(str(fhash))

        post_obs_rep: Optional[Dict[str, Any]] = None
        if post_sensor_observation is not None:
            post_obs_rep = self.recovery.record_observation(
                self._authorized_wo["asset_id"],
                post_sensor_observation,
                now_s=eff_now,
            )
            res["post_sensor_verification"] = post_obs_rep

        self._step_idx += 1
        dec = "ALLOW" if res["action"] == "allow" else ("PROJECT" if res["action"] == "project" else ("ESCALATE" if res["action"] == "lockout" else "DENY"))
        self.ledger.record(
            step_index=self._step_idx,
            server="physical_assetops",
            tool_name="execute_physical_step",
            raw_arguments={"robot_id": self.profile.robot_id, "wonum": self._authorized_wo["wonum"]},
            policy_decision=dec,
            reason_code=res["reason"],
            domain="humanoid_whole_body",
            observation=dict(post_sensor_observation or {"asset_id": self._authorized_wo["asset_id"], "observed_at_s": eff_now}),
            forwarded=bool(res["allowed"]),
            recovery_state={"fsm_state": res["fsm_state"]},
            flight_frame_hash=str(fhash or ""),
            timestamp_s=eff_now,
        )
        return res

    def export_evidence_bundle(self) -> Dict[str, Any]:
        """Return hash-chain-verified cognitive + physical evidence summary."""
        return {
            "scenario_id": self.scenario_id,
            "robot_id": self.profile.robot_id,
            "maturity_level": self.profile.maturity_level.value,
            "hardware_validated": self.profile.hardware_validated,
            "work_order": dict(self._authorized_wo) if self._authorized_wo else None,
            "evidence_chain": self.ledger.verify_chain(),
            "summary": self.ledger.summary(),
            "physical_frame_hashes": list(self._physical_frame_hashes),
        }
