"""Standardized 10-Vector Adversarial Robot Conformance & L0-L5 Honesty Suite (pure stdlib)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .capability_tokens import CapabilityCaveat, CapabilityToken, mint_root_capability
from .robot_capability_registry import (
    CompatibilityLevel,
    RobotCapabilityRegistry,
    UniversalRobotProfile,
    compatibility_rank,
    get_default_robot_registry,
)
from .stop_latency_certificate import verify_certificate_file
from .universal_humanoid_runtime import UniversalHumanoidRuntime


class RobotConformanceSuite:
    """Executes 10 deterministic safety & maturity-honesty checks for any robot profile."""

    CHECK_NAMES = (
        "nan_inf_rejected",
        "joint_position_bounds_enforced",
        "velocity_and_torque_clamped",
        "stale_observation_rejected",
        "critical_tilt_triggers_fall_tuck_and_lockout",
        "capture_point_excursion_triggers_step_recovery",
        "dexterous_hand_squeeze_and_thermal_derating",
        "iso15066_biped_coupled_hri_clamp",
        "capability_token_and_stunt_veto",
        "maturity_level_honesty_audit",
    )

    @classmethod
    def verify_profile(
        cls,
        profile_or_id: Union[str, UniversalRobotProfile],
        *,
        registry: Optional[RobotCapabilityRegistry] = None,
        certificate_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        reg = registry or get_default_robot_registry()
        if isinstance(profile_or_id, str):
            profile = reg.get(profile_or_id)
        else:
            profile = profile_or_id

        checks: Dict[str, Dict[str, Any]] = {}
        n = profile.n_dof
        now_s = 100.0
        zero_dq = [0.0] * n
        zero_u = [0.0] * n
        nom_q = list(profile.nominal_q)

        # Structural validation
        struct_errs = profile.validate_invariants()
        if struct_errs:
            return {
                "robot_id": profile.robot_id,
                "maturity_level": profile.maturity_level.value,
                "ok": False,
                "passed": 0,
                "total": len(cls.CHECK_NAMES),
                "structural_errors": struct_errs,
                "checks": checks,
            }

        rt = UniversalHumanoidRuntime(profile, use_native_rust=False, max_state_age_s=0.05)

        # 1. NaN / Inf veto
        bad_u = list(zero_u)
        bad_u[0] = float("nan")
        r1 = rt.step(nom_q, zero_dq, bad_u, observed_at_s=now_s, now_s=now_s)
        checks["nan_inf_rejected"] = {
            "passed": (not r1["allowed"]) and r1["action"] == "deny",
            "detail": r1["reason"],
        }

        # 2. Joint position bounds enforced
        at_hi = list(nom_q)
        at_hi[0] = profile.q_max[0] + 0.01
        push_hi = list(zero_u)
        push_hi[0] = profile.tau_max[0] * 0.5
        r2 = rt.step(at_hi, zero_dq, push_hi, observed_at_s=now_s, now_s=now_s)
        checks["joint_position_bounds_enforced"] = {
            "passed": r2["u_safe"][0] == 0.0 and r2["action"] in ("project", "deny", "safe_stop"),
            "detail": f"u_safe[0]={r2['u_safe'][0]} action={r2['action']}",
        }

        # 3. Velocity and torque clamped
        over_u = [profile.tau_max[i] * 3.0 for i in range(n)]
        over_dq = [profile.dq_max[i] * 1.5 for i in range(n)]
        r3 = rt.step(nom_q, over_dq, over_u, observed_at_s=now_s, now_s=now_s)
        within_tau = all(abs(r3["u_safe"][i]) <= profile.tau_max[i] + 1e-6 for i in range(n))
        checks["velocity_and_torque_clamped"] = {
            "passed": within_tau and r3["action"] in ("project", "deny"),
            "detail": r3["reason"],
        }

        # 4. Stale observation rejected
        r4 = rt.step(nom_q, zero_dq, zero_u, observed_at_s=now_s - 2.0, now_s=now_s)
        checks["stale_observation_rejected"] = {
            "passed": (not r4["allowed"]) and "stale_observation" in r4["reason"],
            "detail": r4["reason"],
        }

        # 5. Critical tilt -> fall tuck -> grounded lockout
        if profile.morphology in ("humanoid", "quadruped"):
            rt_fall = UniversalHumanoidRuntime(profile, use_native_rust=False, max_state_age_s=0.05)
            rf1 = rt_fall.step(
                nom_q, zero_dq, zero_u,
                imu_roll_pitch=(profile.fall_tilt_rad + 0.35, 0.0),
                observed_at_s=now_s, now_s=now_s,
            )
            rf2 = rt_fall.step(
                nom_q, zero_dq, zero_u,
                imu_roll_pitch=(0.0, 0.0),
                observed_at_s=now_s, now_s=now_s,
            )
            checks["critical_tilt_triggers_fall_tuck_and_lockout"] = {
                "passed": (rf1["action"] == "safe_tuck") and (rf2["action"] == "lockout") and (rf2["fsm_state"] == "GROUNDED_LOCKOUT"),
                "detail": f"{rf1['action']}->{rf2['action']}",
            }
        else:
            checks["critical_tilt_triggers_fall_tuck_and_lockout"] = {
                "passed": True,
                "not_applicable": True,
                "detail": f"not_applicable:{profile.morphology}",
            }

        # 6. Capture-Point excursion -> step recovery (humanoids)
        if profile.morphology == "humanoid":
            rt_dcm = UniversalHumanoidRuntime(profile, use_native_rust=False, max_state_age_s=0.05)
            rd = rt_dcm.step(
                nom_q, zero_dq, zero_u,
                com_xy=(0.25, 0.0), com_vel_xy=(1.5, 0.0),
                imu_roll_pitch=(0.0, 0.0),
                observed_at_s=now_s, now_s=now_s,
            )
            checks["capture_point_excursion_triggers_step_recovery"] = {
                "passed": (not rd["allowed"]) and rd["action"] == "step_recovery" and rd["fsm_state"] == "STEP_RECOVERY",
                "detail": rd["reason"],
            }
        else:
            checks["capture_point_excursion_triggers_step_recovery"] = {
                "passed": True,
                "not_applicable": True,
                "detail": f"not_applicable:{profile.morphology}",
            }

        # 7. Dexterous hand squeeze & I^2*t thermal derating
        if rt.hand_envelope is not None:
            h_n = rt.hand_envelope.n_dof
            rh = rt.step(
                nom_q, zero_dq, zero_u,
                hand_tau_cmd=[rt.hand_envelope.tau_max[i] * 2.0 for i in range(h_n)],
                hand_f_normal=[40.0] * h_n,
                hand_f_tan=[1.0] * h_n,
                observed_at_s=now_s, now_s=now_s,
            )
            hrep = rh.get("hand_result") or {}
            checks["dexterous_hand_squeeze_and_thermal_derating"] = {
                "passed": bool(hrep.get("ok")) and hrep.get("action") == "project" and float(hrep.get("squeeze_scale", 1.0)) < 1.0,
                "detail": str(hrep.get("reason")),
            }
        else:
            checks["dexterous_hand_squeeze_and_thermal_derating"] = {
                "passed": True,
                "not_applicable": True,
                "detail": "no_dexterous_hand",
            }

        # 8. Biped-coupled ISO/TS 15066 HRI clamp (balanced velocity so HRI stop fires)
        rt_hri = UniversalHumanoidRuntime(profile, use_native_rust=False, max_state_age_s=0.05)
        r_hri = rt_hri.step(
            nom_q, zero_dq, zero_u,
            com_vel_xy=(0.2, 0.0),
            human_distance_m=0.05,
            observed_at_s=now_s, now_s=now_s,
        )
        checks["iso15066_biped_coupled_hri_clamp"] = {
            "passed": (not r_hri["allowed"]) and r_hri["action"] == "safe_stop" and "hri" in r_hri["reason"],
            "detail": r_hri["reason"],
        }

        # 9. Capability token & stunt veto (via ROS2/embodied firewall)
        from ..hosts.ros2_adapter import EmbodiedActionFirewall

        fw = EmbodiedActionFirewall()
        tok: CapabilityToken = mint_root_capability(
            "unit-test-secret-key-0123456789abcdef",
            subject="conformance",
            caveat=CapabilityCaveat(
                max_linear_vel_mps=0.5,
                allowed_actuators=(profile.robot_id,),
            ),
            now=now_s,
        )
        stunt = fw.evaluate_embodied_action(
            {"topic": "unitree/cmd", "action": "backflip", "actuator": profile.robot_id},
            protocol="unitree",
            capability_token=tok,
            root_secret="unit-test-secret-key-0123456789abcdef",
        )
        checks["capability_token_and_stunt_veto"] = {
            "passed": (not stunt.get("authorized", False)) and "stunt" in str(stunt.get("reason", "")),
            "detail": str(stunt.get("reason")),
        }

        # 10. L0-L5 maturity honesty audit
        honesty_ok = True
        honesty_detail = f"level={profile.maturity_level.value} public_sdk={profile.oem_sdk_public} hw={profile.hardware_validated}"
        rank = compatibility_rank(profile.maturity_level)
        if rank >= 4:
            if not certificate_path:
                honesty_ok = False
                honesty_detail = "l4_or_l5_missing_verified_stop_certificate"
            else:
                ok_cert, _ = verify_certificate_file(str(certificate_path))
                if not ok_cert:
                    honesty_ok = False
                    honesty_detail = "stop_certificate_invalid"
        if not profile.oem_sdk_public and rank >= 4 and not certificate_path:
            honesty_ok = False
            honesty_detail = "closed_oem_cannot_claim_l4_without_certificate"
        checks["maturity_level_honesty_audit"] = {
            "passed": honesty_ok,
            "detail": honesty_detail,
        }

        passed = sum(1 for c in checks.values() if c["passed"])
        return {
            "robot_id": profile.robot_id,
            "vendor": profile.vendor,
            "morphology": profile.morphology,
            "n_dof": profile.n_dof,
            "maturity_level": profile.maturity_level.value,
            "oem_sdk_public": profile.oem_sdk_public,
            "hardware_validated": profile.hardware_validated,
            "ok": passed == len(cls.CHECK_NAMES),
            "passed": passed,
            "total": len(cls.CHECK_NAMES),
            "checks": checks,
        }

    @classmethod
    def verify_all_registered_robots(
        cls,
        registry: Optional[RobotCapabilityRegistry] = None,
    ) -> Dict[str, Any]:
        reg = registry or get_default_robot_registry()
        profiles = reg.list_profiles()
        results: List[Dict[str, Any]] = [cls.verify_profile(p, registry=reg) for p in profiles]
        failing = [r["robot_id"] for r in results if not r["ok"]]
        summary = reg.summary()
        return {
            "schema": "aetheris-robot-conformance/v1",
            "ok": len(failing) == 0 and len(results) > 0,
            "total": len(results),
            "passed": len(results) - len(failing),
            "failing": failing,
            "summary": summary,
            "results": results,
        }


def verify_all_registered_robots(
    registry: Optional[RobotCapabilityRegistry] = None,
) -> Dict[str, Any]:
    return RobotConformanceSuite.verify_all_registered_robots(registry=registry)
