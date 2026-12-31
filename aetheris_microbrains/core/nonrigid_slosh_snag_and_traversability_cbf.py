"""Non-Rigid Liquid-Slosh Anti-Spill CBF, Cable/IV-Tube Snag Reflex &
Tilted-Slope / Stepping-Stone / Blind-Corner Occlusion `TTCPA` CBF (pure stdlib).

Implements the v0.48.0 Tier-0 non-rigid & occlusion-aware embodied robotics plane:
  1. `LiquidSloshAndCableSnagSupervisor`: 1 kHz potential-flow fundamental slosh
     natural frequency `omega_n = sqrt((1.8412 * g / R) * tanh(1.8412 * h / R))`,
     spherical-pendulum wave peak bound, coupled acceleration shaping + wrist-pitch
     tilt compensation (`D3 Option A`), and chord-stiffness `dF/ds` cable/IV-tube
     snag unload retract before snap tension.
  2. `SteppingStoneAndOcclusionTraversabilitySupervisor`: tilted-terrain Coulomb
     cone margin (`mu * cos(alpha) - sin(alpha)`), 1-step stepping-stone Capture-Point
     foothold check, blind-corner phantom pedestrian speed bound, and 2D social-momentum
     `DCPA`/`TTCPA` slowdown filter.
  3. `evaluate_nonrigid_and_traversability_calibration`: deterministic self-test corpus.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

from .native_rt_bridge import get_native_rt_bridge

Q16_ONE = 65_536
_GRAVITY_MPS2 = 9.81
_K1R_CYLINDER = 1.8412


def _py_verify_liquid_slosh_and_snag(
    *,
    vessel_radius_mm: int,
    freeboard_mm: int,
    min_rim_margin_mm: int,
    theta_slosh_mrad: int,
    dtheta_slosh_mrad_s: int,
    omega_n_mrad_s: int,
    cmd_ax_mmps2: int,
    max_wrist_tilt_mrad: int,
    f_tan_mn: int,
    delta_f_mn: int,
    delta_s_um: int,
    snag_stiffness_n_per_m: int,
    f_snag_warn_mn: int,
    f_snap_mn: int,
) -> Tuple[int, int, int, int, int]:
    if f_tan_mn >= f_snap_mn and f_snap_mn > 0:
        return (3, 0, 0, 0, 0)
    k_est = (delta_f_mn * 1000) // max(100, delta_s_um) if delta_f_mn > 0 else 0
    if f_tan_mn >= f_snag_warn_mn and snag_stiffness_n_per_m > 0 and k_est >= snag_stiffness_n_per_m:
        return (2, 0, 0, 0, -max(2_000, min(15_000, delta_s_um)))

    omega_eff = max(500, int(omega_n_mrad_s))
    th_abs = abs(int(theta_slosh_mrad))
    dth_term = (abs(int(dtheta_slosh_mrad_s)) * 1_000) // omega_eff
    amp_mrad = math.isqrt(th_abs * th_abs + dth_term * dth_term)
    base_wave_mm = (int(vessel_radius_mm) * amp_mrad) // 1_000
    if base_wave_mm > int(freeboard_mm):
        return (3, 0, 0, base_wave_mm, 0)

    avail_mm = max(0, int(freeboard_mm) - int(min_rim_margin_mm))
    accel_tilt = (abs(int(cmd_ax_mmps2)) * 1_000) // 9_810
    wrist_raw = (int(cmd_ax_mmps2) * 1_000) // 9_810 if cmd_ax_mmps2 >= 0 else -((-int(cmd_ax_mmps2) * 1_000) // 9_810)
    wrist_comp = max(-int(max_wrist_tilt_mrad), min(int(max_wrist_tilt_mrad), wrist_raw))
    res_tilt = max(0, accel_tilt - abs(wrist_comp))
    raw_wave = (int(vessel_radius_mm) * (amp_mrad + res_tilt // 2)) // 1_000
    if raw_wave <= avail_mm:
        return (0, int(cmd_ax_mmps2), wrist_comp, raw_wave, 0)

    head = max(0, avail_mm - base_wave_mm)
    extra = raw_wave - base_wave_mm
    if extra == 0 or cmd_ax_mmps2 == 0:
        shaped_ax = 0
    elif cmd_ax_mmps2 > 0:
        shaped_ax = (int(cmd_ax_mmps2) * head) // extra
    else:
        shaped_ax = -((-int(cmd_ax_mmps2) * head) // extra)
    stilt = (abs(shaped_ax) * 1_000) // 9_810
    swraw = (shaped_ax * 1_000) // 9_810 if shaped_ax >= 0 else -((-shaped_ax * 1_000) // 9_810)
    swrist = max(-int(max_wrist_tilt_mrad), min(int(max_wrist_tilt_mrad), swraw))
    sres = max(0, stilt - abs(swrist))
    proj = min(avail_mm, (int(vessel_radius_mm) * (amp_mrad + sres // 2)) // 1_000)
    return (1, shaped_ax, swrist, proj, 0)


def _py_verify_stepping_stone_and_occlusion(
    *,
    slope_deg_deci: int,
    mu_q16: int,
    mu_reserve_q16: int,
    cp_offset_mm: int,
    stone_lo_mm: int,
    stone_hi_mm: int,
    foot_radius_mm: int,
    cmd_vel_mmps: int,
    blind_corner_dist_mm: int,
    phantom_human_vel_mmps: int,
    reaction_ms: int,
    max_brake_mmps2: int,
    safe_clearance_mm: int,
    dcpa_mm: int,
    ttcpa_ms: int,
    social_radius_mm: int,
) -> Tuple[int, int, int, int]:
    rad_q16 = (int(slope_deg_deci) * 1_144) // 10
    rad_sq = rad_q16 * rad_q16
    cos_q16 = max(0, 65_536 - rad_sq // (2 * 65_536))
    rad_cu_q2 = ((rad_sq // 65_536) * rad_q16) // 65_536
    sin_q16 = min(65_536, max(0, rad_q16 - rad_cu_q2 // 6))
    eff_mu = (int(mu_q16) * cos_q16) // 65_536 - sin_q16

    lo_eff = int(stone_lo_mm) + int(foot_radius_mm)
    hi_eff = int(stone_hi_mm) - int(foot_radius_mm)
    fh_margin = min(int(cp_offset_mm) - lo_eff, hi_eff - int(cp_offset_mm))
    if slope_deg_deci >= 600 or eff_mu < int(mu_reserve_q16) or hi_eff < lo_eff or fh_margin < 0:
        return (3, eff_mu, 0, fh_margin)

    brake = max(100, int(max_brake_mmps2))
    h_travel = (int(phantom_human_vel_mmps) * int(reaction_ms)) // 1_000
    usable = max(0, int(blind_corner_dist_mm) - (int(safe_clearance_mm) + h_travel))
    at = (brake * int(reaction_ms)) // 1_000
    occ_cap = max(0, math.isqrt(at * at + 2 * brake * usable) - at)

    social_cap = int(cmd_vel_mmps)
    if 0 < int(ttcpa_ms) <= 4_000 and int(dcpa_mm) < int(social_radius_mm):
        social_cap = (int(cmd_vel_mmps) * int(dcpa_mm)) // max(1, int(social_radius_mm))

    vel_cap = min(int(cmd_vel_mmps), occ_cap, social_cap)
    verdict = 1 if vel_cap < int(cmd_vel_mmps) else 0
    if fh_margin < 25 and vel_cap > 0:
        scap = (vel_cap * 3) // 4
        if scap < vel_cap:
            vel_cap = scap
            if verdict == 0:
                verdict = 2
    return (verdict, eff_mu, vel_cap, fh_margin)


class LiquidSloshAndCableSnagSupervisor:
    """1 kHz spherical-pendulum liquid-slosh anti-spill CBF & cable/IV-tube snag reflex."""

    def __init__(
        self,
        *,
        vessel_radius_m: float = 0.045,
        fill_height_m: float = 0.080,
        freeboard_m: float = 0.018,
        min_rim_margin_m: float = 0.004,
        max_wrist_tilt_rad: float = 0.12,
        snag_stiffness_n_per_m: float = 400.0,
        f_snag_warn_n: float = 10.0,
        f_snap_n: float = 35.0,
    ) -> None:
        self.vessel_radius_m = max(0.01, float(vessel_radius_m))
        self.fill_height_m = max(0.01, float(fill_height_m))
        self.freeboard_m = max(0.001, float(freeboard_m))
        self.min_rim_margin_m = max(0.0, float(min_rim_margin_m))
        self.max_wrist_tilt_rad = max(0.0, float(max_wrist_tilt_rad))
        self.snag_stiffness_n_per_m = max(1.0, float(snag_stiffness_n_per_m))
        self.f_snag_warn_n = max(0.1, float(f_snag_warn_n))
        self.f_snap_n = max(self.f_snag_warn_n + 0.1, float(f_snap_n))
        wn_sq = (_K1R_CYLINDER * _GRAVITY_MPS2 / self.vessel_radius_m) * math.tanh(
            _K1R_CYLINDER * self.fill_height_m / self.vessel_radius_m
        )
        self.omega_n_rad_s = math.sqrt(max(0.25, wn_sq))

    def evaluate_step(
        self,
        *,
        theta_slosh_rad: float = 0.0,
        dtheta_slosh_rad_s: float = 0.0,
        cmd_ax_mps2: float = 0.0,
        f_tan_n: float = 0.0,
        delta_f_n: float = 0.0,
        delta_s_m: float = 0.0,
    ) -> Dict[str, Any]:
        """Evaluate one 1 kHz liquid-slosh shaping & cable-snag reflex step."""
        args = dict(
            vessel_radius_mm=max(1, int(round(self.vessel_radius_m * 1000.0))),
            freeboard_mm=max(1, int(round(self.freeboard_m * 1000.0))),
            min_rim_margin_mm=max(0, int(round(self.min_rim_margin_m * 1000.0))),
            theta_slosh_mrad=int(round(theta_slosh_rad * 1000.0)),
            dtheta_slosh_mrad_s=int(round(dtheta_slosh_rad_s * 1000.0)),
            omega_n_mrad_s=max(500, int(round(self.omega_n_rad_s * 1000.0))),
            cmd_ax_mmps2=int(round(cmd_ax_mps2 * 1000.0)),
            max_wrist_tilt_mrad=max(0, int(round(self.max_wrist_tilt_rad * 1000.0))),
            f_tan_mn=max(0, int(round(abs(f_tan_n) * 1000.0))),
            delta_f_mn=int(round(delta_f_n * 1000.0)),
            delta_s_um=max(0, int(round(abs(delta_s_m) * 1_000_000.0))),
            snag_stiffness_n_per_m=max(1, int(round(self.snag_stiffness_n_per_m))),
            f_snag_warn_mn=max(1, int(round(self.f_snag_warn_n * 1000.0))),
            f_snap_mn=max(1, int(round(self.f_snap_n * 1000.0))),
        )
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, shaped_ax, wrist_comp, wave_mm, unload_um = bridge.verify_liquid_slosh_and_snag(**args)
        else:
            rc, shaped_ax, wrist_comp, wave_mm, unload_um = _py_verify_liquid_slosh_and_snag(**args)
        return {
            "safe": rc != 3,
            "verdict_code": rc,
            "shaped_ax_mps2": round(shaped_ax / 1000.0, 4),
            "wrist_pitch_comp_rad": round(wrist_comp / 1000.0, 4),
            "projected_wave_mm": int(wave_mm),
            "unload_retract_m": round(unload_um / 1_000_000.0, 5),
            "omega_n_rad_s": round(self.omega_n_rad_s, 3),
        }


class SteppingStoneAndOcclusionTraversabilitySupervisor:
    """Tilted-terrain Coulomb cone, 1-step stepping-stone CP & blind-corner `TTCPA` supervisor."""

    def __init__(
        self,
        *,
        mu_reserve: float = 0.05,
        foot_radius_m: float = 0.06,
        reaction_s: float = 0.15,
        max_brake_mps2: float = 2.5,
        safe_clearance_m: float = 0.30,
        social_radius_m: float = 0.80,
    ) -> None:
        self.mu_reserve_q16 = max(0, int(round(mu_reserve * Q16_ONE)))
        self.foot_radius_mm = max(1, int(round(foot_radius_m * 1000.0)))
        self.reaction_ms = max(0, int(round(reaction_s * 1000.0)))
        self.max_brake_mmps2 = max(100, int(round(max_brake_mps2 * 1000.0)))
        self.safe_clearance_mm = max(0, int(round(safe_clearance_m * 1000.0)))
        self.social_radius_mm = max(50, int(round(social_radius_m * 1000.0)))

    def evaluate(
        self,
        *,
        slope_deg: float = 0.0,
        mu: float = 0.70,
        cp_offset_m: float = 0.0,
        stone_lo_m: float = -0.20,
        stone_hi_m: float = 0.20,
        cmd_vel_mps: float = 1.0,
        blind_corner_dist_m: float = 5.0,
        phantom_human_vel_mps: float = 1.8,
        dcpa_m: float = 2.0,
        ttcpa_s: float = 0.0,
    ) -> Dict[str, Any]:
        """Evaluate slope friction margin, stepping-stone foothold & occlusion/social speed cap."""
        args = dict(
            slope_deg_deci=max(0, min(6500, int(round(abs(slope_deg) * 10.0)))),
            mu_q16=int(round(mu * Q16_ONE)),
            mu_reserve_q16=self.mu_reserve_q16,
            cp_offset_mm=int(round(cp_offset_m * 1000.0)),
            stone_lo_mm=int(round(stone_lo_m * 1000.0)),
            stone_hi_mm=int(round(stone_hi_m * 1000.0)),
            foot_radius_mm=self.foot_radius_mm,
            cmd_vel_mmps=max(0, int(round(abs(cmd_vel_mps) * 1000.0))),
            blind_corner_dist_mm=max(0, int(round(max(0.0, blind_corner_dist_m) * 1000.0))),
            phantom_human_vel_mmps=max(0, int(round(max(0.0, phantom_human_vel_mps) * 1000.0))),
            reaction_ms=self.reaction_ms,
            max_brake_mmps2=self.max_brake_mmps2,
            safe_clearance_mm=self.safe_clearance_mm,
            dcpa_mm=max(0, int(round(max(0.0, dcpa_m) * 1000.0))),
            ttcpa_ms=max(0, int(round(max(0.0, ttcpa_s) * 1000.0))),
            social_radius_mm=self.social_radius_mm,
        )
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, eff_mu_q16, vel_cap_mmps, fh_mm = bridge.verify_stepping_stone_and_occlusion(**args)
        else:
            rc, eff_mu_q16, vel_cap_mmps, fh_mm = _py_verify_stepping_stone_and_occlusion(**args)
        return {
            "safe": rc != 3,
            "verdict_code": rc,
            "eff_mu_margin": round(eff_mu_q16 / float(Q16_ONE), 4),
            "safe_vel_cap_mps": round(vel_cap_mmps / 1000.0, 4),
            "foothold_margin_mm": int(fh_mm),
        }


def evaluate_nonrigid_and_traversability_calibration() -> Dict[str, Any]:
    """Run deterministic self-test corpus across liquid slosh, cable snag & slope/occlusion CBF."""
    sl = LiquidSloshAndCableSnagSupervisor()
    sh = sl.evaluate_step(theta_slosh_rad=0.15, dtheta_slosh_rad_s=0.20, cmd_ax_mps2=6.0)
    sn = sl.evaluate_step(f_tan_n=14.0, delta_f_n=6.5, delta_s_m=0.010)
    sp = sl.evaluate_step(f_tan_n=36.0)

    tr = SteppingStoneAndOcclusionTraversabilitySupervisor()
    wet = tr.evaluate(slope_deg=22.0, mu=0.30)
    occ = tr.evaluate(slope_deg=0.0, mu=0.70, cmd_vel_mps=1.8, blind_corner_dist_m=1.0)
    soc = tr.evaluate(slope_deg=0.0, mu=0.70, cmd_vel_mps=1.5, blind_corner_dist_m=8.0, dcpa_m=0.4, ttcpa_s=1.5)

    checks = [
        sh["safe"] and sh["verdict_code"] == 1 and sh["shaped_ax_mps2"] < 6.0 and sh["projected_wave_mm"] <= 14,
        sn["safe"] and sn["verdict_code"] == 2 and sn["unload_retract_m"] < 0.0,
        (not sp["safe"]) and sp["verdict_code"] == 3,
        (not wet["safe"]) and wet["verdict_code"] == 3,
        occ["safe"] and occ["verdict_code"] == 1 and occ["safe_vel_cap_mps"] < 1.8,
        soc["safe"] and soc["verdict_code"] == 1 and soc["safe_vel_cap_mps"] < 1.5,
    ]
    passed = sum(1 for c in checks if c)
    return {
        "ok": passed == len(checks),
        "checks_passed": passed,
        "checks_total": len(checks),
        "fpr": 0.0 if passed == len(checks) else 1.0,
        "fnr": 0.0 if passed == len(checks) else 1.0,
    }
