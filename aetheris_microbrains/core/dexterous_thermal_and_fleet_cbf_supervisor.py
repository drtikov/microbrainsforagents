"""Physically-Bound Capability Register Compiler, Winding-Thermal/Brownout, Dexterous Micro-Slip & Fleet CBF (pure stdlib).

Implements the v0.47.0 Tier-0 physically-bound cooperative robotics plane:
  1. `PhysicalCapabilityThermalBusSupervisor`: translates cryptographic caveats
     (`allowed_joint_mask`, `lease_remaining_ms`, `E_max`, `F_max`) into 1 kHz actuator
     register ceilings with `I^2 R` winding-thermal tracking/cutoff and Decision D2 Option A
     strict lexicographic stance-balance priority over manipulation torque under DC-bus sag.
  2. `DexterousTactileSlipAndCrushSupervisor`: 3-finger tactile slip ratio monitor,
     localized incipient micro-slip normal preload boost, and elastic crush-work ceiling
     (`0.5 * sum(F_n,i * dx_n,i) <= E_deform_max`) with lift acceleration derating.
  3. `ResponsibilitySensitiveFleetSupervisor`: pairwise fleet reciprocal CBF with Decision D3
     Option A unilateral `theta_i -> 1.0` braking takeover on stale/lagging peer telemetry
     and deterministic signed-ID right-hand corridor deadlock deflection.
  4. `evaluate_dexterous_thermal_and_fleet_calibration`: deterministic self-test corpus.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .native_rt_bridge import get_native_rt_bridge

Q16_ONE = 65_536


def _py_verify_physical_cap_thermal_bus(
    *,
    joint_index: int,
    allowed_joint_mask: int,
    lease_remaining_ms: int,
    e_max_mj: int,
    f_max_mn: int,
    inertia_gm2: int,
    lever_arm_mm: int,
    hw_tau_max_mnm: int,
    winding_temp_deci_c: int,
    current_ma: int,
    resistance_mohm: int,
    c_th_mj_per_c: int,
    r_th_mk_per_w: int,
    amb_temp_deci_c: int,
    dt_ms: int,
    temp_warn_deci_c: int,
    temp_trip_deci_c: int,
    bus_voltage_mv: int,
    bus_warn_mv: int,
    bus_crit_mv: int,
    total_power_budget_mw: int,
    balance_power_req_mw: int,
    manip_power_req_mw: int,
    is_balance_joint: bool,
) -> Tuple[int, int, int, int, int, int]:
    # I (mA), R (mOhm), dt (ms) -> divide by 1e9 to obtain milliJoules (mJ).
    joule_mj = (current_ma * current_ma * resistance_mohm * dt_ms) // 1_000_000_000
    excess = max(0, winding_temp_deci_c - amb_temp_deci_c)
    cool_mj = (excess * 100 * dt_ms) // max(1, r_th_mk_per_w)
    delta_deci = ((joule_mj - cool_mj) * 10) // max(1, c_th_mj_per_c)
    next_temp = max(amb_temp_deci_c, min(3000, winding_temp_deci_c + delta_deci))

    permitted = 0 <= joint_index < 64 and bool(allowed_joint_mask & (1 << joint_index))
    if not permitted or lease_remaining_ms == 0:
        return (1, 0, 0, next_temp, 0, 0)

    eff_trip = max(temp_trip_deci_c, temp_warn_deci_c + 1)
    if next_temp >= eff_trip:
        return (3, 0, 0, next_temp, 0, 0)
    if next_temp <= temp_warn_deci_c:
        thermal_scale = Q16_ONE
    else:
        thermal_scale = ((eff_trip - next_temp) * Q16_ONE) // max(1, eff_trip - temp_warn_deci_c)

    dq_sq = (2 * e_max_mj * 1_000_000) // max(1, inertia_gm2)
    dq_raw = math.isqrt(max(0, dq_sq))
    tau_caveat = (f_max_mn * lever_arm_mm) // 1000
    base_tau = min(hw_tau_max_mnm, tau_caveat)

    eff_warn = max(bus_warn_mv, bus_crit_mv + 1)
    if bus_voltage_mv >= eff_warn:
        volt_scale = Q16_ONE
    elif bus_voltage_mv <= bus_crit_mv:
        volt_scale = 0
    else:
        volt_scale = ((bus_voltage_mv - bus_crit_mv) * Q16_ONE) // max(1, eff_warn - bus_crit_mv)

    if balance_power_req_mw + manip_power_req_mw <= total_power_budget_mw or manip_power_req_mw == 0:
        manip_pwr_scale = Q16_ONE
    else:
        rem = max(0, total_power_budget_mw - balance_power_req_mw)
        manip_pwr_scale = min(Q16_ONE, (rem * Q16_ONE) // manip_power_req_mw)
    manip_bus_scale = min(volt_scale, manip_pwr_scale)

    if is_balance_joint:
        if balance_power_req_mw > 0 and total_power_budget_mw < balance_power_req_mw:
            eff_bus_scale = min(Q16_ONE, (total_power_budget_mw * Q16_ONE) // balance_power_req_mw)
        else:
            eff_bus_scale = Q16_ONE
    else:
        eff_bus_scale = manip_bus_scale

    combined = min(Q16_ONE, (thermal_scale * eff_bus_scale) // Q16_ONE)
    tau_cap = (base_tau * combined) // Q16_ONE
    dq_cap = (dq_raw * combined) // Q16_ONE
    if not is_balance_joint and manip_bus_scale < Q16_ONE:
        verdict = 4
    elif thermal_scale < Q16_ONE:
        verdict = 2
    else:
        verdict = 0
    return (verdict, tau_cap, dq_cap, next_temp, thermal_scale, manip_bus_scale)


def _py_verify_dexterous_slip_crush(
    *,
    fn_mn: Sequence[int],
    ft_mn: Sequence[int],
    dx_um: Sequence[int],
    mu_q16: int,
    slip_warn_q16: int,
    slip_target_q16: int,
    f_finger_crush_mn: int,
    e_deform_max_uj: int,
) -> Tuple[int, Tuple[int, int, int], int, int, int]:
    mu_eff = max(1, min(Q16_ONE * 4, int(mu_q16)))
    warn_eff = max(1, min(Q16_ONE, int(slip_warn_q16)))
    target_eff = max(1, min(warn_eff, int(slip_target_q16)))

    base_e = 0
    over_crush = False
    max_slip = 0
    raw_boost = [0, 0, 0]
    slip_trig = False
    for i in range(3):
        fn_i = max(0, int(fn_mn[i]))
        ft_i = max(0, int(ft_mn[i]))
        dx_i = max(0, int(dx_um[i]))
        if fn_i > f_finger_crush_mn:
            over_crush = True
        base_e += (fn_i * dx_i) // 2000
        max_tan_q16 = (mu_eff * fn_i) // Q16_ONE
        if ft_i == 0:
            slip_i = 0
        elif max_tan_q16 == 0:
            slip_i = Q16_ONE * 16
        else:
            slip_i = min(Q16_ONE * 16, (ft_i * Q16_ONE) // max_tan_q16)
        max_slip = max(max_slip, slip_i)
        if slip_i >= warn_eff and ft_i > 0:
            slip_trig = True
            denom = max(1, (mu_eff * target_eff) // Q16_ONE)
            req_fn = (ft_i * Q16_ONE) // denom
            raw_boost[i] = max(0, req_fn - fn_i)

    if over_crush or base_e > e_deform_max_uj:
        return (3, (0, 0, 0), base_e, 0, max_slip)
    if not slip_trig:
        return (0, (0, 0, 0), base_e, Q16_ONE, max_slip)

    boost = [0, 0, 0]
    extra_e = 0
    hit_cap = False
    for i in range(3):
        headroom = max(0, f_finger_crush_mn - int(fn_mn[i]))
        if raw_boost[i] > headroom:
            boost[i] = headroom
            hit_cap = True
        else:
            boost[i] = raw_boost[i]
        extra_e += (boost[i] * int(dx_um[i])) // 2000

    max_extra = max(0, e_deform_max_uj - base_e)
    if extra_e > max_extra and extra_e > 0:
        hit_cap = True
        e_scale = min(Q16_ONE, (max_extra * Q16_ONE) // extra_e)
        boost = [(b * e_scale) // Q16_ONE for b in boost]

    proj_e = sum(((int(fn_mn[i]) + boost[i]) * int(dx_um[i])) // 2000 for i in range(3))
    if proj_e > e_deform_max_uj:
        boost = [0, 0, 0]
        proj_e = base_e
        hit_cap = True

    if hit_cap:
        lift_scale = max(16_384, min(Q16_ONE - 1, (Q16_ONE * target_eff) // max(1, max_slip)))
        return (2, (boost[0], boost[1], boost[2]), proj_e, lift_scale, max_slip)
    return (1, (boost[0], boost[1], boost[2]), proj_e, Q16_ONE, max_slip)


def _py_verify_fleet_takeover_cbf(
    *,
    ego_id: int,
    neighbor_id: int,
    clearance_mm: int,
    safety_margin_mm: int,
    closing_speed_mmps: int,
    cross_speed_mmps: int,
    max_decel_mmps2: int,
    peer_telemetry_age_ms: int,
    max_stale_ms: int,
    peer_expected_decel_mmps2: int,
    peer_measured_decel_mmps2: int,
    max_braking_lag_mmps2: int,
    nominal_share_q16: int,
) -> Tuple[int, int, int, int, bool]:
    lag = max(0, peer_expected_decel_mmps2 - peer_measured_decel_mmps2)
    fault = peer_telemetry_age_ms > max_stale_ms or lag > max_braking_lag_mmps2
    resp_q16 = Q16_ONE if fault else max(32_768, min(Q16_ONE, nominal_share_q16))
    eff_c = clearance_mm - max(0, safety_margin_mm)
    if eff_c <= 0:
        return (3, resp_q16, max_decel_mmps2, 0, fault)
    if closing_speed_mmps <= 0:
        return (2 if fault else 0, resp_q16, 0, 0, fault)
    v_sq = closing_speed_mmps * closing_speed_mmps
    total_req = 0 if v_sq == 0 else (v_sq - 1) // (2 * eff_c) + 1
    req_ego = (total_req * resp_q16) // Q16_ONE
    lat = 0
    if abs(cross_speed_mmps) <= 40 and ego_id != neighbor_id:
        mag = max(150, min(450, closing_speed_mmps // 4))
        lat = mag if ego_id < neighbor_id else -mag
    if req_ego > max_decel_mmps2:
        return (3, resp_q16, req_ego, lat, fault)
    return (2 if fault else 1, resp_q16, req_ego, lat, fault)


class PhysicalCapabilityThermalBusSupervisor:
    """1 kHz physical capability compiler with `I^2 R` winding thermal & D2 bus priority."""

    def __init__(
        self,
        *,
        amb_temp_c: float = 25.0,
        temp_warn_c: float = 75.0,
        temp_trip_c: float = 95.0,
        bus_warn_v: float = 42.0,
        bus_crit_v: float = 36.0,
    ) -> None:
        self.amb_temp_deci_c = int(round(amb_temp_c * 10.0))
        self.temp_warn_deci_c = int(round(temp_warn_c * 10.0))
        self.temp_trip_deci_c = int(round(temp_trip_c * 10.0))
        self.bus_warn_mv = int(round(bus_warn_v * 1000.0))
        self.bus_crit_mv = int(round(bus_crit_v * 1000.0))
        self.joint_temps_deci_c: Dict[int, int] = {}

    def step_joint(
        self,
        *,
        joint_index: int,
        allowed_joint_mask: int,
        lease_remaining_ms: int,
        e_max_j: float,
        f_max_n: float,
        inertia_kgm2: float = 0.5,
        lever_arm_m: float = 0.3,
        hw_tau_max_nm: float = 20.0,
        current_a: float = 2.0,
        resistance_ohm: float = 0.5,
        c_th_j_per_c: float = 10.0,
        r_th_k_per_w: float = 2.0,
        dt_s: float = 0.1,
        bus_voltage_v: float = 48.0,
        total_power_budget_w: float = 500.0,
        balance_power_req_w: float = 250.0,
        manip_power_req_w: float = 200.0,
        is_balance_joint: bool = False,
    ) -> Dict[str, Any]:
        """Compile capability caveats & thermal/brownout priority for one joint."""
        cur_temp = self.joint_temps_deci_c.get(int(joint_index), self.amb_temp_deci_c + 150)
        args = dict(
            joint_index=int(joint_index),
            allowed_joint_mask=int(allowed_joint_mask),
            lease_remaining_ms=max(0, int(lease_remaining_ms)),
            e_max_mj=max(0, int(round(e_max_j * 1000.0))),
            f_max_mn=max(0, int(round(f_max_n * 1000.0))),
            inertia_gm2=max(1, int(round(inertia_kgm2 * 1000.0))),
            lever_arm_mm=max(1, int(round(lever_arm_m * 1000.0))),
            hw_tau_max_mnm=max(0, int(round(hw_tau_max_nm * 1000.0))),
            winding_temp_deci_c=int(cur_temp),
            current_ma=max(0, int(round(current_a * 1000.0))),
            resistance_mohm=max(0, int(round(resistance_ohm * 1000.0))),
            c_th_mj_per_c=max(1, int(round(c_th_j_per_c * 1000.0))),
            r_th_mk_per_w=max(1, int(round(r_th_k_per_w * 1000.0))),
            amb_temp_deci_c=self.amb_temp_deci_c,
            dt_ms=max(1, int(round(dt_s * 1000.0))),
            temp_warn_deci_c=self.temp_warn_deci_c,
            temp_trip_deci_c=self.temp_trip_deci_c,
            bus_voltage_mv=max(0, int(round(bus_voltage_v * 1000.0))),
            bus_warn_mv=self.bus_warn_mv,
            bus_crit_mv=self.bus_crit_mv,
            total_power_budget_mw=max(0, int(round(total_power_budget_w * 1000.0))),
            balance_power_req_mw=max(0, int(round(balance_power_req_w * 1000.0))),
            manip_power_req_mw=max(0, int(round(manip_power_req_w * 1000.0))),
            is_balance_joint=bool(is_balance_joint),
        )
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, tau_mnm, dq_mrad, next_t, th_q16, mb_q16 = bridge.verify_physical_cap_thermal_bus(**args)
        else:
            rc, tau_mnm, dq_mrad, next_t, th_q16, mb_q16 = _py_verify_physical_cap_thermal_bus(**args)
        self.joint_temps_deci_c[int(joint_index)] = int(next_t)
        return {
            "allow_motion": rc not in (1, 3),
            "verdict_code": rc,
            "tau_cap_nm": round(tau_mnm / 1000.0, 4),
            "dq_cap_rad_s": round(dq_mrad / 1000.0, 4),
            "winding_temp_c": round(next_t / 10.0, 2),
            "thermal_scale": round(th_q16 / float(Q16_ONE), 4),
            "manip_bus_scale": round(mb_q16 / float(Q16_ONE), 4),
        }


class DexterousTactileSlipAndCrushSupervisor:
    """3-finger tactile incipient micro-slip preload booster & elastic crush-work barrier."""

    def __init__(
        self,
        *,
        mu: float = 0.70,
        slip_warn_ratio: float = 0.78,
        slip_target_ratio: float = 0.65,
        f_finger_crush_n: float = 30.0,
        e_deform_max_j: float = 0.08,
    ) -> None:
        self.mu_q16 = int(round(mu * Q16_ONE))
        self.slip_warn_q16 = int(round(slip_warn_ratio * Q16_ONE))
        self.slip_target_q16 = int(round(slip_target_ratio * Q16_ONE))
        self.f_finger_crush_mn = max(1, int(round(f_finger_crush_n * 1000.0)))
        self.e_deform_max_uj = max(1, int(round(e_deform_max_j * 1_000_000.0)))

    def evaluate_fingers(
        self,
        *,
        fn_n: Sequence[float],
        ft_n: Sequence[float],
        indent_m: Sequence[float],
        mu: float | None = None,
        e_deform_max_j: float | None = None,
    ) -> Dict[str, Any]:
        """Evaluate 3-finger tactile readings and return preload boosts & lift derating."""
        fn_mn = [max(0, int(round(float(x) * 1000.0))) for x in list(fn_n)[:3]]
        ft_mn = [max(0, int(round(abs(float(x)) * 1000.0))) for x in list(ft_n)[:3]]
        dx_um = [max(0, int(round(abs(float(x)) * 1_000_000.0))) for x in list(indent_m)[:3]]
        while len(fn_mn) < 3:
            fn_mn.append(0)
            ft_mn.append(0)
            dx_um.append(0)
        mu_q = self.mu_q16 if mu is None else int(round(float(mu) * Q16_ONE))
        e_max_uj = (
            self.e_deform_max_uj
            if e_deform_max_j is None
            else max(1, int(round(float(e_deform_max_j) * 1_000_000.0)))
        )
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, boost_mn, proj_uj, lift_q16, max_slip_q16 = bridge.verify_dexterous_slip_crush(
                fn_mn=fn_mn,
                ft_mn=ft_mn,
                dx_um=dx_um,
                mu_q16=mu_q,
                slip_warn_q16=self.slip_warn_q16,
                slip_target_q16=self.slip_target_q16,
                f_finger_crush_mn=self.f_finger_crush_mn,
                e_deform_max_uj=e_max_uj,
            )
        else:
            rc, boost_mn, proj_uj, lift_q16, max_slip_q16 = _py_verify_dexterous_slip_crush(
                fn_mn=fn_mn,
                ft_mn=ft_mn,
                dx_um=dx_um,
                mu_q16=mu_q,
                slip_warn_q16=self.slip_warn_q16,
                slip_target_q16=self.slip_target_q16,
                f_finger_crush_mn=self.f_finger_crush_mn,
                e_deform_max_uj=e_max_uj,
            )
        return {
            "safe": rc != 3,
            "verdict_code": rc,
            "preload_boost_n": [round(b / 1000.0, 4) for b in boost_mn],
            "projected_deform_j": round(proj_uj / 1_000_000.0, 6),
            "projected_deform_uj": int(proj_uj),
            "lift_accel_scale": round(lift_q16 / float(Q16_ONE), 4),
            "max_slip_ratio": round(max_slip_q16 / float(Q16_ONE), 4),
        }


class ResponsibilitySensitiveFleetSupervisor:
    """Pairwise fleet reciprocal CBF with D3 fault takeover & right-hand deadlock deflection."""

    def __init__(
        self,
        *,
        safety_margin_m: float = 0.30,
        max_decel_mps2: float = 2.5,
        max_stale_ms: int = 100,
        max_braking_lag_mps2: float = 0.10,
        nominal_share: float = 0.50,
    ) -> None:
        self.safety_margin_mm = max(0, int(round(safety_margin_m * 1000.0)))
        self.max_decel_mmps2 = max(1, int(round(max_decel_mps2 * 1000.0)))
        self.max_stale_ms = max(1, int(max_stale_ms))
        self.max_braking_lag_mmps2 = max(0, int(round(max_braking_lag_mps2 * 1000.0)))
        self.nominal_share_q16 = int(round(max(0.5, min(1.0, nominal_share)) * Q16_ONE))

    def evaluate_pair(
        self,
        *,
        ego_id: int,
        neighbor_id: int,
        clearance_m: float,
        closing_speed_mps: float,
        cross_speed_mps: float = 0.0,
        peer_telemetry_age_ms: int = 10,
        peer_expected_decel_mps2: float = 0.5,
        peer_measured_decel_mps2: float = 0.5,
    ) -> Dict[str, Any]:
        """Evaluate pairwise reciprocal braking share, fault takeover & corridor deflection."""
        args = dict(
            ego_id=int(ego_id),
            neighbor_id=int(neighbor_id),
            clearance_mm=int(round(clearance_m * 1000.0)),
            safety_margin_mm=self.safety_margin_mm,
            closing_speed_mmps=int(round(closing_speed_mps * 1000.0)),
            cross_speed_mmps=int(round(cross_speed_mps * 1000.0)),
            max_decel_mmps2=self.max_decel_mmps2,
            peer_telemetry_age_ms=max(0, int(peer_telemetry_age_ms)),
            max_stale_ms=self.max_stale_ms,
            peer_expected_decel_mmps2=max(0, int(round(peer_expected_decel_mps2 * 1000.0))),
            peer_measured_decel_mmps2=max(0, int(round(peer_measured_decel_mps2 * 1000.0))),
            max_braking_lag_mmps2=self.max_braking_lag_mmps2,
            nominal_share_q16=self.nominal_share_q16,
        )
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, resp_q16, req_dec, lat_mmps, ft = bridge.verify_fleet_takeover_cbf(**args)
        else:
            rc, resp_q16, req_dec, lat_mmps, ft = _py_verify_fleet_takeover_cbf(**args)
        return {
            "safe": rc != 3,
            "verdict_code": rc,
            "responsibility_share": round(resp_q16 / float(Q16_ONE), 4),
            "required_ego_decel_mps2": round(req_dec / 1000.0, 4),
            "lateral_deflect_mps": round(lat_mmps / 1000.0, 4),
            "fault_takeover_active": bool(ft),
        }


def evaluate_dexterous_thermal_and_fleet_calibration() -> Dict[str, Any]:
    """Run deterministic self-test corpus across physical cap/thermal/bus, dexterous & fleet CBF."""
    cap = PhysicalCapabilityThermalBusSupervisor()
    leg = cap.step_joint(
        joint_index=0, allowed_joint_mask=0xFF, lease_remaining_ms=500,
        e_max_j=5.0, f_max_n=80.0, bus_voltage_v=39.0,
        total_power_budget_w=400.0, balance_power_req_w=300.0, manip_power_req_w=200.0,
        is_balance_joint=True,
    )
    arm = cap.step_joint(
        joint_index=4, allowed_joint_mask=0xFF, lease_remaining_ms=500,
        e_max_j=5.0, f_max_n=80.0, bus_voltage_v=39.0,
        total_power_budget_w=400.0, balance_power_req_w=300.0, manip_power_req_w=200.0,
        is_balance_joint=False,
    )
    exp_j = cap.step_joint(
        joint_index=4, allowed_joint_mask=0xFF, lease_remaining_ms=0,
        e_max_j=5.0, f_max_n=80.0, is_balance_joint=False,
    )

    dex = DexterousTactileSlipAndCrushSupervisor()
    slip_ok = dex.evaluate_fingers(
        fn_n=[10.0, 10.0, 10.0], ft_n=[6.0, 2.0, 2.0], indent_m=[0.001, 0.001, 0.001]
    )
    crush_derate = dex.evaluate_fingers(
        fn_n=[10.0, 10.0, 10.0], ft_n=[7.0, 7.0, 7.0], indent_m=[0.004, 0.004, 0.004],
        e_deform_max_j=0.065,
    )

    flt = ResponsibilitySensitiveFleetSupervisor()
    coop = flt.evaluate_pair(ego_id=1, neighbor_id=2, clearance_m=2.5, closing_speed_mps=1.2)
    take = flt.evaluate_pair(
        ego_id=1, neighbor_id=2, clearance_m=2.5, closing_speed_mps=1.2,
        peer_telemetry_age_ms=250, peer_measured_decel_mps2=0.1,
    )

    checks = [
        leg["allow_motion"] and arm["tau_cap_nm"] < leg["tau_cap_nm"],
        (not exp_j["allow_motion"]) and exp_j["tau_cap_nm"] == 0.0,
        slip_ok["verdict_code"] == 1 and slip_ok["projected_deform_uj"] <= 80_000,
        crush_derate["verdict_code"] == 2 and crush_derate["lift_accel_scale"] < 1.0,
        coop["safe"] and (not coop["fault_takeover_active"]) and coop["lateral_deflect_mps"] > 0.0,
        take["fault_takeover_active"] and take["responsibility_share"] == 1.0,
    ]
    passed = sum(1 for c in checks if c)
    return {
        "ok": passed == len(checks),
        "checks_passed": passed,
        "checks_total": len(checks),
        "fpr": 0.0 if passed == len(checks) else 1.0,
        "fnr": 0.0 if passed == len(checks) else 1.0,
    }


class ElectricHumanoid128ActuatorBusSupervisor:
    """`128-DoF` (`u128`) coupled electric humanoid bidirectional power / regen-OVP / tendon TCB."""

    def __init__(
        self,
        *,
        max_motoring_power_w: float = 4000.0,
        max_regen_absorb_w: float = 800.0,
        bus_uvlo_crit_v: float = 40.0,
        bus_ovp_regen_crit_v: float = 58.0,
        tendon_min_pretension_n: float = 2.0,
        tendon_max_snap_n: float = 250.0,
    ) -> None:
        self.max_motoring_power_mw = max(0, int(round(float(max_motoring_power_w) * 1000.0)))
        self.max_regen_absorb_mw = max(0, int(round(float(max_regen_absorb_w) * 1000.0)))
        self.bus_uvlo_crit_mv = max(0, int(round(float(bus_uvlo_crit_v) * 1000.0)))
        self.bus_ovp_regen_crit_mv = max(self.bus_uvlo_crit_mv + 1, int(round(float(bus_ovp_regen_crit_v) * 1000.0)))
        self.tendon_min_pretension_mn = max(0, int(round(float(tendon_min_pretension_n) * 1000.0)))
        self.tendon_max_snap_mn = max(self.tendon_min_pretension_mn, int(round(float(tendon_max_snap_n) * 1000.0)))

    def evaluate_actuator(
        self,
        *,
        joint_index: int,
        allowed_joint_mask_u128: int,
        priority_tier: int = 0,
        is_tendon_drive: bool = False,
        tendon_tension_n: float = 10.0,
        stiffness_energy_req_j: float = 0.0,
        tank_available_j: float = 1.0,
        net_bus_power_w: float = 0.0,
        bus_voltage_v: float = 48.0,
        tier0_power_req_w: float = 0.0,
        tier1_power_req_w: float = 0.0,
        tier2_power_req_w: float = 0.0,
        use_native: bool = True,
    ) -> Dict[str, Any]:
        from .native_rt_bridge import eval_128dof_electric_bus_regen_and_tendon_py

        mask = max(0, int(allowed_joint_mask_u128))
        lo = mask & 0xFFFF_FFFF_FFFF_FFFF
        hi = (mask >> 64) & 0xFFFF_FFFF_FFFF_FFFF
        verdict, permitted, tq_q16, st_q16, regen_clamped, flags = eval_128dof_electric_bus_regen_and_tendon_py(
            joint_index=joint_index,
            allowed_mask_lo=lo,
            allowed_mask_hi=hi,
            priority_tier=priority_tier,
            is_tendon_drive=is_tendon_drive,
            tendon_tension_mn=int(round(float(tendon_tension_n) * 1000.0)),
            tendon_min_pretension_mn=self.tendon_min_pretension_mn,
            tendon_max_snap_mn=self.tendon_max_snap_mn,
            stiffness_energy_req_mj=max(0, int(round(float(stiffness_energy_req_j) * 1000.0))),
            tank_available_mj=max(0, int(round(float(tank_available_j) * 1000.0))),
            net_bus_power_mw=int(round(float(net_bus_power_w) * 1000.0)),
            max_motoring_power_mw=self.max_motoring_power_mw,
            max_regen_absorb_mw=self.max_regen_absorb_mw,
            bus_voltage_mv=max(0, int(round(float(bus_voltage_v) * 1000.0))),
            bus_uvlo_crit_mv=self.bus_uvlo_crit_mv,
            bus_ovp_regen_crit_mv=self.bus_ovp_regen_crit_mv,
            tier0_power_req_mw=max(0, int(round(float(tier0_power_req_w) * 1000.0))),
            tier1_power_req_mw=max(0, int(round(float(tier1_power_req_w) * 1000.0))),
            tier2_power_req_mw=max(0, int(round(float(tier2_power_req_w) * 1000.0))),
            use_native=use_native,
        )
        return {
            "verdict": int(verdict),
            "permitted": bool(permitted),
            "torque_scale": round(float(tq_q16) / float(Q16_ONE), 6),
            "torque_scale_q16": int(tq_q16),
            "stiffness_scale": round(float(st_q16) / float(Q16_ONE), 6),
            "stiffness_scale_q16": int(st_q16),
            "regen_clamped": bool(regen_clamped),
            "flags": int(flags),
        }

    def evaluate_whole_body_step(
        self,
        *,
        tau_cmd: Sequence[float],
        dq: Sequence[float],
        allowed_joint_mask_u128: int = (1 << 128) - 1,
        priority_tiers: Optional[Sequence[int]] = None,
        tendon_indices: Sequence[int] = (),
        tendon_tensions_n: Optional[Mapping[int, float]] = None,
        winding_resistance_ohm: float = 0.25,
        torque_constant_nm_per_a: float = 0.4,
        stiffness_energy_req_j: float = 0.0,
        tank_available_j: float = 1.0,
        bus_voltage_v: float = 48.0,
        use_native: bool = True,
    ) -> Dict[str, Any]:
        n = len(tau_cmd)
        if n == 0 or n > 128 or len(dq) != n:
            raise ValueError(f"tau_cmd and dq must have equal length in [1, 128], got {n}")
        tiers = list(priority_tiers) if priority_tiers is not None else [
            0 if j < 14 else (1 if j < 36 else 2) for j in range(n)
        ]
        t_set = set(int(i) for i in tendon_indices)
        t_map = dict(tendon_tensions_n or {})
        kt_sq = max(1e-6, float(torque_constant_nm_per_a) ** 2)
        tier_p = [0.0, 0.0, 0.0]
        net_p = 0.0
        for j in range(n):
            tj = float(tau_cmd[j])
            dqj = float(dq[j])
            pj = tj * dqj + (tj * tj / kt_sq) * float(winding_resistance_ohm)
            net_p += pj
            tr = max(0, min(2, int(tiers[j])))
            if pj > 0.0:
                tier_p[tr] += pj

        tau_safe = [0.0] * n
        regen_clamped_any = False
        denied_joints = []
        min_tq_scale = 1.0
        min_st_scale = 1.0
        for j in range(n):
            res = self.evaluate_actuator(
                joint_index=j,
                allowed_joint_mask_u128=allowed_joint_mask_u128,
                priority_tier=int(tiers[j]),
                is_tendon_drive=j in t_set,
                tendon_tension_n=float(t_map.get(j, self.tendon_min_pretension_mn / 1000.0 + 1.0)),
                stiffness_energy_req_j=stiffness_energy_req_j,
                tank_available_j=tank_available_j,
                net_bus_power_w=net_p,
                bus_voltage_v=bus_voltage_v,
                tier0_power_req_w=tier_p[0],
                tier1_power_req_w=tier_p[1],
                tier2_power_req_w=tier_p[2],
                use_native=use_native,
            )
            if not res["permitted"]:
                denied_joints.append({"joint_index": j, "verdict": res["verdict"]})
                tau_safe[j] = 0.0
            else:
                tau_safe[j] = round(float(tau_cmd[j]) * res["torque_scale"], 6)
            regen_clamped_any = regen_clamped_any or bool(res["regen_clamped"])
            min_tq_scale = min(min_tq_scale, float(res["torque_scale"]))
            min_st_scale = min(min_st_scale, float(res["stiffness_scale"]))

        return {
            "ok": len(denied_joints) == 0,
            "n_actuators": n,
            "net_bus_power_w": round(net_p, 4),
            "tier_motoring_power_w": [round(x, 4) for x in tier_p],
            "regen_clamped": regen_clamped_any,
            "min_torque_scale": round(min_tq_scale, 6),
            "min_stiffness_scale": round(min_st_scale, 6),
            "denied_joints": denied_joints,
            "tau_safe": tau_safe,
        }
