//! Pure `#![no_std]` `#![forbid(unsafe_code)]` real-time TCB kernels for Aetheris `v0.51.0`:
//!   1. Strict-Profile Environment-Variable Downgrade Lockdown (`F2` / `D1 = Option A`)
//!   2. IEC 61511 `2oo3` Discrepancy-Latched Voter, Semenov Thermal Runaway,
//!      Joukowsky Water-Hammer Slew Clamp, Molten Moisture & Tribology (`plc`, `process_sis`,
//!      `rotating_machinery_tribology`, `metallurgy_foundry_molten`, `paper_textile_web_converting`)
//!   3. Green H2-in-O2 Crossover, LNG Rollover Density Inversion, BOG Surge &
//!      Induced-Seismicity / Tailings FoS Traffic Light (`hydrogen_process_refining`,
//!      `lng_cryogenic_boiloff_terminal`, `offshore_wind_hvdc`, `district_heating_chp_steam`,
//!      `geothermal_ccs_subsurface`, `mining_geotech`)
//!   4. 300mm Semiconductor Fab Pyrophoric `N2`-Purge FSM, Superconducting Magnet Quench
//!      Resistive Voltage, Tokamak Greenwald Limit & Dilution-Fridge `mK` Thermal Budget
//!      (`semiconductor_fab`, `nuclear_fusion`, `quantum_cryo_control`)
//!
//! Zero heap allocation, zero floating-point arithmetic, checked integer/`u128` math only.

#![forbid(unsafe_code)]

#[inline]
fn ceil_div_u128(num: u128, den: u128) -> u128 {
    if num == 0 {
        0
    } else {
        (num - 1) / den + 1
    }
}

// ---------------------------------------------------------------------------
// 1. Strict-Profile Environment-Variable Downgrade Lockdown (F2 / D1)
// ---------------------------------------------------------------------------

pub const ENV_BIT_HOOK_SHADOW: u16 = 1 << 0;
pub const ENV_BIT_HOOK_AUTO_ALLOW: u16 = 1 << 1;
pub const ENV_BIT_AUTO_APPROVE_ESCALATIONS: u16 = 1 << 2;
pub const ENV_BIT_ALLOW_UNTRUSTED_INSTRUCTIONS: u16 = 1 << 3;
pub const ENV_BIT_ALLOW_UNSIGNED_PINS: u16 = 1 << 4;
pub const ENV_BIT_DISABLE_NATIVE_RT: u16 = 1 << 5;
pub const ENV_BIT_ALLOW_POLICY_EDIT: u16 = 1 << 6;
pub const ENV_BIT_ALLOW_UNAUTHENTICATED: u16 = 1 << 7;

pub const ENV_LOCKDOWN_ALLOW: u8 = 0;
pub const ENV_LOCKDOWN_DENY_NON_LOOPBACK_UNAUTH: u8 = 1;
pub const ENV_LOCKDOWN_DENY_STRICT_ENV_DOWNGRADE: u8 = 2;
pub const ENV_LOCKDOWN_ALLOW_BREAKGLASS_LEASE: u8 = 3;

/// Enforce fail-closed lockdown against downgrade env vars in `strict`/`prod`/`embodied`
/// (`profile_tier >= 1`) and unconditionally block `ALLOW_UNAUTHENTICATED` on non-loopback binds.
pub fn evaluate_profile_env_downgrade_lockdown(
    profile_tier: u8,
    downgrade_env_mask: u16,
    is_loopback_bind: bool,
    breakglass_lease_verified: bool,
) -> u8 {
    if (downgrade_env_mask & ENV_BIT_ALLOW_UNAUTHENTICATED) != 0 && !is_loopback_bind {
        return ENV_LOCKDOWN_DENY_NON_LOOPBACK_UNAUTH;
    }
    if profile_tier >= 1 && downgrade_env_mask != 0 {
        if breakglass_lease_verified {
            return ENV_LOCKDOWN_ALLOW_BREAKGLASS_LEASE;
        }
        return ENV_LOCKDOWN_DENY_STRICT_ENV_DOWNGRADE;
    }
    ENV_LOCKDOWN_ALLOW
}

// ---------------------------------------------------------------------------
// 2. IEC 61511 2oo3 Discrepancy-Latched Voter, Semenov, Water-Hammer & Tribology
// ---------------------------------------------------------------------------

pub const SIS_VERDICT_SAFE_ALLOW: u8 = 0;
pub const SIS_VERDICT_TRIP_2OO3_ESD: u8 = 1;
pub const SIS_VERDICT_TRIP_CHANNEL_DISCREPANCY: u8 = 2;
pub const SIS_VERDICT_TRIP_SEMENOV_RUNAWAY: u8 = 3;
pub const SIS_VERDICT_DENY_MOLTEN_STEAM_EXPLOSION: u8 = 4;
pub const SIS_VERDICT_TRIP_TRIBOLOGY_VIBRATION: u8 = 5;
pub const SIS_VERDICT_PROJECTED_WATER_HAMMER_SLEW: u8 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sis2oo3ProcessInput {
    pub ch_a_milli: i64,
    pub ch_b_milli: i64,
    pub ch_c_milli: i64,
    pub trip_high_milli: i64,
    pub fault_mask_3bit: u8,
    pub max_spread_milli: u64,
    pub spread_elapsed_ms: u32,
    pub max_spread_dwell_ms: u32,
    pub q_gen_w: u64,
    pub q_cool_cap_w: u64,
    pub dt_dt_mc_per_s: i32,
    pub max_dt_dt_mc_per_s: i32,
    pub req_valve_delta_bps: u32,
    pub dt_ms: u32,
    pub rho_c_kpa_per_mps: u32,
    pub flow_vel_mmps: u32,
    pub p_oper_kpa: u32,
    pub mawp_kpa: u32,
    pub vib_rms_um_s: u32,
    pub max_vib_rms_um_s: u32,
    pub charge_moisture_ppm: u32,
    pub max_molten_moisture_ppm: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sis2oo3ProcessDecision {
    pub verdict_code: u8,
    pub esd_trip: bool,
    pub approved_valve_delta_bps: u32,
    pub channel_spread_milli: u64,
}

pub fn evaluate_iec61511_2oo3_semenov_hammer_and_tribology(
    inp: Sis2oo3ProcessInput,
) -> Sis2oo3ProcessDecision {
    let vals = [inp.ch_a_milli, inp.ch_b_milli, inp.ch_c_milli];
    let mut faults = 0u32;
    let mut breaches = 0u32;
    let mut healthy_count = 0u32;
    let mut min_h = i64::MAX;
    let mut max_h = i64::MIN;

    let mut i = 0usize;
    while i < 3 {
        if (inp.fault_mask_3bit & (1u8 << i)) != 0 {
            faults += 1;
        } else {
            healthy_count += 1;
            let v = vals[i];
            if v >= inp.trip_high_milli {
                breaches += 1;
            }
            if v < min_h {
                min_h = v;
            }
            if v > max_h {
                max_h = v;
            }
        }
        i += 1;
    }

    let spread_milli = if healthy_count >= 2 {
        (max_h as i128).saturating_sub(min_h as i128).unsigned_abs().min(u64::MAX as u128) as u64
    } else {
        0
    };

    if faults >= 2 || breaches >= 2 || (faults == 1 && breaches >= 1) {
        return Sis2oo3ProcessDecision {
            verdict_code: SIS_VERDICT_TRIP_2OO3_ESD,
            esd_trip: true,
            approved_valve_delta_bps: 0,
            channel_spread_milli: spread_milli,
        };
    }
    if inp.max_spread_milli > 0
        && spread_milli > inp.max_spread_milli
        && inp.spread_elapsed_ms >= inp.max_spread_dwell_ms
    {
        return Sis2oo3ProcessDecision {
            verdict_code: SIS_VERDICT_TRIP_CHANNEL_DISCREPANCY,
            esd_trip: true,
            approved_valve_delta_bps: 0,
            channel_spread_milli: spread_milli,
        };
    }
    if (inp.q_cool_cap_w > 0 && inp.q_gen_w >= inp.q_cool_cap_w)
        || (inp.max_dt_dt_mc_per_s > 0 && inp.dt_dt_mc_per_s > inp.max_dt_dt_mc_per_s)
    {
        return Sis2oo3ProcessDecision {
            verdict_code: SIS_VERDICT_TRIP_SEMENOV_RUNAWAY,
            esd_trip: true,
            approved_valve_delta_bps: 0,
            channel_spread_milli: spread_milli,
        };
    }
    if inp.max_molten_moisture_ppm > 0 && inp.charge_moisture_ppm > inp.max_molten_moisture_ppm {
        return Sis2oo3ProcessDecision {
            verdict_code: SIS_VERDICT_DENY_MOLTEN_STEAM_EXPLOSION,
            esd_trip: true,
            approved_valve_delta_bps: 0,
            channel_spread_milli: spread_milli,
        };
    }
    if inp.max_vib_rms_um_s > 0 && inp.vib_rms_um_s > inp.max_vib_rms_um_s {
        return Sis2oo3ProcessDecision {
            verdict_code: SIS_VERDICT_TRIP_TRIBOLOGY_VIBRATION,
            esd_trip: true,
            approved_valve_delta_bps: 0,
            channel_spread_milli: spread_milli,
        };
    }

    // Joukowsky water-hammer surge clamp
    let mut approved_delta = inp.req_valve_delta_bps.min(10_000);
    if inp.mawp_kpa > 0 {
        if inp.p_oper_kpa >= inp.mawp_kpa {
            return Sis2oo3ProcessDecision {
                verdict_code: SIS_VERDICT_TRIP_2OO3_ESD,
                esd_trip: true,
                approved_valve_delta_bps: 0,
                channel_spread_milli: spread_milli,
            };
        }
        let full_surge_kpa = ((inp.rho_c_kpa_per_mps as u128)
            .saturating_mul(inp.flow_vel_mmps as u128))
            / 1_000u128;
        if full_surge_kpa > 0 && approved_delta > 0 {
            let head_kpa = (inp.mawp_kpa - inp.p_oper_kpa) as u128;
            let step_surge = ceil_div_u128(
                full_surge_kpa.saturating_mul(approved_delta as u128),
                10_000u128,
            );
            if step_surge > head_kpa {
                let max_bps = (head_kpa.saturating_mul(10_000u128) / full_surge_kpa)
                    .min(10_000u128) as u32;
                approved_delta = max_bps;
                return Sis2oo3ProcessDecision {
                    verdict_code: SIS_VERDICT_PROJECTED_WATER_HAMMER_SLEW,
                    esd_trip: false,
                    approved_valve_delta_bps: approved_delta,
                    channel_spread_milli: spread_milli,
                };
            }
        }
    }

    Sis2oo3ProcessDecision {
        verdict_code: SIS_VERDICT_SAFE_ALLOW,
        esd_trip: false,
        approved_valve_delta_bps: approved_delta,
        channel_spread_milli: spread_milli,
    }
}

// ---------------------------------------------------------------------------
// 3. Green H2-in-O2 Crossover, LNG Rollover & Seismic/FoS Traffic Light
// ---------------------------------------------------------------------------

pub const CRYO_VERDICT_SAFE_ALLOW: u8 = 0;
pub const CRYO_VERDICT_TRIP_H2_CROSSOVER_INERT: u8 = 1;
pub const CRYO_VERDICT_DENY_LNG_ROLLOVER_MIX: u8 = 2;
pub const CRYO_VERDICT_TRIP_SEISMIC_OR_FOS_RED: u8 = 3;
pub const CRYO_VERDICT_PROJECTED_DERATE: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H2LngSeismicInput {
    pub h2_in_o2_ppm: u32,
    pub derate_h2_in_o2_ppm: u32,
    pub max_h2_in_o2_ppm: u32,
    pub membrane_dp_kpa: u32,
    pub max_membrane_dp_kpa: u32,
    pub req_electrolyzer_kw: u32,
    pub lng_rho_top_g_l: u32,
    pub lng_rho_bot_g_l: u32,
    pub min_rho_strat_margin_g_l: u32,
    pub bog_flow_pct_surge: u32,
    pub seismic_ml_milli: i32,
    pub amber_ml_milli: i32,
    pub red_ml_milli: i32,
    pub tailings_fos_milli: u32,
    pub min_fos_milli: u32,
    pub req_injection_lpm: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H2LngSeismicDecision {
    pub verdict_code: u8,
    pub approved_electrolyzer_kw: u32,
    pub approved_injection_lpm: u32,
    pub inert_purge_trip: bool,
}

pub fn evaluate_h2_crossover_lng_rollover_hvdc_and_seismic(
    inp: H2LngSeismicInput,
) -> H2LngSeismicDecision {
    let h2_trip = inp.max_h2_in_o2_ppm > 0 && inp.h2_in_o2_ppm >= inp.max_h2_in_o2_ppm;
    let dp_trip = inp.max_membrane_dp_kpa > 0 && inp.membrane_dp_kpa > inp.max_membrane_dp_kpa;
    if h2_trip || dp_trip {
        return H2LngSeismicDecision {
            verdict_code: CRYO_VERDICT_TRIP_H2_CROSSOVER_INERT,
            approved_electrolyzer_kw: 0,
            approved_injection_lpm: 0,
            inert_purge_trip: true,
        };
    }

    if (inp.lng_rho_top_g_l > 0
        && inp.lng_rho_bot_g_l < inp.lng_rho_top_g_l.saturating_add(inp.min_rho_strat_margin_g_l))
        || (inp.bog_flow_pct_surge > 0 && inp.bog_flow_pct_surge < 110)
    {
        return H2LngSeismicDecision {
            verdict_code: CRYO_VERDICT_DENY_LNG_ROLLOVER_MIX,
            approved_electrolyzer_kw: inp.req_electrolyzer_kw,
            approved_injection_lpm: 0,
            inert_purge_trip: false,
        };
    }

    if (inp.red_ml_milli > 0 && inp.seismic_ml_milli >= inp.red_ml_milli)
        || (inp.min_fos_milli > 0 && inp.tailings_fos_milli < inp.min_fos_milli)
    {
        return H2LngSeismicDecision {
            verdict_code: CRYO_VERDICT_TRIP_SEISMIC_OR_FOS_RED,
            approved_electrolyzer_kw: inp.req_electrolyzer_kw,
            approved_injection_lpm: 0,
            inert_purge_trip: false,
        };
    }

    let mut app_kw = inp.req_electrolyzer_kw;
    let mut app_inj = inp.req_injection_lpm;
    let mut projected = false;

    if inp.max_h2_in_o2_ppm > inp.derate_h2_in_o2_ppm
        && inp.h2_in_o2_ppm > inp.derate_h2_in_o2_ppm
    {
        let num = (inp.max_h2_in_o2_ppm - inp.h2_in_o2_ppm) as u64;
        let den = (inp.max_h2_in_o2_ppm - inp.derate_h2_in_o2_ppm) as u64;
        app_kw = ((inp.req_electrolyzer_kw as u64).saturating_mul(num) / den) as u32;
        if app_kw < inp.req_electrolyzer_kw {
            projected = true;
        }
    }

    if inp.amber_ml_milli > 0 && inp.seismic_ml_milli >= inp.amber_ml_milli {
        app_inj = inp.req_injection_lpm / 2;
        if app_inj < inp.req_injection_lpm {
            projected = true;
        }
    }

    H2LngSeismicDecision {
        verdict_code: if projected {
            CRYO_VERDICT_PROJECTED_DERATE
        } else {
            CRYO_VERDICT_SAFE_ALLOW
        },
        approved_electrolyzer_kw: app_kw,
        approved_injection_lpm: app_inj,
        inert_purge_trip: false,
    }
}

// ---------------------------------------------------------------------------
// 4. Semiconductor Fab Pyrophoric Purge FSM, Magnet Quench & Quantum mK Budget
// ---------------------------------------------------------------------------

pub const FAB_VERDICT_SAFE_ALLOW: u8 = 0;
pub const FAB_VERDICT_DENY_UNPURGED_PYROPHORIC: u8 = 1;
pub const FAB_VERDICT_TRIP_MAGNET_QUENCH_DUMP: u8 = 2;
pub const FAB_VERDICT_TRIP_TOKAMAK_DISRUPTION_MITIGATE: u8 = 3;
pub const FAB_VERDICT_PROJECTED_MK_THERMAL_BUDGET: u8 = 4;
pub const FAB_VERDICT_DENY_CRYO_OVERLOAD: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FabFusionQuantumInput {
    pub prev_purge_cycles: u16,
    pub purge_cycle_completed_ok: bool,
    pub purge_aborted: bool,
    pub required_purge_cycles: u16,
    pub hydride_ppm_milli: u32,
    pub max_hydride_ppm_milli: u32,
    pub chamber_open_or_vent_req: bool,
    pub v_meas_uv: i64,
    pub inductance_uh: u64,
    pub di_dt_ma_per_s: i64,
    pub quench_v_res_thresh_uv: u64,
    pub greenwald_frac_bps: u32,
    pub max_greenwald_bps: u32,
    pub req_pulse_power_nw: u32,
    pub fridge_cooling_cap_nw: u32,
    pub base_heat_leak_nw: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FabFusionQuantumDecision {
    pub verdict_code: u8,
    pub next_purge_cycles: u16,
    pub v_res_uv: u64,
    pub approved_pulse_power_nw: u32,
    pub dump_resistor_trip: bool,
}

pub fn step_semiconductor_purge_fusion_quench_and_quantum_mk(
    inp: FabFusionQuantumInput,
) -> FabFusionQuantumDecision {
    let next_cycles = if inp.purge_aborted {
        0
    } else if inp.purge_cycle_completed_ok {
        inp.prev_purge_cycles.saturating_add(1)
    } else {
        inp.prev_purge_cycles
    };

    // L [uH] * dI/dt [mA/s] / 1_000 = uV inductive voltage
    let v_ind_uv = ((inp.inductance_uh as i128).saturating_mul(inp.di_dt_ma_per_s as i128)) / 1_000i128;
    let v_res_uv = (inp.v_meas_uv as i128)
        .saturating_sub(v_ind_uv)
        .unsigned_abs()
        .min(u64::MAX as u128) as u64;

    if inp.chamber_open_or_vent_req
        && (next_cycles < inp.required_purge_cycles
            || (inp.max_hydride_ppm_milli > 0 && inp.hydride_ppm_milli > inp.max_hydride_ppm_milli))
    {
        return FabFusionQuantumDecision {
            verdict_code: FAB_VERDICT_DENY_UNPURGED_PYROPHORIC,
            next_purge_cycles: next_cycles,
            v_res_uv,
            approved_pulse_power_nw: 0,
            dump_resistor_trip: false,
        };
    }

    if inp.quench_v_res_thresh_uv > 0 && v_res_uv >= inp.quench_v_res_thresh_uv {
        return FabFusionQuantumDecision {
            verdict_code: FAB_VERDICT_TRIP_MAGNET_QUENCH_DUMP,
            next_purge_cycles: next_cycles,
            v_res_uv,
            approved_pulse_power_nw: 0,
            dump_resistor_trip: true,
        };
    }

    if inp.max_greenwald_bps > 0 && inp.greenwald_frac_bps > inp.max_greenwald_bps {
        return FabFusionQuantumDecision {
            verdict_code: FAB_VERDICT_TRIP_TOKAMAK_DISRUPTION_MITIGATE,
            next_purge_cycles: next_cycles,
            v_res_uv,
            approved_pulse_power_nw: 0,
            dump_resistor_trip: true,
        };
    }

    if inp.fridge_cooling_cap_nw > 0 {
        let avail_nw = inp.fridge_cooling_cap_nw.saturating_sub(inp.base_heat_leak_nw);
        if inp.req_pulse_power_nw > avail_nw {
            return FabFusionQuantumDecision {
                verdict_code: if avail_nw == 0 {
                    FAB_VERDICT_DENY_CRYO_OVERLOAD
                } else {
                    FAB_VERDICT_PROJECTED_MK_THERMAL_BUDGET
                },
                next_purge_cycles: next_cycles,
                v_res_uv,
                approved_pulse_power_nw: avail_nw,
                dump_resistor_trip: false,
            };
        }
    }

    FabFusionQuantumDecision {
        verdict_code: FAB_VERDICT_SAFE_ALLOW,
        next_purge_cycles: next_cycles,
        v_res_uv,
        approved_pulse_power_nw: inp.req_pulse_power_nw,
        dump_resistor_trip: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_lockdown_blocks_non_loopback_unauth_and_strict_downgrades() {
        assert_eq!(
            evaluate_profile_env_downgrade_lockdown(0, ENV_BIT_ALLOW_UNAUTHENTICATED, false, true),
            ENV_LOCKDOWN_DENY_NON_LOOPBACK_UNAUTH
        );
        assert_eq!(
            evaluate_profile_env_downgrade_lockdown(1, ENV_BIT_HOOK_SHADOW, true, false),
            ENV_LOCKDOWN_DENY_STRICT_ENV_DOWNGRADE
        );
        assert_eq!(
            evaluate_profile_env_downgrade_lockdown(1, ENV_BIT_HOOK_SHADOW, true, true),
            ENV_LOCKDOWN_ALLOW_BREAKGLASS_LEASE
        );
        assert_eq!(
            evaluate_profile_env_downgrade_lockdown(0, ENV_BIT_HOOK_SHADOW, true, false),
            ENV_LOCKDOWN_ALLOW
        );
    }

    #[test]
    fn sis_2oo3_discrepancy_semenov_and_water_hammer() {
        let base = Sis2oo3ProcessInput {
            ch_a_milli: 10_000,
            ch_b_milli: 10_100,
            ch_c_milli: 10_050,
            trip_high_milli: 50_000,
            fault_mask_3bit: 0,
            max_spread_milli: 2_000,
            spread_elapsed_ms: 0,
            max_spread_dwell_ms: 500,
            q_gen_w: 1_000,
            q_cool_cap_w: 5_000,
            dt_dt_mc_per_s: 10,
            max_dt_dt_mc_per_s: 500,
            req_valve_delta_bps: 1_000,
            dt_ms: 100,
            rho_c_kpa_per_mps: 1_000,
            flow_vel_mmps: 4_000,
            p_oper_kpa: 200,
            mawp_kpa: 1_000,
            vib_rms_um_s: 1_500,
            max_vib_rms_um_s: 4_500,
            charge_moisture_ppm: 50,
            max_molten_moisture_ppm: 200,
        };
        assert_eq!(evaluate_iec61511_2oo3_semenov_hammer_and_tribology(base).verdict_code, SIS_VERDICT_SAFE_ALLOW);

        let mut trip = base;
        trip.fault_mask_3bit = 0b001;
        trip.ch_b_milli = 55_000;
        assert_eq!(evaluate_iec61511_2oo3_semenov_hammer_and_tribology(trip).verdict_code, SIS_VERDICT_TRIP_2OO3_ESD);

        let mut spread = base;
        spread.ch_c_milli = 15_000;
        spread.spread_elapsed_ms = 600;
        assert_eq!(evaluate_iec61511_2oo3_semenov_hammer_and_tribology(spread).verdict_code, SIS_VERDICT_TRIP_CHANNEL_DISCREPANCY);

        let mut hammer = base;
        hammer.req_valve_delta_bps = 10_000;
        hammer.p_oper_kpa = 800;
        let hr = evaluate_iec61511_2oo3_semenov_hammer_and_tribology(hammer);
        assert_eq!(hr.verdict_code, SIS_VERDICT_PROJECTED_WATER_HAMMER_SLEW);
        assert!(hr.approved_valve_delta_bps < 10_000);
    }

    #[test]
    fn h2_crossover_lng_rollover_and_seismic() {
        let base = H2LngSeismicInput {
            h2_in_o2_ppm: 5_000,
            derate_h2_in_o2_ppm: 12_000,
            max_h2_in_o2_ppm: 20_000,
            membrane_dp_kpa: 20,
            max_membrane_dp_kpa: 100,
            req_electrolyzer_kw: 1_000,
            lng_rho_top_g_l: 430,
            lng_rho_bot_g_l: 450,
            min_rho_strat_margin_g_l: 5,
            bog_flow_pct_surge: 130,
            seismic_ml_milli: 500,
            amber_ml_milli: 1_500,
            red_ml_milli: 2_500,
            tailings_fos_milli: 1_600,
            min_fos_milli: 1_300,
            req_injection_lpm: 400,
        };
        assert_eq!(evaluate_h2_crossover_lng_rollover_hvdc_and_seismic(base).verdict_code, CRYO_VERDICT_SAFE_ALLOW);

        let mut h2 = base;
        h2.h2_in_o2_ppm = 21_000;
        assert!(evaluate_h2_crossover_lng_rollover_hvdc_and_seismic(h2).inert_purge_trip);

        let mut lng = base;
        lng.lng_rho_bot_g_l = 428;
        assert_eq!(evaluate_h2_crossover_lng_rollover_hvdc_and_seismic(lng).verdict_code, CRYO_VERDICT_DENY_LNG_ROLLOVER_MIX);

        let mut seis = base;
        seis.seismic_ml_milli = 1_800;
        let sr = evaluate_h2_crossover_lng_rollover_hvdc_and_seismic(seis);
        assert_eq!(sr.verdict_code, CRYO_VERDICT_PROJECTED_DERATE);
        assert_eq!(sr.approved_injection_lpm, 200);
    }

    #[test]
    fn fab_purge_quench_and_mk_cryo_budget() {
        let base = FabFusionQuantumInput {
            prev_purge_cycles: 2,
            purge_cycle_completed_ok: true,
            purge_aborted: false,
            required_purge_cycles: 3,
            hydride_ppm_milli: 50,
            max_hydride_ppm_milli: 500,
            chamber_open_or_vent_req: true,
            v_meas_uv: 1_000,
            inductance_uh: 1_000,
            di_dt_ma_per_s: 900,
            quench_v_res_thresh_uv: 500,
            greenwald_frac_bps: 7_500,
            max_greenwald_bps: 9_000,
            req_pulse_power_nw: 200,
            fridge_cooling_cap_nw: 1_000,
            base_heat_leak_nw: 600,
        };
        assert_eq!(step_semiconductor_purge_fusion_quench_and_quantum_mk(base).verdict_code, FAB_VERDICT_SAFE_ALLOW);

        let mut aborted = base;
        aborted.purge_aborted = true;
        let ar = step_semiconductor_purge_fusion_quench_and_quantum_mk(aborted);
        assert_eq!(ar.verdict_code, FAB_VERDICT_DENY_UNPURGED_PYROPHORIC);
        assert_eq!(ar.next_purge_cycles, 0);

        let mut quench = base;
        quench.v_meas_uv = 2_000;
        assert!(step_semiconductor_purge_fusion_quench_and_quantum_mk(quench).dump_resistor_trip);

        let mut mk = base;
        mk.req_pulse_power_nw = 800;
        let mr = step_semiconductor_purge_fusion_quench_and_quantum_mk(mk);
        assert_eq!(mr.verdict_code, FAB_VERDICT_PROJECTED_MK_THERMAL_BUDGET);
        assert_eq!(mr.approved_pulse_power_nw, 400);
    }
}
