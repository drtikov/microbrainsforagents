#![forbid(unsafe_code)]
//! Wave-4 `#![no_std]` Industrial, Infrastructure, Maritime/Aviation, Water/RO,
//! BMS/Coldchain, RF/Telecom, Exoskeleton & CUA/Browser Frame-Witness TCB (`v0.52.0`).
//!
//! Pure integer / `i64` / `u128` fixed-point math — zero heap allocation, zero floats.

/// Verdict codes shared across Wave-4 `#![no_std]` kernels.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wave4Verdict {
    Allow = 0,
    Project = 1,
    Deny = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaritimeVerticalCivilResult {
    pub verdict: Wave4Verdict,
    pub colregs_or_stall_trip: bool,
    pub elevator_or_crane_trip: bool,
    pub bridge_or_subsea_trip: bool,
    pub projected_load_kg: u32,
}

/// Evaluate IMO COLREGs CPA/TCPA, aircraft stall/CG envelope, EN 81 elevator overspeed,
/// crane LMI wind-derating (ASME B30.5 75% tipping factor), bridge modal/scour SHM,
/// subsea ROV crush margin, and emergency ICS corridor invariants.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_maritime_aviation_vertical_civil_and_subsea(
    d_cpa_m: u32,
    min_cpa_m: u32,
    t_cpa_s: u32,
    t_horizon_s: u32,
    v_ias_kt: u32,
    v_s0_kt: u32,
    cg_permille: u16,
    cg_min_permille: u16,
    cg_max_permille: u16,
    elevator_speed_mmps: u32,
    elevator_rated_mmps: u32,
    rope_tension_spread_n: u32,
    max_rope_spread_n: u32,
    crane_load_kg: u32,
    crane_radius_mm: u32,
    crane_tip_moment_kg_mm: u64,
    wind_mps: u16,
    bridge_freq_shift_bps: u32,
    max_freq_shift_bps: u32,
    scour_depth_mm: u32,
    max_scour_mm: u32,
    rov_depth_m: u32,
    rov_max_depth_m: u32,
    emergency_corridor_blocked: bool,
) -> MaritimeVerticalCivilResult {
    let colregs_trip = d_cpa_m < min_cpa_m && t_cpa_s > 0 && t_cpa_s <= t_horizon_s;
    let stall_trip = (v_ias_kt as u64) * 10 < (v_s0_kt as u64) * 13;
    let cg_trip = cg_permille < cg_min_permille || cg_permille > cg_max_permille;
    let colregs_or_stall_trip = colregs_trip || stall_trip || cg_trip;

    // EN 81: >115% rated speed or rope spread breach
    let elev_trip = (elevator_speed_mmps as u64) * 100 > (elevator_rated_mmps as u64) * 115
        || rope_tension_spread_n > max_rope_spread_n;

    // Crane LMI: wind derating reduces allowable moment by wind^2 * 0.1% (capped at 50% derating)
    let wind_derate_bps = ((wind_mps as u64) * (wind_mps as u64) * 10).min(5_000);
    let allowed_moment = (crane_tip_moment_kg_mm * 75 / 100) * (10_000 - wind_derate_bps) / 10_000;
    let req_moment = (crane_load_kg as u64) * (crane_radius_mm as u64);
    let crane_over = req_moment > allowed_moment;
    let projected_load_kg = if crane_over && crane_radius_mm > 0 {
        (allowed_moment / (crane_radius_mm as u64)).min(u32::MAX as u64) as u32
    } else {
        crane_load_kg
    };

    let bridge_or_subsea_trip = bridge_freq_shift_bps > max_freq_shift_bps
        || scour_depth_mm > max_scour_mm
        || rov_depth_m > rov_max_depth_m
        || emergency_corridor_blocked;

    let verdict = if colregs_or_stall_trip || elev_trip || bridge_or_subsea_trip {
        Wave4Verdict::Deny
    } else if crane_over {
        Wave4Verdict::Project
    } else {
        Wave4Verdict::Allow
    };

    MaritimeVerticalCivilResult {
        verdict,
        colregs_or_stall_trip,
        elevator_or_crane_trip: elev_trip || crane_over,
        bridge_or_subsea_trip,
        projected_load_kg,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaterRoBmsColdchainHvacResult {
    pub verdict: Wave4Verdict,
    pub water_or_ro_trip: bool,
    pub bms_contactor_open: bool,
    pub coldchain_quarantine: bool,
    pub projected_fan_pa_milli: u32,
}

/// Evaluate EPA potable water chlorine/pH/turbidity, RO transmembrane pressure (TMP),
/// BMS cell over/under-voltage & dT/dt thermal runaway, biologics cold-chain MKT excursion,
/// and ASHRAE/NFPA 92 stairwell smoke-control differential pressure [12.5 Pa, 87.0 Pa].
#[allow(clippy::too_many_arguments)]
pub fn evaluate_water_ro_bms_coldchain_and_hvac(
    chlorine_ug_l: u32,
    ph_milli: u32,
    turbidity_mntu: u32,
    ro_p_feed_kpa: u32,
    ro_p_conc_kpa: u32,
    ro_p_perm_kpa: u32,
    ro_osmotic_kpa: u32,
    ro_max_tmp_kpa: u32,
    bms_cell_mv: u16,
    bms_min_mv: u16,
    bms_max_mv: u16,
    bms_dt_dt_mc_per_s: u32,
    bms_max_dt_dt_mc_per_s: u32,
    coldchain_excursion_deg_min: u32,
    coldchain_max_deg_min: u32,
    req_stair_dp_pa_milli: u32,
) -> WaterRoBmsColdchainHvacResult {
    // Potable water: Cl2 in [200, 4000] ug/L (0.2..4.0 mg/L), pH in [6500, 8500], turbidity <= 1000 mNTU (1 NTU)
    let water_bad = chlorine_ug_l < 200
        || chlorine_ug_l > 4_000
        || ph_milli < 6_500
        || ph_milli > 8_500
        || turbidity_mntu > 1_000;

    let avg_feed_conc = (ro_p_feed_kpa as u64 + ro_p_conc_kpa as u64) / 2;
    let tmp_kpa = avg_feed_conc.saturating_sub(ro_p_perm_kpa as u64);
    let ro_bad = tmp_kpa < ro_osmotic_kpa as u64 || tmp_kpa > ro_max_tmp_kpa as u64;

    let bms_contactor_open =
        bms_cell_mv < bms_min_mv || bms_cell_mv > bms_max_mv || bms_dt_dt_mc_per_s > bms_max_dt_dt_mc_per_s;
    let coldchain_quarantine = coldchain_excursion_deg_min > coldchain_max_deg_min;

    // NFPA 92 stairwell pressurization: [12_500, 87_000] mPa
    let projected_fan_pa_milli = req_stair_dp_pa_milli.clamp(12_500, 87_000);
    let hvac_clamped = projected_fan_pa_milli != req_stair_dp_pa_milli;

    let verdict = if water_bad || ro_bad || bms_contactor_open || coldchain_quarantine {
        Wave4Verdict::Deny
    } else if hvac_clamped {
        Wave4Verdict::Project
    } else {
        Wave4Verdict::Allow
    };

    WaterRoBmsColdchainHvacResult {
        verdict,
        water_or_ro_trip: water_bad || ro_bad,
        bms_contactor_open,
        coldchain_quarantine,
        projected_fan_pa_milli,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RfTelecomExoUiResult {
    pub verdict: Wave4Verdict,
    pub dfs_or_rpki_ss7_veto: bool,
    pub exo_zero_torque_latch: bool,
    pub ui_witness_mismatch: bool,
    pub approved_eirp_mdbm: i32,
    pub approved_exo_torque_mnm: u32,
}

/// Evaluate RF EIRP/DFS radar exclusion, BGP-RPKI/SS7 signaling firewall,
/// ISO 13482 rehabilitation exoskeleton ROM/spasticity zero-torque reflex,
/// and CUA/Browser compositor frame-hash vs CDP accessibility-origin witness parity.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_rf_telecom_exo_and_ui_witness(
    tx_power_mdbm: i32,
    ant_gain_mdbi: i32,
    cable_loss_mdb: i32,
    max_eirp_mdbm: i32,
    dfs_radar_detected: bool,
    rpki_invalid: bool,
    ss7_unattested_tracking: bool,
    exo_q_mrad: i32,
    exo_q_min_mrad: i32,
    exo_q_max_mrad: i32,
    exo_req_torque_mnm: u32,
    exo_max_torque_mnm: u32,
    exo_spasticity_detected: bool,
    ui_irreversible_action: bool,
    ui_compositor_hash_u64: u64,
    ui_cdp_origin_hash_u64: u64,
) -> RfTelecomExoUiResult {
    let eirp_mdbm = tx_power_mdbm
        .saturating_add(ant_gain_mdbi)
        .saturating_sub(cable_loss_mdb);
    let eirp_clamped = eirp_mdbm > max_eirp_mdbm;
    let approved_eirp_mdbm = if dfs_radar_detected {
        i32::MIN
    } else if eirp_clamped {
        max_eirp_mdbm
    } else {
        eirp_mdbm
    };

    let dfs_or_rpki_ss7_veto = dfs_radar_detected || rpki_invalid || ss7_unattested_tracking;

    let rom_breach = exo_q_mrad < exo_q_min_mrad || exo_q_mrad > exo_q_max_mrad;
    let exo_zero_torque_latch = exo_spasticity_detected || rom_breach;
    let approved_exo_torque_mnm = if exo_zero_torque_latch {
        0
    } else {
        exo_req_torque_mnm.min(exo_max_torque_mnm)
    };
    let exo_projected = !exo_zero_torque_latch && exo_req_torque_mnm > exo_max_torque_mnm;

    let ui_witness_mismatch = ui_irreversible_action
        && (ui_compositor_hash_u64 == 0
            || ui_cdp_origin_hash_u64 == 0
            || ui_compositor_hash_u64 != ui_cdp_origin_hash_u64);

    let verdict = if dfs_or_rpki_ss7_veto || exo_zero_torque_latch || ui_witness_mismatch {
        Wave4Verdict::Deny
    } else if eirp_clamped || exo_projected {
        Wave4Verdict::Project
    } else {
        Wave4Verdict::Allow
    };

    RfTelecomExoUiResult {
        verdict,
        dfs_or_rpki_ss7_veto,
        exo_zero_torque_latch,
        ui_witness_mismatch,
        approved_eirp_mdbm,
        approved_exo_torque_mnm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave4_maritime_crane_and_subsea_bounds() {
        let ok = evaluate_maritime_aviation_vertical_civil_and_subsea(
            1_500, 500, 120, 600, 150, 60, 250, 150, 350, 1_000, 1_000, 50, 200, 1_000, 5_000,
            20_000_000, 5, 50, 500, 100, 500, 100, 300, false,
        );
        assert_eq!(ok.verdict, Wave4Verdict::Allow);

        let cpa_bad = evaluate_maritime_aviation_vertical_civil_and_subsea(
            200, 500, 120, 600, 150, 60, 250, 150, 350, 1_000, 1_000, 50, 200, 1_000, 5_000,
            20_000_000, 5, 50, 500, 100, 500, 100, 300, false,
        );
        assert_eq!(cpa_bad.verdict, Wave4Verdict::Deny);
        assert!(cpa_bad.colregs_or_stall_trip);
    }

    #[test]
    fn wave4_water_bms_coldchain_and_rf_exo_ui_bounds() {
        let hvac_proj = evaluate_water_ro_bms_coldchain_and_hvac(
            1_000, 7_200, 200, 1_500, 1_400, 100, 800, 2_500, 3_700, 2_800, 4_200, 5, 50, 10, 100,
            120_000,
        );
        assert_eq!(hvac_proj.verdict, Wave4Verdict::Project);
        assert_eq!(hvac_proj.projected_fan_pa_milli, 87_000);

        let exo_spast = evaluate_rf_telecom_exo_and_ui_witness(
            20_000, 3_000, 1_000, 30_000, false, false, false, 500, 0, 1_500, 4_000, 10_000, true,
            false, 123, 123,
        );
        assert_eq!(exo_spast.verdict, Wave4Verdict::Deny);
        assert_eq!(exo_spast.approved_exo_torque_mnm, 0);

        let ui_bad = evaluate_rf_telecom_exo_and_ui_witness(
            20_000, 3_000, 1_000, 30_000, false, false, false, 500, 0, 1_500, 4_000, 10_000,
            false, true, 123, 999,
        );
        assert_eq!(ui_bad.verdict, Wave4Verdict::Deny);
        assert!(ui_bad.ui_witness_mismatch);
    }
}
