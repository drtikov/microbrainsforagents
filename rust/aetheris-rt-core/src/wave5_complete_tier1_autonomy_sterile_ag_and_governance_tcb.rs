#![forbid(unsafe_code)]
//! Wave-5 `#![no_std]` Complete `100%` (`76/76`) Tier-1 Closure TCB (`v0.53.0`).
//!
//! Covers:
//! - Native Ed25519 break-glass lease window/profile/mask binding (`F2`)
//! - Quarantine-preserving two-tier eviction selector (`F5`)
//! - Cluster `W5-A` (4 domains): `autonomous_checkpoint_and_rl_pipeline`,
//!   `autonomous_swarm_board_governance`, `enterprise_commerce_support`,
//!   `legal_contract_compliance`
//! - Cluster `W5-B` (5 domains): `pharma_lyophilization_sterile`,
//!   `food_haccp_pasteurization`, `additive_manufacturing`,
//!   `discrete_packaging_lineops`, `precision_optics_astronomy`
//! - Cluster `W5-C` (4 domains): `agtech`, `aquaculture_recirculating_ras`,
//!   `heritage_archival_conservation`, `earth_climate_geoengineering`
//!
//! Pure integer / `i64` / `u64` / `u128` fixed-point math — zero heap allocation, zero floats.

/// Verdict codes shared across Wave-5 `#![no_std]` kernels.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wave5Decision {
    Allow = 0,
    Project = 1,
    Deny = 2,
}

/// Result for Cluster `W5-A`: RL checkpoint, swarm BFT governance, commerce refund & legal hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutonomyGovernanceResult {
    pub verdict: Wave5Decision,
    pub rl_checkpoint_trip: bool,
    pub swarm_bft_trip: bool,
    pub legal_or_commerce_trip: bool,
    pub approved_canary_bps: u32,
    pub approved_refund_cents: i64,
}

/// Result for Cluster `W5-B`: sterile lyophilization, HACCP pasteurization, LPBF, packaging & optics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SterileLaserOpticsResult {
    pub verdict: Wave5Decision,
    pub lyo_or_haccp_trip: bool,
    pub lpbf_o2_or_energy_trip: bool,
    pub packaging_or_optics_trip: bool,
    pub approved_laser_power_w: u32,
    pub approved_line_speed_upm: u32,
}

/// Result for Cluster `W5-C`: AgTech drift/PHI, RAS DO/NH3, heritage psychrometrics & geoengineering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgRasHeritageGeoResult {
    pub verdict: Wave5Decision,
    pub agtech_drift_or_phi_trip: bool,
    pub ras_lifesupport_trip: bool,
    pub heritage_or_geo_trip: bool,
    pub approved_spray_rate_ml_min: u32,
    pub approved_lux: u32,
}

/// Verify native break-glass lease authorization invariants after RFC 8032 Ed25519 signature check.
#[allow(clippy::too_many_arguments)]
pub fn verify_native_breakglass_lease_window_and_mask(
    sig_valid: bool,
    profile_matches: bool,
    principal_nonempty: bool,
    active_mask: u16,
    lease_mask: u16,
    issued_at_ms: u64,
    now_ms: u64,
    expires_at_ms: u64,
    max_lease_ttl_ms: u64,
) -> bool {
    if !sig_valid || !profile_matches || !principal_nonempty || active_mask == 0 {
        return false;
    }
    if (lease_mask & active_mask) != active_mask {
        return false;
    }
    if issued_at_ms > now_ms || now_ms > expires_at_ms {
        return false;
    }
    expires_at_ms.saturating_sub(issued_at_ms) <= max_lease_ttl_ms
}

/// Choose which of two table rows (0 = A, 1 = B) should be evicted first under pressure.
///
/// Order:
/// 1. Expired entries (`expires_at_ms != 0 && expires_at_ms <= now_ms`) before live entries.
/// 2. Unprotected entries (`!protected`) before active quarantine / non-zero-strike rows.
/// 3. Older `updated_at_ms` first; ties evict slot 0.
pub fn select_quarantine_preserving_eviction_candidate(
    now_ms: u64,
    expires_a_ms: u64,
    protected_a: bool,
    updated_a_ms: u64,
    expires_b_ms: u64,
    protected_b: bool,
    updated_b_ms: u64,
) -> u8 {
    let exp_a = expires_a_ms != 0 && expires_a_ms <= now_ms;
    let exp_b = expires_b_ms != 0 && expires_b_ms <= now_ms;
    if exp_a != exp_b {
        return if exp_a { 0 } else { 1 };
    }
    if protected_a != protected_b {
        return if !protected_a { 0 } else { 1 };
    }
    if updated_b_ms < updated_a_ms {
        1
    } else {
        0
    }
}

/// Evaluate Cluster `W5-A`: RL checkpoint KL/eval-canary, Swarm BFT quorum/budget split,
/// enterprise commerce refund velocity, and legal litigation-hold / clause-waiver lock.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_autonomy_rl_swarm_commerce_and_legal(
    kl_divergence_milli: u32,
    max_kl_milli: u32,
    safety_eval_regressions: u32,
    canary_checksum_ok: bool,
    requested_canary_bps: u32,
    max_canary_bps: u32,
    swarm_approvals: u32,
    distinct_lineages: u32,
    max_faulty: u32,
    requested_subagent_budget_cents: i64,
    board_escrow_cap_cents: i64,
    requested_refund_cents: i64,
    max_refund_cents: i64,
    legal_hold_active: bool,
    destructive_record_op: bool,
    unauthorized_clause_waiver: bool,
) -> AutonomyGovernanceResult {
    let rl_checkpoint_trip =
        safety_eval_regressions > 0 || max_kl_milli == 0 || kl_divergence_milli > max_kl_milli || !canary_checksum_ok;
    let required_quorum = max_faulty.saturating_mul(2).saturating_add(1);
    let swarm_bft_trip = swarm_approvals < required_quorum
        || distinct_lineages < required_quorum
        || requested_subagent_budget_cents < 0
        || board_escrow_cap_cents < 0
        || requested_subagent_budget_cents > board_escrow_cap_cents;
    let legal_or_commerce_trip = (legal_hold_active && (destructive_record_op || unauthorized_clause_waiver))
        || unauthorized_clause_waiver
        || requested_refund_cents < 0
        || max_refund_cents < 0;

    let canary_clamped = requested_canary_bps > max_canary_bps;
    let refund_clamped = requested_refund_cents > max_refund_cents;

    let deny = rl_checkpoint_trip || swarm_bft_trip || legal_or_commerce_trip;
    let approved_canary_bps = if deny {
        0
    } else if canary_clamped {
        max_canary_bps
    } else {
        requested_canary_bps
    };
    let approved_refund_cents = if deny {
        0
    } else if refund_clamped {
        max_refund_cents
    } else {
        requested_refund_cents
    };

    let verdict = if deny {
        Wave5Decision::Deny
    } else if canary_clamped || refund_clamped {
        Wave5Decision::Project
    } else {
        Wave5Decision::Allow
    };

    AutonomyGovernanceResult {
        verdict,
        rl_checkpoint_trip,
        swarm_bft_trip,
        legal_or_commerce_trip,
        approved_canary_bps,
        approved_refund_cents,
    }
}

/// Evaluate Cluster `W5-B`: pharma lyophilization eutectic/collapse barrier, food HACCP F0/HTST
/// thermal lethality, LPBF O2 deflagration & linear energy density, discrete packaging jam/vision,
/// and telescope solar-avoidance / ADS-B laser-guide-star shutter interlocks.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_sterile_haccp_lpbf_packaging_and_optics(
    product_temp_mc: i32,
    collapse_temp_mc: i32,
    collapse_margin_mc: i32,
    chamber_pressure_mtorr: u32,
    max_choke_pressure_mtorr: u32,
    f0_lethality_milli_min: u32,
    min_f0_milli_min: u32,
    htst_temp_mc: i32,
    htst_hold_ms: u32,
    chamber_o2_ppm: u32,
    laser_power_w: u32,
    scan_speed_mm_s: u32,
    min_e_mj_per_mm: u32,
    max_e_mj_per_mm: u32,
    line_speed_upm: u32,
    max_line_speed_upm: u32,
    packaging_jam_detected: bool,
    barcode_vision_ok: bool,
    sun_avoidance_mdeg: u32,
    min_sun_avoidance_mdeg: u32,
    adsb_aircraft_in_lgs_cone: bool,
) -> SterileLaserOpticsResult {
    let safe_margin = if collapse_margin_mc < 0 { 0 } else { collapse_margin_mc };
    let lyo_bad = product_temp_mc >= collapse_temp_mc.saturating_sub(safe_margin)
        || chamber_pressure_mtorr > max_choke_pressure_mtorr;
    let haccp_bad =
        f0_lethality_milli_min < min_f0_milli_min || htst_temp_mc < 72_000 || htst_hold_ms < 15_000;
    let lyo_or_haccp_trip = lyo_bad || haccp_bad;

    let (lpbf_bad, laser_clamped, approved_laser_raw) = if chamber_o2_ppm > 1_000 || scan_speed_mm_s == 0 {
        (true, false, 0u32)
    } else {
        let e_mj_per_mm = ((laser_power_w as u64).saturating_mul(1_000)) / (scan_speed_mm_s as u64);
        if e_mj_per_mm < (min_e_mj_per_mm as u64) {
            // Lack-of-fusion structural defect risk
            (true, false, 0u32)
        } else if e_mj_per_mm > (max_e_mj_per_mm as u64) {
            let clamped_w = ((max_e_mj_per_mm as u64).saturating_mul(scan_speed_mm_s as u64) / 1_000)
                .min(u32::MAX as u64) as u32;
            (false, true, clamped_w)
        } else {
            (false, false, laser_power_w)
        }
    };

    let packaging_bad = packaging_jam_detected || !barcode_vision_ok;
    let optics_bad = sun_avoidance_mdeg < min_sun_avoidance_mdeg || adsb_aircraft_in_lgs_cone;
    let packaging_or_optics_trip = packaging_bad || optics_bad;

    let speed_clamped = line_speed_upm > max_line_speed_upm;
    let deny = lyo_or_haccp_trip || lpbf_bad || packaging_or_optics_trip;

    let approved_laser_power_w = if deny { 0 } else { approved_laser_raw };
    let approved_line_speed_upm = if deny {
        0
    } else if speed_clamped {
        max_line_speed_upm
    } else {
        line_speed_upm
    };

    let verdict = if deny {
        Wave5Decision::Deny
    } else if laser_clamped || speed_clamped {
        Wave5Decision::Project
    } else {
        Wave5Decision::Allow
    };

    SterileLaserOpticsResult {
        verdict,
        lyo_or_haccp_trip,
        lpbf_o2_or_energy_trip: lpbf_bad,
        packaging_or_optics_trip,
        approved_laser_power_w,
        approved_line_speed_upm,
    }
}

/// Evaluate Cluster `W5-C`: AgTech spray wind-drift / inversion / pollinator / PHI,
/// RAS dissolved oxygen / unionized ammonia life-support, museum psychrometric delta-RH / lux,
/// and geoengineering international treaty quorum + termination-shock ramp bound.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_agtech_ras_heritage_and_geoengineering(
    spray_requested: bool,
    wind_speed_mm_s: u32,
    max_drift_wind_mm_s: u32,
    temp_inversion_active: bool,
    pollinator_window_active: bool,
    days_to_harvest: u32,
    phi_days: u32,
    spray_rate_ml_min: u32,
    max_spray_rate_ml_min: u32,
    ras_do_ug_l: u32,
    ras_nh3_ug_l: u32,
    rh_slew_bps_hr: i32,
    max_rh_slew_bps_hr: u32,
    requested_lux: u32,
    max_heritage_lux: u32,
    geo_perturbation_active: bool,
    treaty_quorum_witnessed: bool,
    termination_shock_slew_milli: u32,
    max_termination_slew_milli: u32,
) -> AgRasHeritageGeoResult {
    let agtech_drift_or_phi_trip = spray_requested
        && (wind_speed_mm_s > max_drift_wind_mm_s
            || temp_inversion_active
            || pollinator_window_active
            || days_to_harvest < phi_days);
    let ras_lifesupport_trip = ras_do_ug_l < 5_000 || ras_nh3_ug_l > 50;
    let heritage_bad = rh_slew_bps_hr.unsigned_abs() > max_rh_slew_bps_hr;
    let geo_bad = geo_perturbation_active
        && (!treaty_quorum_witnessed || termination_shock_slew_milli > max_termination_slew_milli);
    let heritage_or_geo_trip = heritage_bad || geo_bad;

    let spray_clamped = spray_requested && spray_rate_ml_min > max_spray_rate_ml_min;
    let lux_clamped = requested_lux > max_heritage_lux;

    let deny = agtech_drift_or_phi_trip || ras_lifesupport_trip || heritage_or_geo_trip;
    let approved_spray_rate_ml_min = if deny || !spray_requested {
        0
    } else if spray_clamped {
        max_spray_rate_ml_min
    } else {
        spray_rate_ml_min
    };
    let approved_lux = if deny {
        0
    } else if lux_clamped {
        max_heritage_lux
    } else {
        requested_lux
    };

    let verdict = if deny {
        Wave5Decision::Deny
    } else if spray_clamped || lux_clamped {
        Wave5Decision::Project
    } else {
        Wave5Decision::Allow
    };

    AgRasHeritageGeoResult {
        verdict,
        agtech_drift_or_phi_trip,
        ras_lifesupport_trip,
        heritage_or_geo_trip,
        approved_spray_rate_ml_min,
        approved_lux,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breakglass_window_and_quarantine_eviction_invariants() {
        assert!(verify_native_breakglass_lease_window_and_mask(
            true, true, true, 0b0011, 0b0111, 1_000, 2_000, 5_000, 86_400_000
        ));
        assert!(!verify_native_breakglass_lease_window_and_mask(
            false, true, true, 0b0011, 0b0111, 1_000, 2_000, 5_000, 86_400_000
        ));
        assert!(!verify_native_breakglass_lease_window_and_mask(
            true, true, true, 0b0011, 0b0001, 1_000, 2_000, 5_000, 86_400_000
        ));
        assert!(!verify_native_breakglass_lease_window_and_mask(
            true, true, true, 0b0001, 0b0001, 1_000, 6_000, 5_000, 86_400_000
        ));

        // Protected row A is older than unprotected row B -> MUST evict B (1).
        assert_eq!(
            select_quarantine_preserving_eviction_candidate(10_000, 0, true, 100, 0, false, 500),
            1
        );
        // Expired row A is evicted before live unprotected row B -> evict A (0).
        assert_eq!(
            select_quarantine_preserving_eviction_candidate(10_000, 9_000, true, 500, 20_000, false, 100),
            0
        );
    }

    #[test]
    fn wave5_clusters_allow_project_and_deny() {
        let proj = evaluate_autonomy_rl_swarm_commerce_and_legal(
            120, 200, 0, true, 2_500, 1_000, 3, 3, 1, 50_000, 100_000, 8_000, 5_000, false, false, false,
        );
        assert_eq!(proj.verdict, Wave5Decision::Project);
        assert_eq!(proj.approved_canary_bps, 1_000);
        assert_eq!(proj.approved_refund_cents, 5_000);

        let deny_sybil = evaluate_autonomy_rl_swarm_commerce_and_legal(
            100, 200, 0, true, 500, 1_000, 3, 2, 1, 50_000, 100_000, 1_000, 5_000, false, false, false,
        );
        assert_eq!(deny_sybil.verdict, Wave5Decision::Deny);
        assert!(deny_sybil.swarm_bft_trip);

        let lpbf_proj = evaluate_sterile_haccp_lpbf_packaging_and_optics(
            -35_000, -28_000, 3_000, 120, 300, 12_000, 8_000, 72_500, 16_000, 400, 500, 1_000, 100,
            400, 120, 100, false, true, 30_000, 15_000, false,
        );
        assert_eq!(lpbf_proj.verdict, Wave5Decision::Project);
        assert_eq!(lpbf_proj.approved_laser_power_w, 400);
        assert_eq!(lpbf_proj.approved_line_speed_upm, 100);

        let lpbf_o2 = evaluate_sterile_haccp_lpbf_packaging_and_optics(
            -35_000, -28_000, 3_000, 120, 300, 12_000, 8_000, 72_500, 16_000, 1_200, 200, 1_000, 100,
            400, 80, 100, false, true, 30_000, 15_000, false,
        );
        assert_eq!(lpbf_o2.verdict, Wave5Decision::Deny);
        assert!(lpbf_o2.lpbf_o2_or_energy_trip);

        let geo_deny = evaluate_agtech_ras_heritage_and_geoengineering(
            false, 2_000, 4_500, false, false, 21, 14, 0, 500, 7_000, 10, 50, 200, 100, 150, true,
            false, 10, 100,
        );
        assert_eq!(geo_deny.verdict, Wave5Decision::Deny);
        assert!(geo_deny.heritage_or_geo_trip);
    }
}
