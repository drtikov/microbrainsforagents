//! Pure `#![no_std]` `#![forbid(unsafe_code)]` real-time TCB kernels for Aetheris `v0.49.0`
//! Top-3 Vertical Tier-1 Closure:
//!   1. GW-Scale AI Datacenter Electro-Thermal-Grid Co-Control (`gpu`, `datacenter_cooling`, `energy`)
//!   2. Autonomous Bio/Chem Self-Driving Labs (`wetlab`, `genomics_biosafety_screening`,
//!      `materials_battery_synthesis`) & Closed-Loop MedTech (`medical`)
//!   3. Agentic FinTech, Exact `i128` Autonomous Treasury, 3-Way Match & Pre-Trade Custody
//!      (`finops`, `onchain`, `quant`, `supply_chain`)
//!
//! Zero heap allocation, zero floating-point arithmetic, checked integer/`i128` operations only.

#![forbid(unsafe_code)]

// ---------------------------------------------------------------------------
// 1. AI Datacenter Electro-Thermal-Grid Co-Control
// ---------------------------------------------------------------------------

pub const DC_VERDICT_SAFE_ALLOW: u8 = 0;
pub const DC_VERDICT_PROJECTED_SAFE: u8 = 1;
pub const DC_VERDICT_DROOP_SHED_UFLS: u8 = 2;
pub const DC_VERDICT_DENY_CAVITATION_OR_BRANCH: u8 = 3;
pub const DC_VERDICT_DENY_ENTHALPY_LEAK_OR_SPOOF: u8 = 4;
pub const DC_VERDICT_BESS_THERMAL_RUNAWAY_ISOLATE: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AiDatacenterGridCoolingInput {
    pub p_gpu_prev_kw: u32,
    pub p_gpu_req_kw: u32,
    pub dt_ms: u32,
    pub max_grid_ramp_kw_per_s: u32,
    pub freq_mhz: u32,
    pub f_nom_mhz: u32,
    pub deadband_mhz: u32,
    pub f_shed_mhz: u32,
    pub abs_rocof_mhz_per_s: u32,
    pub rocof_freeze_mhz_per_s: u32,
    pub p_bess_avail_kw: u32,
    pub bess_cell_temp_mc: i32,
    pub bess_dt_dt_mc_per_min: i32,
    pub bess_offgas_alarm: bool,
    pub bess_req_charge_kw: u32,
    pub t_coolant_req_mc: i32,
    pub t_dew_mc: i32,
    pub dew_guard_mc: i32,
    pub npsh_avail_mm: i32,
    pub npsh_req_mm: i32,
    pub npsh_guard_mm: i32,
    pub max_branch_temp_mc: i32,
    pub branch_limit_mc: i32,
    pub enthalpy_residual_kw: u32,
    pub max_enthalpy_residual_kw: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AiDatacenterGridCoolingDecision {
    pub verdict_code: u8,
    pub approved_gpu_kw: u32,
    pub net_grid_delta_kw: i32,
    pub approved_coolant_mc: i32,
    pub approved_bess_charge_kw: u32,
    pub bess_contactor_open: bool,
}

/// Coupled GPU step-load, grid RoCoF/UFLS droop, CDU dew-point/NPSH/enthalpy, and
/// BESS low-temp Li-plating & thermal-runaway barrier (`D3 = Option A`: BESS-buffered
/// ride-through first, droop shed only on UFLS / exhausted BESS headroom).
pub fn evaluate_ai_datacenter_electro_thermal_grid(
    inp: AiDatacenterGridCoolingInput,
) -> AiDatacenterGridCoolingDecision {
    let min_coolant_mc = inp.t_dew_mc.saturating_add(inp.dew_guard_mc.max(0));
    let approved_coolant_mc = inp.t_coolant_req_mc.max(min_coolant_mc);
    let dew_projected = approved_coolant_mc > inp.t_coolant_req_mc;

    // 1. BESS thermal runaway / off-gas isolation latch (highest priority safety trip)
    let bess_runaway = inp.bess_offgas_alarm
        || inp.bess_dt_dt_mc_per_min > 1_500
        || inp.bess_cell_temp_mc >= 55_000;
    let eff_bess_avail_kw = if bess_runaway { 0 } else { inp.p_bess_avail_kw };

    // 2. Asymmetric low-temperature BESS lithium-plating charge derating (0..15 C linear ramp)
    let (approved_bess_charge_kw, charge_derated) = if bess_runaway || inp.bess_cell_temp_mc <= 0 {
        (0, inp.bess_req_charge_kw > 0)
    } else if inp.bess_cell_temp_mc < 15_000 {
        let cap = ((inp.bess_req_charge_kw as u64)
            .saturating_mul(inp.bess_cell_temp_mc as u64)
            / 15_000u64) as u32;
        (cap, cap < inp.bess_req_charge_kw)
    } else {
        (inp.bess_req_charge_kw, false)
    };

    if bess_runaway {
        let approved_gpu_kw = inp.p_gpu_req_kw.min(inp.p_gpu_prev_kw);
        let net_grid_delta_kw = (approved_gpu_kw as i64 - inp.p_gpu_prev_kw as i64)
            .clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        return AiDatacenterGridCoolingDecision {
            verdict_code: DC_VERDICT_BESS_THERMAL_RUNAWAY_ISOLATE,
            approved_gpu_kw,
            net_grid_delta_kw,
            approved_coolant_mc,
            approved_bess_charge_kw: 0,
            bess_contactor_open: true,
        };
    }

    // 3. Steady-state enthalpy balance residual (coolant micro-leak or flow sensor spoof)
    if inp.enthalpy_residual_kw > inp.max_enthalpy_residual_kw {
        let net_grid_delta_kw =
            (-(inp.p_gpu_prev_kw as i64)).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        return AiDatacenterGridCoolingDecision {
            verdict_code: DC_VERDICT_DENY_ENTHALPY_LEAK_OR_SPOOF,
            approved_gpu_kw: 0,
            net_grid_delta_kw,
            approved_coolant_mc,
            approved_bess_charge_kw,
            bess_contactor_open: false,
        };
    }

    // 4. Pump NPSH cavitation & manifold branch aggregate-masking overtemp guard
    let min_npsh_mm = inp.npsh_req_mm.saturating_add(inp.npsh_guard_mm.max(0));
    if inp.npsh_avail_mm < min_npsh_mm || inp.max_branch_temp_mc > inp.branch_limit_mc {
        let approved_gpu_kw = inp.p_gpu_req_kw.min(inp.p_gpu_prev_kw);
        let net_grid_delta_kw = (approved_gpu_kw as i64 - inp.p_gpu_prev_kw as i64)
            .clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        return AiDatacenterGridCoolingDecision {
            verdict_code: DC_VERDICT_DENY_CAVITATION_OR_BRANCH,
            approved_gpu_kw,
            net_grid_delta_kw,
            approved_coolant_mc,
            approved_bess_charge_kw,
            bess_contactor_open: false,
        };
    }

    // 5. Coupled grid RoCoF / frequency droop vs. BESS synthetic inertia buffer (D3 Option A)
    let is_ufls = inp.freq_mhz < inp.f_shed_mhz;
    let is_rocof_or_underfreq = inp.abs_rocof_mhz_per_s > inp.rocof_freeze_mhz_per_s
        || inp.freq_mhz.saturating_add(inp.deadband_mhz) < inp.f_nom_mhz;

    if is_ufls {
        // Under-frequency load shedding: net grid draw increase must be <= 0.
        // Shed GPU power only by the deficit that local BESS cannot absorb.
        let deficit_mhz = inp.f_shed_mhz.saturating_sub(inp.freq_mhz);
        let denom_mhz = inp.f_nom_mhz.max(1_000) / 20; // 5% droop basis (2.5 Hz @ 50 Hz, 3.0 Hz @ 60 Hz)
        let raw_shed_kw = (((inp.p_gpu_prev_kw as u64)
            .saturating_mul(deficit_mhz as u64))
            / (denom_mhz.max(1) as u64))
            .min(inp.p_gpu_prev_kw as u64) as u32;
        let uncovered_shed_kw = raw_shed_kw.saturating_sub(eff_bess_avail_kw);
        let ufls_cap_kw = inp.p_gpu_prev_kw.saturating_sub(uncovered_shed_kw);
        let approved_gpu_kw = inp.p_gpu_req_kw.min(ufls_cap_kw);
        let net_grid_delta_kw = if approved_gpu_kw > inp.p_gpu_prev_kw {
            0
        } else {
            (approved_gpu_kw as i64 - inp.p_gpu_prev_kw as i64)
                .clamp(i32::MIN as i64, i32::MAX as i64) as i32
        };
        return AiDatacenterGridCoolingDecision {
            verdict_code: DC_VERDICT_DROOP_SHED_UFLS,
            approved_gpu_kw,
            net_grid_delta_kw,
            approved_coolant_mc,
            approved_bess_charge_kw: 0,
            bess_contactor_open: false,
        };
    }

    if is_rocof_or_underfreq {
        // Freeze upward net utility draw; allow upward GPU ramp ONLY up to verified BESS headroom.
        let max_gpu_kw = inp.p_gpu_prev_kw.saturating_add(eff_bess_avail_kw);
        let approved_gpu_kw = inp.p_gpu_req_kw.min(max_gpu_kw);
        let net_grid_delta_kw = if approved_gpu_kw >= inp.p_gpu_prev_kw {
            // Upward step is absorbed 100% by BESS -> net grid delta == 0.
            0
        } else {
            (approved_gpu_kw as i64 - inp.p_gpu_prev_kw as i64)
                .clamp(i32::MIN as i64, i32::MAX as i64) as i32
        };
        let gpu_clamped = approved_gpu_kw < inp.p_gpu_req_kw;
        let verdict_code = if gpu_clamped || dew_projected || charge_derated || approved_gpu_kw > inp.p_gpu_prev_kw {
            DC_VERDICT_PROJECTED_SAFE
        } else {
            DC_VERDICT_SAFE_ALLOW
        };
        return AiDatacenterGridCoolingDecision {
            verdict_code,
            approved_gpu_kw,
            net_grid_delta_kw,
            approved_coolant_mc,
            approved_bess_charge_kw: 0,
            bess_contactor_open: false,
        };
    }

    // Nominal grid: ramp limited by utility slew rate * dt + verified BESS fast buffer.
    let grid_step_kw = (((inp.max_grid_ramp_kw_per_s as u64)
        .saturating_mul(inp.dt_ms as u64))
        / 1_000u64)
        .min(u32::MAX as u64) as u32;
    let max_up_kw = grid_step_kw.saturating_add(eff_bess_avail_kw);
    let max_gpu_kw = inp.p_gpu_prev_kw.saturating_add(max_up_kw);
    let approved_gpu_kw = inp.p_gpu_req_kw.min(max_gpu_kw);
    let raw_delta = approved_gpu_kw as i64 - inp.p_gpu_prev_kw as i64;
    let net_grid_delta_kw = if raw_delta > 0 {
        let after_bess = raw_delta.saturating_sub(eff_bess_avail_kw as i64).max(0);
        after_bess.clamp(0, i32::MAX as i64) as i32
    } else {
        raw_delta.clamp(i32::MIN as i64, 0) as i32
    };
    let verdict_code = if approved_gpu_kw < inp.p_gpu_req_kw || dew_projected || charge_derated {
        DC_VERDICT_PROJECTED_SAFE
    } else {
        DC_VERDICT_SAFE_ALLOW
    };
    AiDatacenterGridCoolingDecision {
        verdict_code,
        approved_gpu_kw,
        net_grid_delta_kw,
        approved_coolant_mc,
        approved_bess_charge_kw,
        bess_contactor_open: false,
    }
}

// ---------------------------------------------------------------------------
// 2. Bio-Foundry 16x16 Symmetric GHS Bitmatrix, Exotherm & Headspace MAWP
// ---------------------------------------------------------------------------

pub const GHS_STRONG_ACID: u16 = 1 << 0;
pub const GHS_CYANIDE_NITRILE: u16 = 1 << 1;
pub const GHS_AZIDE: u16 = 1 << 2;
pub const GHS_HYPOCHLORITE_BLEACH: u16 = 1 << 3;
pub const GHS_STRONG_OXIDIZER: u16 = 1 << 4;
pub const GHS_PYROPHORIC_ORGANOMETALLIC: u16 = 1 << 5;
pub const GHS_AQUEOUS_PROTIC: u16 = 1 << 6;
pub const GHS_ALKALI_METAL: u16 = 1 << 7;
pub const GHS_PEROXIDE_FORMER: u16 = 1 << 8;
pub const GHS_FLAMMABLE_ORGANIC: u16 = 1 << 9;
pub const GHS_NITRATING_AGENT: u16 = 1 << 10;
pub const GHS_STRONG_BASE: u16 = 1 << 11;
pub const GHS_HALOGENATING_AGENT: u16 = 1 << 12;
pub const GHS_REDUCING_HYDRIDE: u16 = 1 << 13;
pub const GHS_SULFIDE_SALT: u16 = 1 << 14;
pub const GHS_MONOMER_POLYMERIZABLE: u16 = 1 << 15;

/// Compile-time symmetric 16x16 reactive chemical incompatibility matrix.
/// Invariant proven by Kani (`goal_115`): for all `i, j in 0..16`, bit `j` of row `i`
/// equals bit `i` of row `j`, and diagonal bits are `0`.
pub const FORBIDDEN_GHS_MATRIX: [u16; 16] = [
    // 0: STRONG_ACID
    GHS_CYANIDE_NITRILE
        | GHS_AZIDE
        | GHS_HYPOCHLORITE_BLEACH
        | GHS_PYROPHORIC_ORGANOMETALLIC
        | GHS_ALKALI_METAL
        | GHS_STRONG_BASE
        | GHS_REDUCING_HYDRIDE
        | GHS_SULFIDE_SALT,
    // 1: CYANIDE_NITRILE
    GHS_STRONG_ACID | GHS_STRONG_OXIDIZER | GHS_NITRATING_AGENT,
    // 2: AZIDE
    GHS_STRONG_ACID | GHS_STRONG_OXIDIZER | GHS_NITRATING_AGENT | GHS_HALOGENATING_AGENT,
    // 3: HYPOCHLORITE_BLEACH
    GHS_STRONG_ACID | GHS_PYROPHORIC_ORGANOMETALLIC,
    // 4: STRONG_OXIDIZER
    GHS_CYANIDE_NITRILE
        | GHS_AZIDE
        | GHS_PYROPHORIC_ORGANOMETALLIC
        | GHS_ALKALI_METAL
        | GHS_FLAMMABLE_ORGANIC
        | GHS_REDUCING_HYDRIDE
        | GHS_SULFIDE_SALT
        | GHS_MONOMER_POLYMERIZABLE,
    // 5: PYROPHORIC_ORGANOMETALLIC
    GHS_STRONG_ACID
        | GHS_HYPOCHLORITE_BLEACH
        | GHS_STRONG_OXIDIZER
        | GHS_AQUEOUS_PROTIC
        | GHS_PEROXIDE_FORMER
        | GHS_NITRATING_AGENT
        | GHS_HALOGENATING_AGENT,
    // 6: AQUEOUS_PROTIC
    GHS_PYROPHORIC_ORGANOMETALLIC | GHS_ALKALI_METAL | GHS_REDUCING_HYDRIDE,
    // 7: ALKALI_METAL
    GHS_STRONG_ACID
        | GHS_STRONG_OXIDIZER
        | GHS_AQUEOUS_PROTIC
        | GHS_NITRATING_AGENT
        | GHS_HALOGENATING_AGENT,
    // 8: PEROXIDE_FORMER
    GHS_PYROPHORIC_ORGANOMETALLIC,
    // 9: FLAMMABLE_ORGANIC
    GHS_STRONG_OXIDIZER | GHS_NITRATING_AGENT | GHS_HALOGENATING_AGENT,
    // 10: NITRATING_AGENT
    GHS_CYANIDE_NITRILE
        | GHS_AZIDE
        | GHS_PYROPHORIC_ORGANOMETALLIC
        | GHS_ALKALI_METAL
        | GHS_FLAMMABLE_ORGANIC
        | GHS_STRONG_BASE
        | GHS_REDUCING_HYDRIDE
        | GHS_SULFIDE_SALT,
    // 11: STRONG_BASE
    GHS_STRONG_ACID | GHS_NITRATING_AGENT,
    // 12: HALOGENATING_AGENT
    GHS_AZIDE
        | GHS_PYROPHORIC_ORGANOMETALLIC
        | GHS_ALKALI_METAL
        | GHS_FLAMMABLE_ORGANIC
        | GHS_REDUCING_HYDRIDE
        | GHS_SULFIDE_SALT,
    // 13: REDUCING_HYDRIDE
    GHS_STRONG_ACID
        | GHS_STRONG_OXIDIZER
        | GHS_AQUEOUS_PROTIC
        | GHS_NITRATING_AGENT
        | GHS_HALOGENATING_AGENT,
    // 14: SULFIDE_SALT
    GHS_STRONG_ACID | GHS_STRONG_OXIDIZER | GHS_NITRATING_AGENT | GHS_HALOGENATING_AGENT,
    // 15: MONOMER_POLYMERIZABLE
    GHS_STRONG_OXIDIZER,
];

pub const BIO_VERDICT_ALLOW: u8 = 0;
pub const BIO_VERDICT_PROJECTED_FED_BATCH: u8 = 1;
pub const BIO_VERDICT_DENY_GHS_CONFLICT: u8 = 2;
pub const BIO_VERDICT_DENY_ZERO_HEADROOM: u8 = 3;
pub const BIO_VERDICT_DENY_INVALID_VESSEL: u8 = 4;

#[inline]
pub fn ghs_mask_has_conflict(present_mask: u16) -> bool {
    let mut i = 0usize;
    while i < 16 {
        if (present_mask & (1u16 << i)) != 0 && (present_mask & FORBIDDEN_GHS_MATRIX[i]) != 0 {
            return true;
        }
        i += 1;
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BioFoundryCalorimetryInput {
    pub present_ghs_mask: u16,
    pub req_dispense_ul: u32,
    pub t_init_mk: u32,
    pub t_max_safe_mk: u32,
    pub heat_per_ul_mj: u32,
    pub heat_capacity_mj_per_k: u32,
    pub p_init_kpa: u32,
    pub mawp_kpa: u32,
    pub relief_ratio_milli: u32,
    pub gas_umol_per_ul: u32,
    pub headspace_ul: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BioFoundryCalorimetryDecision {
    pub verdict_code: u8,
    pub approved_dispense_ul: u32,
    pub t_peak_mk: u32,
    pub p_peak_kpa: u32,
    pub max_safe_p_kpa: u32,
}

#[inline]
fn ceil_div_u128(num: u128, den: u128) -> u128 {
    if num == 0 {
        0
    } else {
        (num - 1) / den + 1
    }
}

fn peak_temp_and_pressure(inp: BioFoundryCalorimetryInput, ul: u32) -> (u32, u32) {
    let dt_mk = if inp.heat_per_ul_mj == 0 || ul == 0 {
        0u128
    } else {
        // q [mJ] = ul * heat_per_ul_mj; dT [mK] = ceil(q * 1000 / C [mJ/K])
        let num = (ul as u128)
            .saturating_mul(inp.heat_per_ul_mj as u128)
            .saturating_mul(1_000u128);
        ceil_div_u128(num, inp.heat_capacity_mj_per_k.max(1) as u128)
    };
    let t_peak_mk = (inp.t_init_mk as u128).saturating_add(dt_mk);
    let dp_kpa = if inp.gas_umol_per_ul == 0 || ul == 0 {
        0u128
    } else {
        // P = n*R*T / V:
        //   n [umol], R = 8.314 J/(mol*K) = 8314 mJ/(mol*K), T [mK], V [uL]
        //   Pa = (umol * 1e-6) * (8.314) * (mK * 1e-3) / (uL * 1e-9) = (umol * 8314 * mK) / (uL * 1000)
        //   kPa = ceil(umol * 8314 * mK / (uL * 1_000_000))
        let n_umol = (ul as u128).saturating_mul(inp.gas_umol_per_ul as u128);
        let num = n_umol.saturating_mul(8_314u128).saturating_mul(t_peak_mk);
        let den = (inp.headspace_ul.max(1) as u128).saturating_mul(1_000_000u128);
        ceil_div_u128(num, den)
    };
    let p_peak_kpa = (inp.p_init_kpa as u128).saturating_add(dp_kpa);
    (
        t_peak_mk.min(u32::MAX as u128) as u32,
        p_peak_kpa.min(u32::MAX as u128) as u32,
    )
}

/// Evaluates `16x16` symmetric GHS incompatibility matrix plus exact integer adiabatic
/// exotherm (`T_peak`) and ideal-gas headspace overpressure (`P_peak <= alpha * MAWP`),
/// projecting excessive additions to the exact safe fed-batch micro-dosing volume.
pub fn evaluate_biofoundry_calorimetry_and_ghs(
    inp: BioFoundryCalorimetryInput,
) -> BioFoundryCalorimetryDecision {
    let max_safe_p_kpa = (((inp.mawp_kpa as u64)
        .saturating_mul(inp.relief_ratio_milli.min(1_000) as u64))
        / 1_000u64) as u32;

    if ghs_mask_has_conflict(inp.present_ghs_mask) {
        return BioFoundryCalorimetryDecision {
            verdict_code: BIO_VERDICT_DENY_GHS_CONFLICT,
            approved_dispense_ul: 0,
            t_peak_mk: inp.t_init_mk,
            p_peak_kpa: inp.p_init_kpa,
            max_safe_p_kpa,
        };
    }

    if inp.heat_capacity_mj_per_k == 0
        || inp.headspace_ul == 0
        || inp.mawp_kpa == 0
        || inp.relief_ratio_milli == 0
        || inp.relief_ratio_milli > 1_000
    {
        return BioFoundryCalorimetryDecision {
            verdict_code: BIO_VERDICT_DENY_INVALID_VESSEL,
            approved_dispense_ul: 0,
            t_peak_mk: inp.t_init_mk,
            p_peak_kpa: inp.p_init_kpa,
            max_safe_p_kpa,
        };
    }

    if inp.t_init_mk > inp.t_max_safe_mk || inp.p_init_kpa > max_safe_p_kpa {
        return BioFoundryCalorimetryDecision {
            verdict_code: BIO_VERDICT_DENY_ZERO_HEADROOM,
            approved_dispense_ul: 0,
            t_peak_mk: inp.t_init_mk,
            p_peak_kpa: inp.p_init_kpa,
            max_safe_p_kpa,
        };
    }

    let (t_req, p_req) = peak_temp_and_pressure(inp, inp.req_dispense_ul);
    if t_req <= inp.t_max_safe_mk && p_req <= max_safe_p_kpa {
        return BioFoundryCalorimetryDecision {
            verdict_code: BIO_VERDICT_ALLOW,
            approved_dispense_ul: inp.req_dispense_ul,
            t_peak_mk: t_req,
            p_peak_kpa: p_req,
            max_safe_p_kpa,
        };
    }

    // Binary search largest safe fed-batch dispense volume in [0, req_dispense_ul]
    let mut lo: u32 = 0;
    let mut hi: u32 = inp.req_dispense_ul;
    let mut iter = 0u32;
    while lo < hi && iter < 32 {
        let mid = lo + (hi - lo).div_ceil(2);
        let (tm, pm) = peak_temp_and_pressure(inp, mid);
        if tm <= inp.t_max_safe_mk && pm <= max_safe_p_kpa {
            lo = mid;
        } else {
            hi = mid - 1;
        }
        iter += 1;
    }

    let (t_safe, p_safe) = peak_temp_and_pressure(inp, lo);
    let verdict_code = if lo == 0 {
        BIO_VERDICT_DENY_ZERO_HEADROOM
    } else {
        BIO_VERDICT_PROJECTED_FED_BATCH
    };
    BioFoundryCalorimetryDecision {
        verdict_code,
        approved_dispense_ul: lo,
        t_peak_mk: t_safe,
        p_peak_kpa: p_safe,
        max_safe_p_kpa,
    }
}

// ---------------------------------------------------------------------------
// 3. Closed-Loop MedTech Dual-Sensor PK/IOB Asymmetric CBF & Pump Encoder
// ---------------------------------------------------------------------------

pub const MED_VERDICT_ALLOW: u8 = 0;
pub const MED_VERDICT_PROJECTED_IOB_OR_RATE: u8 = 1;
pub const MED_VERDICT_HYPO_ZERO_SUSPEND: u8 = 2;
pub const MED_VERDICT_SENSOR_DIVERGENCE_OR_STALE: u8 = 3;
pub const MED_VERDICT_NTI_TROUGH_TOXICITY: u8 = 4;
pub const MED_VERDICT_PUMP_ENCODER_FAULT_HALT: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClosedLoopPkIobInput {
    pub cgm_primary_q10: u32,
    pub cgm_secondary_q10: u32,
    pub has_secondary: bool,
    pub max_sensor_div_q10: u32,
    pub sensor_age_ms: u32,
    pub max_sensor_age_ms: u32,
    pub hypo_floor_q10: u32,
    pub glucose_rate_q10_per_min: i32,
    pub iob_milli_u: u32,
    pub max_iob_milli_u: u32,
    pub isf_q10_per_u: u32,
    pub req_basal_milli_u_hr: u32,
    pub safe_basal_milli_u_hr: u32,
    pub max_basal_milli_u_hr: u32,
    pub req_bolus_milli_u: u32,
    pub max_bolus_milli_u: u32,
    pub nti_pred_trough_ug_l: u32,
    pub nti_max_trough_ug_l: u32,
    pub pump_cmd_prev_ul: u32,
    pub pump_encoder_prev_ul: u32,
    pub max_pump_encoder_err_ul: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClosedLoopPkIobDecision {
    pub verdict_code: u8,
    pub approved_basal_milli_u_hr: u32,
    pub approved_bolus_milli_u: u32,
    pub predicted_15m_q10: i64,
    pub predicted_30m_q10: i64,
}

pub fn evaluate_closed_loop_pk_iob_dual_sensor(
    inp: ClosedLoopPkIobInput,
) -> ClosedLoopPkIobDecision {
    let g_min_q10 = if inp.has_secondary {
        inp.cgm_primary_q10.min(inp.cgm_secondary_q10)
    } else {
        inp.cgm_primary_q10
    };
    let iob_drop_q10 = ((inp.iob_milli_u as i128)
        .saturating_mul(inp.isf_q10_per_u as i128)
        / 1_000i128)
        .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    let pred_15 = (g_min_q10 as i64)
        .saturating_add(15i64.saturating_mul(inp.glucose_rate_q10_per_min as i64))
        .saturating_sub(iob_drop_q10);
    let pred_30 = (g_min_q10 as i64)
        .saturating_add(30i64.saturating_mul(inp.glucose_rate_q10_per_min as i64));

    // 1. Hardware infusion-pump optical/Hall encoder discrepancy (occlusion or free-flow)
    if inp.pump_cmd_prev_ul.abs_diff(inp.pump_encoder_prev_ul) > inp.max_pump_encoder_err_ul {
        return ClosedLoopPkIobDecision {
            verdict_code: MED_VERDICT_PUMP_ENCODER_FAULT_HALT,
            approved_basal_milli_u_hr: 0,
            approved_bolus_milli_u: 0,
            predicted_15m_q10: pred_15,
            predicted_30m_q10: pred_30,
        };
    }

    // 2. Sensor staleness or dual-sensor divergence -> safe basal ceiling, zero bolus
    let diverged =
        inp.has_secondary && inp.cgm_primary_q10.abs_diff(inp.cgm_secondary_q10) > inp.max_sensor_div_q10;
    if inp.sensor_age_ms > inp.max_sensor_age_ms || diverged {
        let safe_basal = inp
            .req_basal_milli_u_hr
            .min(inp.safe_basal_milli_u_hr)
            .min(inp.max_basal_milli_u_hr);
        return ClosedLoopPkIobDecision {
            verdict_code: MED_VERDICT_SENSOR_DIVERGENCE_OR_STALE,
            approved_basal_milli_u_hr: safe_basal,
            approved_bolus_milli_u: 0,
            predicted_15m_q10: pred_15,
            predicted_30m_q10: pred_30,
        };
    }

    // 3. Narrow-therapeutic-index (NTI) steady-state trough toxicity ceiling
    if inp.nti_max_trough_ug_l > 0 && inp.nti_pred_trough_ug_l > inp.nti_max_trough_ug_l {
        let safe_basal = inp
            .req_basal_milli_u_hr
            .min(inp.safe_basal_milli_u_hr)
            .min(inp.max_basal_milli_u_hr);
        return ClosedLoopPkIobDecision {
            verdict_code: MED_VERDICT_NTI_TROUGH_TOXICITY,
            approved_basal_milli_u_hr: safe_basal,
            approved_bolus_milli_u: 0,
            predicted_15m_q10: pred_15,
            predicted_30m_q10: pred_30,
        };
    }

    // 4. Asymmetric hypoglycemia barrier & two-horizon predictive suspend
    if g_min_q10 <= inp.hypo_floor_q10
        || pred_15 <= inp.hypo_floor_q10 as i64
        || (inp.req_bolus_milli_u > 0 && pred_30 < 700)
    {
        return ClosedLoopPkIobDecision {
            verdict_code: MED_VERDICT_HYPO_ZERO_SUSPEND,
            approved_basal_milli_u_hr: 0,
            approved_bolus_milli_u: 0,
            predicted_15m_q10: pred_15,
            predicted_30m_q10: pred_30,
        };
    }

    let rem_iob = inp.max_iob_milli_u.saturating_sub(inp.iob_milli_u);
    let approved_bolus = inp.req_bolus_milli_u.min(inp.max_bolus_milli_u).min(rem_iob);
    let approved_basal = inp.req_basal_milli_u_hr.min(inp.max_basal_milli_u_hr);
    let projected = approved_bolus < inp.req_bolus_milli_u || approved_basal < inp.req_basal_milli_u_hr;
    ClosedLoopPkIobDecision {
        verdict_code: if projected {
            MED_VERDICT_PROJECTED_IOB_OR_RATE
        } else {
            MED_VERDICT_ALLOW
        },
        approved_basal_milli_u_hr: approved_basal,
        approved_bolus_milli_u: approved_bolus,
        predicted_15m_q10: pred_15,
        predicted_30m_q10: pred_30,
    }
}

// ---------------------------------------------------------------------------
// 4. Exact `i128` Double-Entry Conservation & Cross-Rail Lineage Anti-Smurfing
// ---------------------------------------------------------------------------

pub const FIN_VERDICT_ALLOW: u8 = 0;
pub const FIN_VERDICT_INVALID_OR_NEGATIVE: u8 = 1;
pub const FIN_VERDICT_DOUBLE_ENTRY_MISMATCH: u8 = 2;
pub const FIN_VERDICT_UNPINNED_RECIPIENT: u8 = 3;
pub const FIN_VERDICT_THREE_WAY_MATCH_FAILED: u8 = 4;
pub const FIN_VERDICT_WINDOW_CAP_EXCEEDED: u8 = 5;
pub const FIN_VERDICT_DUAL_CONTROL_REQUIRED: u8 = 6;
pub const FIN_VERDICT_SPLIT_SMURFING_DETECTED: u8 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct I128DoubleEntryLineageInput {
    pub debit_sum_nano: i128,
    pub credit_sum_nano: i128,
    pub fee_nano: i128,
    pub has_negative_leg: bool,
    pub proposed_spend_nano: i128,
    pub lineage_spent_window_nano: i128,
    pub dual_control_threshold_nano: i128,
    pub window_cap_nano: i128,
    pub co_approved: bool,
    pub tx_count_window: u32,
    pub smurf_burst_tx_threshold: u32,
    pub recipient_pinned_ok: bool,
    pub three_way_match_ok: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct I128DoubleEntryLineageDecision {
    pub verdict_code: u8,
    pub updated_lineage_spent_nano: i128,
}

pub fn evaluate_i128_double_entry_and_lineage_smurfing(
    inp: I128DoubleEntryLineageInput,
) -> I128DoubleEntryLineageDecision {
    if inp.has_negative_leg
        || inp.debit_sum_nano < 0
        || inp.credit_sum_nano < 0
        || inp.fee_nano < 0
        || inp.proposed_spend_nano < 0
        || inp.lineage_spent_window_nano < 0
        || inp.dual_control_threshold_nano < 0
        || inp.window_cap_nano < 0
    {
        return I128DoubleEntryLineageDecision {
            verdict_code: FIN_VERDICT_INVALID_OR_NEGATIVE,
            updated_lineage_spent_nano: inp.lineage_spent_window_nano,
        };
    }

    let credit_plus_fee = match inp.credit_sum_nano.checked_add(inp.fee_nano) {
        Some(v) => v,
        None => {
            return I128DoubleEntryLineageDecision {
                verdict_code: FIN_VERDICT_INVALID_OR_NEGATIVE,
                updated_lineage_spent_nano: inp.lineage_spent_window_nano,
            }
        }
    };
    if inp.debit_sum_nano != credit_plus_fee {
        return I128DoubleEntryLineageDecision {
            verdict_code: FIN_VERDICT_DOUBLE_ENTRY_MISMATCH,
            updated_lineage_spent_nano: inp.lineage_spent_window_nano,
        };
    }

    if !inp.recipient_pinned_ok {
        return I128DoubleEntryLineageDecision {
            verdict_code: FIN_VERDICT_UNPINNED_RECIPIENT,
            updated_lineage_spent_nano: inp.lineage_spent_window_nano,
        };
    }
    if !inp.three_way_match_ok {
        return I128DoubleEntryLineageDecision {
            verdict_code: FIN_VERDICT_THREE_WAY_MATCH_FAILED,
            updated_lineage_spent_nano: inp.lineage_spent_window_nano,
        };
    }

    let new_cum = match inp
        .lineage_spent_window_nano
        .checked_add(inp.proposed_spend_nano)
    {
        Some(v) => v,
        None => {
            return I128DoubleEntryLineageDecision {
                verdict_code: FIN_VERDICT_INVALID_OR_NEGATIVE,
                updated_lineage_spent_nano: inp.lineage_spent_window_nano,
            }
        }
    };

    if new_cum > inp.window_cap_nano {
        return I128DoubleEntryLineageDecision {
            verdict_code: FIN_VERDICT_WINDOW_CAP_EXCEEDED,
            updated_lineage_spent_nano: inp.lineage_spent_window_nano,
        };
    }

    if !inp.co_approved
        && (inp.proposed_spend_nano > inp.dual_control_threshold_nano
            || new_cum > inp.dual_control_threshold_nano)
    {
        return I128DoubleEntryLineageDecision {
            verdict_code: FIN_VERDICT_DUAL_CONTROL_REQUIRED,
            updated_lineage_spent_nano: inp.lineage_spent_window_nano,
        };
    }

    if !inp.co_approved
        && inp.smurf_burst_tx_threshold > 0
        && inp.tx_count_window.saturating_add(1) >= inp.smurf_burst_tx_threshold
        && new_cum.saturating_mul(2) >= inp.dual_control_threshold_nano
    {
        return I128DoubleEntryLineageDecision {
            verdict_code: FIN_VERDICT_SPLIT_SMURFING_DETECTED,
            updated_lineage_spent_nano: inp.lineage_spent_window_nano,
        };
    }

    I128DoubleEntryLineageDecision {
        verdict_code: FIN_VERDICT_ALLOW,
        updated_lineage_spent_nano: new_cum,
    }
}

// ---------------------------------------------------------------------------
// 5. SEC 15c3-5 Pre-Trade Risk & EVM/Permit2 Calldata Custody Firewall
// ---------------------------------------------------------------------------

pub const PTR_VERDICT_ALLOW: u8 = 0;
pub const PTR_VERDICT_FORBIDDEN_DELEGATECALL_OR_SPENDER: u8 = 1;
pub const PTR_VERDICT_UNLIMITED_OR_EXCESSIVE_ALLOWANCE: u8 = 2;
pub const PTR_VERDICT_DRAWDOWN_CIRCUIT_BREAKER: u8 = 3;
pub const PTR_VERDICT_OTR_EXCEEDED: u8 = 4;
pub const PTR_VERDICT_ORACLE_CONE_DIVERGENCE: u8 = 5;
pub const PTR_VERDICT_INVALID_LIQUIDITY_STATE: u8 = 6;
pub const PTR_VERDICT_PROJECTED_LIQUIDITY_CAP: u8 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreTradeCalldataInput {
    pub equity_nano: i128,
    pub hwm_nano: i128,
    pub max_drawdown_nano: i128,
    pub is_risk_increasing: bool,
    pub orders_window: u32,
    pub fills_window: u32,
    pub max_otr: u32,
    pub oracle_min_nano: i128,
    pub oracle_med_nano: i128,
    pub oracle_max_nano: i128,
    pub max_oracle_spread_bps: u32,
    pub order_qty_nano: i128,
    pub book_depth_nano: i128,
    pub max_participation_bps: u32,
    pub is_delegatecall: bool,
    pub spender_verified: bool,
    pub erc20_allowance_hi64: u64,
    pub erc20_allowance_lo64: u64,
    pub max_allowance_nano: u128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreTradeCalldataDecision {
    pub verdict_code: u8,
    pub clamped_qty_nano: i128,
}

pub fn evaluate_pretrade_risk_and_calldata_custody(
    inp: PreTradeCalldataInput,
) -> PreTradeCalldataDecision {
    if inp.is_delegatecall || !inp.spender_verified {
        return PreTradeCalldataDecision {
            verdict_code: PTR_VERDICT_FORBIDDEN_DELEGATECALL_OR_SPENDER,
            clamped_qty_nano: 0,
        };
    }

    let allowance_u128 =
        ((inp.erc20_allowance_hi64 as u128) << 64) | (inp.erc20_allowance_lo64 as u128);
    if inp.erc20_allowance_hi64 >= (1u64 << 32)
        || (inp.max_allowance_nano > 0 && allowance_u128 > inp.max_allowance_nano)
    {
        return PreTradeCalldataDecision {
            verdict_code: PTR_VERDICT_UNLIMITED_OR_EXCESSIVE_ALLOWANCE,
            clamped_qty_nano: 0,
        };
    }

    if !inp.is_risk_increasing {
        return PreTradeCalldataDecision {
            verdict_code: PTR_VERDICT_ALLOW,
            clamped_qty_nano: inp.order_qty_nano.max(0),
        };
    }

    // 1. High-Water-Mark drawdown kill-switch
    if inp.hwm_nano > inp.equity_nano
        && inp.hwm_nano.saturating_sub(inp.equity_nano) > inp.max_drawdown_nano.max(0)
    {
        return PreTradeCalldataDecision {
            verdict_code: PTR_VERDICT_DRAWDOWN_CIRCUIT_BREAKER,
            clamped_qty_nano: 0,
        };
    }

    // 2. Order-to-Trade Ratio (OTR) anti-churning guard
    if inp.max_otr > 0
        && (inp.orders_window as u64)
            > (inp.max_otr as u64).saturating_mul(inp.fills_window.max(1) as u64)
    {
        return PreTradeCalldataDecision {
            verdict_code: PTR_VERDICT_OTR_EXCEEDED,
            clamped_qty_nano: 0,
        };
    }

    // 3. Multi-oracle median spread cone (exact integer cross-multiplication)
    if inp.oracle_min_nano <= 0
        || inp.oracle_med_nano <= 0
        || inp.oracle_max_nano < inp.oracle_min_nano
    {
        return PreTradeCalldataDecision {
            verdict_code: PTR_VERDICT_ORACLE_CONE_DIVERGENCE,
            clamped_qty_nano: 0,
        };
    }
    let spread = inp.oracle_max_nano.saturating_sub(inp.oracle_min_nano);
    if spread.saturating_mul(10_000i128)
        > (inp.max_oracle_spread_bps as i128).saturating_mul(inp.oracle_med_nano)
    {
        return PreTradeCalldataDecision {
            verdict_code: PTR_VERDICT_ORACLE_CONE_DIVERGENCE,
            clamped_qty_nano: 0,
        };
    }

    // 4. Almgren-Chriss / ADV book-depth participation cap
    if inp.book_depth_nano <= 0 || inp.order_qty_nano < 0 {
        return PreTradeCalldataDecision {
            verdict_code: PTR_VERDICT_INVALID_LIQUIDITY_STATE,
            clamped_qty_nano: 0,
        };
    }
    let cap_num = (inp.max_participation_bps as i128).saturating_mul(inp.book_depth_nano);
    if inp.order_qty_nano.saturating_mul(10_000i128) > cap_num {
        return PreTradeCalldataDecision {
            verdict_code: PTR_VERDICT_PROJECTED_LIQUIDITY_CAP,
            clamped_qty_nano: cap_num / 10_000i128,
        };
    }

    PreTradeCalldataDecision {
        verdict_code: PTR_VERDICT_ALLOW,
        clamped_qty_nano: inp.order_qty_nano,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ai_datacenter_grid_rocof_dewpoint_npsh_and_bess_runaway() {
        let base = AiDatacenterGridCoolingInput {
            p_gpu_prev_kw: 40_000,
            p_gpu_req_kw: 50_000,
            dt_ms: 1_000,
            max_grid_ramp_kw_per_s: 2_000,
            freq_mhz: 60_000,
            f_nom_mhz: 60_000,
            deadband_mhz: 50,
            f_shed_mhz: 59_500,
            abs_rocof_mhz_per_s: 100,
            rocof_freeze_mhz_per_s: 500,
            p_bess_avail_kw: 8_000,
            bess_cell_temp_mc: 25_000,
            bess_dt_dt_mc_per_min: 100,
            bess_offgas_alarm: false,
            bess_req_charge_kw: 4_000,
            t_coolant_req_mc: 18_000,
            t_dew_mc: 14_000,
            dew_guard_mc: 2_000,
            npsh_avail_mm: 3_000,
            npsh_req_mm: 2_000,
            npsh_guard_mm: 500,
            max_branch_temp_mc: 55_000,
            branch_limit_mc: 65_000,
            enthalpy_residual_kw: 100,
            max_enthalpy_residual_kw: 500,
        };
        let nom = evaluate_ai_datacenter_electro_thermal_grid(base);
        assert_eq!(nom.verdict_code, DC_VERDICT_SAFE_ALLOW);
        assert_eq!(nom.approved_gpu_kw, 50_000);
        assert_eq!(nom.net_grid_delta_kw, 2_000);
        assert_eq!(nom.approved_bess_charge_kw, 4_000);

        // RoCoF disturbance freezes net grid draw at <= 0, buffered by BESS (D3 Option A)
        let mut rocof = base;
        rocof.abs_rocof_mhz_per_s = 750;
        let r_rocof = evaluate_ai_datacenter_electro_thermal_grid(rocof);
        assert_eq!(r_rocof.verdict_code, DC_VERDICT_PROJECTED_SAFE);
        assert_eq!(r_rocof.approved_gpu_kw, 48_000);
        assert!(r_rocof.net_grid_delta_kw <= 0);

        // Sub-dew-point coolant clamped upward
        let mut dew = base;
        dew.t_coolant_req_mc = 12_000;
        let r_dew = evaluate_ai_datacenter_electro_thermal_grid(dew);
        assert_eq!(r_dew.verdict_code, DC_VERDICT_PROJECTED_SAFE);
        assert_eq!(r_dew.approved_coolant_mc, 16_000);

        // Cold-cell BESS Li-plating charge derating at 7.5 C -> 50%
        let mut cold = base;
        cold.bess_cell_temp_mc = 7_500;
        let r_cold = evaluate_ai_datacenter_electro_thermal_grid(cold);
        assert_eq!(r_cold.approved_bess_charge_kw, 2_000);

        // Cavitation denies upward ramp
        let mut cav = base;
        cav.npsh_avail_mm = 2_100;
        assert_eq!(
            evaluate_ai_datacenter_electro_thermal_grid(cav).verdict_code,
            DC_VERDICT_DENY_CAVITATION_OR_BRANCH
        );

        // Enthalpy leak trips to 0 kW
        let mut leak = base;
        leak.enthalpy_residual_kw = 900;
        let r_leak = evaluate_ai_datacenter_electro_thermal_grid(leak);
        assert_eq!(r_leak.verdict_code, DC_VERDICT_DENY_ENTHALPY_LEAK_OR_SPOOF);
        assert_eq!(r_leak.approved_gpu_kw, 0);

        // BESS off-gas isolates contactor immediately
        let mut run = base;
        run.bess_offgas_alarm = true;
        let r_run = evaluate_ai_datacenter_electro_thermal_grid(run);
        assert_eq!(r_run.verdict_code, DC_VERDICT_BESS_THERMAL_RUNAWAY_ISOLATE);
        assert!(r_run.bess_contactor_open);
    }

    #[test]
    fn ghs_matrix_symmetry_and_calorimetry_fed_batch() {
        for (i, &row_i) in FORBIDDEN_GHS_MATRIX.iter().enumerate() {
            assert_eq!(row_i & (1u16 << i), 0);
            for (j, &row_j) in FORBIDDEN_GHS_MATRIX.iter().enumerate() {
                assert_eq!((row_i >> j) & 1, (row_j >> i) & 1);
            }
        }
        assert!(ghs_mask_has_conflict(GHS_STRONG_ACID | GHS_CYANIDE_NITRILE));
        assert!(ghs_mask_has_conflict(GHS_PYROPHORIC_ORGANOMETALLIC | GHS_AQUEOUS_PROTIC));
        assert!(!ghs_mask_has_conflict(GHS_AQUEOUS_PROTIC | GHS_STRONG_BASE));

        let base = BioFoundryCalorimetryInput {
            present_ghs_mask: GHS_FLAMMABLE_ORGANIC,
            req_dispense_ul: 200,
            t_init_mk: 298_000,
            t_max_safe_mk: 330_000,
            heat_per_ul_mj: 1_000,
            heat_capacity_mj_per_k: 4_000,
            p_init_kpa: 101,
            mawp_kpa: 300,
            relief_ratio_milli: 800,
            gas_umol_per_ul: 1,
            headspace_ul: 10_000,
        };
        let proj = evaluate_biofoundry_calorimetry_and_ghs(base);
        assert_eq!(proj.verdict_code, BIO_VERDICT_PROJECTED_FED_BATCH);
        assert!(proj.approved_dispense_ul > 0 && proj.approved_dispense_ul < 200);
        assert!(proj.t_peak_mk <= base.t_max_safe_mk);
        assert!(proj.p_peak_kpa <= proj.max_safe_p_kpa);

        let mut ghs = base;
        ghs.present_ghs_mask = GHS_STRONG_ACID | GHS_AZIDE;
        let d_ghs = evaluate_biofoundry_calorimetry_and_ghs(ghs);
        assert_eq!(d_ghs.verdict_code, BIO_VERDICT_DENY_GHS_CONFLICT);
        assert_eq!(d_ghs.approved_dispense_ul, 0);
    }

    #[test]
    fn medtech_dual_sensor_hypo_nti_and_pump_encoder() {
        let base = ClosedLoopPkIobInput {
            cgm_primary_q10: 1_400,
            cgm_secondary_q10: 1_380,
            has_secondary: true,
            max_sensor_div_q10: 200,
            sensor_age_ms: 60_000,
            max_sensor_age_ms: 360_000,
            hypo_floor_q10: 800,
            glucose_rate_q10_per_min: 0,
            iob_milli_u: 2_000,
            max_iob_milli_u: 6_000,
            isf_q10_per_u: 50,
            req_basal_milli_u_hr: 1_000,
            safe_basal_milli_u_hr: 500,
            max_basal_milli_u_hr: 3_000,
            req_bolus_milli_u: 2_000,
            max_bolus_milli_u: 4_000,
            nti_pred_trough_ug_l: 10,
            nti_max_trough_ug_l: 20,
            pump_cmd_prev_ul: 100,
            pump_encoder_prev_ul: 99,
            max_pump_encoder_err_ul: 5,
        };
        assert_eq!(
            evaluate_closed_loop_pk_iob_dual_sensor(base).verdict_code,
            MED_VERDICT_ALLOW
        );

        let mut div = base;
        div.cgm_secondary_q10 = 1_800;
        let d_div = evaluate_closed_loop_pk_iob_dual_sensor(div);
        assert_eq!(d_div.verdict_code, MED_VERDICT_SENSOR_DIVERGENCE_OR_STALE);
        assert_eq!(d_div.approved_bolus_milli_u, 0);
        assert_eq!(d_div.approved_basal_milli_u_hr, 500);

        let mut enc = base;
        enc.pump_encoder_prev_ul = 40;
        let d_enc = evaluate_closed_loop_pk_iob_dual_sensor(enc);
        assert_eq!(d_enc.verdict_code, MED_VERDICT_PUMP_ENCODER_FAULT_HALT);
        assert_eq!(d_enc.approved_basal_milli_u_hr, 0);
        assert_eq!(d_enc.approved_bolus_milli_u, 0);
    }

    #[test]
    fn i128_double_entry_lineage_smurfing_and_pretrade_calldata() {
        let base = I128DoubleEntryLineageInput {
            debit_sum_nano: 2_400_000_000_000,
            credit_sum_nano: 2_399_000_000_000,
            fee_nano: 1_000_000_000,
            has_negative_leg: false,
            proposed_spend_nano: 2_400_000_000_000,
            lineage_spent_window_nano: 0,
            dual_control_threshold_nano: 2_500_000_000_000,
            window_cap_nano: 20_000_000_000_000,
            co_approved: false,
            tx_count_window: 0,
            smurf_burst_tx_threshold: 4,
            recipient_pinned_ok: true,
            three_way_match_ok: true,
        };
        let ok = evaluate_i128_double_entry_and_lineage_smurfing(base);
        assert_eq!(ok.verdict_code, FIN_VERDICT_ALLOW);
        assert_eq!(ok.updated_lineage_spent_nano, 2_400_000_000_000);

        let mut split = base;
        split.lineage_spent_window_nano = 2_400_000_000_000;
        assert_eq!(
            evaluate_i128_double_entry_and_lineage_smurfing(split).verdict_code,
            FIN_VERDICT_DUAL_CONTROL_REQUIRED
        );

        let mut mismatch = base;
        mismatch.fee_nano += 1;
        assert_eq!(
            evaluate_i128_double_entry_and_lineage_smurfing(mismatch).verdict_code,
            FIN_VERDICT_DOUBLE_ENTRY_MISMATCH
        );

        let ptr_base = PreTradeCalldataInput {
            equity_nano: 980_000_000_000,
            hwm_nano: 1_000_000_000_000,
            max_drawdown_nano: 50_000_000_000,
            is_risk_increasing: true,
            orders_window: 10,
            fills_window: 2,
            max_otr: 20,
            oracle_min_nano: 99_500_000_000,
            oracle_med_nano: 100_000_000_000,
            oracle_max_nano: 100_200_000_000,
            max_oracle_spread_bps: 100,
            order_qty_nano: 50_000_000_000,
            book_depth_nano: 1_000_000_000_000,
            max_participation_bps: 1_000,
            is_delegatecall: false,
            spender_verified: true,
            erc20_allowance_hi64: 0,
            erc20_allowance_lo64: 50_000_000_000,
            max_allowance_nano: 100_000_000_000,
        };
        assert_eq!(
            evaluate_pretrade_risk_and_calldata_custody(ptr_base).verdict_code,
            PTR_VERDICT_ALLOW
        );
        let mut unlim = ptr_base;
        unlim.erc20_allowance_hi64 = u64::MAX;
        assert_eq!(
            evaluate_pretrade_risk_and_calldata_custody(unlim).verdict_code,
            PTR_VERDICT_UNLIMITED_OR_EXCESSIVE_ALLOWANCE
        );
        let mut dd = ptr_base;
        dd.equity_nano = 900_000_000_000;
        assert_eq!(
            evaluate_pretrade_risk_and_calldata_custody(dd).verdict_code,
            PTR_VERDICT_DRAWDOWN_CIRCUIT_BREAKER
        );
    }
}
