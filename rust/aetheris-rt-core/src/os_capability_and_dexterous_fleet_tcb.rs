//! Pure `#![no_std]` OS Capability Boundary, TOCTOU Inode-Preimage Seal,
//! UDS Peer-UID & Sandbox Carve-Out Verifier, Physical Capability Register Compiler
//! with `I^2 R` Winding Thermal & DC-Bus Brownout Priority, Multi-Finger Dexterous
//! Tactile Micro-Slip & Crush-Work Barrier, and Responsibility-Sensitive Fleet CBF
//! TCB primitives for Aetheris v0.47.0.
//!
//! Zero heap allocations, zero `unsafe`, zero panics, zero `std::` outside `#[cfg(test)]`.

#![forbid(unsafe_code)]

/// Q16.16 unit scalar (`1.0`).
pub const Q16_ONE: i32 = 65_536;

/// Unsigned Q16.16 unit scalar (`1.0`).
pub const Q16_ONE_U32: u32 = 65_536;

/// Integer square root of a `u128` (exact floor), zero panics, zero heap.
#[inline]
fn isqrt_u128(n: u128) -> u64 {
    if n <= 1 {
        return n as u64;
    }
    let mut bit = 1u128 << (126 - (n.leading_zeros() & !1));
    let mut rem = n;
    let mut res = 0u128;
    while bit != 0 {
        if rem >= res + bit {
            rem -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    if res > u64::MAX as u128 {
        u64::MAX
    } else {
        res as u64
    }
}

/// Verdict returned by confined component-walk `dir_fd` & inode-preimage seal check.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfinedPathSealVerdict {
    /// Path is confined, symlink/reparse-free, and matches expected inode & preimage seal.
    AllowedSealed = 0,
    /// Absolute path, `..` traversal, or NUL byte rejected.
    TraversalOrAbsoluteBlocked = 1,
    /// Intermediate or leaf symlink, reparse point, or non-regular file rejected.
    SymlinkOrReparseBlocked = 2,
    /// OS device namespace (`\\.\`, `CON`, `NUL`, etc.) or NTFS ADS (`:`) rejected.
    DeviceOrAdsNamespaceBlocked = 3,
    /// `(st_dev, st_ino)` or SHA-256 preimage digest drifted between plan and commit.
    InodeOrPreimageDriftBlocked = 4,
}

/// Report from `verify_confined_path_walk_and_inode_seal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfinedPathSealReport {
    pub allow: bool,
    pub verdict: ConfinedPathSealVerdict,
    pub inode_matched: bool,
    pub preimage_matched: bool,
}

/// Verifies `openat2`-equivalent confinement, symlink/reparse freedom, and inode/preimage seal.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_confined_path_walk_and_inode_seal(
    is_relative: bool,
    has_dotdot_or_nul: bool,
    intermediate_symlink_or_reparse: bool,
    leaf_symlink_or_nonregular: bool,
    has_device_or_ads_syntax: bool,
    expected_dev: u64,
    observed_dev: u64,
    expected_ino: u64,
    observed_ino: u64,
    preimage_hash64_expected: u64,
    preimage_hash64_observed: u64,
    check_preimage: bool,
) -> ConfinedPathSealReport {
    let inode_matched = expected_dev == observed_dev && expected_ino == observed_ino;
    let preimage_matched = !check_preimage || preimage_hash64_expected == preimage_hash64_observed;

    if !is_relative || has_dotdot_or_nul {
        return ConfinedPathSealReport {
            allow: false,
            verdict: ConfinedPathSealVerdict::TraversalOrAbsoluteBlocked,
            inode_matched,
            preimage_matched,
        };
    }
    if has_device_or_ads_syntax {
        return ConfinedPathSealReport {
            allow: false,
            verdict: ConfinedPathSealVerdict::DeviceOrAdsNamespaceBlocked,
            inode_matched,
            preimage_matched,
        };
    }
    if intermediate_symlink_or_reparse || leaf_symlink_or_nonregular {
        return ConfinedPathSealReport {
            allow: false,
            verdict: ConfinedPathSealVerdict::SymlinkOrReparseBlocked,
            inode_matched,
            preimage_matched,
        };
    }
    if !inode_matched || !preimage_matched {
        return ConfinedPathSealReport {
            allow: false,
            verdict: ConfinedPathSealVerdict::InodeOrPreimageDriftBlocked,
            inode_matched,
            preimage_matched,
        };
    }
    ConfinedPathSealReport {
        allow: true,
        verdict: ConfinedPathSealVerdict::AllowedSealed,
        inode_matched: true,
        preimage_matched: true,
    }
}

/// Verdict returned by server-side UDS peer credential & sandbox carve-out verification.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UdsAndCarveoutVerdict {
    /// Peer UID, socket hygiene, carve-out isolation, and backend policy satisfied.
    Allowed = 0,
    /// `SO_PEERCRED` / `LOCAL_PEERCRED` UID does not match expected daemon owner UID.
    PeerUidMismatch = 1,
    /// Parent directory mode is not `0o700` or socket path is a symlink.
    SocketModeOrSymlinkUnsafe = 2,
    /// Requested writable carve-out overlaps a secret blackhole (`~/.ssh`, `.env`, etc.).
    SecretBlackholeOverlap = 3,
    /// Requested writable carve-out overlaps an immutable control-plane RO shield.
    ControlPlaneWriteOverlap = 4,
    /// Decision D1 Option A: strict/prod/embodied requires unavailable kernel sandbox.
    KernelSandboxRequiredUnavailable = 5,
}

/// Report from `verify_uds_peer_credential_and_sandbox_carveout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UdsAndCarveoutReport {
    pub allow: bool,
    pub verdict: UdsAndCarveoutVerdict,
    pub degraded_warning: bool,
}

/// Verifies UDS peer UID, bind hygiene, non-overlapping carve-out masks, and D1 sandbox policy.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_uds_peer_credential_and_sandbox_carveout(
    peer_uid: u32,
    expected_uid: u32,
    dir_mode_0700_ok: bool,
    socket_not_symlink: bool,
    writable_mask: u32,
    secret_blackhole_mask: u32,
    control_plane_ro_mask: u32,
    kernel_sandbox_available: bool,
    strict_profile: bool,
    require_kernel_sandbox: bool,
) -> UdsAndCarveoutReport {
    if peer_uid != expected_uid {
        return UdsAndCarveoutReport {
            allow: false,
            verdict: UdsAndCarveoutVerdict::PeerUidMismatch,
            degraded_warning: false,
        };
    }
    if !dir_mode_0700_ok || !socket_not_symlink {
        return UdsAndCarveoutReport {
            allow: false,
            verdict: UdsAndCarveoutVerdict::SocketModeOrSymlinkUnsafe,
            degraded_warning: false,
        };
    }
    if (writable_mask & secret_blackhole_mask) != 0 {
        return UdsAndCarveoutReport {
            allow: false,
            verdict: UdsAndCarveoutVerdict::SecretBlackholeOverlap,
            degraded_warning: false,
        };
    }
    if (writable_mask & control_plane_ro_mask) != 0 {
        return UdsAndCarveoutReport {
            allow: false,
            verdict: UdsAndCarveoutVerdict::ControlPlaneWriteOverlap,
            degraded_warning: false,
        };
    }
    if require_kernel_sandbox && !kernel_sandbox_available {
        if strict_profile {
            return UdsAndCarveoutReport {
                allow: false,
                verdict: UdsAndCarveoutVerdict::KernelSandboxRequiredUnavailable,
                degraded_warning: false,
            };
        }
        return UdsAndCarveoutReport {
            allow: true,
            verdict: UdsAndCarveoutVerdict::Allowed,
            degraded_warning: true,
        };
    }
    UdsAndCarveoutReport {
        allow: true,
        verdict: UdsAndCarveoutVerdict::Allowed,
        degraded_warning: false,
    }
}

/// Verdict returned by physical capability register compiler, thermal integrator, and bus allocator.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysicalCapThermalVerdict {
    /// Joint permitted, lease active, winding cool, and DC-bus nominal.
    Nominal = 0,
    /// Joint bit not in `allowed_joint_mask` or `lease_remaining_ms == 0`.
    JointUnpermittedOrLeaseExpired = 1,
    /// Winding temperature entered `[T_warn, T_trip)`; torque smoothly derated.
    ThermalDerated = 2,
    /// Winding temperature reached/exceeded `T_trip`; motion cutoff latched.
    ThermalCutoffLatched = 3,
    /// Decision D2 Option A: DC-bus sag/overload scaled manipulation to protect stance balance.
    BusSagManipulationScaled = 4,
}

/// Report from `verify_physical_capability_thermal_and_bus_sag`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalCapThermalReport {
    pub allow_motion: bool,
    pub verdict: PhysicalCapThermalVerdict,
    pub tau_cap_mnm: u32,
    pub dq_cap_mrad_s: u32,
    pub next_temp_deci_c: i32,
    pub thermal_scale_q16: i32,
    pub manip_bus_scale_q16: i32,
}

/// Compiles physical capability caveats into 1 kHz register limits with `I^2 R` thermal & D2 bus priority.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_physical_capability_thermal_and_bus_sag(
    joint_index: u8,
    allowed_joint_mask: u64,
    lease_remaining_ms: u32,
    e_max_mj: u32,
    f_max_mn: u32,
    inertia_gm2: u32,
    lever_arm_mm: u32,
    hw_tau_max_mnm: u32,
    winding_temp_deci_c: i32,
    current_ma: u32,
    resistance_mohm: u32,
    c_th_mj_per_c: u32,
    r_th_mk_per_w: u32,
    amb_temp_deci_c: i32,
    dt_ms: u32,
    temp_warn_deci_c: i32,
    temp_trip_deci_c: i32,
    bus_voltage_mv: u32,
    bus_warn_mv: u32,
    bus_crit_mv: u32,
    total_power_budget_mw: u32,
    balance_power_req_mw: u32,
    manip_power_req_mw: u32,
    is_balance_joint: bool,
) -> PhysicalCapThermalReport {
    // Update I^2 * R winding thermal state first (even when joint is disabled, motor cools).
    // I (mA) -> 1e-3 A; R (mOhm) -> 1e-3 Ohm; dt (ms) -> 1e-3 s.
    // Product is 1e-9 J; dividing by 1e9 yields exact mJ (1e-3 J).
    let joule_mj = ((current_ma as u128)
        .saturating_mul(current_ma as u128)
        .saturating_mul(resistance_mohm as u128)
        .saturating_mul(dt_ms as u128))
        / 1_000_000_000u128;
    let excess_deci_c = winding_temp_deci_c.saturating_sub(amb_temp_deci_c).max(0) as u128;
    let r_th_eff = r_th_mk_per_w.max(1) as u128;
    let cool_mj = excess_deci_c
        .saturating_mul(100)
        .saturating_mul(dt_ms as u128)
        / r_th_eff;
    let c_th_eff = c_th_mj_per_c.max(1) as i128;
    let net_mj = (joule_mj as i128).saturating_sub(cool_mj as i128);
    let delta_deci = (net_mj.saturating_mul(10)) / c_th_eff;
    let raw_next = (winding_temp_deci_c as i128).saturating_add(delta_deci);
    let next_temp_deci_c = raw_next.clamp(amb_temp_deci_c as i128, 3000) as i32;

    // Unpermitted joint or expired lease zeroes all hardware registers immediately.
    let joint_allowed = joint_index < 64 && (allowed_joint_mask & (1u64 << joint_index)) != 0;
    if !joint_allowed || lease_remaining_ms == 0 {
        return PhysicalCapThermalReport {
            allow_motion: false,
            verdict: PhysicalCapThermalVerdict::JointUnpermittedOrLeaseExpired,
            tau_cap_mnm: 0,
            dq_cap_mrad_s: 0,
            next_temp_deci_c,
            thermal_scale_q16: 0,
            manip_bus_scale_q16: 0,
        };
    }

    // Winding thermal cutoff latch & linear derating ramp.
    let eff_trip = temp_trip_deci_c.max(temp_warn_deci_c.saturating_add(1));
    let thermal_scale_q16 = if next_temp_deci_c >= eff_trip {
        0
    } else if next_temp_deci_c <= temp_warn_deci_c {
        Q16_ONE
    } else {
        let span = (eff_trip as i64).saturating_sub(temp_warn_deci_c as i64).max(1);
        let rem = (eff_trip as i64).saturating_sub(next_temp_deci_c as i64).max(0);
        (((rem as i128) * (Q16_ONE as i128)) / (span as i128)).clamp(0, Q16_ONE as i128) as i32
    };

    if thermal_scale_q16 == 0 {
        return PhysicalCapThermalReport {
            allow_motion: false,
            verdict: PhysicalCapThermalVerdict::ThermalCutoffLatched,
            tau_cap_mnm: 0,
            dq_cap_mrad_s: 0,
            next_temp_deci_c,
            thermal_scale_q16: 0,
            manip_bus_scale_q16: 0,
        };
    }

    // Kinetic energy caveat -> angular velocity cap (mrad/s).
    let j_eff = inertia_gm2.max(1) as u128;
    let dq_sq_mrad2 = ((2u128).saturating_mul(e_max_mj as u128).saturating_mul(1_000_000)) / j_eff;
    let dq_raw = isqrt_u128(dq_sq_mrad2).min(u32::MAX as u64) as u32;

    // Force caveat -> torque cap (mN*m).
    let tau_caveat_mnm = (((f_max_mn as u128).saturating_mul(lever_arm_mm as u128)) / 1000)
        .min(u32::MAX as u128) as u32;
    let base_tau_cap = hw_tau_max_mnm.min(tau_caveat_mnm);

    // Decision D2 Option A: strict lexicographic priority — stance-balance power preserved first!
    let eff_bus_warn = bus_warn_mv.max(bus_crit_mv.saturating_add(1));
    let volt_scale_q16 = if bus_voltage_mv >= eff_bus_warn {
        Q16_ONE
    } else if bus_voltage_mv <= bus_crit_mv {
        0
    } else {
        let span = (eff_bus_warn - bus_crit_mv) as u128;
        let rem = (bus_voltage_mv - bus_crit_mv) as u128;
        ((rem * (Q16_ONE_U32 as u128)) / span.max(1)).min(Q16_ONE_U32 as u128) as i32
    };

    let total_req = balance_power_req_mw.saturating_add(manip_power_req_mw);
    let manip_power_scale_q16 = if total_req <= total_power_budget_mw || manip_power_req_mw == 0 {
        Q16_ONE
    } else {
        let rem_for_manip = total_power_budget_mw.saturating_sub(balance_power_req_mw) as u128;
        ((rem_for_manip * (Q16_ONE_U32 as u128)) / (manip_power_req_mw as u128))
            .min(Q16_ONE_U32 as u128) as i32
    };
    let manip_bus_scale_q16 = volt_scale_q16.min(manip_power_scale_q16);

    let eff_bus_scale_q16 = if is_balance_joint {
        if balance_power_req_mw > 0 && total_power_budget_mw < balance_power_req_mw {
            ((total_power_budget_mw as u128 * Q16_ONE_U32 as u128) / (balance_power_req_mw as u128))
                .min(Q16_ONE_U32 as u128) as i32
        } else {
            Q16_ONE
        }
    } else {
        manip_bus_scale_q16
    };

    let combined_scale = (((thermal_scale_q16 as u128) * (eff_bus_scale_q16 as u128))
        / (Q16_ONE_U32 as u128))
        .min(Q16_ONE_U32 as u128);
    let tau_cap_mnm =
        (((base_tau_cap as u128) * combined_scale) / (Q16_ONE_U32 as u128)) as u32;
    let dq_cap_mrad_s =
        (((dq_raw as u128) * combined_scale) / (Q16_ONE_U32 as u128)) as u32;

    let verdict = if !is_balance_joint && manip_bus_scale_q16 < Q16_ONE {
        PhysicalCapThermalVerdict::BusSagManipulationScaled
    } else if thermal_scale_q16 < Q16_ONE {
        PhysicalCapThermalVerdict::ThermalDerated
    } else {
        PhysicalCapThermalVerdict::Nominal
    };

    PhysicalCapThermalReport {
        allow_motion: tau_cap_mnm > 0 || (base_tau_cap == 0 && thermal_scale_q16 > 0),
        verdict,
        tau_cap_mnm,
        dq_cap_mrad_s,
        next_temp_deci_c,
        thermal_scale_q16,
        manip_bus_scale_q16,
    }
}

/// Verdict returned by multi-finger dexterous tactile micro-slip & elastic crush-work barrier.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DexterousSlipCrushVerdict {
    /// All fingers inside friction cone and total elastic crush work within ceiling.
    StableGrasp = 0,
    /// Incipient micro-slip compensated by localized normal preload boost inside crush budget.
    MicroSlipPreloadBoosted = 1,
    /// Preload needed to stop slip exceeds crush ceiling; boost clamped & lift accel derated.
    SlipCrushConflictDerateLift = 2,
    /// Current contact force or deformation work already exceeds fragile crush ceiling.
    CrushCeilingLatched = 3,
}

/// Report from `verify_dexterous_multifinger_slip_and_crush_work`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DexterousSlipCrushReport {
    pub safe: bool,
    pub verdict: DexterousSlipCrushVerdict,
    pub preload_boost_mn: [u32; 3],
    pub projected_deform_uj: u32,
    pub lift_accel_scale_q16: i32,
    pub max_slip_ratio_q16: i32,
}

/// Checks 3-finger tactile slip ratios, computes micro-slip preload boost, and enforces elastic crush work.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_dexterous_multifinger_slip_and_crush_work(
    fn_mn: [u32; 3],
    ft_mn: [u32; 3],
    indent_um: [u32; 3],
    mu_q16: i32,
    slip_warn_q16: i32,
    slip_target_q16: i32,
    f_finger_crush_mn: u32,
    e_deform_max_uj: u32,
) -> DexterousSlipCrushReport {
    let mu_eff = mu_q16.clamp(1, Q16_ONE * 4) as u128;
    let warn_eff = slip_warn_q16.clamp(1, Q16_ONE);
    let target_eff = slip_target_q16.clamp(1, warn_eff) as u128;

    let mut base_energy_uj: u64 = 0;
    let mut finger_over_crush = false;
    let mut max_slip_q16: i32 = 0;
    let mut raw_boost: [u32; 3] = [0; 3];
    let mut slip_triggered = false;

    let mut i = 0;
    while i < 3 {
        let fn_i = fn_mn[i];
        let ft_i = ft_mn[i];
        let dx_i = indent_um[i];
        if fn_i > f_finger_crush_mn {
            finger_over_crush = true;
        }
        // 0.5 * F_mN * dx_um * 1e-9 J = (F_mN * dx_um) / 2000 uJ
        let e_i = ((fn_i as u128).saturating_mul(dx_i as u128) / 2000).min(u64::MAX as u128) as u64;
        base_energy_uj = base_energy_uj.saturating_add(e_i);

        let max_tan_q16 = (mu_eff.saturating_mul(fn_i as u128)) / (Q16_ONE_U32 as u128);
        let slip_i = if ft_i == 0 {
            0
        } else {
            (ft_i as u128)
                .saturating_mul(Q16_ONE_U32 as u128)
                .checked_div(max_tan_q16)
                .map_or(Q16_ONE * 16, |v| v.min((Q16_ONE * 16) as u128) as i32)
        };
        if slip_i > max_slip_q16 {
            max_slip_q16 = slip_i;
        }

        if slip_i >= warn_eff && ft_i > 0 {
            slip_triggered = true;
            let denom = (mu_eff.saturating_mul(target_eff)) / (Q16_ONE_U32 as u128);
            let denom_eff = denom.max(1);
            let req_fn = (((ft_i as u128).saturating_mul(Q16_ONE_U32 as u128)) / denom_eff)
                .min(u32::MAX as u128) as u32;
            raw_boost[i] = req_fn.saturating_sub(fn_i);
        }
        i += 1;
    }

    if finger_over_crush || base_energy_uj > e_deform_max_uj as u64 {
        return DexterousSlipCrushReport {
            safe: false,
            verdict: DexterousSlipCrushVerdict::CrushCeilingLatched,
            preload_boost_mn: [0; 3],
            projected_deform_uj: base_energy_uj.min(u32::MAX as u64) as u32,
            lift_accel_scale_q16: 0,
            max_slip_ratio_q16: max_slip_q16,
        };
    }

    if !slip_triggered {
        return DexterousSlipCrushReport {
            safe: true,
            verdict: DexterousSlipCrushVerdict::StableGrasp,
            preload_boost_mn: [0; 3],
            projected_deform_uj: base_energy_uj as u32,
            lift_accel_scale_q16: Q16_ONE,
            max_slip_ratio_q16: max_slip_q16,
        };
    }

    // Clamp per-finger boost against per-finger force cap first, then total crush work budget.
    let mut boost: [u32; 3] = [0; 3];
    let mut extra_energy_uj: u64 = 0;
    let mut hit_crush_cap = false;

    i = 0;
    while i < 3 {
        let headroom = f_finger_crush_mn.saturating_sub(fn_mn[i]);
        if raw_boost[i] > headroom {
            boost[i] = headroom;
            hit_crush_cap = true;
        } else {
            boost[i] = raw_boost[i];
        }
        let de_i =
            ((boost[i] as u128).saturating_mul(indent_um[i] as u128) / 2000).min(u64::MAX as u128)
                as u64;
        extra_energy_uj = extra_energy_uj.saturating_add(de_i);
        i += 1;
    }

    let max_extra = (e_deform_max_uj as u64).saturating_sub(base_energy_uj);
    if extra_energy_uj > max_extra && extra_energy_uj > 0 {
        hit_crush_cap = true;
        let energy_scale =
            (((max_extra as u128) * (Q16_ONE_U32 as u128)) / (extra_energy_uj as u128))
                .min(Q16_ONE_U32 as u128);
        i = 0;
        while i < 3 {
            boost[i] = (((boost[i] as u128) * energy_scale) / (Q16_ONE_U32 as u128)) as u32;
            i += 1;
        }
    }

    let mut projected_uj: u64 = 0;
    i = 0;
    while i < 3 {
        let f_tot = fn_mn[i].saturating_add(boost[i]);
        let e_i = ((f_tot as u128).saturating_mul(indent_um[i] as u128) / 2000)
            .min(u64::MAX as u128) as u64;
        projected_uj = projected_uj.saturating_add(e_i);
        i += 1;
    }
    // Guard against integer rounding pushing sum 1 uJ past max_extra.
    if projected_uj > e_deform_max_uj as u64 {
        boost = [0; 3];
        projected_uj = base_energy_uj;
        hit_crush_cap = true;
    }

    if hit_crush_cap {
        let lift_scale = if max_slip_q16 > Q16_ONE {
            (((Q16_ONE_U32 as u128) * (target_eff)) / (max_slip_q16 as u128))
                .clamp(16_384, (Q16_ONE - 1) as u128) as i32
        } else {
            (((Q16_ONE_U32 as u128) * (target_eff)) / (max_slip_q16.max(1) as u128))
                .clamp(16_384, (Q16_ONE - 1) as u128) as i32
        };
        return DexterousSlipCrushReport {
            safe: true,
            verdict: DexterousSlipCrushVerdict::SlipCrushConflictDerateLift,
            preload_boost_mn: boost,
            projected_deform_uj: projected_uj as u32,
            lift_accel_scale_q16: lift_scale,
            max_slip_ratio_q16: max_slip_q16,
        };
    }

    DexterousSlipCrushReport {
        safe: true,
        verdict: DexterousSlipCrushVerdict::MicroSlipPreloadBoosted,
        preload_boost_mn: boost,
        projected_deform_uj: projected_uj as u32,
        lift_accel_scale_q16: Q16_ONE,
        max_slip_ratio_q16: max_slip_q16,
    }
}

/// Verdict returned by responsibility-sensitive pairwise fleet CBF with fault takeover.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FleetTakeoverVerdict {
    /// Positive margin with zero closing threat.
    ClearNominal = 0,
    /// Healthy neighbor shares braking responsibility (`theta_i < 1.0`).
    CooperativeBraking = 1,
    /// Decision D3 Option A: stale/lagging peer triggered 100% unilateral ego braking.
    UnilateralFaultTakeover = 2,
    /// Required braking exceeds ego actuator deceleration or clearance already breached.
    EmergencyStopEnvelopeBreached = 3,
}

/// Report from `verify_fleet_reciprocal_cbf_and_fault_takeover`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FleetTakeoverReport {
    pub safe: bool,
    pub verdict: FleetTakeoverVerdict,
    pub responsibility_q16: i32,
    pub required_ego_decel_mmps2: u32,
    pub lateral_deflect_mmps: i32,
    pub fault_takeover_active: bool,
}

/// Evaluates pairwise fleet reciprocal CBF with D3 fault takeover and right-hand symmetry breaking.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_fleet_reciprocal_cbf_and_fault_takeover(
    ego_id: u32,
    neighbor_id: u32,
    clearance_mm: i32,
    safety_margin_mm: i32,
    closing_speed_mmps: i32,
    cross_speed_mmps: i32,
    max_decel_mmps2: u32,
    peer_telemetry_age_ms: u32,
    max_stale_ms: u32,
    peer_expected_decel_mmps2: u32,
    peer_measured_decel_mmps2: u32,
    max_braking_lag_mmps2: u32,
    nominal_share_q16: i32,
) -> FleetTakeoverReport {
    let lag_mmps2 = peer_expected_decel_mmps2.saturating_sub(peer_measured_decel_mmps2);
    let fault_takeover_active =
        peer_telemetry_age_ms > max_stale_ms || lag_mmps2 > max_braking_lag_mmps2;
    let responsibility_q16 = if fault_takeover_active {
        Q16_ONE
    } else {
        nominal_share_q16.clamp(32_768, Q16_ONE)
    };

    let eff_clearance_mm = clearance_mm.saturating_sub(safety_margin_mm.max(0));
    if eff_clearance_mm <= 0 {
        return FleetTakeoverReport {
            safe: false,
            verdict: FleetTakeoverVerdict::EmergencyStopEnvelopeBreached,
            responsibility_q16,
            required_ego_decel_mmps2: max_decel_mmps2,
            lateral_deflect_mmps: 0,
            fault_takeover_active,
        };
    }

    if closing_speed_mmps <= 0 {
        return FleetTakeoverReport {
            safe: true,
            verdict: if fault_takeover_active {
                FleetTakeoverVerdict::UnilateralFaultTakeover
            } else {
                FleetTakeoverVerdict::ClearNominal
            },
            responsibility_q16,
            required_ego_decel_mmps2: 0,
            lateral_deflect_mmps: 0,
            fault_takeover_active,
        };
    }

    let v = closing_speed_mmps as u128;
    let d_eff = eff_clearance_mm as u128;
    // Required total decel = v^2 / (2 * d_eff) (mm/s^2), rounded up.
    let v_sq = v.saturating_mul(v);
    let denom = 2u128.saturating_mul(d_eff);
    let total_req_decel = if v_sq == 0 {
        0u128
    } else {
        (v_sq - 1) / denom + 1
    };
    let req_ego_u128 =
        (total_req_decel.saturating_mul(responsibility_q16 as u128)) / (Q16_ONE_U32 as u128);
    let required_ego_decel_mmps2 = req_ego_u128.min(u32::MAX as u128) as u32;

    // Deterministic right-hand tangential deflection under symmetric head-on corridor deadlock.
    let lateral_deflect_mmps = if cross_speed_mmps.saturating_abs() <= 40 && ego_id != neighbor_id {
        let mag = (closing_speed_mmps / 4).clamp(150, 450);
        if ego_id < neighbor_id {
            mag
        } else {
            -mag
        }
    } else {
        0
    };

    if required_ego_decel_mmps2 > max_decel_mmps2 {
        return FleetTakeoverReport {
            safe: false,
            verdict: FleetTakeoverVerdict::EmergencyStopEnvelopeBreached,
            responsibility_q16,
            required_ego_decel_mmps2,
            lateral_deflect_mmps,
            fault_takeover_active,
        };
    }

    FleetTakeoverReport {
        safe: true,
        verdict: if fault_takeover_active {
            FleetTakeoverVerdict::UnilateralFaultTakeover
        } else {
            FleetTakeoverVerdict::CooperativeBraking
        },
        responsibility_q16,
        required_ego_decel_mmps2,
        lateral_deflect_mmps,
        fault_takeover_active,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confined_path_seal_rejects_traversal_symlink_device_and_inode_drift() {
        let ok = verify_confined_path_walk_and_inode_seal(
            true, false, false, false, false, 7, 7, 42, 42, 0xABCD, 0xABCD, true,
        );
        assert!(ok.allow && ok.verdict == ConfinedPathSealVerdict::AllowedSealed);

        let trav = verify_confined_path_walk_and_inode_seal(
            true, true, false, false, false, 7, 7, 42, 42, 0xABCD, 0xABCD, true,
        );
        assert!(!trav.allow && trav.verdict == ConfinedPathSealVerdict::TraversalOrAbsoluteBlocked);

        let sym = verify_confined_path_walk_and_inode_seal(
            true, false, true, false, false, 7, 7, 42, 42, 0xABCD, 0xABCD, true,
        );
        assert!(!sym.allow && sym.verdict == ConfinedPathSealVerdict::SymlinkOrReparseBlocked);

        let dev = verify_confined_path_walk_and_inode_seal(
            true, false, false, false, true, 7, 7, 42, 42, 0xABCD, 0xABCD, true,
        );
        assert!(!dev.allow && dev.verdict == ConfinedPathSealVerdict::DeviceOrAdsNamespaceBlocked);

        let drift = verify_confined_path_walk_and_inode_seal(
            true, false, false, false, false, 7, 7, 42, 43, 0xABCD, 0xABCD, true,
        );
        assert!(!drift.allow && drift.verdict == ConfinedPathSealVerdict::InodeOrPreimageDriftBlocked);
    }

    #[test]
    fn uds_peer_uid_carveout_and_d1_policy_enforced() {
        let ok = verify_uds_peer_credential_and_sandbox_carveout(
            1000, 1000, true, true, 0b001, 0b100, 0b010, true, true, true,
        );
        assert!(ok.allow && !ok.degraded_warning);

        let uid_bad = verify_uds_peer_credential_and_sandbox_carveout(
            1001, 1000, true, true, 0b001, 0b100, 0b010, true, true, true,
        );
        assert!(!uid_bad.allow && uid_bad.verdict == UdsAndCarveoutVerdict::PeerUidMismatch);

        let sec_bad = verify_uds_peer_credential_and_sandbox_carveout(
            1000, 1000, true, true, 0b101, 0b100, 0b010, true, true, true,
        );
        assert!(!sec_bad.allow && sec_bad.verdict == UdsAndCarveoutVerdict::SecretBlackholeOverlap);

        let d1_strict = verify_uds_peer_credential_and_sandbox_carveout(
            1000, 1000, true, true, 0, 0b100, 0b010, false, true, true,
        );
        assert!(
            !d1_strict.allow
                && d1_strict.verdict == UdsAndCarveoutVerdict::KernelSandboxRequiredUnavailable
        );

        let d1_dev = verify_uds_peer_credential_and_sandbox_carveout(
            1000, 1000, true, true, 0, 0b100, 0b010, false, false, true,
        );
        assert!(d1_dev.allow && d1_dev.degraded_warning);
    }

    #[test]
    fn physical_cap_thermal_and_d2_bus_sag_priority() {
        let expired = verify_physical_capability_thermal_and_bus_sag(
            2, 0xFF, 0, 5000, 50_000, 500, 300, 20_000, 400, 2000, 500, 10_000, 2_000, 250, 100,
            750, 950, 48_000, 42_000, 36_000, 500_000, 300_000, 200_000, false,
        );
        assert!(!expired.allow_motion && expired.tau_cap_mnm == 0);

        let leg_sag = verify_physical_capability_thermal_and_bus_sag(
            0, 0xFF, 1000, 5000, 80_000, 500, 300, 20_000, 400, 2000, 500, 10_000, 2_000, 250,
            100, 750, 950, 39_000, 42_000, 36_000, 400_000, 300_000, 200_000, true,
        );
        let arm_sag = verify_physical_capability_thermal_and_bus_sag(
            4, 0xFF, 1000, 5000, 80_000, 500, 300, 20_000, 400, 2000, 500, 10_000, 2_000, 250,
            100, 750, 950, 39_000, 42_000, 36_000, 400_000, 300_000, 200_000, false,
        );
        assert!(leg_sag.allow_motion && leg_sag.tau_cap_mnm == 20_000);
        assert!(arm_sag.verdict == PhysicalCapThermalVerdict::BusSagManipulationScaled);
        assert!(arm_sag.tau_cap_mnm < leg_sag.tau_cap_mnm);

        let hot = verify_physical_capability_thermal_and_bus_sag(
            4, 0xFF, 1000, 5000, 80_000, 500, 300, 20_000, 960, 10_000, 500, 10_000, 2_000, 250,
            100, 750, 950, 48_000, 42_000, 36_000, 500_000, 200_000, 200_000, false,
        );
        assert!(!hot.allow_motion && hot.verdict == PhysicalCapThermalVerdict::ThermalCutoffLatched);
    }

    #[test]
    fn dexterous_micro_slip_preload_and_crush_work_barrier() {
        let boosted = verify_dexterous_multifinger_slip_and_crush_work(
            [10_000, 10_000, 10_000],
            [6_000, 2_000, 2_000],
            [1_000, 1_000, 1_000],
            45_875, // mu = 0.70
            51_118, // warn = 0.78
            42_598, // target = 0.65
            30_000,
            80_000,
        );
        assert!(boosted.safe && boosted.verdict == DexterousSlipCrushVerdict::MicroSlipPreloadBoosted);
        assert!(boosted.preload_boost_mn[0] > 0 && boosted.projected_deform_uj <= 80_000);

        let conflict = verify_dexterous_multifinger_slip_and_crush_work(
            [10_000, 10_000, 10_000],
            [7_000, 7_000, 7_000],
            [4_000, 4_000, 4_000],
            45_875,
            51_118,
            42_598,
            15_000,
            65_000,
        );
        assert!(conflict.safe && conflict.verdict == DexterousSlipCrushVerdict::SlipCrushConflictDerateLift);
        assert!(conflict.projected_deform_uj <= 65_000 && conflict.lift_accel_scale_q16 < Q16_ONE);
    }

    #[test]
    fn fleet_reciprocal_cbf_fault_takeover_and_right_hand_symmetry() {
        let coop = verify_fleet_reciprocal_cbf_and_fault_takeover(
            1, 2, 2_500, 300, 1_200, 0, 2_500, 10, 100, 500, 480, 100, 32_768,
        );
        assert!(coop.safe && !coop.fault_takeover_active && coop.responsibility_q16 == 32_768);
        assert!(coop.lateral_deflect_mmps > 0);

        let peer_b = verify_fleet_reciprocal_cbf_and_fault_takeover(
            2, 1, 2_500, 300, 1_200, 0, 2_500, 10, 100, 500, 480, 100, 32_768,
        );
        assert!(peer_b.lateral_deflect_mmps < 0);

        let takeover = verify_fleet_reciprocal_cbf_and_fault_takeover(
            1, 2, 2_500, 300, 1_200, 0, 2_500, 250, 100, 500, 100, 100, 32_768,
        );
        assert!(takeover.fault_takeover_active && takeover.responsibility_q16 == Q16_ONE);
        assert!(takeover.required_ego_decel_mmps2 > coop.required_ego_decel_mmps2);
    }
}
