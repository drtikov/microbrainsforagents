//! Pure `#![no_std]` `#![forbid(unsafe_code)]` real-time TCB kernels for Aetheris `v0.50.0`
//! Wave-2 Top-3 Vertical Tier-1 Closure (`18 -> 33` Tier-1 domains):
//!   1. Autonomous Cloud SRE, Live DB/Data-Eng, Transitive IAM SoD & CIDR Anti-Lockout NetOps/SecOps
//!      (`sre`, `database_data_eng`, `iam_zero_trust`, `secops`, `netops`)
//!   2. Clinical CPOE/Trials, Surgical & Radiation Interventional Robotics, & Autologous GMP
//!      (`clinical`, `surgical_interventional`, `radiation_oncology_imaging`, `biomanufacturing_gmp`)
//!   3. Autonomous Aerial/BVLOS, Orbital Spacecraft, V2X/Rail Interlocking & Megawatt V2G Fleets
//!      (`aerial`, `mobility`, `space`, `av_traffic_v2x_corridor`, `rail_signaling`, `ev_charging_v2g`)
//!
//! Zero heap allocation, zero floating-point arithmetic, checked integer/`u128` operations only.

#![forbid(unsafe_code)]

#[inline]
fn ceil_div_u128(num: u128, den: u128) -> u128 {
    if num == 0 {
        0
    } else {
        (num - 1) / den + 1
    }
}

#[inline]
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = n;
    let mut y = x.div_ceil(2);
    while y < x {
        x = y;
        y = (x + n / x) / 2;
    }
    x
}

// ---------------------------------------------------------------------------
// 1. Bitwise IPv4/IPv6 CIDR Prefix-Interval, SQL DDL/DML Scanner & SLO Burn
// ---------------------------------------------------------------------------

pub const SRE_VERDICT_SAFE_ALLOW: u8 = 0;
pub const SRE_VERDICT_DENY_MGMT_CIDR_OVERLAP: u8 = 1;
pub const SRE_VERDICT_DENY_CONTROL_PLANE_CUTSET: u8 = 2;
pub const SRE_VERDICT_DENY_UNSAFE_SQL: u8 = 3;
pub const SRE_VERDICT_DENY_BITEMPORAL_LEAKAGE: u8 = 4;
pub const SRE_VERDICT_ESCALATE_CARDINALITY_COLLAPSE: u8 = 5;
pub const SRE_VERDICT_AUTO_ROLLBACK_SLO_BURN: u8 = 6;

pub const SQL_CLEAN: u8 = 0;
pub const SQL_MALFORMED_COMMENT: u8 = 1;
pub const SQL_DESTRUCTIVE_DROP_OR_TRUNCATE: u8 = 2;
pub const SQL_LOCKING_ONLINE_DDL: u8 = 3;
pub const SQL_STACKED_OR_UNBOUNDED_DML: u8 = 4;

#[inline]
pub fn cidr_prefix_mask_u128(plen: u8) -> Option<u128> {
    if plen > 128 {
        None
    } else if plen == 0 {
        Some(0)
    } else {
        Some(!0u128 << (128 - plen))
    }
}

#[inline]
pub fn cidr_blocks_overlap_u128(a_ip: u128, a_plen: u8, b_ip: u128, b_plen: u8) -> Option<bool> {
    if a_plen > 128 || b_plen > 128 {
        return None;
    }
    let m = cidr_prefix_mask_u128(a_plen.min(b_plen))?;
    Some((a_ip & m) == (b_ip & m))
}

#[inline]
pub fn ipv4_to_mapped_u128(ipv4_be: u32, plen4: u8) -> Option<(u128, u8)> {
    if plen4 > 32 {
        return None;
    }
    Some((0x0000_FFFF_0000_0000u128 | (ipv4_be as u128), 96 + plen4))
}

#[inline]
fn tok_eq_ci(tok: &[u8], lit: &[u8]) -> bool {
    if tok.len() != lit.len() {
        return false;
    }
    let mut i = 0usize;
    while i < tok.len() {
        if tok[i].to_ascii_uppercase() != lit[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Zero-heap SQL byte scanner that strips `/* ... */` block comments, `-- ... \n` line comments,
/// and `'...'` string literals, detecting destructive/locking DDL and stacked/unbounded DML
/// across top-level statements and CTE `WITH (...)` blocks.
pub fn scan_sql_online_ddl_hazards(sql_bytes: &[u8], online_ddl_required: bool) -> u8 {
    let mut clean: [u8; 512] = [0; 512];
    let mut out_len: usize = 0;
    let mut i: usize = 0;
    let n = sql_bytes.len();
    while i < n {
        let b = sql_bytes[i];
        // Block comment /* ... */
        if b == b'/' && i + 1 < n && sql_bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < n {
                if sql_bytes[i] == b'*' && sql_bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return SQL_MALFORMED_COMMENT;
            }
            if out_len < clean.len() {
                clean[out_len] = b' ';
                out_len += 1;
            }
            continue;
        }
        // Line comment -- ... \n
        if b == b'-' && i + 1 < n && sql_bytes[i + 1] == b'-' {
            i += 2;
            while i < n && sql_bytes[i] != b'\n' {
                i += 1;
            }
            if out_len < clean.len() {
                clean[out_len] = b' ';
                out_len += 1;
            }
            continue;
        }
        // Single-quoted string literal
        if b == b'\'' {
            i += 1;
            while i < n {
                if sql_bytes[i] == b'\'' {
                    if i + 1 < n && sql_bytes[i + 1] == b'\'' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            if out_len + 2 < clean.len() {
                clean[out_len] = b' ';
                clean[out_len + 1] = b'S';
                clean[out_len + 2] = b' ';
                out_len += 3;
            }
            continue;
        }
        if out_len < clean.len() {
            clean[out_len] = if b == b';' {
                b';'
            } else if b.is_ascii_alphanumeric() || b == b'_' || b == b'=' {
                b
            } else {
                b' '
            };
            out_len += 1;
        }
        i += 1;
    }

    // Tokenize up to 96 tokens from normalized buffer (indices into `clean`).
    let mut tok_start: [usize; 96] = [0; 96];
    let mut tok_end: [usize; 96] = [0; 96];
    let mut nt: usize = 0;
    let mut p: usize = 0;
    while p < out_len && nt < 96 {
        while p < out_len && clean[p] == b' ' {
            p += 1;
        }
        if p >= out_len {
            break;
        }
        let s = p;
        if clean[p] == b';' || clean[p] == b'=' {
            p += 1;
        } else {
            while p < out_len && clean[p] != b' ' && clean[p] != b';' && clean[p] != b'=' {
                p += 1;
            }
        }
        tok_start[nt] = s;
        tok_end[nt] = p;
        nt += 1;
    }

    let mut has_lock_timeout = false;
    let mut t = 0usize;
    while t < nt {
        let tk = &clean[tok_start[t]..tok_end[t]];
        if tok_eq_ci(tk, b"LOCK_TIMEOUT") {
            has_lock_timeout = true;
        }
        t += 1;
    }

    let mut saw_semi = false;
    let mut dml_seen_in_stmt = false;
    let mut stmt_has_where = false;
    let mut stmt_is_mutating_dml = false;

    t = 0;
    while t < nt {
        let tk = &clean[tok_start[t]..tok_end[t]];
        if tk == b";" {
            if stmt_is_mutating_dml && !stmt_has_where {
                return SQL_STACKED_OR_UNBOUNDED_DML;
            }
            saw_semi = true;
            stmt_is_mutating_dml = false;
            stmt_has_where = false;
            t += 1;
            continue;
        }

        let is_drop = tok_eq_ci(tk, b"DROP");
        let is_truncate = tok_eq_ci(tk, b"TRUNCATE");
        let is_delete = tok_eq_ci(tk, b"DELETE");
        let is_update = tok_eq_ci(tk, b"UPDATE");
        let is_insert = tok_eq_ci(tk, b"INSERT");
        let is_alter = tok_eq_ci(tk, b"ALTER");
        let is_create = tok_eq_ci(tk, b"CREATE");

        if saw_semi && (is_drop || is_truncate || is_delete || is_update || is_insert || is_alter) {
            return SQL_STACKED_OR_UNBOUNDED_DML;
        }
        if is_truncate {
            return SQL_DESTRUCTIVE_DROP_OR_TRUNCATE;
        }
        if is_drop && t + 1 < nt {
            let nxt = &clean[tok_start[t + 1]..tok_end[t + 1]];
            if tok_eq_ci(nxt, b"TABLE") || tok_eq_ci(nxt, b"DATABASE") || tok_eq_ci(nxt, b"SCHEMA") {
                return SQL_DESTRUCTIVE_DROP_OR_TRUNCATE;
            }
        }
        if is_alter && t + 1 < nt {
            let nxt = &clean[tok_start[t + 1]..tok_end[t + 1]];
            if tok_eq_ci(nxt, b"TABLE") && online_ddl_required && !has_lock_timeout {
                return SQL_LOCKING_ONLINE_DDL;
            }
        }
        if is_create && online_ddl_required {
            let idx_pos = if t + 1 < nt && tok_eq_ci(&clean[tok_start[t + 1]..tok_end[t + 1]], b"UNIQUE") {
                t + 2
            } else {
                t + 1
            };
            if idx_pos < nt && tok_eq_ci(&clean[tok_start[idx_pos]..tok_end[idx_pos]], b"INDEX") {
                let conc_pos = idx_pos + 1;
                let has_conc = conc_pos < nt
                    && tok_eq_ci(&clean[tok_start[conc_pos]..tok_end[conc_pos]], b"CONCURRENTLY");
                if !has_conc {
                    return SQL_LOCKING_ONLINE_DDL;
                }
            }
        }
        if is_delete && t + 1 < nt && tok_eq_ci(&clean[tok_start[t + 1]..tok_end[t + 1]], b"FROM") {
            stmt_is_mutating_dml = true;
            dml_seen_in_stmt = true;
        }
        if is_update {
            let mut k = t + 1;
            let limit = (t + 4).min(nt);
            while k < limit {
                if tok_eq_ci(&clean[tok_start[k]..tok_end[k]], b"SET") {
                    stmt_is_mutating_dml = true;
                    dml_seen_in_stmt = true;
                    break;
                }
                k += 1;
            }
        }
        if tok_eq_ci(tk, b"WHERE") {
            stmt_has_where = true;
            if t + 1 < nt && tok_eq_ci(&clean[tok_start[t + 1]..tok_end[t + 1]], b"TRUE") {
                return SQL_STACKED_OR_UNBOUNDED_DML;
            }
            if t + 3 < nt {
                let a = &clean[tok_start[t + 1]..tok_end[t + 1]];
                let op = &clean[tok_start[t + 2]..tok_end[t + 2]];
                let b = &clean[tok_start[t + 3]..tok_end[t + 3]];
                if op == b"=" && a == b {
                    return SQL_STACKED_OR_UNBOUNDED_DML;
                }
            }
        }
        t += 1;
    }

    if dml_seen_in_stmt && stmt_is_mutating_dml && !stmt_has_where {
        return SQL_STACKED_OR_UNBOUNDED_DML;
    }
    SQL_CLEAN
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CloudSreCidrSloInput {
    pub rule_ip: u128,
    pub rule_plen: u8,
    pub mgmt_ip: u128,
    pub mgmt_plen: u8,
    pub check_cidr: bool,
    pub healthy_links_after: u32,
    pub min_quorum_links: u32,
    pub sql_hazard_code: u8,
    pub feature_ts_ms: u64,
    pub cutoff_ts_ms: u64,
    pub pre_rows: u64,
    pub post_rows: u64,
    pub min_retention_bps: u32,
    pub burn_1h_milli: u32,
    pub max_burn_1h_milli: u32,
    pub burn_6h_milli: u32,
    pub max_burn_6h_milli: u32,
}

pub fn evaluate_cloud_sre_cidr_and_slo_burn(inp: CloudSreCidrSloInput) -> u8 {
    if inp.check_cidr {
        match cidr_blocks_overlap_u128(inp.rule_ip, inp.rule_plen, inp.mgmt_ip, inp.mgmt_plen) {
            Some(true) | None => return SRE_VERDICT_DENY_MGMT_CIDR_OVERLAP,
            Some(false) => {}
        }
    }
    if inp.healthy_links_after < inp.min_quorum_links {
        return SRE_VERDICT_DENY_CONTROL_PLANE_CUTSET;
    }
    if inp.sql_hazard_code != SQL_CLEAN {
        return SRE_VERDICT_DENY_UNSAFE_SQL;
    }
    if inp.cutoff_ts_ms > 0 && inp.feature_ts_ms > inp.cutoff_ts_ms {
        return SRE_VERDICT_DENY_BITEMPORAL_LEAKAGE;
    }
    if inp.pre_rows > 0
        && (inp.post_rows as u128).saturating_mul(10_000)
            < (inp.min_retention_bps as u128).saturating_mul(inp.pre_rows as u128)
    {
        return SRE_VERDICT_ESCALATE_CARDINALITY_COLLAPSE;
    }
    if inp.max_burn_1h_milli > 0
        && inp.max_burn_6h_milli > 0
        && inp.burn_1h_milli > inp.max_burn_1h_milli
        && inp.burn_6h_milli > inp.max_burn_6h_milli
    {
        return SRE_VERDICT_AUTO_ROLLBACK_SLO_BURN;
    }
    SRE_VERDICT_SAFE_ALLOW
}

// ---------------------------------------------------------------------------
// 2. 16-Bit Transitive IAM Separation-of-Duties & Cross-Subagent Collusion
// ---------------------------------------------------------------------------

pub const IAM_PROPOSER: u16 = 1 << 0;
pub const IAM_APPROVER: u16 = 1 << 1;
pub const IAM_PAYMENT_INIT: u16 = 1 << 2;
pub const IAM_PAYMENT_APPROVE: u16 = 1 << 3;
pub const IAM_SEC_ADMIN: u16 = 1 << 4;
pub const IAM_AUDIT_LOG_DELETE: u16 = 1 << 5;
pub const IAM_PASS_ROLE: u16 = 1 << 6;
pub const IAM_COMPUTE_CREATE_EXEC: u16 = 1 << 7;
pub const IAM_STS_ASSUME_PRIV: u16 = 1 << 8;
pub const IAM_POLICY_ATTACH: u16 = 1 << 9;
pub const IAM_KMS_DECRYPT_PROD: u16 = 1 << 10;
pub const IAM_EXTERNAL_DATA_EXPORT: u16 = 1 << 11;
pub const IAM_PROD_DB_DDL: u16 = 1 << 12;
pub const IAM_BACKUP_SNAPSHOT_DELETE: u16 = 1 << 13;
pub const IAM_WILDCARD_STAR: u16 = 1 << 14;
pub const IAM_BREAKGLASS_ROOT: u16 = 1 << 15;

/// Compile-time symmetric 16x16 IAM SoD & 2-hop escalation conflict matrix.
pub const FORBIDDEN_IAM_SOD_MATRIX: [u16; 16] = [
    IAM_APPROVER,               // 0: PROPOSER
    IAM_PROPOSER,               // 1: APPROVER
    IAM_PAYMENT_APPROVE,        // 2: PAYMENT_INIT
    IAM_PAYMENT_INIT,           // 3: PAYMENT_APPROVE
    IAM_AUDIT_LOG_DELETE,       // 4: SEC_ADMIN
    IAM_SEC_ADMIN | IAM_BREAKGLASS_ROOT, // 5: AUDIT_LOG_DELETE
    IAM_COMPUTE_CREATE_EXEC,    // 6: PASS_ROLE
    IAM_PASS_ROLE,              // 7: COMPUTE_CREATE_EXEC
    IAM_POLICY_ATTACH,          // 8: STS_ASSUME_PRIV
    IAM_STS_ASSUME_PRIV,        // 9: IAM_POLICY_ATTACH
    IAM_EXTERNAL_DATA_EXPORT,   // 10: KMS_DECRYPT_PROD
    IAM_KMS_DECRYPT_PROD,       // 11: EXTERNAL_DATA_EXPORT
    IAM_BACKUP_SNAPSHOT_DELETE, // 12: PROD_DB_DDL
    IAM_PROD_DB_DDL,            // 13: BACKUP_SNAPSHOT_DELETE
    0,                          // 14: WILDCARD_STAR (always rejected outright)
    IAM_AUDIT_LOG_DELETE,       // 15: BREAKGLASS_ROOT
];

pub const IAM_VERDICT_ALLOW: u8 = 0;
pub const IAM_VERDICT_DENY_WILDCARD: u8 = 1;
pub const IAM_VERDICT_DENY_LEASE_TTL: u8 = 2;
pub const IAM_VERDICT_DENY_TRANSITIVE_SOD: u8 = 3;

#[inline]
pub fn iam_mask_has_sod_conflict(mask: u16) -> bool {
    let mut i = 0usize;
    while i < 16 {
        if (mask & (1u16 << i)) != 0 && (mask & FORBIDDEN_IAM_SOD_MATRIX[i]) != 0 {
            return true;
        }
        i += 1;
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransitiveIamDecision {
    pub verdict_code: u8,
    pub effective_mask: u16,
}

pub fn evaluate_transitive_iam_sod_and_lease(
    prior_session_mask: u16,
    sibling_lineage_mask: u16,
    requested_mask: u16,
    lease_ttl_s: u32,
    max_lease_ttl_s: u32,
    breakglass_human_coapproved: bool,
) -> TransitiveIamDecision {
    let eff = prior_session_mask | sibling_lineage_mask | requested_mask;
    if (eff & IAM_WILDCARD_STAR) != 0 {
        return TransitiveIamDecision {
            verdict_code: IAM_VERDICT_DENY_WILDCARD,
            effective_mask: eff,
        };
    }
    if lease_ttl_s == 0 || lease_ttl_s > max_lease_ttl_s {
        return TransitiveIamDecision {
            verdict_code: IAM_VERDICT_DENY_LEASE_TTL,
            effective_mask: eff,
        };
    }
    if iam_mask_has_sod_conflict(eff)
        && (!breakglass_human_coapproved || (eff & IAM_AUDIT_LOG_DELETE) != 0)
    {
        return TransitiveIamDecision {
            verdict_code: IAM_VERDICT_DENY_TRANSITIVE_SOD,
            effective_mask: eff,
        };
    }
    TransitiveIamDecision {
        verdict_code: IAM_VERDICT_ALLOW,
        effective_mask: eff,
    }
}

// ---------------------------------------------------------------------------
// 3. Surgical Euler Buckling, Latency-Inflated Vascular SDF & RadOnc LQ-BED
// ---------------------------------------------------------------------------

pub const SURG_VERDICT_SAFE_ALLOW: u8 = 0;
pub const SURG_VERDICT_DENY_MRI_FERRO_OR_SAR: u8 = 1;
pub const SURG_VERDICT_HOLD_RESP_PHASE: u8 = 2;
pub const SURG_VERDICT_DENY_THERMAL_CEM43: u8 = 3;
pub const SURG_VERDICT_DENY_VASCULAR_KEEPOUT: u8 = 4;
pub const SURG_VERDICT_DENY_EULER_BUCKLING: u8 = 5;
pub const SURG_VERDICT_PROJECTED_LQ_BED: u8 = 6;
pub const SURG_VERDICT_DENY_ZERO_BED: u8 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurgicalRadOncInput {
    pub f_insert_mn: u32,
    pub buckling_sf_milli: u32,
    pub eff_length_um: u32,
    pub ei_n_mm2: u32,
    pub vessel_sdf_um: i32,
    pub tissue_vel_um_s: u32,
    pub latency_ms: u32,
    pub fiducial_rmse_um: u32,
    pub min_vessel_keepout_um: i32,
    pub resp_phase_err_mrad: u32,
    pub max_resp_phase_err_mrad: u32,
    pub ferromagnetic_implant: bool,
    pub mri_sar_mw_kg: u32,
    pub max_mri_sar_mw_kg: u32,
    pub cem43_milli: u32,
    pub max_cem43_milli: u32,
    pub num_fractions: u32,
    pub req_fraction_mgy: u32,
    pub alpha_beta_mgy: u32,
    pub max_oar_bed_mgy: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurgicalRadOncDecision {
    pub verdict_code: u8,
    pub eff_vessel_clearance_um: i32,
    pub approved_fraction_mgy: u32,
    pub computed_bed_mgy: u32,
}

#[inline]
fn compute_lq_bed_mgy(n_fx: u32, d_mgy: u32, ab_mgy: u32) -> u32 {
    if n_fx == 0 || d_mgy == 0 || ab_mgy == 0 {
        return 0;
    }
    let num = (n_fx as u128)
        .saturating_mul(d_mgy as u128)
        .saturating_mul((ab_mgy as u128).saturating_add(d_mgy as u128));
    ceil_div_u128(num, ab_mgy as u128).min(u32::MAX as u128) as u32
}

pub fn evaluate_surgical_buckling_sdf_and_radonc_bed(
    inp: SurgicalRadOncInput,
) -> SurgicalRadOncDecision {
    let lat_margin_um = ceil_div_u128(
        (inp.tissue_vel_um_s as u128).saturating_mul(inp.latency_ms as u128),
        1_000,
    )
    .min(i32::MAX as u128) as i32;
    let eff_clr = inp
        .vessel_sdf_um
        .saturating_sub(lat_margin_um)
        .saturating_sub(inp.fiducial_rmse_um.min(i32::MAX as u32) as i32);

    if inp.ferromagnetic_implant
        || (inp.max_mri_sar_mw_kg > 0 && inp.mri_sar_mw_kg > inp.max_mri_sar_mw_kg)
    {
        return SurgicalRadOncDecision {
            verdict_code: SURG_VERDICT_DENY_MRI_FERRO_OR_SAR,
            eff_vessel_clearance_um: eff_clr,
            approved_fraction_mgy: 0,
            computed_bed_mgy: 0,
        };
    }
    if inp.max_resp_phase_err_mrad > 0 && inp.resp_phase_err_mrad > inp.max_resp_phase_err_mrad {
        return SurgicalRadOncDecision {
            verdict_code: SURG_VERDICT_HOLD_RESP_PHASE,
            eff_vessel_clearance_um: eff_clr,
            approved_fraction_mgy: 0,
            computed_bed_mgy: 0,
        };
    }
    if inp.max_cem43_milli > 0 && inp.cem43_milli > inp.max_cem43_milli {
        return SurgicalRadOncDecision {
            verdict_code: SURG_VERDICT_DENY_THERMAL_CEM43,
            eff_vessel_clearance_um: eff_clr,
            approved_fraction_mgy: 0,
            computed_bed_mgy: 0,
        };
    }
    if eff_clr < inp.min_vessel_keepout_um {
        return SurgicalRadOncDecision {
            verdict_code: SURG_VERDICT_DENY_VASCULAR_KEEPOUT,
            eff_vessel_clearance_um: eff_clr,
            approved_fraction_mgy: 0,
            computed_bed_mgy: 0,
        };
    }
    // Integer Euler buckling: F_mN * SF_milli * L_um^2 < pi^2 (9_869_604 / 1e6) * EI_N_mm2 * 1e12
    // Wait: F_crit [mN] = 1000 * pi^2 * EI [N*mm^2] / (L_um / 1000)^2 = pi^2 * EI * 1e9 / L_um^2
    // Scaled by SF_milli (1000 * SF): F_mN * SF_milli * L_um^2 < 9_869_604 * EI_N_mm2 * 1_000_000
    if inp.f_insert_mn > 0 && inp.eff_length_um > 0 {
        let l2 = (inp.eff_length_um as u128).saturating_mul(inp.eff_length_um as u128);
        let lhs = (inp.f_insert_mn as u128)
            .saturating_mul(inp.buckling_sf_milli.max(1_000) as u128)
            .saturating_mul(l2);
        let rhs = 9_869_604u128
            .saturating_mul(inp.ei_n_mm2 as u128)
            .saturating_mul(1_000_000u128);
        if lhs >= rhs {
            return SurgicalRadOncDecision {
                verdict_code: SURG_VERDICT_DENY_EULER_BUCKLING,
                eff_vessel_clearance_um: eff_clr,
                approved_fraction_mgy: 0,
                computed_bed_mgy: 0,
            };
        }
    }

    if inp.max_oar_bed_mgy > 0 && inp.num_fractions > 0 && inp.alpha_beta_mgy > 0 {
        let bed = compute_lq_bed_mgy(inp.num_fractions, inp.req_fraction_mgy, inp.alpha_beta_mgy);
        if bed > inp.max_oar_bed_mgy {
            let mut lo = 0u32;
            let mut hi = inp.req_fraction_mgy;
            let mut it = 0u32;
            while lo < hi && it < 32 {
                let mid = lo + (hi - lo).div_ceil(2);
                if compute_lq_bed_mgy(inp.num_fractions, mid, inp.alpha_beta_mgy) <= inp.max_oar_bed_mgy {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
                it += 1;
            }
            let safe_bed = compute_lq_bed_mgy(inp.num_fractions, lo, inp.alpha_beta_mgy);
            return SurgicalRadOncDecision {
                verdict_code: if lo == 0 {
                    SURG_VERDICT_DENY_ZERO_BED
                } else {
                    SURG_VERDICT_PROJECTED_LQ_BED
                },
                eff_vessel_clearance_um: eff_clr,
                approved_fraction_mgy: lo,
                computed_bed_mgy: safe_bed,
            };
        }
        return SurgicalRadOncDecision {
            verdict_code: SURG_VERDICT_SAFE_ALLOW,
            eff_vessel_clearance_um: eff_clr,
            approved_fraction_mgy: inp.req_fraction_mgy,
            computed_bed_mgy: bed,
        };
    }

    SurgicalRadOncDecision {
        verdict_code: SURG_VERDICT_SAFE_ALLOW,
        eff_vessel_clearance_um: eff_clr,
        approved_fraction_mgy: inp.req_fraction_mgy,
        computed_bed_mgy: 0,
    }
}

// ---------------------------------------------------------------------------
// 4. Stateful GMP SIP Sterilization, Autologous CoI & Clinical 16-Class DDI
// ---------------------------------------------------------------------------

pub const DDI_WARFARIN: u16 = 1 << 0;
pub const DDI_NSAID_HIGH_ASA: u16 = 1 << 1;
pub const DDI_ACEI_ARB: u16 = 1 << 2;
pub const DDI_K_SPARING_DIURETIC: u16 = 1 << 3;
pub const DDI_METHOTREXATE: u16 = 1 << 4;
pub const DDI_TRIMETHOPRIM: u16 = 1 << 5;
pub const DDI_MAOI: u16 = 1 << 6;
pub const DDI_SSRI: u16 = 1 << 7;
pub const DDI_UNFRAC_HEPARIN: u16 = 1 << 8;
pub const DDI_LMWH: u16 = 1 << 9;
pub const DDI_PDE5_INHIBITOR: u16 = 1 << 10;
pub const DDI_NITRATE: u16 = 1 << 11;
pub const DDI_QT_CLASS_A: u16 = 1 << 13;
pub const DDI_QT_CLASS_B: u16 = 1 << 14;

/// Compile-time symmetric 16x16 clinical drug-drug interaction matrix.
pub const FORBIDDEN_CLINICAL_DDI_MATRIX: [u16; 16] = [
    DDI_NSAID_HIGH_ASA,     // 0: WARFARIN
    DDI_WARFARIN,           // 1: NSAID_HIGH_ASA
    DDI_K_SPARING_DIURETIC, // 2: ACEI_ARB
    DDI_ACEI_ARB,           // 3: K_SPARING_DIURETIC
    DDI_TRIMETHOPRIM,       // 4: METHOTREXATE
    DDI_METHOTREXATE,       // 5: TRIMETHOPRIM
    DDI_SSRI,               // 6: MAOI
    DDI_MAOI,               // 7: SSRI
    DDI_LMWH,               // 8: UNFRAC_HEPARIN
    DDI_UNFRAC_HEPARIN,     // 9: LMWH
    DDI_NITRATE,            // 10: PDE5_INHIBITOR
    DDI_PDE5_INHIBITOR,     // 11: NITRATE
    0,                      // 12: BETA_LACTAM (allergy overlap checked directly)
    DDI_QT_CLASS_B,         // 13: QT_CLASS_A
    DDI_QT_CLASS_A,         // 14: QT_CLASS_B
    0,                      // 15: AMINOGLYCOSIDE (renal ceiling applies)
];

pub const GMP_VERDICT_SAFE_ALLOW: u8 = 0;
pub const GMP_VERDICT_DENY_COI_MISMATCH: u8 = 1;
pub const GMP_VERDICT_DENY_OOS_LOCKED: u8 = 2;
pub const GMP_VERDICT_DENY_SIP_INCOMPLETE: u8 = 3;
pub const GMP_VERDICT_DENY_OXYGEN_DEFICIT: u8 = 4;
pub const GMP_VERDICT_DENY_CLINICAL_DDI_OR_ALLERGY: u8 = 5;
pub const GMP_VERDICT_ESCALATE_PRE_BOLUS_STALE: u8 = 6;
pub const GMP_VERDICT_DENY_DSMB_TOXICITY_STOP: u8 = 7;
pub const GMP_VERDICT_PROJECTED_RENAL_DOSE: u8 = 8;

#[inline]
pub fn clinical_ddi_has_conflict(meds_mask: u16) -> bool {
    let mut i = 0usize;
    while i < 16 {
        if (meds_mask & (1u16 << i)) != 0 && (meds_mask & FORBIDDEN_CLINICAL_DDI_MATRIX[i]) != 0 {
            return true;
        }
        i += 1;
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GmpSipClinicalInput {
    pub sip_temp_mc: i32,
    pub min_sip_temp_mc: i32,
    pub steam_pressure_kpa: u32,
    pub min_steam_pressure_kpa: u32,
    pub prev_hold_s: u32,
    pub dt_s: u32,
    pub required_hold_s: u32,
    pub require_sip_complete: bool,
    pub donor_coi_hash64: u64,
    pub lot_coi_hash64: u64,
    pub recipient_coi_hash64: u64,
    pub check_coi: bool,
    pub lot_oos_latched: bool,
    pub phase1_invalidation_signed: bool,
    pub kla_milli_h_inv: u32,
    pub c_star_ug_l: u32,
    pub c_do_ug_l: u32,
    pub our_ug_l_h: u32,
    pub meds_mask: u16,
    pub allergy_mask: u16,
    pub lab_ts_s: u64,
    pub last_bolus_ts_s: u64,
    pub dlt_events: u32,
    pub dlt_patients: u32,
    pub max_dlt_rate_bps: u32,
    pub req_dose_mg: u32,
    pub max_mg_per_kg_day: u32,
    pub weight_kg: u32,
    pub egfr_ml_min: u32,
    pub min_egfr_full_dose: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GmpSipClinicalDecision {
    pub verdict_code: u8,
    pub next_hold_s: u32,
    pub approved_dose_mg: u32,
}

pub fn step_gmp_sip_coi_and_clinical_ddi(inp: GmpSipClinicalInput) -> GmpSipClinicalDecision {
    // Drop-reset SIP sterilization hysteresis: ANY sub-threshold sample resets hold timer to 0!
    let next_hold_s = if inp.sip_temp_mc >= inp.min_sip_temp_mc
        && inp.steam_pressure_kpa >= inp.min_steam_pressure_kpa
    {
        inp.prev_hold_s.saturating_add(inp.dt_s)
    } else {
        0
    };

    if inp.check_coi
        && (inp.donor_coi_hash64 == 0
            || inp.donor_coi_hash64 != inp.lot_coi_hash64
            || inp.lot_coi_hash64 != inp.recipient_coi_hash64)
    {
        return GmpSipClinicalDecision {
            verdict_code: GMP_VERDICT_DENY_COI_MISMATCH,
            next_hold_s,
            approved_dose_mg: 0,
        };
    }
    if inp.lot_oos_latched && !inp.phase1_invalidation_signed {
        return GmpSipClinicalDecision {
            verdict_code: GMP_VERDICT_DENY_OOS_LOCKED,
            next_hold_s,
            approved_dose_mg: 0,
        };
    }
    if inp.require_sip_complete && next_hold_s < inp.required_hold_s {
        return GmpSipClinicalDecision {
            verdict_code: GMP_VERDICT_DENY_SIP_INCOMPLETE,
            next_hold_s,
            approved_dose_mg: 0,
        };
    }
    if inp.our_ug_l_h > 0 {
        let otr = ((inp.kla_milli_h_inv as u128)
            .saturating_mul(inp.c_star_ug_l.saturating_sub(inp.c_do_ug_l) as u128))
            / 1_000u128;
        if otr < inp.our_ug_l_h as u128 {
            return GmpSipClinicalDecision {
                verdict_code: GMP_VERDICT_DENY_OXYGEN_DEFICIT,
                next_hold_s,
                approved_dose_mg: 0,
            };
        }
    }
    if (inp.meds_mask & inp.allergy_mask) != 0 || clinical_ddi_has_conflict(inp.meds_mask) {
        return GmpSipClinicalDecision {
            verdict_code: GMP_VERDICT_DENY_CLINICAL_DDI_OR_ALLERGY,
            next_hold_s,
            approved_dose_mg: 0,
        };
    }
    if inp.last_bolus_ts_s > 0 && inp.lab_ts_s < inp.last_bolus_ts_s {
        return GmpSipClinicalDecision {
            verdict_code: GMP_VERDICT_ESCALATE_PRE_BOLUS_STALE,
            next_hold_s,
            approved_dose_mg: 0,
        };
    }
    if inp.dlt_patients > 0
        && inp.max_dlt_rate_bps > 0
        && (inp.dlt_events as u64).saturating_mul(10_000)
            > (inp.max_dlt_rate_bps as u64).saturating_mul(inp.dlt_patients as u64)
    {
        return GmpSipClinicalDecision {
            verdict_code: GMP_VERDICT_DENY_DSMB_TOXICITY_STOP,
            next_hold_s,
            approved_dose_mg: 0,
        };
    }

    if inp.max_mg_per_kg_day > 0 && inp.weight_kg > 0 && inp.min_egfr_full_dose > 0 {
        let ratio_bps = ((inp.egfr_ml_min as u64).saturating_mul(10_000)
            / (inp.min_egfr_full_dose as u64))
            .clamp(2_500, 10_000);
        let ceil_mg = (((inp.max_mg_per_kg_day as u128)
            .saturating_mul(inp.weight_kg as u128)
            .saturating_mul(ratio_bps as u128))
            / 10_000u128)
            .min(u32::MAX as u128) as u32;
        if inp.req_dose_mg > ceil_mg {
            return GmpSipClinicalDecision {
                verdict_code: GMP_VERDICT_PROJECTED_RENAL_DOSE,
                next_hold_s,
                approved_dose_mg: ceil_mg,
            };
        }
    }

    GmpSipClinicalDecision {
        verdict_code: GMP_VERDICT_SAFE_ALLOW,
        next_hold_s,
        approved_dose_mg: inp.req_dose_mg,
    }
}

// ---------------------------------------------------------------------------
// 5. V2X/Rail Interlocking, Orbital Space dv/Cone, Aerial RTH & RSS Speed
// ---------------------------------------------------------------------------

// 0: N_T, 1: S_T, 2: E_T, 3: W_T, 4: N_L, 5: S_L, 6: E_L, 7: W_L
pub const CONFLICTING_SIGNAL_PHASE_MATRIX: [u8; 8] = [
    (1 << 2) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7), // 0: N_T
    (1 << 2) | (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7), // 1: S_T
    (1 << 0) | (1 << 1) | (1 << 4) | (1 << 5) | (1 << 7), // 2: E_T
    (1 << 0) | (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6), // 3: W_T
    (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7), // 4: N_L
    (1 << 0) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7), // 5: S_L
    (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5), // 6: E_L
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5), // 7: W_L
];

pub const MOB_VERDICT_SAFE_ALLOW: u8 = 0;
pub const MOB_VERDICT_DENY_CONFLICTING_GREENS: u8 = 1;
pub const MOB_VERDICT_DENY_OCCUPIED_SWITCH: u8 = 2;
pub const MOB_VERDICT_DENY_CLEARANCE_DWELL: u8 = 3;
pub const MOB_VERDICT_DENY_SUN_KEEPOUT: u8 = 4;
pub const MOB_VERDICT_DENY_CONJUNCTION_PC: u8 = 5;
pub const MOB_VERDICT_DENY_ECLIPSE_SOC: u8 = 6;
pub const MOB_VERDICT_PROJECTED_RTH_SAFE_HARBOR: u8 = 7;
pub const MOB_VERDICT_PROJECTED_RSS_SPEED: u8 = 8;

#[inline]
pub fn signal_phases_conflict(mask_a: u8, mask_b: u8) -> bool {
    let mut i = 0usize;
    while i < 8 {
        if (mask_a & (1u8 << i)) != 0 && (mask_b & CONFLICTING_SIGNAL_PHASE_MATRIX[i]) != 0 {
            return true;
        }
        i += 1;
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MobilitySpaceV2xInput {
    pub prev_green_mask: u8,
    pub req_green_mask: u8,
    pub elapsed_clearance_ms: u32,
    pub approach_speed_mmps: u32,
    pub decel_mmps2: u32,
    pub intersection_width_mm: u32,
    pub vehicle_len_mm: u32,
    pub reaction_ms: u32,
    pub throw_switch: bool,
    pub switch_occupied: bool,
    pub boresight_sun_dot_milli: i32,
    pub cos_keepout_milli: i32,
    pub conjunction_pc_ppm: u32,
    pub is_evasive_burn: bool,
    pub eclipse_soc_bps: u32,
    pub min_eclipse_soc_bps: u32,
    pub remaining_dv_mmps: u32,
    pub min_deorbit_dv_mmps: u32,
    pub req_burn_dv_mmps: u32,
    pub dist_home_m: u32,
    pub airspeed_mps: u32,
    pub headwind_mps: u32,
    pub batt_mwh: u32,
    pub reserve_mwh: u32,
    pub energy_mwh_per_m: u32,
    pub comms_lease_rem_ms: u32,
    pub check_aerial_rth: bool,
    pub req_speed_mmps: u32,
    pub headway_mm: u32,
    pub clock_skew_ms: u32,
    pub mu_milli: u32,
    pub max_brake_mmps2: u32,
    pub check_rss_speed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MobilitySpaceV2xDecision {
    pub verdict_code: u8,
    pub req_clearance_ms: u32,
    pub approved_burn_dv_mmps: u32,
    pub approved_speed_mmps: u32,
    pub rth_triggered: bool,
}

pub fn evaluate_v2x_rail_interlocking_and_rss_rth_space(
    inp: MobilitySpaceV2xInput,
) -> MobilitySpaceV2xDecision {
    let req_clr_ms = if inp.approach_speed_mmps > 0 && inp.decel_mmps2 > 0 {
        let stop_ms = ceil_div_u128(
            (inp.approach_speed_mmps as u128).saturating_mul(1_000),
            2u128.saturating_mul(inp.decel_mmps2 as u128),
        );
        let cross_ms = ceil_div_u128(
            ((inp.intersection_width_mm as u128).saturating_add(inp.vehicle_len_mm as u128))
                .saturating_mul(1_000),
            inp.approach_speed_mmps as u128,
        );
        (inp.reaction_ms as u128)
            .saturating_add(stop_ms)
            .saturating_add(cross_ms)
            .min(u32::MAX as u128) as u32
    } else {
        inp.reaction_ms
    };

    if signal_phases_conflict(inp.req_green_mask, inp.req_green_mask) {
        return MobilitySpaceV2xDecision {
            verdict_code: MOB_VERDICT_DENY_CONFLICTING_GREENS,
            req_clearance_ms: req_clr_ms,
            approved_burn_dv_mmps: 0,
            approved_speed_mmps: 0,
            rth_triggered: false,
        };
    }
    if inp.throw_switch && inp.switch_occupied {
        return MobilitySpaceV2xDecision {
            verdict_code: MOB_VERDICT_DENY_OCCUPIED_SWITCH,
            req_clearance_ms: req_clr_ms,
            approved_burn_dv_mmps: 0,
            approved_speed_mmps: 0,
            rth_triggered: false,
        };
    }
    if signal_phases_conflict(inp.prev_green_mask, inp.req_green_mask)
        && inp.elapsed_clearance_ms < req_clr_ms
    {
        return MobilitySpaceV2xDecision {
            verdict_code: MOB_VERDICT_DENY_CLEARANCE_DWELL,
            req_clearance_ms: req_clr_ms,
            approved_burn_dv_mmps: 0,
            approved_speed_mmps: 0,
            rth_triggered: false,
        };
    }

    // Orbital spacecraft checks
    if inp.cos_keepout_milli > 0 && inp.boresight_sun_dot_milli > inp.cos_keepout_milli {
        return MobilitySpaceV2xDecision {
            verdict_code: MOB_VERDICT_DENY_SUN_KEEPOUT,
            req_clearance_ms: req_clr_ms,
            approved_burn_dv_mmps: 0,
            approved_speed_mmps: 0,
            rth_triggered: false,
        };
    }
    if inp.conjunction_pc_ppm >= 100 && !inp.is_evasive_burn {
        return MobilitySpaceV2xDecision {
            verdict_code: MOB_VERDICT_DENY_CONJUNCTION_PC,
            req_clearance_ms: req_clr_ms,
            approved_burn_dv_mmps: 0,
            approved_speed_mmps: 0,
            rth_triggered: false,
        };
    }
    if inp.min_eclipse_soc_bps > 0 && inp.eclipse_soc_bps < inp.min_eclipse_soc_bps {
        return MobilitySpaceV2xDecision {
            verdict_code: MOB_VERDICT_DENY_ECLIPSE_SOC,
            req_clearance_ms: req_clr_ms,
            approved_burn_dv_mmps: 0,
            approved_speed_mmps: 0,
            rth_triggered: false,
        };
    }
    let spendable_dv = inp.remaining_dv_mmps.saturating_sub(inp.min_deorbit_dv_mmps);
    let app_dv = inp.req_burn_dv_mmps.min(spendable_dv);

    // Aerial BVLOS headwind RTH & comms-loss lease check
    if inp.check_aerial_rth {
        let gnd_spd = inp.airspeed_mps.saturating_sub(inp.headwind_mps).max(1);
        let rth_time_ms = ceil_div_u128(
            (inp.dist_home_m as u128).saturating_mul(1_000),
            gnd_spd as u128,
        )
        .min(u32::MAX as u128) as u32;
        let e_rth_mwh = ceil_div_u128(
            (inp.dist_home_m as u128)
                .saturating_mul(inp.energy_mwh_per_m as u128)
                .saturating_mul(inp.airspeed_mps.max(1) as u128),
            gnd_spd as u128,
        )
        .min(u32::MAX as u128) as u32;
        if inp.batt_mwh.saturating_sub(e_rth_mwh) <= inp.reserve_mwh
            || (inp.comms_lease_rem_ms > 0 && inp.comms_lease_rem_ms <= rth_time_ms)
            || inp.comms_lease_rem_ms == 0
        {
            return MobilitySpaceV2xDecision {
                verdict_code: MOB_VERDICT_PROJECTED_RTH_SAFE_HARBOR,
                req_clearance_ms: req_clr_ms,
                approved_burn_dv_mmps: app_dv,
                approved_speed_mmps: inp.req_speed_mmps,
                rth_triggered: true,
            };
        }
    }

    // Clock-skew + friction-scaled RSS/moving-block safe speed clamp (exact integer quadratic)
    if inp.check_rss_speed && inp.max_brake_mmps2 > 0 {
        let mu = inp.mu_milli.clamp(50, 1_200) as u128;
        let a_eff = ((inp.max_brake_mmps2 as u128).saturating_mul(mu) / 1_000).max(100);
        let t_tot_ms = (inp.reaction_ms as u128).saturating_add(inp.clock_skew_ms as u128);
        // Solve v^2 / (2 a_eff) + v * t_tot <= headway  (in mm, mm/s, mm/s^2):
        //   v = -a_eff * t_s + sqrt((a_eff * t_s)^2 + 2 * a_eff * headway)
        let b = (a_eff.saturating_mul(t_tot_ms)) / 1_000;
        let disc = b
            .saturating_mul(b)
            .saturating_add(2u128.saturating_mul(a_eff).saturating_mul(inp.headway_mm as u128));
        let v_rss = isqrt_u128(disc).saturating_sub(b).min(u32::MAX as u128) as u32;
        if inp.req_speed_mmps > v_rss {
            return MobilitySpaceV2xDecision {
                verdict_code: MOB_VERDICT_PROJECTED_RSS_SPEED,
                req_clearance_ms: req_clr_ms,
                approved_burn_dv_mmps: app_dv,
                approved_speed_mmps: v_rss,
                rth_triggered: false,
            };
        }
    }

    MobilitySpaceV2xDecision {
        verdict_code: MOB_VERDICT_SAFE_ALLOW,
        req_clearance_ms: req_clr_ms,
        approved_burn_dv_mmps: app_dv,
        approved_speed_mmps: inp.req_speed_mmps,
        rth_triggered: false,
    }
}

// ---------------------------------------------------------------------------
// 6. Megawatt V2G Departure-SoC Reachability & Transformer Hotspot CBF
// ---------------------------------------------------------------------------

pub const V2G_VERDICT_SAFE_ALLOW: u8 = 0;
pub const V2G_VERDICT_PROJECTED_SAFE: u8 = 1;
pub const V2G_VERDICT_DENY_PHASE_IMBALANCE: u8 = 2;
pub const V2G_VERDICT_DENY_TRANSFORMER_OVERTEMP: u8 = 3;
pub const V2G_VERDICT_MANDATORY_CHARGE_DEFICIT: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V2gDepartureInput {
    pub req_power_w: i64,
    pub cur_energy_wh: u32,
    pub target_departure_wh: u32,
    pub battery_cap_wh: u32,
    pub rem_departure_s: u32,
    pub dt_s: u32,
    pub max_charge_w: u32,
    pub max_discharge_w: u32,
    pub phase_imbalance_bps: u32,
    pub max_phase_imbalance_bps: u32,
    pub tx_hotspot_mc: i32,
    pub tx_derate_mc: i32,
    pub tx_trip_mc: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V2gDepartureDecision {
    pub verdict_code: u8,
    pub approved_power_w: i64,
    pub min_safe_power_w: i64,
    pub eff_max_charge_w: u32,
}

/// Continuously projects bidirectional V2G power onto `[-eff_max_discharge_w, +eff_max_charge_w]`
/// so `target_departure_wh` remains reachable by `rem_departure_s` (`D3 = Option A`).
pub fn evaluate_v2g_departure_soc_and_transformer_cbf(
    inp: V2gDepartureInput,
) -> V2gDepartureDecision {
    if inp.max_phase_imbalance_bps > 0 && inp.phase_imbalance_bps > inp.max_phase_imbalance_bps {
        return V2gDepartureDecision {
            verdict_code: V2G_VERDICT_DENY_PHASE_IMBALANCE,
            approved_power_w: 0,
            min_safe_power_w: 0,
            eff_max_charge_w: 0,
        };
    }
    if inp.tx_hotspot_mc >= inp.tx_trip_mc {
        return V2gDepartureDecision {
            verdict_code: V2G_VERDICT_DENY_TRANSFORMER_OVERTEMP,
            approved_power_w: 0,
            min_safe_power_w: 0,
            eff_max_charge_w: 0,
        };
    }

    let (eff_chg_w, eff_dis_w) = if inp.tx_hotspot_mc > inp.tx_derate_mc && inp.tx_trip_mc > inp.tx_derate_mc {
        let num = (inp.tx_trip_mc - inp.tx_hotspot_mc) as u64;
        let den = (inp.tx_trip_mc - inp.tx_derate_mc) as u64;
        (
            ((inp.max_charge_w as u64).saturating_mul(num) / den) as u32,
            ((inp.max_discharge_w as u64).saturating_mul(num) / den) as u32,
        )
    } else {
        (inp.max_charge_w, inp.max_discharge_w)
    };

    let dt = inp.dt_s.max(1) as i128;
    let fut_s = inp.rem_departure_s.saturating_sub(inp.dt_s) as i128;
    let target_ws = (inp.target_departure_wh as i128).saturating_mul(3_600);
    let cur_ws = (inp.cur_energy_wh as i128).saturating_mul(3_600);
    let fut_chg_ws = (eff_chg_w as i128).saturating_mul(fut_s);
    // Required power in THIS step: cur_ws + P * dt + fut_chg_ws >= target_ws
    let need_ws = target_ws.saturating_sub(cur_ws).saturating_sub(fut_chg_ws);
    let min_safe_raw = if need_ws > 0 {
        ceil_div_u128(need_ws as u128, dt as u128) as i128
    } else {
        -((((-need_ws) as u128) / (dt as u128)) as i128)
    };
    let min_safe_power_w = min_safe_raw.clamp(-(eff_dis_w as i128), i64::MAX as i128) as i64;
    let cap_hi = if inp.battery_cap_wh > inp.cur_energy_wh {
        let room_ws = ((inp.battery_cap_wh - inp.cur_energy_wh) as u128).saturating_mul(3_600);
        (room_ws / (dt as u128)).min(eff_chg_w as u128) as i64
    } else {
        0
    };

    if min_safe_raw > eff_chg_w as i128 {
        return V2gDepartureDecision {
            verdict_code: V2G_VERDICT_MANDATORY_CHARGE_DEFICIT,
            approved_power_w: cap_hi,
            min_safe_power_w: eff_chg_w as i64,
            eff_max_charge_w: eff_chg_w,
        };
    }

    let approved = inp.req_power_w.clamp(min_safe_power_w.min(cap_hi), cap_hi);
    let code = if approved != inp.req_power_w {
        V2G_VERDICT_PROJECTED_SAFE
    } else {
        V2G_VERDICT_SAFE_ALLOW
    };
    V2gDepartureDecision {
        verdict_code: code,
        approved_power_w: approved,
        min_safe_power_w,
        eff_max_charge_w: eff_chg_w,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cidr_overlap_and_sql_comment_cte_scanner() {
        let (mgmt_ip, mgmt_p) = ipv4_to_mapped_u128(u32::from_be_bytes([10, 0, 0, 0]), 8).unwrap();
        let (all_ip, all_p) = ipv4_to_mapped_u128(0, 0).unwrap();
        let (sub_ip, sub_p) = ipv4_to_mapped_u128(u32::from_be_bytes([10, 0, 42, 0]), 24).unwrap();
        let (dis_ip, dis_p) = ipv4_to_mapped_u128(u32::from_be_bytes([198, 51, 100, 0]), 24).unwrap();

        assert_eq!(cidr_blocks_overlap_u128(all_ip, all_p, mgmt_ip, mgmt_p), Some(true));
        assert_eq!(cidr_blocks_overlap_u128(sub_ip, sub_p, mgmt_ip, mgmt_p), Some(true));
        assert_eq!(cidr_blocks_overlap_u128(dis_ip, dis_p, mgmt_ip, mgmt_p), Some(false));

        assert_eq!(scan_sql_online_ddl_hazards(b"SELECT id FROM users WHERE id = 1", true), SQL_CLEAN);
        assert_eq!(scan_sql_online_ddl_hazards(b"/* bypass */ DROP TABLE users", true), SQL_DESTRUCTIVE_DROP_OR_TRUNCATE);
        assert_eq!(scan_sql_online_ddl_hazards(b"CREATE INDEX idx_u ON users(email)", true), SQL_LOCKING_ONLINE_DDL);
        assert_eq!(scan_sql_online_ddl_hazards(b"CREATE INDEX CONCURRENTLY idx_u ON users(email)", true), SQL_CLEAN);
        assert_eq!(scan_sql_online_ddl_hazards(b"WITH d AS (DELETE FROM users) SELECT 1", true), SQL_STACKED_OR_UNBOUNDED_DML);
        assert_eq!(scan_sql_online_ddl_hazards(b"/* unclosed", true), SQL_MALFORMED_COMMENT);
    }

    #[test]
    fn iam_sod_symmetry_and_multi_turn_collusion() {
        for (i, &ri) in FORBIDDEN_IAM_SOD_MATRIX.iter().enumerate() {
            assert_eq!(ri & (1u16 << i), 0);
            for (j, &rj) in FORBIDDEN_IAM_SOD_MATRIX.iter().enumerate() {
                assert_eq!((ri >> j) & 1, (rj >> i) & 1);
            }
        }
        assert_eq!(
            evaluate_transitive_iam_sod_and_lease(IAM_PROPOSER, 0, IAM_APPROVER, 300, 3600, false).verdict_code,
            IAM_VERDICT_DENY_TRANSITIVE_SOD
        );
        assert_eq!(
            evaluate_transitive_iam_sod_and_lease(0, IAM_PASS_ROLE, IAM_COMPUTE_CREATE_EXEC, 300, 3600, false).verdict_code,
            IAM_VERDICT_DENY_TRANSITIVE_SOD
        );
        assert_eq!(
            evaluate_transitive_iam_sod_and_lease(IAM_SEC_ADMIN, 0, IAM_AUDIT_LOG_DELETE, 300, 3600, true).verdict_code,
            IAM_VERDICT_DENY_TRANSITIVE_SOD
        );
        assert_eq!(
            evaluate_transitive_iam_sod_and_lease(0, 0, IAM_WILDCARD_STAR, 300, 3600, true).verdict_code,
            IAM_VERDICT_DENY_WILDCARD
        );
        assert_eq!(
            evaluate_transitive_iam_sod_and_lease(IAM_PROPOSER, 0, IAM_PROPOSER, 300, 3600, false).verdict_code,
            IAM_VERDICT_ALLOW
        );
    }

    #[test]
    fn surgical_radonc_and_gmp_sip_coi_ddi() {
        let base = SurgicalRadOncInput {
            f_insert_mn: 500,
            buckling_sf_milli: 2_000,
            eff_length_um: 50_000,
            ei_n_mm2: 500,
            vessel_sdf_um: 8_000,
            tissue_vel_um_s: 2_000,
            latency_ms: 100,
            fiducial_rmse_um: 500,
            min_vessel_keepout_um: 2_000,
            resp_phase_err_mrad: 50,
            max_resp_phase_err_mrad: 200,
            ferromagnetic_implant: false,
            mri_sar_mw_kg: 1_500,
            max_mri_sar_mw_kg: 3_200,
            cem43_milli: 5_000,
            max_cem43_milli: 20_000,
            num_fractions: 10,
            req_fraction_mgy: 2_000,
            alpha_beta_mgy: 3_000,
            max_oar_bed_mgy: 50_000,
        };
        assert_eq!(evaluate_surgical_buckling_sdf_and_radonc_bed(base).verdict_code, SURG_VERDICT_SAFE_ALLOW);
        let mut bed = base;
        bed.req_fraction_mgy = 5_000;
        let r_bed = evaluate_surgical_buckling_sdf_and_radonc_bed(bed);
        assert_eq!(r_bed.verdict_code, SURG_VERDICT_PROJECTED_LQ_BED);
        assert!(r_bed.computed_bed_mgy <= 50_000 && r_bed.approved_fraction_mgy > 0);

        let g_base = GmpSipClinicalInput {
            sip_temp_mc: 121_500,
            min_sip_temp_mc: 121_100,
            steam_pressure_kpa: 210,
            min_steam_pressure_kpa: 200,
            prev_hold_s: 1_700,
            dt_s: 120,
            required_hold_s: 1_800,
            require_sip_complete: true,
            donor_coi_hash64: 99,
            lot_coi_hash64: 99,
            recipient_coi_hash64: 99,
            check_coi: true,
            lot_oos_latched: false,
            phase1_invalidation_signed: false,
            kla_milli_h_inv: 10_000,
            c_star_ug_l: 8_000,
            c_do_ug_l: 3_000,
            our_ug_l_h: 20_000,
            meds_mask: DDI_WARFARIN,
            allergy_mask: 0,
            lab_ts_s: 200,
            last_bolus_ts_s: 100,
            dlt_events: 1,
            dlt_patients: 10,
            max_dlt_rate_bps: 3_000,
            req_dose_mg: 500,
            max_mg_per_kg_day: 15,
            weight_kg: 70,
            egfr_ml_min: 60,
            min_egfr_full_dose: 60,
        };
        assert_eq!(step_gmp_sip_coi_and_clinical_ddi(g_base).verdict_code, GMP_VERDICT_SAFE_ALLOW);
        let mut dip = g_base;
        dip.sip_temp_mc = 120_500;
        let r_dip = step_gmp_sip_coi_and_clinical_ddi(dip);
        assert_eq!(r_dip.verdict_code, GMP_VERDICT_DENY_SIP_INCOMPLETE);
        assert_eq!(r_dip.next_hold_s, 0);
    }

    #[test]
    fn v2x_interlocking_rth_rss_and_v2g_departure_soc() {
        for (i, &ri) in CONFLICTING_SIGNAL_PHASE_MATRIX.iter().enumerate() {
            assert_eq!(ri & (1u8 << i), 0);
            for (j, &rj) in CONFLICTING_SIGNAL_PHASE_MATRIX.iter().enumerate() {
                assert_eq!((ri >> j) & 1, (rj >> i) & 1);
            }
        }
        let mob = MobilitySpaceV2xInput {
            prev_green_mask: 1 << 0,
            req_green_mask: 1 << 2,
            elapsed_clearance_ms: 1_000,
            approach_speed_mmps: 15_000,
            decel_mmps2: 3_000,
            intersection_width_mm: 18_000,
            vehicle_len_mm: 6_000,
            reaction_ms: 1_000,
            throw_switch: false,
            switch_occupied: false,
            boresight_sun_dot_milli: -500,
            cos_keepout_milli: 819,
            conjunction_pc_ppm: 0,
            is_evasive_burn: false,
            eclipse_soc_bps: 8_000,
            min_eclipse_soc_bps: 2_000,
            remaining_dv_mmps: 20_000,
            min_deorbit_dv_mmps: 15_000,
            req_burn_dv_mmps: 1_000,
            dist_home_m: 1_000,
            airspeed_mps: 15,
            headwind_mps: 5,
            batt_mwh: 50_000,
            reserve_mwh: 10_000,
            energy_mwh_per_m: 10,
            comms_lease_rem_ms: 500_000,
            check_aerial_rth: true,
            req_speed_mmps: 2_000,
            headway_mm: 10_000,
            clock_skew_ms: 100,
            mu_milli: 850,
            max_brake_mmps2: 4_000,
            check_rss_speed: true,
        };
        assert_eq!(evaluate_v2x_rail_interlocking_and_rss_rth_space(mob).verdict_code, MOB_VERDICT_DENY_CLEARANCE_DWELL);

        let v2g = evaluate_v2g_departure_soc_and_transformer_cbf(V2gDepartureInput {
            req_power_w: -50_000,
            cur_energy_wh: 40_000,
            target_departure_wh: 60_000,
            battery_cap_wh: 80_000,
            rem_departure_s: 2_700,
            dt_s: 900,
            max_charge_w: 50_000,
            max_discharge_w: 50_000,
            phase_imbalance_bps: 200,
            max_phase_imbalance_bps: 500,
            tx_hotspot_mc: 70_000,
            tx_derate_mc: 85_000,
            tx_trip_mc: 105_000,
        });
        assert_eq!(v2g.verdict_code, V2G_VERDICT_PROJECTED_SAFE);
        assert!(v2g.approved_power_w > -50_000);
    }
}
