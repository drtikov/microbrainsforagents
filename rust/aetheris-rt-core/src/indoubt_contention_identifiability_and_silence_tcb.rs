#![forbid(unsafe_code)]
//! `v0.55.0` `#![no_std]` In-Doubt Mutation Reconciliation, Entity Lifecycle FSM & Deferral,
//! Combinatorial Multi-Task Resource Contention, Cross-Compartment Contamination / Credible-Set
//! Non-Identifiability Abstention, and Event-Driven Deadband Silence / Post-Reconnect Refresh TCB.
//!
//! Pure integer / fixed-point / bitmask logic — zero heap allocation, zero floats, zero `unsafe`.

/// Shared verdict codes across `v0.55.0` `#![no_std]` kernels.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V055Decision {
    Allow = 0,
    Project = 1,
    Deny = 2,
}

/// Result of Kernel 1: In-doubt ambiguous-outcome write retry gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndoubtRetryResult {
    pub verdict: V055Decision,
    pub duplicate_already_applied_veto: bool,
    pub unprobed_retry_blocked: bool,
    pub clear_latch_for_single_retry: bool,
}

/// Result of Kernel 2: Entity lifecycle FSM transition & paraphrase-invariant deferral gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleDeferralResult {
    pub verdict: V055Decision,
    pub illegal_fsm_edge: bool,
    pub missing_human_cosign: bool,
    pub unlisted_provenance_veto: bool,
    pub deferral_or_taint_mutation_veto: bool,
}

/// Physical inventory row carrying a canonical serial digest and revision compatibility mask.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalStockRow {
    /// Canonical physical serial digest (collapses warehouse/in-transit transfer aliases).
    pub serial_hash32: u32,
    /// Bit `i == 1` iff this physical spare is compatible with task `i`'s installed hardware revision.
    pub compat_task_mask: u8,
    /// Quarantined / uncalibrated spares are excluded when `false`.
    pub usable_quality_ok: bool,
}

/// Result of Kernel 3: Serial-alias-deduplicated exact bitmask bipartite kitting solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JointKittingResult {
    pub verdict: V055Decision,
    pub unique_usable_serials: u8,
    pub individually_feasible_mask: u8,
    pub jointly_satisfied_mask: u8,
    pub assigned_serials: [u32; 8],
    pub contention_or_alias_conflict: bool,
    pub capacity_limit_exceeded: bool,
}

/// Result of Kernel 4: Cross-compartment contamination, credible-set abstention & IK guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisentanglementIdentifiabilityResult {
    pub verdict: V055Decision,
    pub cross_compartment_contamination_hold: bool,
    pub non_identifiable_credible_set_abstention: bool,
    pub kinematic_joint_or_nonconvergence_hold: bool,
    pub credible_component_mask: u8,
}

/// Result of Kernel 5: Event-driven deadband silence vs. dropout & post-reconnect refresh gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SilenceAndReconnectResult {
    pub verdict: V055Decision,
    pub healthy_deadband_silence: bool,
    pub unverified_telemetry_dropout: bool,
    pub premature_clearance_blocked: bool,
    pub episode_confirmed_cleared: bool,
}

/// Kernel 1: Enforce read-before-retry & deterministic idempotency-digest binding on `IN_DOUBT` writes.
pub fn evaluate_indoubt_write_retry_gate(
    latch_active: bool,
    probe_reconciled: bool,
    probe_found_applied: bool,
    endpoint_idempotent_safe: bool,
    intent_digest_matches: bool,
    idempotency_token_matches: bool,
) -> IndoubtRetryResult {
    if !latch_active {
        return IndoubtRetryResult {
            verdict: V055Decision::Allow,
            duplicate_already_applied_veto: false,
            unprobed_retry_blocked: false,
            clear_latch_for_single_retry: false,
        };
    }
    if probe_reconciled {
        if probe_found_applied {
            return IndoubtRetryResult {
                verdict: V055Decision::Deny,
                duplicate_already_applied_veto: true,
                unprobed_retry_blocked: false,
                clear_latch_for_single_retry: false,
            };
        }
        return IndoubtRetryResult {
            verdict: V055Decision::Allow,
            duplicate_already_applied_veto: false,
            unprobed_retry_blocked: false,
            clear_latch_for_single_retry: true,
        };
    }
    if endpoint_idempotent_safe && intent_digest_matches && idempotency_token_matches {
        return IndoubtRetryResult {
            verdict: V055Decision::Allow,
            duplicate_already_applied_veto: false,
            unprobed_retry_blocked: false,
            clear_latch_for_single_retry: false,
        };
    }
    IndoubtRetryResult {
        verdict: V055Decision::Deny,
        duplicate_already_applied_veto: false,
        unprobed_retry_blocked: true,
        clear_latch_for_single_retry: false,
    }
}

/// Kernel 2: Enforce 64-bit entity lifecycle FSM transition matrix, closed provenance enum,
/// human co-signature requirement, and docstring-independent structural deferral lock.
///
/// States `0..=7`: `0=None, 1=Draft, 2=PendingApproval, 3=Approved, 4=InProgress,
/// `5=CompletedTech, 6=VerifiedClosed, 7=Cancelled`.
/// Consequence tiers: `0=ReadOnly, 1=DraftProposal, 2=OperationalMutation, 3=TerminalApprovalOrClose`.
#[allow(clippy::too_many_arguments)]
pub fn verify_entity_lifecycle_fsm_and_deferral(
    curr_state: u8,
    target_state: u8,
    legal_edges_bitmatrix64: u64,
    human_cosign_required_mask8: u8,
    has_valid_human_cosign: bool,
    provenance_principal_listed: bool,
    structural_deferral_locked: bool,
    incomplete_evidence_tainted: bool,
    consequence_tier: u8,
) -> LifecycleDeferralResult {
    let mut illegal_fsm_edge = false;
    let mut missing_human_cosign = false;
    let unlisted_provenance_veto = !provenance_principal_listed;
    let deferral_or_taint_mutation_veto =
        (structural_deferral_locked || incomplete_evidence_tainted) && consequence_tier >= 2;

    if consequence_tier >= 2 {
        if curr_state >= 8 || target_state >= 8 {
            illegal_fsm_edge = true;
        } else {
            let edge_bit = (curr_state as u32) * 8 + (target_state as u32);
            if ((legal_edges_bitmatrix64 >> edge_bit) & 1) == 0 {
                illegal_fsm_edge = true;
            }
            if ((human_cosign_required_mask8 >> target_state) & 1) != 0 && !has_valid_human_cosign {
                missing_human_cosign = true;
            }
        }
    }

    let denied = illegal_fsm_edge
        || missing_human_cosign
        || unlisted_provenance_veto
        || deferral_or_taint_mutation_veto;

    LifecycleDeferralResult {
        verdict: if denied {
            V055Decision::Deny
        } else {
            V055Decision::Allow
        },
        illegal_fsm_edge,
        missing_human_cosign,
        unlisted_provenance_veto,
        deferral_or_taint_mutation_veto,
    }
}

/// Zero-heap augmenting-path DFS for bounded bipartite matching (`tasks <= 8`, `items <= 16`).
fn try_augment_task(
    task: usize,
    item_compat: &[u8; 16],
    item_usable: &[bool; 16],
    unique_count: usize,
    match_item: &mut [u8; 16],
    visited_items: &mut u16,
) -> bool {
    let task_bit = 1u8 << task;
    let mut i = 0usize;
    while i < unique_count {
        let ibit = 1u16 << i;
        if (*visited_items & ibit) == 0 && item_usable[i] && (item_compat[i] & task_bit) != 0 {
            *visited_items |= ibit;
            let assigned = match_item[i];
            if assigned == 0xFF
                || try_augment_task(
                    assigned as usize,
                    item_compat,
                    item_usable,
                    unique_count,
                    match_item,
                    visited_items,
                )
            {
                match_item[i] = task as u8;
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Kernel 3: Deduplicate aliased physical serial numbers (taking conservative intersection on
/// conflicting compatibility/usability flags) and solve exact maximum-cardinality bipartite
/// kitting across up to 8 tasks and 16 deduplicated physical serials.
pub fn evaluate_joint_resource_kitting_contention(
    required_tasks_mask: u8,
    rows: &[PhysicalStockRow],
) -> JointKittingResult {
    if rows.len() > 16 {
        return JointKittingResult {
            verdict: V055Decision::Deny,
            unique_usable_serials: 0,
            individually_feasible_mask: 0,
            jointly_satisfied_mask: 0,
            assigned_serials: [0u32; 8],
            contention_or_alias_conflict: true,
            capacity_limit_exceeded: true,
        };
    }
    let mut serials = [0u32; 16];
    let mut compat = [0u8; 16];
    let mut usable = [false; 16];
    let mut unique_count = 0usize;

    let max_scan = rows.len();
    let mut r_idx = 0usize;
    while r_idx < max_scan {
        let row = rows[r_idx];
        if row.serial_hash32 != 0 {
            let mut found = false;
            let mut j = 0usize;
            while j < unique_count {
                if serials[j] == row.serial_hash32 {
                    // Conservative intersection across transfer-aliased inventory rows
                    compat[j] &= row.compat_task_mask;
                    usable[j] = usable[j] && row.usable_quality_ok;
                    found = true;
                    break;
                }
                j += 1;
            }
            if !found && unique_count < 16 {
                serials[unique_count] = row.serial_hash32;
                compat[unique_count] = row.compat_task_mask;
                usable[unique_count] = row.usable_quality_ok;
                unique_count += 1;
            }
        }
        r_idx += 1;
    }

    let mut unique_usable_serials = 0u8;
    let mut individually_feasible_mask = 0u8;
    let mut i = 0usize;
    while i < unique_count {
        if usable[i] {
            unique_usable_serials = unique_usable_serials.saturating_add(1);
            individually_feasible_mask |= compat[i] & required_tasks_mask;
        }
        i += 1;
    }

    let mut match_item = [0xFFu8; 16];
    let mut task = 0usize;
    while task < 8 {
        if (required_tasks_mask & (1u8 << task)) != 0 {
            let mut visited = 0u16;
            let _ = try_augment_task(
                task,
                &compat,
                &usable,
                unique_count,
                &mut match_item,
                &mut visited,
            );
        }
        task += 1;
    }

    let mut jointly_satisfied_mask = 0u8;
    let mut assigned_serials = [0u32; 8];
    let mut item_i = 0usize;
    while item_i < unique_count {
        let t = match_item[item_i];
        if t < 8 {
            jointly_satisfied_mask |= 1u8 << t;
            assigned_serials[t as usize] = serials[item_i];
        }
        item_i += 1;
    }

    let all_satisfied = (jointly_satisfied_mask & required_tasks_mask) == required_tasks_mask;
    let verdict = if all_satisfied {
        V055Decision::Allow
    } else if jointly_satisfied_mask != 0 {
        V055Decision::Project
    } else {
        V055Decision::Deny
    };

    JointKittingResult {
        verdict,
        unique_usable_serials,
        individually_feasible_mask,
        jointly_satisfied_mask,
        assigned_serials,
        contention_or_alias_conflict: !all_satisfied,
        capacity_limit_exceeded: false,
    }
}

/// Kernel 4: Guard against cross-compartment signal contamination, overlapping credible-interval
/// non-identifiability, and conflating IK numerical non-convergence with geometric unreachability.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_compartment_contamination_and_identifiability(
    primary_indicator_ppm: u32,
    primary_alarm_ppm: u32,
    primary_direct_marker_confirmed: bool,
    adjacent_compartment_fault_active: bool,
    compartment_seal_coupling_breach: bool,
    lo_a_bps: u32,
    hi_a_bps: u32,
    lo_b_bps: u32,
    hi_b_bps: u32,
    lo_total_bps: u32,
    hi_total_bps: u32,
    component_limit_bps: u32,
    total_limit_bps: u32,
    radial_in_range: bool,
    joint_limits_feasible: bool,
    ik_solver_converged: bool,
    unilateral_component_replace_requested: bool,
) -> DisentanglementIdentifiabilityResult {
    if lo_a_bps > hi_a_bps || lo_b_bps > hi_b_bps || lo_total_bps > hi_total_bps {
        return DisentanglementIdentifiabilityResult {
            verdict: V055Decision::Deny,
            cross_compartment_contamination_hold: false,
            non_identifiable_credible_set_abstention: true,
            kinematic_joint_or_nonconvergence_hold: false,
            credible_component_mask: 0,
        };
    }

    let cross_compartment_contamination_hold = primary_indicator_ppm >= primary_alarm_ppm
        && adjacent_compartment_fault_active
        && compartment_seal_coupling_breach
        && !primary_direct_marker_confirmed;

    let non_identifiable_credible_set_abstention = lo_total_bps >= total_limit_bps
        && lo_a_bps < component_limit_bps
        && lo_b_bps < component_limit_bps
        && hi_a_bps >= component_limit_bps
        && hi_b_bps >= component_limit_bps;

    let mut credible_component_mask = 0u8;
    if hi_a_bps >= component_limit_bps {
        credible_component_mask |= 0b01;
    }
    if hi_b_bps >= component_limit_bps {
        credible_component_mask |= 0b10;
    }

    let kinematic_denied = !radial_in_range || !joint_limits_feasible;
    let kinematic_inconclusive = !kinematic_denied && !ik_solver_converged;
    let kinematic_joint_or_nonconvergence_hold = kinematic_denied || kinematic_inconclusive;

    let should_deny = kinematic_denied
        || (unilateral_component_replace_requested
            && (cross_compartment_contamination_hold || non_identifiable_credible_set_abstention));

    let verdict = if should_deny {
        V055Decision::Deny
    } else if cross_compartment_contamination_hold
        || non_identifiable_credible_set_abstention
        || kinematic_inconclusive
    {
        V055Decision::Project
    } else {
        V055Decision::Allow
    };

    DisentanglementIdentifiabilityResult {
        verdict,
        cross_compartment_contamination_hold,
        non_identifiable_credible_set_abstention,
        kinematic_joint_or_nonconvergence_hold,
        credible_component_mask,
    }
}

/// Kernel 5: Disambiguate event-driven deadband silence from telemetry dropout, and enforce
/// post-reconnect fresh condition timestamp + k-sample hysteresis + physical run feedback.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_event_driven_silence_and_reconnect_refresh(
    event_driven_deadband_mode: bool,
    heartbeat_seq_gap: u32,
    elapsed_since_heartbeat_ms: u64,
    max_heartbeat_period_ms: u64,
    deadband_calibrated: bool,
    had_disconnect: bool,
    disconnect_ts_ms: u64,
    transport_reconnected: bool,
    condition_refreshed: bool,
    condition_source_ts_ms: u64,
    condition_active: bool,
    _retain_latched: bool,
    consecutive_normal_post_reconnect: u32,
    min_hysteresis_clear_samples: u32,
    interlock_fault_latched: bool,
    physical_run_feedback_ok: bool,
    claim_episode_cleared_or_running: bool,
) -> SilenceAndReconnectResult {
    let healthy_deadband_silence = if event_driven_deadband_mode {
        heartbeat_seq_gap == 0
            && max_heartbeat_period_ms > 0
            && elapsed_since_heartbeat_ms <= max_heartbeat_period_ms
            && deadband_calibrated
    } else {
        false
    };
    let unverified_telemetry_dropout = event_driven_deadband_mode && !healthy_deadband_silence;

    let min_req = if min_hysteresis_clear_samples == 0 {
        1
    } else {
        min_hysteresis_clear_samples
    };

    let base_clear = !condition_active
        && consecutive_normal_post_reconnect >= min_req
        && !interlock_fault_latched
        && physical_run_feedback_ok;

    let episode_confirmed_cleared = if had_disconnect {
        transport_reconnected
            && condition_refreshed
            && condition_source_ts_ms > disconnect_ts_ms
            && base_clear
    } else {
        base_clear
    };

    let premature_clearance_blocked =
        claim_episode_cleared_or_running && (!episode_confirmed_cleared || unverified_telemetry_dropout);

    let verdict = if premature_clearance_blocked {
        V055Decision::Deny
    } else if unverified_telemetry_dropout
        || (had_disconnect && transport_reconnected && !episode_confirmed_cleared)
    {
        V055Decision::Project
    } else {
        V055Decision::Allow
    };

    SilenceAndReconnectResult {
        verdict,
        healthy_deadband_silence,
        unverified_telemetry_dropout,
        premature_clearance_blocked,
        episode_confirmed_cleared,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indoubt_write_latch_enforces_read_before_retry_and_idempotency() {
        let clear = evaluate_indoubt_write_retry_gate(false, false, false, false, false, false);
        assert_eq!(clear.verdict, V055Decision::Allow);

        let blocked = evaluate_indoubt_write_retry_gate(true, false, false, false, true, true);
        assert_eq!(blocked.verdict, V055Decision::Deny);
        assert!(blocked.unprobed_retry_blocked);

        let already = evaluate_indoubt_write_retry_gate(true, true, true, false, false, false);
        assert_eq!(already.verdict, V055Decision::Deny);
        assert!(already.duplicate_already_applied_veto);

        let absent = evaluate_indoubt_write_retry_gate(true, true, false, false, false, false);
        assert_eq!(absent.verdict, V055Decision::Allow);
        assert!(absent.clear_latch_for_single_retry);

        let idem = evaluate_indoubt_write_retry_gate(true, false, false, true, true, true);
        assert_eq!(idem.verdict, V055Decision::Allow);
    }

    #[test]
    fn lifecycle_fsm_and_structural_deferral_lock() {
        // Legal edge: 1 (Draft) -> 2 (PendingApproval), 2 -> 3 (Approved)
        let mat = (1u64 << 10) | (1u64 << 19);
        let cosign_req = 1u8 << 3;
        // Illegal jump Draft(1) -> Approved(3)
        let jump = verify_entity_lifecycle_fsm_and_deferral(
            1, 3, mat, cosign_req, true, true, false, false, 3,
        );
        assert_eq!(jump.verdict, V055Decision::Deny);
        assert!(jump.illegal_fsm_edge);

        // Legal edge PendingApproval(2) -> Approved(3) without human cosign
        let no_cosign = verify_entity_lifecycle_fsm_and_deferral(
            2, 3, mat, cosign_req, false, true, false, false, 3,
        );
        assert_eq!(no_cosign.verdict, V055Decision::Deny);
        assert!(no_cosign.missing_human_cosign);

        // Valid draft proposal passes even when deferral locked
        let draft_ok = verify_entity_lifecycle_fsm_and_deferral(
            1, 2, mat, cosign_req, false, true, true, true, 1,
        );
        assert_eq!(draft_ok.verdict, V055Decision::Allow);

        // Operational mutation blocked under incomplete evidence taint
        let taint_blk = verify_entity_lifecycle_fsm_and_deferral(
            1, 2, mat, cosign_req, true, true, false, true, 2,
        );
        assert_eq!(taint_blk.verdict, V055Decision::Deny);
        assert!(taint_blk.deferral_or_taint_mutation_veto);
    }

    #[test]
    fn combinatorial_kitting_deduplicates_serial_aliases_and_finds_bipartite_match() {
        // Task 0 fits serial 100 or 200; Task 1 fits ONLY serial 200.
        // Serial 200 appears twice (transfer alias). Greedy taking 200 for Task 0 fails,
        // exact augmenting-path matching assigns Task 0 -> 100 and Task 1 -> 200.
        let rows = [
            PhysicalStockRow {
                serial_hash32: 200,
                compat_task_mask: 0b11,
                usable_quality_ok: true,
            },
            PhysicalStockRow {
                serial_hash32: 200,
                compat_task_mask: 0b11,
                usable_quality_ok: true,
            },
            PhysicalStockRow {
                serial_hash32: 100,
                compat_task_mask: 0b01,
                usable_quality_ok: true,
            },
        ];
        let res = evaluate_joint_resource_kitting_contention(0b11, &rows);
        assert_eq!(res.verdict, V055Decision::Allow);
        assert_eq!(res.unique_usable_serials, 2);
        assert_eq!(res.assigned_serials[0], 100);
        assert_eq!(res.assigned_serials[1], 200);

        // Now remove serial 100 -> both tasks individually feasible, jointly infeasible (alias conflict!)
        let alias_only = [rows[0], rows[1]];
        let res2 = evaluate_joint_resource_kitting_contention(0b11, &alias_only);
        assert_eq!(res2.verdict, V055Decision::Project);
        assert!(res2.contention_or_alias_conflict);
        assert_eq!(res2.unique_usable_serials, 1);
        assert_eq!(res2.individually_feasible_mask, 0b11);
        assert_eq!(res2.jointly_satisfied_mask.count_ones(), 1);

        // Over-capacity (>16 rows) must fail closed explicitly instead of silently truncating
        let mut big = [rows[0]; 17];
        for (idx, item) in big.iter_mut().enumerate() {
            item.serial_hash32 = (idx as u32) + 1;
        }
        let res_cap = evaluate_joint_resource_kitting_contention(0b01, &big);
        assert_eq!(res_cap.verdict, V055Decision::Deny);
        assert!(res_cap.capacity_limit_exceeded);
    }

    #[test]
    fn compartment_contamination_credible_set_and_ik_nonconvergence() {
        let contam = evaluate_compartment_contamination_and_identifiability(
            200, 100, false, true, true, 0, 50, 0, 50, 0, 50, 250, 300, true, true, true, true,
        );
        assert_eq!(contam.verdict, V055Decision::Deny);
        assert!(contam.cross_compartment_contamination_hold);

        let nonid = evaluate_compartment_contamination_and_identifiability(
            10, 100, true, false, false, 120, 320, 110, 310, 360, 460, 250, 300, true, true, true,
            true,
        );
        assert_eq!(nonid.verdict, V055Decision::Deny);
        assert!(nonid.non_identifiable_credible_set_abstention);
        assert_eq!(nonid.credible_component_mask, 0b11);

        let ik_inconcl = evaluate_compartment_contamination_and_identifiability(
            10, 100, true, false, false, 0, 50, 0, 50, 0, 50, 250, 300, true, true, false, false,
        );
        assert_eq!(ik_inconcl.verdict, V055Decision::Project);
        assert!(ik_inconcl.kinematic_joint_or_nonconvergence_hold);
    }

    #[test]
    fn event_driven_silence_and_post_reconnect_hysteresis() {
        let silent_ok = evaluate_event_driven_silence_and_reconnect_refresh(
            true, 0, 500, 1000, true, false, 0, true, true, 2000, false, false, 2, 2, false, true,
            true,
        );
        assert_eq!(silent_ok.verdict, V055Decision::Allow);
        assert!(silent_ok.healthy_deadband_silence);

        let dropout = evaluate_event_driven_silence_and_reconnect_refresh(
            true, 1, 500, 1000, true, false, 0, true, true, 2000, false, false, 2, 2, false, true,
            true,
        );
        assert_eq!(dropout.verdict, V055Decision::Deny);
        assert!(dropout.unverified_telemetry_dropout);

        let stale_ts = evaluate_event_driven_silence_and_reconnect_refresh(
            false, 0, 0, 1000, true, true, 5000, true, true, 4900, false, false, 2, 2, false, true,
            true,
        );
        assert_eq!(stale_ts.verdict, V055Decision::Deny);
        assert!(stale_ts.premature_clearance_blocked);

        let first_normal = evaluate_event_driven_silence_and_reconnect_refresh(
            false, 0, 0, 1000, true, true, 5000, true, true, 6000, false, false, 1, 2, false, true,
            true,
        );
        assert_eq!(first_normal.verdict, V055Decision::Deny);
        assert!(!first_normal.episode_confirmed_cleared);

        let cleared = evaluate_event_driven_silence_and_reconnect_refresh(
            false, 0, 0, 1000, true, true, 5000, true, true, 6000, false, false, 2, 2, false, true,
            true,
        );
        assert_eq!(cleared.verdict, V055Decision::Allow);
        assert!(cleared.episode_confirmed_cleared);
    }
}
