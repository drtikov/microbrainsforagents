//! `#![no_std]` Cross-Boundary Finality, Causal Effect DAG & Physical-Dwell TCB (`v0.58.0`).
//!
//! Pure integer and bitmask decision kernels with zero heap allocation, zero floating point,
//! and zero unsafe code. Enforces:
//!   1. Receiver capability grades (`R0`–`R3`) and immutable `max_sends = 1` ceiling for
//!      `R0`/`R1` and `PHYSICAL_ACTUATOR` routes; `R2` requires atomic MVCC Fence-Tombstone CAS
//!      plus contiguous retention coverage before Attempt 2.
//!   2. Bounded 16-node `u16` bitmask `CausalEffectDAG` predecessor bundle-pin gating and
//!      non-compensating blast-radius freeze (`SAFE_HOLD_INTERLOCK`).
//!   3. Strict ascending lexicographic multi-resource lock rank ordering (deadlock freedom).
//!   4. Fixed-point micro-unit physical dwell, anti-freeze sensor delta, plant-innovation
//!      residual, and independent multi-lineage witness verification (`physical-witness/2`).

#![forbid(unsafe_code)]

/// Maximum number of nodes permitted in a bounded `#![no_std]` `CausalEffectDAG`.
pub const MAX_CAUSAL_DAG_NODES: usize = 16;

/// Maximum number of locks in a canonical multi-resource reservation batch.
pub const MAX_CANONICAL_LOCKS: usize = 16;

/// Machine-probed receiver capability grades (`R0`–`R3`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceiverCapabilityGrade {
    /// Fire-and-acknowledge opaque endpoint with no authoritative state/receipt probe.
    R0Opaque = 0,
    /// Authenticated point-in-time readback, but no contiguous historical change feed.
    R1ReadbackNoFeed = 1,
    /// Optimistic-concurrency CAS (`If-Match` / `_rev`) plus contiguous `_changes` feed.
    R2MvccCasFeed = 2,
    /// Native monotonic fence + slot receipts + contiguous `_changes` + signed barrier probe.
    R3CooperatingFencedFeed = 3,
}

impl ReceiverCapabilityGrade {
    /// Decode a raw grade byte, failing closed to `R0Opaque` on unknown codes.
    #[inline]
    pub const fn from_u8_fail_closed(code: u8) -> Self {
        match code {
            1 => Self::R1ReadbackNoFeed,
            2 => Self::R2MvccCasFeed,
            3 => Self::R3CooperatingFencedFeed,
            _ => Self::R0Opaque,
        }
    }
}

/// Bitmask flags emitted by [`verify_receiver_grade_and_retry_ceiling`].
pub const RF_PHYSICAL_CEILING: u32 = 1 << 0;
pub const RF_GRADE_NO_RETRY: u32 = 1 << 1;
pub const RF_COMPLETE_COVERAGE: u32 = 1 << 2;
pub const RF_TOMBSTONE_VERIFIED: u32 = 1 << 3;
pub const RF_NATIVE_FENCE_VERIFIED: u32 = 1 << 4;
pub const RF_RETENTION_GAP: u32 = 1 << 5;

/// Deterministic receiver capability grade & retry ceiling evaluation result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceiverRetryEvaluation {
    /// `0` allowed, `1` physical single-send ceiling, `2` grade denies retry,
    /// `3` max_sends exhausted, `4` retention coverage gap, `5` missing MVCC tombstone CAS,
    /// `6` missing signed native fence.
    pub verdict: u8,
    /// Effective ceiling clamped by capability grade and actuation class.
    pub effective_max_sends: u8,
    /// True iff a retry send (`sends_used >= 1`) is explicitly authorized.
    pub allow_retry_dispatch: bool,
    /// True iff contiguous change-feed coverage can detect neighbor tampering (`A -> B -> A`).
    pub complete_coverage: bool,
    /// Diagnostic bitmask flags (`RF_*`).
    pub flags: u32,
}

/// Verify receiver capability grade (`R0`–`R3`), actuation class ceiling, and retry preconditions.
#[allow(clippy::too_many_arguments)]
pub const fn verify_receiver_grade_and_retry_ceiling(
    grade_code: u8,
    is_physical_actuator: bool,
    configured_max_sends: u8,
    sends_used: u8,
    has_signed_native_fence: bool,
    has_mvcc_tombstone_cas: bool,
    retention_floor_le_baseline: bool,
) -> ReceiverRetryEvaluation {
    let grade = ReceiverCapabilityGrade::from_u8_fail_closed(grade_code);
    let g = grade as u8;
    let mut flags: u32 = 0;
    if is_physical_actuator {
        flags |= RF_PHYSICAL_CEILING;
    }
    if g <= 1 {
        flags |= RF_GRADE_NO_RETRY;
    }
    if has_mvcc_tombstone_cas {
        flags |= RF_TOMBSTONE_VERIFIED;
    }
    if has_signed_native_fence {
        flags |= RF_NATIVE_FENCE_VERIFIED;
    }
    if !retention_floor_le_baseline {
        flags |= RF_RETENTION_GAP;
    }

    let complete_coverage = (g == 2 || g == 3) && retention_floor_le_baseline;
    if complete_coverage {
        flags |= RF_COMPLETE_COVERAGE;
    }

    let effective_max_sends = if configured_max_sends == 0 {
        0
    } else if is_physical_actuator || g <= 1 || configured_max_sends == 1 {
        1
    } else {
        2
    };

    // Initial send (sends_used == 0) is allowed whenever at least 1 send is configured.
    if sends_used == 0 && configured_max_sends >= 1 {
        return ReceiverRetryEvaluation {
            verdict: 0,
            effective_max_sends,
            allow_retry_dispatch: false,
            complete_coverage,
            flags,
        };
    }

    if is_physical_actuator {
        return ReceiverRetryEvaluation {
            verdict: 1,
            effective_max_sends,
            allow_retry_dispatch: false,
            complete_coverage,
            flags,
        };
    }
    if g <= 1 {
        return ReceiverRetryEvaluation {
            verdict: 2,
            effective_max_sends,
            allow_retry_dispatch: false,
            complete_coverage,
            flags,
        };
    }
    if sends_used >= effective_max_sends {
        return ReceiverRetryEvaluation {
            verdict: 3,
            effective_max_sends,
            allow_retry_dispatch: false,
            complete_coverage,
            flags,
        };
    }
    if !retention_floor_le_baseline {
        return ReceiverRetryEvaluation {
            verdict: 4,
            effective_max_sends,
            allow_retry_dispatch: false,
            complete_coverage,
            flags,
        };
    }
    if g == 2 && !has_mvcc_tombstone_cas {
        return ReceiverRetryEvaluation {
            verdict: 5,
            effective_max_sends,
            allow_retry_dispatch: false,
            complete_coverage,
            flags,
        };
    }
    if g == 3 && !has_signed_native_fence {
        return ReceiverRetryEvaluation {
            verdict: 6,
            effective_max_sends,
            allow_retry_dispatch: false,
            complete_coverage,
            flags,
        };
    }

    ReceiverRetryEvaluation {
        verdict: 0,
        effective_max_sends,
        allow_retry_dispatch: true,
        complete_coverage,
        flags,
    }
}

/// Bitmask flags emitted by [`verify_causal_dag_predecessor_and_freeze_gate`].
pub const DF_INVALID_TOPOLOGY: u32 = 1 << 0;
pub const DF_FROZEN_VIOLATION: u32 = 1 << 1;
pub const DF_FROZEN_AMBIGUITY: u32 = 1 << 2;
pub const DF_RELEASE_INTERLOCK: u32 = 1 << 3;
pub const DF_PARENT_PIN_MISSING: u32 = 1 << 4;
pub const DF_UPSTREAM_ABORTED: u32 = 1 << 5;

/// Evaluation result for a single `CausalEffectDAG` node dispatch gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DagGateEvaluation {
    /// `0` allow dispatch, `1` invalid topology, `2` frozen by violation,
    /// `3` frozen by ambiguity (`IN_DOUBT`/`PARKED`), `4` release interlock awaiting finality,
    /// `5` blocked by upstream aborted node, `6` awaiting parent commit,
    /// `7` missing verified parent `effect-bundle/3` pin.
    pub verdict: u8,
    /// True iff reserving/dispatching `target_node` is permitted right now.
    pub dispatch_allowed: bool,
    /// True iff the DAG is frozen under ambiguity or violation blast-radius hold.
    pub dag_frozen: bool,
    /// Diagnostic bitmask flags (`DF_*`).
    pub flags: u32,
}

/// Bounded 16-node `u16` bitmask predecessor-proof & non-compensating freeze gate.
#[allow(clippy::too_many_arguments)]
pub const fn verify_causal_dag_predecessor_and_freeze_gate(
    node_count: u8,
    target_node: u8,
    is_release_interlock: bool,
    parent_mask: u16,
    coupled_group_mask: u16,
    committed_verified_mask: u16,
    bundle_pin_verified_mask: u16,
    ambiguous_in_doubt_mask: u16,
    violation_mask: u16,
    aborted_closed_mask: u16,
) -> DagGateEvaluation {
    let mut flags: u32 = if is_release_interlock {
        DF_RELEASE_INTERLOCK
    } else {
        0
    };

    if node_count == 0
        || (node_count as usize) > MAX_CAUSAL_DAG_NODES
        || target_node >= node_count
    {
        return DagGateEvaluation {
            verdict: 1,
            dispatch_allowed: false,
            dag_frozen: false,
            flags: flags | DF_INVALID_TOPOLOGY,
        };
    }

    let u_mask: u16 = if node_count == 16 {
        0xFFFF
    } else {
        (1u16 << node_count) - 1
    };
    let target_bit: u16 = 1u16 << target_node;

    if (parent_mask & !u_mask) != 0 || (parent_mask & target_bit) != 0 {
        return DagGateEvaluation {
            verdict: 1,
            dispatch_allowed: false,
            dag_frozen: false,
            flags: flags | DF_INVALID_TOPOLOGY,
        };
    }

    if (violation_mask & u_mask) != 0 {
        return DagGateEvaluation {
            verdict: 2,
            dispatch_allowed: false,
            dag_frozen: true,
            flags: flags | DF_FROZEN_VIOLATION,
        };
    }

    if (ambiguous_in_doubt_mask & u_mask) != 0 {
        return DagGateEvaluation {
            verdict: 3,
            dispatch_allowed: false,
            dag_frozen: true,
            flags: flags | DF_FROZEN_AMBIGUITY,
        };
    }

    if is_release_interlock {
        let settled_mask = committed_verified_mask | aborted_closed_mask;
        let coupled_in_scope = coupled_group_mask & u_mask;
        let group_settled = (settled_mask & coupled_in_scope) == coupled_in_scope;
        let parents_pinned =
            (parent_mask & committed_verified_mask & bundle_pin_verified_mask) == parent_mask;
        if !group_settled || !parents_pinned {
            if !parents_pinned {
                flags |= DF_PARENT_PIN_MISSING;
            }
            return DagGateEvaluation {
                verdict: 4,
                dispatch_allowed: false,
                dag_frozen: false,
                flags,
            };
        }
        return DagGateEvaluation {
            verdict: 0,
            dispatch_allowed: true,
            dag_frozen: false,
            flags,
        };
    }

    if (parent_mask & aborted_closed_mask) != 0 {
        return DagGateEvaluation {
            verdict: 5,
            dispatch_allowed: false,
            dag_frozen: false,
            flags: flags | DF_UPSTREAM_ABORTED,
        };
    }
    if (parent_mask & committed_verified_mask) != parent_mask {
        return DagGateEvaluation {
            verdict: 6,
            dispatch_allowed: false,
            dag_frozen: false,
            flags,
        };
    }
    if (parent_mask & bundle_pin_verified_mask) != parent_mask {
        return DagGateEvaluation {
            verdict: 7,
            dispatch_allowed: false,
            dag_frozen: false,
            flags: flags | DF_PARENT_PIN_MISSING,
        };
    }

    DagGateEvaluation {
        verdict: 0,
        dispatch_allowed: true,
        dag_frozen: false,
        flags,
    }
}

/// Compare two 32-byte lock-rank digests lexicographically.
/// Returns `-1` if `a < b`, `0` if `a == b`, `1` if `a > b`.
#[inline]
pub const fn cmp_lock_rank32(a: &[u8; 32], b: &[u8; 32]) -> i8 {
    let mut i = 0usize;
    while i < 32 {
        if a[i] < b[i] {
            return -1;
        }
        if a[i] > b[i] {
            return 1;
        }
        i += 1;
    }
    0
}

/// Verify strict ascending lexicographic ordering of `1..=16` multi-resource lock rank digests.
/// Returns `0` ok, `1` empty or > 16, `2` duplicate key, `3` ordering inversion.
pub const fn verify_canonical_lock_rank_order(ranks: &[[u8; 32]]) -> u8 {
    if ranks.is_empty() || ranks.len() > MAX_CANONICAL_LOCKS {
        return 1;
    }
    let mut i = 0usize;
    while i + 1 < ranks.len() {
        let ord = cmp_lock_rank32(&ranks[i], &ranks[i + 1]);
        if ord == 0 {
            return 2;
        }
        if ord > 0 {
            return 3;
        }
        i += 1;
    }
    0
}

/// Bitmask flags emitted by [`verify_physical_dwell_and_innovation_witness`].
pub const PF_SIG_OR_BINDING_INVALID: u32 = 1 << 0;
pub const PF_SOFTWARE_LINEAGE_SPOOF: u32 = 1 << 1;
pub const PF_INSUFFICIENT_LINEAGES: u32 = 1 << 2;
pub const PF_DWELL_INCOMPLETE: u32 = 1 << 3;
pub const PF_POSE_TOLERANCE_BREACH: u32 = 1 << 4;
pub const PF_FROZEN_SENSOR_REPLAY: u32 = 1 << 5;
pub const PF_FORCE_OVERLOAD: u32 = 1 << 6;
pub const PF_PLANT_RESIDUAL_BREACH: u32 = 1 << 7;

/// Verify fixed-point physical dwell continuity, anti-freeze delta, plant residual, and lineage independence.
/// Returns `(verdict, flags)` where `verdict == 0` is `PASS` and `1..=8` identify the exact failure class.
#[allow(clippy::too_many_arguments)]
pub const fn verify_physical_dwell_and_innovation_witness(
    mcap_sig_valid: bool,
    slot_and_attempt_bound: bool,
    physical_lineage_mask: u8,
    software_lineage_mask: u8,
    distinct_calibrations: u8,
    dwell_ticks: u32,
    min_dwell_ticks: u32,
    max_pos_err_um: i64,
    pos_tol_um: i64,
    sensor_delta_um: i64,
    min_sensor_delta_um: i64,
    peak_force_mn: i64,
    max_safe_force_mn: i64,
    plant_residual_um: i64,
    max_residual_um: i64,
) -> (u8, u32) {
    if !mcap_sig_valid || !slot_and_attempt_bound {
        return (1, PF_SIG_OR_BINDING_INVALID);
    }
    if software_lineage_mask != 0 {
        return (2, PF_SOFTWARE_LINEAGE_SPOOF);
    }
    if physical_lineage_mask.count_ones() < 2 || distinct_calibrations < 2 {
        return (3, PF_INSUFFICIENT_LINEAGES);
    }
    if min_dwell_ticks == 0 || dwell_ticks < min_dwell_ticks {
        return (4, PF_DWELL_INCOMPLETE);
    }
    if pos_tol_um < 0 || max_pos_err_um < 0 || max_pos_err_um > pos_tol_um {
        return (5, PF_POSE_TOLERANCE_BREACH);
    }
    if min_sensor_delta_um <= 0 || sensor_delta_um < min_sensor_delta_um {
        return (6, PF_FROZEN_SENSOR_REPLAY);
    }
    if max_safe_force_mn <= 0 || peak_force_mn < 0 || peak_force_mn > max_safe_force_mn {
        return (7, PF_FORCE_OVERLOAD);
    }
    if max_residual_um < 0 || plant_residual_um < 0 || plant_residual_um > max_residual_um {
        return (8, PF_PLANT_RESIDUAL_BREACH);
    }
    (0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receiver_grade_and_physical_retry_ceiling() {
        let r0 = verify_receiver_grade_and_retry_ceiling(0, false, 2, 1, true, true, true);
        assert_eq!(r0.verdict, 2);
        assert_eq!(r0.effective_max_sends, 1);
        assert!(!r0.allow_retry_dispatch);
        assert!(!r0.complete_coverage);

        let r1 = verify_receiver_grade_and_retry_ceiling(1, false, 2, 1, true, true, true);
        assert_eq!(r1.verdict, 2);
        assert!(!r1.complete_coverage);

        let phys = verify_receiver_grade_and_retry_ceiling(3, true, 2, 1, true, true, true);
        assert_eq!(phys.verdict, 1);
        assert_eq!(phys.effective_max_sends, 1);
        assert!(!phys.allow_retry_dispatch);

        let r2_no_tomb = verify_receiver_grade_and_retry_ceiling(2, false, 2, 1, false, false, true);
        assert_eq!(r2_no_tomb.verdict, 5);
        assert!(!r2_no_tomb.allow_retry_dispatch);

        let r2_ok = verify_receiver_grade_and_retry_ceiling(2, false, 2, 1, false, true, true);
        assert_eq!(r2_ok.verdict, 0);
        assert!(r2_ok.allow_retry_dispatch);
        assert!(r2_ok.complete_coverage);

        let r2_gap = verify_receiver_grade_and_retry_ceiling(2, false, 2, 1, false, true, false);
        assert_eq!(r2_gap.verdict, 4);
        assert!(!r2_gap.complete_coverage);

        let r3_no_fence = verify_receiver_grade_and_retry_ceiling(3, false, 2, 1, false, false, true);
        assert_eq!(r3_no_fence.verdict, 6);

        let r3_ok = verify_receiver_grade_and_retry_ceiling(3, false, 2, 1, true, false, true);
        assert_eq!(r3_ok.verdict, 0);
        assert!(r3_ok.allow_retry_dispatch);
    }

    #[test]
    fn causal_dag_predecessor_and_freeze_semantics() {
        // Missing bundle pin blocks normal child
        let np = verify_causal_dag_predecessor_and_freeze_gate(
            3, 1, false, 0b001, 0b111, 0b001, 0b000, 0, 0, 0,
        );
        assert_eq!(np.verdict, 7);
        assert!(!np.dispatch_allowed);

        // Verified parent + pin allows normal child
        let ok = verify_causal_dag_predecessor_and_freeze_gate(
            3, 1, false, 0b001, 0b111, 0b001, 0b001, 0, 0, 0,
        );
        assert_eq!(ok.verdict, 0);
        assert!(ok.dispatch_allowed);

        // Ambiguity freezes both normal children and release interlocks
        let frz = verify_causal_dag_predecessor_and_freeze_gate(
            4, 3, true, 0b001, 0b111, 0b001, 0b001, 0b010, 0, 0,
        );
        assert_eq!(frz.verdict, 3);
        assert!(frz.dag_frozen);
        assert!(!frz.dispatch_allowed);

        // Violation freezes DAG
        let viol = verify_causal_dag_predecessor_and_freeze_gate(
            4, 3, true, 0b001, 0b111, 0b001, 0b001, 0, 0b010, 0,
        );
        assert_eq!(viol.verdict, 2);
        assert!(viol.dag_frozen);

        // Release interlock permitted once coupled group is authoritatively settled
        let rel_ok = verify_causal_dag_predecessor_and_freeze_gate(
            4, 3, true, 0b001, 0b111, 0b011, 0b011, 0, 0, 0b100,
        );
        assert_eq!(rel_ok.verdict, 0);
        assert!(rel_ok.dispatch_allowed);
    }

    #[test]
    fn canonical_lock_order_checks() {
        let mut r1 = [0u8; 32];
        let mut r2 = [0u8; 32];
        let mut r3 = [0u8; 32];
        r1[0] = 1;
        r2[0] = 2;
        r3[0] = 3;
        assert_eq!(verify_canonical_lock_rank_order(&[r1, r2, r3]), 0);
        assert_eq!(verify_canonical_lock_rank_order(&[]), 1);
        assert_eq!(verify_canonical_lock_rank_order(&[r1, r1]), 2);
        assert_eq!(verify_canonical_lock_rank_order(&[r2, r1]), 3);
    }

    #[test]
    fn physical_dwell_and_innovation_checks() {
        assert_eq!(
            verify_physical_dwell_and_innovation_witness(
                true, true, 0b11, 0, 2, 50, 50, 500, 2000, 8000, 500, 900, 1500, 120, 1000
            ),
            (0, 0)
        );
        assert_eq!(
            verify_physical_dwell_and_innovation_witness(
                true, true, 0b11, 0b01, 2, 50, 50, 500, 2000, 8000, 500, 900, 1500, 120, 1000
            )
            .0,
            2
        );
        assert_eq!(
            verify_physical_dwell_and_innovation_witness(
                true, true, 0b11, 0, 2, 50, 50, 14000, 2000, 8000, 500, 900, 1500, 120, 1000
            )
            .0,
            5
        );
        assert_eq!(
            verify_physical_dwell_and_innovation_witness(
                true, true, 0b11, 0, 2, 50, 50, 500, 2000, 0, 500, 900, 1500, 120, 1000
            )
            .0,
            6
        );
    }
}
