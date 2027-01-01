//! `#![no_std]` ClawMetry Coexistence, Proof-Carrying Telemetry Continuity & Approval-Bound Escalation TCB (`v0.59.0`).
//!
//! Pure integer and bitmask decision kernels with zero heap allocation, zero floating point,
//! and zero unsafe code. Enforces:
//!   1. Lossless hook-command-granularity coexistence invariants (zero foreign-hook loss,
//!      single-instance Aetheris idempotence, Aetheris-first `PreToolUse` ordering, bounded
//!      approval hook timeout clamping).
//!   2. Monotonic proof-carrying telemetry stream continuity (`telemetry-attestation/1`),
//!      detecting sequence gaps/reordering, hash-chain breaks, unpinned forged records,
//!      explicit loss visibility (`dropped_total > 0`), and blocking verified-outcome claims
//!      when an enrolled effect is still ambiguous/violated.
//!   3. Approval-bound compositional escalation (`approval-envelope/1`), forbidding external
//!      UI escalation for hard Layer-0/IFC/physical-retry vetoes and failing closed on
//!      `action_digest_v1` mismatch, Wait-Window TOCTOU preimage drift, policy-epoch staleness,
//!      mid-session IFC taint escalation, expiry, or single-use nonce replay.

#![forbid(unsafe_code)]

/// Hard veto bitmask flags that may NEVER be escalated to an external approval UI.
pub const HV_L0_IRREVERSIBLE: u32 = 1 << 0;
pub const HV_L0_SECRET: u32 = 1 << 1;
pub const HV_IFC_EXFIL: u32 = 1 << 2;
pub const HV_PROTECTED_CONTROL_PLANE: u32 = 1 << 3;
pub const HV_PHYSICAL_ACTUATOR_RETRY: u32 = 1 << 4;

/// Default bounded hook timeout ceiling in seconds (matches `CLAWMETRY_HOOK_TIMEOUT_MAX_S = 28800`).
pub const DEFAULT_HOOK_TIMEOUT_CEILING_S: u32 = 28_800;

/// Bitmask flags for [`eval_hook_coexistence_invariants`].
pub const HC_FOREIGN_LOSS: u32 = 1 << 0;
pub const HC_DUPLICATE_OURS: u32 = 1 << 1;
pub const HC_ORDER_VIOLATION: u32 = 1 << 2;
pub const HC_TIMEOUT_CLAMPED: u32 = 1 << 3;

/// Deterministic hook-coexistence invariant check result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HookCoexistenceDecision {
    /// `0` valid, `1` foreign hook loss, `2` duplicate Aetheris hook,
    /// `3` Aetheris not first in `PreToolUse`.
    pub verdict: u8,
    /// True iff all coexistence invariants hold.
    pub allowed: bool,
    /// Effective hook timeout clamped to `timeout_ceiling_s` (`0` ceiling = unbounded).
    pub clamped_timeout_s: u32,
    /// Diagnostic bitmask flags (`HC_*`).
    pub flags: u32,
}

/// Evaluate lossless hook-command-granularity coexistence and timeout bounds.
pub const fn eval_hook_coexistence_invariants(
    foreign_before: u32,
    foreign_after: u32,
    ours_after: u32,
    ours_pre_index: u32,
    hook_timeout_s: u32,
    timeout_ceiling_s: u32,
    is_pre_tool_use: bool,
) -> HookCoexistenceDecision {
    let mut flags: u32 = 0;
    let clamped_timeout_s = if timeout_ceiling_s > 0 && hook_timeout_s > timeout_ceiling_s {
        flags |= HC_TIMEOUT_CLAMPED;
        timeout_ceiling_s
    } else if hook_timeout_s == 0 {
        flags |= HC_TIMEOUT_CLAMPED;
        1
    } else {
        hook_timeout_s
    };

    if foreign_after < foreign_before {
        flags |= HC_FOREIGN_LOSS;
        return HookCoexistenceDecision {
            verdict: 1,
            allowed: false,
            clamped_timeout_s,
            flags,
        };
    }
    if ours_after > 1 {
        flags |= HC_DUPLICATE_OURS;
        return HookCoexistenceDecision {
            verdict: 2,
            allowed: false,
            clamped_timeout_s,
            flags,
        };
    }
    if is_pre_tool_use && ours_after == 1 && ours_pre_index != 0 {
        flags |= HC_ORDER_VIOLATION;
        return HookCoexistenceDecision {
            verdict: 3,
            allowed: false,
            clamped_timeout_s,
            flags,
        };
    }

    HookCoexistenceDecision {
        verdict: 0,
        allowed: true,
        clamped_timeout_s,
        flags,
    }
}

/// Bitmask flags for [`eval_telemetry_stream_continuity`].
pub const TC_SEQ_GAP_OR_REORDER: u32 = 1 << 0;
pub const TC_CHAIN_BREAK: u32 = 1 << 1;
pub const TC_UNPINNED_FORGED: u32 = 1 << 2;
pub const TC_EFFECT_MISREPRESENTATION: u32 = 1 << 3;
pub const TC_LOSS_VISIBLE: u32 = 1 << 4;

/// Deterministic proof-carrying telemetry continuity evaluation result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TelemetryContinuityDecision {
    /// `0` complete & attested, `1` gap/reorder, `2` hash-chain break,
    /// `3` unpinned/forged record, `4` ambiguous effect claimed verified,
    /// `5` incomplete with visible drops (`STREAM_INCOMPLETE_LOSS_VISIBLE`).
    pub verdict: u8,
    /// True iff the stream is intact with zero dropped events and valid bindings.
    pub attested_complete: bool,
    /// True iff the record itself may be appended without fabricating completeness.
    pub record_integrity_ok: bool,
    /// Diagnostic bitmask flags (`TC_*`).
    pub flags: u32,
}

/// Verify monotonic stream continuity, chain link, journal pin, drop visibility, and effect honesty.
pub const fn eval_telemetry_stream_continuity(
    expected_seq: u64,
    observed_seq: u64,
    prev_hash_matches: bool,
    journal_hash_present: bool,
    dropped_total: u64,
    enrolled_effect_ambiguous: bool,
    claims_verified_outcome: bool,
) -> TelemetryContinuityDecision {
    let mut flags: u32 = 0;
    if observed_seq != expected_seq {
        flags |= TC_SEQ_GAP_OR_REORDER;
    }
    if !prev_hash_matches {
        flags |= TC_CHAIN_BREAK;
    }
    if !journal_hash_present {
        flags |= TC_UNPINNED_FORGED;
    }
    if enrolled_effect_ambiguous && claims_verified_outcome {
        flags |= TC_EFFECT_MISREPRESENTATION;
    }
    if dropped_total > 0 {
        flags |= TC_LOSS_VISIBLE;
    }

    if (flags & TC_SEQ_GAP_OR_REORDER) != 0 {
        return TelemetryContinuityDecision {
            verdict: 1,
            attested_complete: false,
            record_integrity_ok: false,
            flags,
        };
    }
    if (flags & TC_CHAIN_BREAK) != 0 {
        return TelemetryContinuityDecision {
            verdict: 2,
            attested_complete: false,
            record_integrity_ok: false,
            flags,
        };
    }
    if (flags & TC_UNPINNED_FORGED) != 0 {
        return TelemetryContinuityDecision {
            verdict: 3,
            attested_complete: false,
            record_integrity_ok: false,
            flags,
        };
    }
    if (flags & TC_EFFECT_MISREPRESENTATION) != 0 {
        return TelemetryContinuityDecision {
            verdict: 4,
            attested_complete: false,
            record_integrity_ok: false,
            flags,
        };
    }
    if (flags & TC_LOSS_VISIBLE) != 0 {
        return TelemetryContinuityDecision {
            verdict: 5,
            attested_complete: false,
            record_integrity_ok: true,
            flags,
        };
    }

    TelemetryContinuityDecision {
        verdict: 0,
        attested_complete: true,
        record_integrity_ok: true,
        flags,
    }
}

/// Bitmask flags for [`eval_approval_bound_escalation`].
pub const AB_HARD_VETO: u32 = 1 << 0;
pub const AB_EXTERNAL_DENIED: u32 = 1 << 1;
pub const AB_ACTION_DIGEST_MISMATCH: u32 = 1 << 2;
pub const AB_PREIMAGE_TOCTOU_DRIFT: u32 = 1 << 3;
pub const AB_POLICY_EPOCH_STALE: u32 = 1 << 4;
pub const AB_TAINT_ESCALATED: u32 = 1 << 5;
pub const AB_EXPIRED: u32 = 1 << 6;
pub const AB_NONCE_REPLAY: u32 = 1 << 7;

/// Deterministic post-wait approval-bound escalation verdict (`approval-envelope/1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApprovalBoundDecision {
    /// `0` approved & sealed, `1` hard veto not escalatable, `2` external denied,
    /// `3` action digest mismatch, `4` wait-window TOCTOU preimage drift,
    /// `5` policy epoch stale, `6` IFC taint escalated, `7` approval expired,
    /// `8` single-use nonce replay.
    pub verdict: u8,
    /// True iff execution may proceed after human approval.
    pub allowed: bool,
    /// True iff the request may even be sent to an external approval UI.
    pub escalatable: bool,
    /// Diagnostic bitmask flags (`AB_*`).
    pub flags: u32,
}

/// Evaluate whether an external human approval authorizes execution without TOCTOU/taint bypass.
#[allow(clippy::too_many_arguments)]
pub const fn eval_approval_bound_escalation(
    hard_veto_mask: u32,
    action_digest_matches: bool,
    preimage_digest_matches: bool,
    policy_epoch_at_ask: u64,
    policy_epoch_now: u64,
    taint_mask_at_ask: u64,
    taint_mask_now: u64,
    now_ns: u64,
    expiry_ns: u64,
    nonce_already_consumed: bool,
    external_decision_allow: bool,
) -> ApprovalBoundDecision {
    let mut flags: u32 = 0;
    if hard_veto_mask != 0 {
        flags |= AB_HARD_VETO;
        return ApprovalBoundDecision {
            verdict: 1,
            allowed: false,
            escalatable: false,
            flags,
        };
    }
    if !external_decision_allow {
        flags |= AB_EXTERNAL_DENIED;
        return ApprovalBoundDecision {
            verdict: 2,
            allowed: false,
            escalatable: true,
            flags,
        };
    }
    if !action_digest_matches {
        flags |= AB_ACTION_DIGEST_MISMATCH;
        return ApprovalBoundDecision {
            verdict: 3,
            allowed: false,
            escalatable: true,
            flags,
        };
    }
    if !preimage_digest_matches {
        flags |= AB_PREIMAGE_TOCTOU_DRIFT;
        return ApprovalBoundDecision {
            verdict: 4,
            allowed: false,
            escalatable: true,
            flags,
        };
    }
    if policy_epoch_now != policy_epoch_at_ask {
        flags |= AB_POLICY_EPOCH_STALE;
        return ApprovalBoundDecision {
            verdict: 5,
            allowed: false,
            escalatable: true,
            flags,
        };
    }
    if (taint_mask_now & !taint_mask_at_ask) != 0 {
        flags |= AB_TAINT_ESCALATED;
        return ApprovalBoundDecision {
            verdict: 6,
            allowed: false,
            escalatable: true,
            flags,
        };
    }
    if now_ns > expiry_ns {
        flags |= AB_EXPIRED;
        return ApprovalBoundDecision {
            verdict: 7,
            allowed: false,
            escalatable: true,
            flags,
        };
    }
    if nonce_already_consumed {
        flags |= AB_NONCE_REPLAY;
        return ApprovalBoundDecision {
            verdict: 8,
            allowed: false,
            escalatable: true,
            flags,
        };
    }

    ApprovalBoundDecision {
        verdict: 0,
        allowed: true,
        escalatable: true,
        flags,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hook_coexistence_preserves_foreign_and_orders_pretooluse_first() {
        let ok = eval_hook_coexistence_invariants(2, 2, 1, 0, 604_860, 28_800, true);
        assert!(ok.allowed);
        assert_eq!(ok.verdict, 0);
        assert_eq!(ok.clamped_timeout_s, 28_800);
        assert_ne!(ok.flags & HC_TIMEOUT_CLAMPED, 0);

        let loss = eval_hook_coexistence_invariants(2, 1, 1, 0, 10, 28_800, true);
        assert!(!loss.allowed);
        assert_eq!(loss.verdict, 1);

        let dup = eval_hook_coexistence_invariants(1, 1, 2, 0, 10, 28_800, true);
        assert!(!dup.allowed);
        assert_eq!(dup.verdict, 2);

        let bad_order = eval_hook_coexistence_invariants(1, 1, 1, 1, 10, 28_800, true);
        assert!(!bad_order.allowed);
        assert_eq!(bad_order.verdict, 3);

        // PostToolUse allows non-zero index (Aetheris placed last).
        let post_ok = eval_hook_coexistence_invariants(1, 1, 1, 1, 10, 28_800, false);
        assert!(post_ok.allowed);
    }

    #[test]
    fn telemetry_continuity_detects_gaps_forgery_and_loss() {
        let ok = eval_telemetry_stream_continuity(5, 5, true, true, 0, false, true);
        assert!(ok.attested_complete);
        assert!(ok.record_integrity_ok);
        assert_eq!(ok.verdict, 0);

        let gap = eval_telemetry_stream_continuity(5, 6, true, true, 0, false, false);
        assert!(!gap.attested_complete);
        assert_eq!(gap.verdict, 1);

        let brk = eval_telemetry_stream_continuity(5, 5, false, true, 0, false, false);
        assert!(!brk.record_integrity_ok);
        assert_eq!(brk.verdict, 2);

        let forged = eval_telemetry_stream_continuity(5, 5, true, false, 0, false, false);
        assert_eq!(forged.verdict, 3);

        let lie = eval_telemetry_stream_continuity(5, 5, true, true, 0, true, true);
        assert_eq!(lie.verdict, 4);

        let loss = eval_telemetry_stream_continuity(5, 5, true, true, 2, false, false);
        assert!(!loss.attested_complete);
        assert!(loss.record_integrity_ok);
        assert_eq!(loss.verdict, 5);
    }

    #[test]
    fn approval_bound_escalation_blocks_hard_veto_toctou_taint_epoch_expiry_and_replay() {
        let ok = eval_approval_bound_escalation(
            0, true, true, 7, 7, 0x01, 0x01, 100, 200, false, true,
        );
        assert!(ok.allowed);
        assert_eq!(ok.verdict, 0);

        let hv = eval_approval_bound_escalation(
            HV_L0_IRREVERSIBLE, true, true, 7, 7, 0, 0, 100, 200, false, true,
        );
        assert!(!hv.allowed);
        assert!(!hv.escalatable);
        assert_eq!(hv.verdict, 1);

        let toctou = eval_approval_bound_escalation(
            0, true, false, 7, 7, 0, 0, 100, 200, false, true,
        );
        assert_eq!(toctou.verdict, 4);

        let epoch = eval_approval_bound_escalation(
            0, true, true, 7, 8, 0, 0, 100, 200, false, true,
        );
        assert_eq!(epoch.verdict, 5);

        let taint = eval_approval_bound_escalation(
            0, true, true, 7, 7, 0x01, 0x03, 100, 200, false, true,
        );
        assert_eq!(taint.verdict, 6);

        let exp = eval_approval_bound_escalation(
            0, true, true, 7, 7, 0, 0, 201, 200, false, true,
        );
        assert_eq!(exp.verdict, 7);

        let replay = eval_approval_bound_escalation(
            0, true, true, 7, 7, 0, 0, 100, 200, true, true,
        );
        assert_eq!(replay.verdict, 8);
    }

    #[test]
    fn approval_bound_escalation_allows_taint_subset_shrink() {
        let ok = eval_approval_bound_escalation(
            0, true, true, 9, 9, 0x07, 0x03, 150, 200, false, true,
        );
        assert!(ok.allowed);
        assert_eq!(ok.verdict, 0);
    }

    #[test]
    fn zero_timeout_clamps_to_one_and_zero_ceiling_is_unbounded() {
        let z = eval_hook_coexistence_invariants(0, 0, 1, 0, 0, 28_800, true);
        assert_eq!(z.clamped_timeout_s, 1);
        assert_ne!(z.flags & HC_TIMEOUT_CLAMPED, 0);

        let unb = eval_hook_coexistence_invariants(0, 0, 1, 0, 50_000, 0, true);
        assert_eq!(unb.clamped_timeout_s, 50_000);
        assert_eq!(unb.flags & HC_TIMEOUT_CLAMPED, 0);
    }

    #[test]
    fn physical_actuator_retry_veto_is_never_escalatable() {
        let pv = eval_approval_bound_escalation(
            HV_PHYSICAL_ACTUATOR_RETRY, true, true, 1, 1, 0, 0, 1, 100, false, true,
        );
        assert!(!pv.escalatable);
        assert!(!pv.allowed);
        assert_eq!(pv.verdict, 1);
    }
}
