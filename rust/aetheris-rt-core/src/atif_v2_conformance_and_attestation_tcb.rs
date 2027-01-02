//! Pure `#![no_std]` `v0.63.0` ATIF v2.0 Stream Consolidation & Attestation TCB:
//!
//! 1. **3-State Turn Machine (`IDLE / GENERATING / OBSERVED`) Rules `R2`–`R10`**
//!    with sticky `is_error`, strict non-folding barrier (`modified_fields | extensions | signature`),
//!    and branch-forced turn splitting (`R10`).
//! 2. **Redaction-Before-Offloading & Truncation Precedence Verifier**
//!    ensuring `blobs/sha256/` never hashes or persists pre-redaction secret bytes.
//! 3. **Inclusive Token Accounting & Copied-Prefix Deduplication Verifier**
//!    enforcing `input_tokens >= cache_read + cache_write`, `output_tokens >= reasoning_tokens`,
//!    and zero double-counting of `original_trajectory_id` copied prefix steps.
//! 4. **Branch-Completeness Merkle/XOR Seal & Archive Containment Verifier**
//!    detecting silent deletion of any sibling `retry`/`rewind` branch, chain breaks,
//!    misordered tar entry #0, or unsafe traversal/link entries.
//!
//! Zero heap allocations, zero floating-point operations, `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub const ATIF_STATE_IDLE: u8 = 0;
pub const ATIF_STATE_GENERATING: u8 = 1;
pub const ATIF_STATE_OBSERVED: u8 = 2;

pub const ATIF_EV_USER_OR_SYS_OR_COMPACT: u8 = 0;
pub const ATIF_EV_AGENT_SLICE: u8 = 1;
pub const ATIF_EV_ACTION_UPDATE: u8 = 2;

pub const ATIF_RULE_INVALID: u8 = 0;
pub const ATIF_RULE_R2_ACTION_MERGE: u8 = 2;
pub const ATIF_RULE_R3_R4_BARRIER: u8 = 3;
pub const ATIF_RULE_R5_OUT_OF_ORDER_ROUTE: u8 = 5;
pub const ATIF_RULE_R6_NEW_TURN_FROM_IDLE: u8 = 6;
pub const ATIF_RULE_R7_COALESCE_SAME_TURN: u8 = 7;
pub const ATIF_RULE_R8_NEW_TURN_AFTER_OBS: u8 = 8;
pub const ATIF_RULE_R9_LATE_METRICS_ATTACH: u8 = 9;
pub const ATIF_RULE_R10_BRANCH_FORCED_SPLIT: u8 = 10;

/// Decision returned by [`eval_atif_turn_step_transition`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtifTurnTransitionDecision {
    pub verdict: u8,
    pub next_state: u8,
    pub rule_applied: u8,
    pub opens_new_step: bool,
    pub allow_content_fold: bool,
    pub sticky_is_error: bool,
}

/// Evaluates one normative ATIF v2.0 Phase-2 turn-machine transition (`R2`–`R10`).
///
/// Verdict codes:
/// - `0`: valid transition
/// - `1`: invalid `curr_state > 2` or `event_kind > 2`
/// - `2`: orphan action update while in `IDLE`
#[allow(clippy::too_many_arguments)]
#[inline]
pub const fn eval_atif_turn_step_transition(
    curr_state: u8,
    event_kind: u8,
    same_active_response_id: bool,
    matches_earlier_open_response_id: bool,
    has_branch_jump: bool,
    action_has_output_or_error: bool,
    prev_action_is_error: bool,
    new_action_is_error: bool,
    late_metrics_or_stop_only: bool,
    slice_has_modified_fields: bool,
    slice_has_extensions: bool,
    slice_has_signature: bool,
) -> AtifTurnTransitionDecision {
    let sticky_is_error = prev_action_is_error || new_action_is_error;
    if curr_state > ATIF_STATE_OBSERVED || event_kind > ATIF_EV_ACTION_UPDATE {
        return AtifTurnTransitionDecision {
            verdict: 1,
            next_state: ATIF_STATE_IDLE,
            rule_applied: ATIF_RULE_INVALID,
            opens_new_step: false,
            allow_content_fold: false,
            sticky_is_error,
        };
    }

    let fold_barrier = slice_has_modified_fields || slice_has_extensions || slice_has_signature;

    // R3 / R4: user, system, and compaction events always emit a standalone step and reset to IDLE.
    if event_kind == ATIF_EV_USER_OR_SYS_OR_COMPACT {
        return AtifTurnTransitionDecision {
            verdict: 0,
            next_state: ATIF_STATE_IDLE,
            rule_applied: ATIF_RULE_R3_R4_BARRIER,
            opens_new_step: true,
            allow_content_fold: false,
            sticky_is_error,
        };
    }

    // R2: in-place action merge.
    if event_kind == ATIF_EV_ACTION_UPDATE {
        if curr_state == ATIF_STATE_IDLE {
            return AtifTurnTransitionDecision {
                verdict: 2,
                next_state: ATIF_STATE_IDLE,
                rule_applied: ATIF_RULE_INVALID,
                opens_new_step: false,
                allow_content_fold: false,
                sticky_is_error,
            };
        }
        let next_state = if curr_state == ATIF_STATE_OBSERVED || action_has_output_or_error {
            ATIF_STATE_OBSERVED
        } else {
            ATIF_STATE_GENERATING
        };
        return AtifTurnTransitionDecision {
            verdict: 0,
            next_state,
            rule_applied: ATIF_RULE_R2_ACTION_MERGE,
            opens_new_step: false,
            allow_content_fold: false,
            sticky_is_error,
        };
    }

    // R10: branch jump ALWAYS forces a new turn step even when response_id matches.
    if has_branch_jump {
        return AtifTurnTransitionDecision {
            verdict: 0,
            next_state: ATIF_STATE_GENERATING,
            rule_applied: ATIF_RULE_R10_BRANCH_FORCED_SPLIT,
            opens_new_step: true,
            allow_content_fold: false,
            sticky_is_error,
        };
    }

    if curr_state == ATIF_STATE_IDLE {
        return AtifTurnTransitionDecision {
            verdict: 0,
            next_state: ATIF_STATE_GENERATING,
            rule_applied: ATIF_RULE_R6_NEW_TURN_FROM_IDLE,
            opens_new_step: true,
            allow_content_fold: false,
            sticky_is_error,
        };
    }

    if curr_state == ATIF_STATE_GENERATING {
        if same_active_response_id {
            return AtifTurnTransitionDecision {
                verdict: 0,
                next_state: ATIF_STATE_GENERATING,
                rule_applied: ATIF_RULE_R7_COALESCE_SAME_TURN,
                opens_new_step: false,
                allow_content_fold: !fold_barrier,
                sticky_is_error,
            };
        }
        if matches_earlier_open_response_id {
            return AtifTurnTransitionDecision {
                verdict: 0,
                next_state: ATIF_STATE_GENERATING,
                rule_applied: ATIF_RULE_R5_OUT_OF_ORDER_ROUTE,
                opens_new_step: false,
                allow_content_fold: !fold_barrier,
                sticky_is_error,
            };
        }
        return AtifTurnTransitionDecision {
            verdict: 0,
            next_state: ATIF_STATE_GENERATING,
            rule_applied: ATIF_RULE_R6_NEW_TURN_FROM_IDLE,
            opens_new_step: true,
            allow_content_fold: false,
            sticky_is_error,
        };
    }

    // curr_state == ATIF_STATE_OBSERVED
    if same_active_response_id && late_metrics_or_stop_only {
        return AtifTurnTransitionDecision {
            verdict: 0,
            next_state: ATIF_STATE_OBSERVED,
            rule_applied: ATIF_RULE_R9_LATE_METRICS_ATTACH,
            opens_new_step: false,
            allow_content_fold: false,
            sticky_is_error,
        };
    }
    if !same_active_response_id && matches_earlier_open_response_id {
        return AtifTurnTransitionDecision {
            verdict: 0,
            next_state: ATIF_STATE_OBSERVED,
            rule_applied: ATIF_RULE_R5_OUT_OF_ORDER_ROUTE,
            opens_new_step: false,
            allow_content_fold: !fold_barrier,
            sticky_is_error,
        };
    }
    AtifTurnTransitionDecision {
        verdict: 0,
        next_state: ATIF_STATE_GENERATING,
        rule_applied: ATIF_RULE_R8_NEW_TURN_AFTER_OBS,
        opens_new_step: true,
        allow_content_fold: false,
        sticky_is_error,
    }
}

/// Verifies strict ATIF v2.0 sanitization ordering: `REDACT -> OFFLOAD -> TRUNCATE`.
///
/// Verdict codes:
/// - `0`: valid sanitization order
/// - `2`: blob offloaded before or without redaction when `redaction_count > 0`
/// - `3`: offloaded blob digest matches raw pre-redaction digest when `redaction_count > 0`
/// - `4`: inline truncation ran before or without redaction when `redaction_count > 0`
/// - `5`: truncation ran before full redacted blob was offloaded
#[allow(clippy::too_many_arguments)]
#[inline]
pub const fn verify_atif_redaction_precedence(
    redaction_count: u32,
    redact_seq: u32,
    offload_seq: u32,
    truncate_seq: u32,
    raw_digest_lo64: u64,
    blob_digest_lo64: u64,
    has_offloaded_blob: bool,
    has_truncation: bool,
) -> (u8, bool) {
    if redaction_count > 0 {
        if has_offloaded_blob && (redact_seq == 0 || offload_seq <= redact_seq) {
            return (2, false);
        }
        if has_offloaded_blob && raw_digest_lo64 == blob_digest_lo64 {
            return (3, false);
        }
        if has_truncation && (redact_seq == 0 || truncate_seq <= redact_seq) {
            return (4, false);
        }
    }
    if has_offloaded_blob && has_truncation && truncate_seq < offload_seq {
        return (5, false);
    }
    (0, true)
}

/// Verifies ATIF v2.0 inclusive token accounting and deduplicates copied prefix steps.
///
/// Verdict codes:
/// - `0`: valid metrics (and updated totals, unchanged when `step_belongs_to_copied_prefix`)
/// - `1`: `u64` accumulator overflow
/// - `2`: `input_tokens < cache_read_tokens + cache_write_tokens` (or cache sum overflow)
/// - `3`: `output_tokens < reasoning_tokens`
#[allow(clippy::too_many_arguments)]
#[inline]
pub const fn verify_atif_inclusive_step_metrics(
    input_tokens: u64,
    cache_read_tokens: u64,
    cache_write_tokens: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
    step_belongs_to_copied_prefix: bool,
    prev_total_input: u64,
    prev_total_output: u64,
) -> (u8, bool, u64, u64) {
    let cache_sum = match cache_read_tokens.checked_add(cache_write_tokens) {
        Some(v) => v,
        None => return (2, false, prev_total_input, prev_total_output),
    };
    if input_tokens < cache_sum {
        return (2, false, prev_total_input, prev_total_output);
    }
    if output_tokens < reasoning_tokens {
        return (3, false, prev_total_input, prev_total_output);
    }
    if step_belongs_to_copied_prefix {
        return (0, true, prev_total_input, prev_total_output);
    }
    let next_in = match prev_total_input.checked_add(input_tokens) {
        Some(v) => v,
        None => return (1, false, prev_total_input, prev_total_output),
    };
    let next_out = match prev_total_output.checked_add(output_tokens) {
        Some(v) => v,
        None => return (1, false, prev_total_input, prev_total_output),
    };
    (0, true, next_in, next_out)
}

/// Verifies ATIF v2.0 branch-completeness seal and archive containment invariants.
///
/// Verdict codes:
/// - `0`: valid seal & safe archive layout
/// - `1`: archive has unsafe traversal/link entry or entry #0 is not `atif.jsonl`
/// - `2`: rolling event hash chain mismatch
/// - `3`: branch count or order-independent XOR commitment mismatch (pruned/tampered branch)
#[allow(clippy::too_many_arguments)]
#[inline]
pub const fn verify_atif_branch_completeness_seal(
    recorded_branch_count: u32,
    observed_branch_count: u32,
    recorded_xor_lo64: u64,
    recorded_xor_hi64: u64,
    observed_xor_lo64: u64,
    observed_xor_hi64: u64,
    event_chain_matches: bool,
    archive_entry0_is_atif_jsonl: bool,
    archive_has_unsafe_path_or_link: bool,
) -> (u8, bool) {
    if archive_has_unsafe_path_or_link || !archive_entry0_is_atif_jsonl {
        return (1, false);
    }
    if recorded_branch_count != observed_branch_count
        || recorded_xor_lo64 != observed_xor_lo64
        || recorded_xor_hi64 != observed_xor_hi64
    {
        return (3, false);
    }
    if !event_chain_matches {
        return (2, false);
    }
    (0, true)
}
