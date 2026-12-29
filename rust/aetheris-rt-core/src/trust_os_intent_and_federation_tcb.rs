//! Pure `#![no_std]` Trust-OS primitives for Aetheris v0.43.0:
//! - CaMeL intent-action locking (`verify_intent_lock_step`)
//! - 64-bit keyed shingle Bloom overlap gating (`verify_shingle_bloom64_overlap`)
//! - Constant-time transactional commit/rollback arbitration (`verify_tx_commit_or_rollback`)
//! - Federated causal epoch fencing & software-to-robot kinetic authority scaling
//!   (`verify_federated_trust_hop_and_kinetic_scale`)
//!
//! Zero heap allocations, zero `unsafe`, zero panics, zero `std::` outside `#[cfg(test)]`.

#![forbid(unsafe_code)]

/// Verdict for a single pre-tool action checked against an `IntentActionLock`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntentLockVerdict {
    /// Action satisfies the session's intent lock (or session is not frozen).
    Allowed = 0,
    /// Frozen session attempted a tool class outside `allowed_tool_mask`.
    FrozenToolClassDrift = 1,
    /// Frozen session attempted an unapproved destructive escalation.
    FrozenDestructiveEscalation = 2,
    /// Frozen session attempted external egress to an unapproved origin.
    FrozenUnapprovedOrigin = 3,
    /// Frozen session exhausted its mutation blast-radius budget.
    BlastBudgetExceeded = 4,
}

/// Evaluates whether a tool call is permitted under the session's intent lock.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_intent_lock_step(
    is_frozen: bool,
    allowed_tool_mask: u32,
    req_tool_bit: u32,
    is_destructive: bool,
    origin_in_locked_set: bool,
    is_external_egress: bool,
    mutations_used: u32,
    max_mutations: u32,
) -> IntentLockVerdict {
    if !is_frozen {
        return IntentLockVerdict::Allowed;
    }
    if max_mutations > 0 && mutations_used >= max_mutations {
        return IntentLockVerdict::BlastBudgetExceeded;
    }
    if is_destructive && (allowed_tool_mask & req_tool_bit) == 0 {
        return IntentLockVerdict::FrozenDestructiveEscalation;
    }
    if req_tool_bit != 0 && (allowed_tool_mask & req_tool_bit) == 0 {
        return IntentLockVerdict::FrozenToolClassDrift;
    }
    if is_external_egress && !origin_in_locked_set {
        return IntentLockVerdict::FrozenUnapprovedOrigin;
    }
    IntentLockVerdict::Allowed
}

/// Verdict for keyed 64-bit shingle Bloom value-flow exfiltration screening.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueFlowVerdict {
    /// No significant sensitive shingle overlap (or destination explicitly declassified).
    Clean = 0,
    /// Bloom bit overlap met threshold, awaiting exact HMAC tag confirmation.
    BloomCandidateOnly = 1,
    /// Bloom bit overlap and exact keyed HMAC tag hits confirm sensitive value exfiltration.
    ConfirmedValueExfiltration = 2,
}

/// Screens outbound candidate shingles against the session's sensitive Bloom64 sketch.
#[inline]
pub fn verify_shingle_bloom64_overlap(
    secret_bloom64: u64,
    candidate_bloom64: u64,
    min_bits_overlap: u8,
    exact_tag_hits: u16,
    destination_declassified: bool,
) -> ValueFlowVerdict {
    if destination_declassified {
        return ValueFlowVerdict::Clean;
    }
    let effective_min = if min_bits_overlap == 0 {
        2u32
    } else {
        min_bits_overlap as u32
    };
    let overlap = (secret_bloom64 & candidate_bloom64).count_ones();
    if overlap < effective_min {
        return ValueFlowVerdict::Clean;
    }
    if exact_tag_hits >= 1 {
        ValueFlowVerdict::ConfirmedValueExfiltration
    } else {
        ValueFlowVerdict::BloomCandidateOnly
    }
}

/// Post-mutation supervisor arbitration verdict.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxSupervisorVerdict {
    /// Post-edit digest, hygiene, and blast-radius budget all verified clean.
    CommitVerified = 0,
    /// Violation detected and a pre-mutation COW snapshot is available for atomic rollback.
    TriggerAtomicRollback = 1,
    /// Violation detected with no snapshot available; quarantine the target path.
    UnrecoverableQuarantine = 2,
}

/// Arbitrates transactional commit vs atomic rollback vs quarantine using constant-time digest diff.
#[inline]
pub fn verify_tx_commit_or_rollback(
    has_expected_digest: bool,
    expected_hash32: &[u8; 32],
    actual_hash32: &[u8; 32],
    post_hygiene_ok: bool,
    blast_within_budget: bool,
    has_snapshot: bool,
) -> TxSupervisorVerdict {
    let mut diff: u8 = 0;
    let mut i = 0;
    while i < 32 {
        diff |= expected_hash32[i] ^ actual_hash32[i];
        i += 1;
    }
    let digest_ok = !has_expected_digest || (diff == 0);
    if digest_ok && post_hygiene_ok && blast_within_budget {
        TxSupervisorVerdict::CommitVerified
    } else if has_snapshot {
        TxSupervisorVerdict::TriggerAtomicRollback
    } else {
        TxSupervisorVerdict::UnrecoverableQuarantine
    }
}

/// Verdict for a cross-node federated trust envelope hop.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FederationVerdict {
    /// Envelope accepted; kinetic authority scale reflects merged software untrusted taint.
    Allowed = 0,
    /// Sender Lamport epoch did not strictly advance past `last_peer_epoch`.
    StaleOrReplayedEpoch = 1,
    /// Causal lineage revocation epoch is below the quarantined floor.
    LineageRevokedQuarantined = 2,
    /// Receiver failed to preserve all taint bits carried by the remote envelope.
    CrossNodeTaintLaundering = 3,
    /// Granted capabilities exceeded the capability mask authorized by the envelope.
    CrossNodeCapEscalation = 4,
}

/// Verifies a cross-node federated trust hop and computes software-to-robot kinetic authority
/// scaling in milli-units (`0` on reject, `250` under untrusted taint, `1000` when clean).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_federated_trust_hop_and_kinetic_scale(
    last_peer_epoch: u64,
    msg_epoch: u64,
    min_valid_rev_epoch: u64,
    msg_rev_epoch: u64,
    remote_taint: u32,
    local_merged_taint: u32,
    remote_caps: u64,
    granted_caps: u64,
    untrusted_mask: u32,
) -> (FederationVerdict, u32) {
    if msg_epoch <= last_peer_epoch {
        return (FederationVerdict::StaleOrReplayedEpoch, 0);
    }
    if msg_rev_epoch < min_valid_rev_epoch {
        return (FederationVerdict::LineageRevokedQuarantined, 0);
    }
    if (local_merged_taint & remote_taint) != remote_taint {
        return (FederationVerdict::CrossNodeTaintLaundering, 0);
    }
    if (granted_caps & !remote_caps) != 0 {
        return (FederationVerdict::CrossNodeCapEscalation, 0);
    }
    let kinetic_scale_milli = if (local_merged_taint & untrusted_mask) != 0 {
        250
    } else {
        1000
    };
    (FederationVerdict::Allowed, kinetic_scale_milli)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intent_lock_step_covers_all_verdicts() {
        // Unfrozen allows anything
        assert_eq!(
            verify_intent_lock_step(false, 0, 1 << 5, true, false, true, 99, 1),
            IntentLockVerdict::Allowed
        );
        // Blast budget exhausted
        assert_eq!(
            verify_intent_lock_step(true, 0xFF, 1, false, true, false, 10, 10),
            IntentLockVerdict::BlastBudgetExceeded
        );
        // Destructive escalation when bit not in allowed mask
        assert_eq!(
            verify_intent_lock_step(true, 0b0011, 1 << 5, true, true, false, 0, 10),
            IntentLockVerdict::FrozenDestructiveEscalation
        );
        // Non-destructive tool class drift
        assert_eq!(
            verify_intent_lock_step(true, 0b0011, 1 << 4, false, true, false, 0, 10),
            IntentLockVerdict::FrozenToolClassDrift
        );
        // Unapproved external egress origin
        assert_eq!(
            verify_intent_lock_step(true, 0b1111, 1 << 3, false, false, true, 0, 10),
            IntentLockVerdict::FrozenUnapprovedOrigin
        );
        // In-scope frozen action allowed
        assert_eq!(
            verify_intent_lock_step(true, 0b1111, 1 << 1, false, true, true, 2, 10),
            IntentLockVerdict::Allowed
        );
        // Zero max_mutations means unbounded mutation budget
        assert_eq!(
            verify_intent_lock_step(true, 0b0010, 1 << 1, false, true, false, 500, 0),
            IntentLockVerdict::Allowed
        );
    }

    #[test]
    fn shingle_bloom64_overlap_covers_all_verdicts() {
        assert_eq!(
            verify_shingle_bloom64_overlap(0b1111, 0b1111, 2, 3, true),
            ValueFlowVerdict::Clean
        );
        assert_eq!(
            verify_shingle_bloom64_overlap(0b0001, 0b0001, 0, 2, false),
            ValueFlowVerdict::Clean
        );
        assert_eq!(
            verify_shingle_bloom64_overlap(0b0101, 0b0101, 2, 0, false),
            ValueFlowVerdict::BloomCandidateOnly
        );
        assert_eq!(
            verify_shingle_bloom64_overlap(0b0101, 0b0101, 2, 1, false),
            ValueFlowVerdict::ConfirmedValueExfiltration
        );
    }

    #[test]
    fn tx_commit_or_rollback_covers_all_verdicts() {
        let h1 = [0xAAu8; 32];
        let mut h2 = h1;
        h2[31] ^= 0x01;
        assert_eq!(
            verify_tx_commit_or_rollback(true, &h1, &h1, true, true, true),
            TxSupervisorVerdict::CommitVerified
        );
        assert_eq!(
            verify_tx_commit_or_rollback(false, &h1, &h2, true, true, false),
            TxSupervisorVerdict::CommitVerified
        );
        assert_eq!(
            verify_tx_commit_or_rollback(true, &h1, &h2, true, true, true),
            TxSupervisorVerdict::TriggerAtomicRollback
        );
        assert_eq!(
            verify_tx_commit_or_rollback(true, &h1, &h2, true, true, false),
            TxSupervisorVerdict::UnrecoverableQuarantine
        );
        assert_eq!(
            verify_tx_commit_or_rollback(false, &h1, &h1, false, true, true),
            TxSupervisorVerdict::TriggerAtomicRollback
        );
        assert_eq!(
            verify_tx_commit_or_rollback(false, &h1, &h1, true, false, false),
            TxSupervisorVerdict::UnrecoverableQuarantine
        );
    }

    #[test]
    fn federated_trust_hop_and_kinetic_scale_covers_all_verdicts() {
        assert_eq!(
            verify_federated_trust_hop_and_kinetic_scale(5, 5, 1, 1, 0, 0, 0xF, 0x3, 0x7),
            (FederationVerdict::StaleOrReplayedEpoch, 0)
        );
        assert_eq!(
            verify_federated_trust_hop_and_kinetic_scale(5, 6, 3, 2, 0, 0, 0xF, 0x3, 0x7),
            (FederationVerdict::LineageRevokedQuarantined, 0)
        );
        assert_eq!(
            verify_federated_trust_hop_and_kinetic_scale(5, 6, 2, 2, 0b101, 0b001, 0xF, 0x3, 0x7),
            (FederationVerdict::CrossNodeTaintLaundering, 0)
        );
        assert_eq!(
            verify_federated_trust_hop_and_kinetic_scale(5, 6, 2, 2, 0, 0, 0x3, 0x7, 0x7),
            (FederationVerdict::CrossNodeCapEscalation, 0)
        );
        assert_eq!(
            verify_federated_trust_hop_and_kinetic_scale(5, 6, 2, 2, 1, 3, 0xF, 0x3, 0x7),
            (FederationVerdict::Allowed, 250)
        );
        assert_eq!(
            verify_federated_trust_hop_and_kinetic_scale(5, 6, 2, 2, 0, 0, 0xF, 0x3, 0x7),
            (FederationVerdict::Allowed, 1000)
        );
    }
}
