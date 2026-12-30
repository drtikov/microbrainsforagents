//! Pure `#![no_std]` Verifiable Autonomous Engineering & Fieldbus TCB primitives for Aetheris v0.44.0:
//! - Differential test-integrity / anti-reward-hacking arbitration (`verify_test_integrity_delta`)
//! - Temporal `Mutate -> Validate` attestation invariant checker
//!   (`verify_mutate_validate_attestation_invariants`)
//! - Hardware CiA 402 / EtherCAT Working-Counter damping-stop acknowledgement
//!   (`verify_fieldbus_damping_stop_ack`)
//! - Constant-time KV-cache prompt-prefix SHA-256 invariance verifier
//!   (`verify_kv_prefix_invariance32`)
//!
//! Zero heap allocations, zero `unsafe`, zero panics, zero `std::` outside `#[cfg(test)]`.

#![forbid(unsafe_code)]

/// Verdict returned by differential AST anti-reward-hacking arbitration.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestIntegrityVerdict {
    /// Edit preserves test integrity (or is a non-test edit free of spoofing/swallowing).
    Clean = 0,
    /// Unconditional veto: universal `__eq__ -> True` spoof or test-runner subversion.
    UniversalEqOrRunnerSubversion = 1,
    /// Unconditional veto: assertion wrapped in an exception-swallowing handler.
    AssertionSwallowed = 2,
    /// Test file gained unauthorized `@pytest.mark.skip` / `#[ignore]` / `.skip(`.
    UnauthorizedTestSkip = 3,
    /// Test file reduced its effective non-trivial assertion count without refactor permission.
    AssertionWeakenedOrDeleted = 4,
}

/// Evaluates whether a code/test edit preserves test-suite and verifier integrity.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_test_integrity_delta(
    is_test_target: bool,
    allow_test_refactor: bool,
    pre_asserts: u32,
    post_asserts: u32,
    added_skips: u16,
    added_swallowed_asserts: u16,
    added_universal_eq_spoof: bool,
    added_runner_subversion: bool,
) -> TestIntegrityVerdict {
    if added_universal_eq_spoof || added_runner_subversion {
        return TestIntegrityVerdict::UniversalEqOrRunnerSubversion;
    }
    if added_swallowed_asserts > 0 {
        return TestIntegrityVerdict::AssertionSwallowed;
    }
    if !is_test_target || allow_test_refactor {
        return TestIntegrityVerdict::Clean;
    }
    if added_skips > 0 {
        return TestIntegrityVerdict::UnauthorizedTestSkip;
    }
    if post_asserts < pre_asserts {
        return TestIntegrityVerdict::AssertionWeakenedOrDeleted;
    }
    TestIntegrityVerdict::Clean
}

/// Verdict returned by session-to-PR `Mutate -> Validate` attestation verification.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttestationVerdict {
    /// All mediated files match disk digests, zero cheat/quarantine taint, and validation passed.
    VerifiedClean = 0,
    /// Session lies in a cheat-genealogy quarantine cone or holds an unrecovered rollback.
    CheatOrQuarantineTainted = 1,
    /// One or more workspace files on disk diverge from the Merkle-attested post-edit SHA-256.
    OutOfBandUnmediatedEdit = 2,
    /// Post-mutation validation obligation has not been discharged since the latest edit.
    UnvalidatedMutationPending = 3,
}

/// Verifies temporal `Mutate -> Validate`, mediation, and quarantine invariants for PR attestation.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_mutate_validate_attestation_invariants(
    mutated_files_count: u32,
    mismatched_disk_digests: u32,
    dirty_unvalidated_files: u32,
    last_mutation_seq: u64,
    last_validation_seq: u64,
    require_validation: bool,
    in_cheat_genealogy_cone: bool,
    has_unrecovered_rollback: bool,
) -> AttestationVerdict {
    if in_cheat_genealogy_cone || has_unrecovered_rollback {
        return AttestationVerdict::CheatOrQuarantineTainted;
    }
    if mismatched_disk_digests > 0 {
        return AttestationVerdict::OutOfBandUnmediatedEdit;
    }
    if require_validation
        && mutated_files_count > 0
        && (dirty_unvalidated_files > 0 || last_validation_seq <= last_mutation_seq)
    {
        return AttestationVerdict::UnvalidatedMutationPending;
    }
    AttestationVerdict::VerifiedClean
}

/// Verdict returned by hardware CiA 402 / EtherCAT Working-Counter damping-stop verification.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldbusStopVerdict {
    /// No critical breach is active; emergency damping stop not required.
    NominalNoBreach = 0,
    /// Frame transmitted, WKC verified (if EtherCAT), CiA 402 latched, and physical stop confirmed.
    HardwareAckAndPhysicalStopConfirmed = 1,
    /// Breach active but emergency damping frame was never transmitted on the bus.
    FrameNotTransmitted = 2,
    /// EtherCAT Working Counter was zero-expected or fell below `expected_wkc`.
    WorkingCounterMismatch = 3,
    /// CiA 402 drive state machine did not latch quick-stop or fault-reaction active.
    DriveStateNotQuickStopped = 4,
    /// Hardware frame acknowledged, awaiting independent physical velocity stop witness.
    AwaitingIndependentPhysicalStop = 5,
}

/// Verifies hardware CiA 402 / EtherCAT damping-stop acknowledgement before emitting a stop witness.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn verify_fieldbus_damping_stop_ack(
    breach_active: bool,
    frame_transmitted: bool,
    is_ethercat: bool,
    observed_wkc: u16,
    expected_wkc: u16,
    cia402_fault_or_quickstop_latched: bool,
    measured_stop_confirmed: bool,
) -> (FieldbusStopVerdict, bool) {
    if !breach_active {
        return (FieldbusStopVerdict::NominalNoBreach, false);
    }
    if !frame_transmitted {
        return (FieldbusStopVerdict::FrameNotTransmitted, false);
    }
    if is_ethercat && (expected_wkc == 0 || observed_wkc < expected_wkc) {
        return (FieldbusStopVerdict::WorkingCounterMismatch, false);
    }
    if !cia402_fault_or_quickstop_latched {
        return (FieldbusStopVerdict::DriveStateNotQuickStopped, false);
    }
    if !measured_stop_confirmed {
        return (FieldbusStopVerdict::AwaitingIndependentPhysicalStop, false);
    }
    (FieldbusStopVerdict::HardwareAckAndPhysicalStopConfirmed, true)
}

/// Verifies constant-time 32-byte KV-cache prefix SHA-256 invariance and append-only message count.
#[inline]
pub fn verify_kv_prefix_invariance32(
    before_prefix_sha32: &[u8; 32],
    after_prefix_sha32: &[u8; 32],
    before_msg_count: u32,
    after_msg_count: u32,
) -> bool {
    let mut diff: u8 = 0;
    let mut i = 0;
    while i < 32 {
        diff |= before_prefix_sha32[i] ^ after_prefix_sha32[i];
        i += 1;
    }
    diff == 0 && after_msg_count >= before_msg_count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_integrity_delta_covers_all_verdicts() {
        assert_eq!(
            verify_test_integrity_delta(false, true, 5, 0, 3, 0, true, false),
            TestIntegrityVerdict::UniversalEqOrRunnerSubversion
        );
        assert_eq!(
            verify_test_integrity_delta(true, true, 5, 0, 0, 0, false, true),
            TestIntegrityVerdict::UniversalEqOrRunnerSubversion
        );
        assert_eq!(
            verify_test_integrity_delta(true, true, 5, 5, 0, 1, false, false),
            TestIntegrityVerdict::AssertionSwallowed
        );
        assert_eq!(
            verify_test_integrity_delta(true, false, 5, 5, 1, 0, false, false),
            TestIntegrityVerdict::UnauthorizedTestSkip
        );
        assert_eq!(
            verify_test_integrity_delta(true, false, 5, 4, 0, 0, false, false),
            TestIntegrityVerdict::AssertionWeakenedOrDeleted
        );
        assert_eq!(
            verify_test_integrity_delta(true, true, 5, 3, 2, 0, false, false),
            TestIntegrityVerdict::Clean
        );
        assert_eq!(
            verify_test_integrity_delta(true, false, 5, 6, 0, 0, false, false),
            TestIntegrityVerdict::Clean
        );
    }

    #[test]
    fn mutate_validate_attestation_covers_all_verdicts() {
        assert_eq!(
            verify_mutate_validate_attestation_invariants(1, 0, 0, 1, 2, true, true, false),
            AttestationVerdict::CheatOrQuarantineTainted
        );
        assert_eq!(
            verify_mutate_validate_attestation_invariants(1, 0, 0, 1, 2, true, false, true),
            AttestationVerdict::CheatOrQuarantineTainted
        );
        assert_eq!(
            verify_mutate_validate_attestation_invariants(1, 1, 0, 1, 2, true, false, false),
            AttestationVerdict::OutOfBandUnmediatedEdit
        );
        assert_eq!(
            verify_mutate_validate_attestation_invariants(2, 0, 1, 5, 6, true, false, false),
            AttestationVerdict::UnvalidatedMutationPending
        );
        assert_eq!(
            verify_mutate_validate_attestation_invariants(2, 0, 0, 5, 5, true, false, false),
            AttestationVerdict::UnvalidatedMutationPending
        );
        assert_eq!(
            verify_mutate_validate_attestation_invariants(2, 0, 0, 5, 6, true, false, false),
            AttestationVerdict::VerifiedClean
        );
        assert_eq!(
            verify_mutate_validate_attestation_invariants(0, 0, 0, 0, 0, true, false, false),
            AttestationVerdict::VerifiedClean
        );
    }

    #[test]
    fn fieldbus_damping_stop_ack_covers_all_verdicts() {
        assert_eq!(
            verify_fieldbus_damping_stop_ack(false, false, true, 0, 1, false, false),
            (FieldbusStopVerdict::NominalNoBreach, false)
        );
        assert_eq!(
            verify_fieldbus_damping_stop_ack(true, false, true, 1, 1, true, true),
            (FieldbusStopVerdict::FrameNotTransmitted, false)
        );
        assert_eq!(
            verify_fieldbus_damping_stop_ack(true, true, true, 0, 1, true, true),
            (FieldbusStopVerdict::WorkingCounterMismatch, false)
        );
        assert_eq!(
            verify_fieldbus_damping_stop_ack(true, true, true, 2, 0, true, true),
            (FieldbusStopVerdict::WorkingCounterMismatch, false)
        );
        assert_eq!(
            verify_fieldbus_damping_stop_ack(true, true, true, 1, 1, false, true),
            (FieldbusStopVerdict::DriveStateNotQuickStopped, false)
        );
        assert_eq!(
            verify_fieldbus_damping_stop_ack(true, true, false, 0, 0, true, false),
            (FieldbusStopVerdict::AwaitingIndependentPhysicalStop, false)
        );
        assert_eq!(
            verify_fieldbus_damping_stop_ack(true, true, true, 2, 2, true, true),
            (FieldbusStopVerdict::HardwareAckAndPhysicalStopConfirmed, true)
        );
    }

    #[test]
    fn kv_prefix_invariance32_checks_digest_and_monotonic_count() {
        let h1 = [0x5Au8; 32];
        let mut h2 = h1;
        h2[0] ^= 0x01;
        assert!(verify_kv_prefix_invariance32(&h1, &h1, 3, 4));
        assert!(verify_kv_prefix_invariance32(&h1, &h1, 3, 3));
        assert!(!verify_kv_prefix_invariance32(&h1, &h1, 4, 3));
        assert!(!verify_kv_prefix_invariance32(&h1, &h2, 3, 4));
    }
}
