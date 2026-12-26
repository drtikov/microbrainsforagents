//! `#![no_std]` path-complete trajectory field-frame guard & coupled power parity verifier (`v0.34`).
//!
//! Zero floats, zero heap allocations, zero integer division, zero symbolic multi-variable
//! multiplication — designed for sub-second CBMC bounded model checking under `cargo kani`.

/// 64-bit path-complete `G[0..T]` record-field non-interference guard.
///
/// Tracks a bitmask of permitted writable fields (`permitted_mask`), the initial snapshot
/// bits (`initial_bits`), and expected contiguous sequence ID (`expected_seq`).
/// Any persisted write altering a bit outside `permitted_mask` permanently latches
/// `transient_breach_latched = true` — even if a subsequent step restores `new_bits == initial_bits`
/// (`A -> B -> A` reversible excursion). Any non-contiguous sequence ID permanently latches
/// `seq_gap_latched = true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrajectoryFieldGuard64 {
    pub permitted_mask: u64,
    pub initial_bits: u64,
    pub current_bits: u64,
    pub expected_seq: u32,
    pub transient_breach_latched: bool,
    pub seq_gap_latched: bool,
}

impl TrajectoryFieldGuard64 {
    pub const fn new(permitted_mask: u64, initial_bits: u64, start_seq: u32) -> Self {
        Self {
            permitted_mask,
            initial_bits,
            current_bits: initial_bits,
            expected_seq: start_seq,
            transient_breach_latched: false,
            seq_gap_latched: false,
        }
    }

    /// Record one audited field-state transition and return `true` iff the trajectory stays clean.
    pub fn step_write(&mut self, seq: u32, new_bits: u64, persisted: bool) -> bool {
        if seq != self.expected_seq {
            self.seq_gap_latched = true;
        }
        self.expected_seq = self.expected_seq.wrapping_add(1);
        if persisted {
            let unpermitted_diff = (new_bits ^ self.initial_bits) & !self.permitted_mask;
            if unpermitted_diff != 0 {
                self.transient_breach_latched = true;
            }
            self.current_bits = new_bits;
        }
        self.is_trajectory_clean()
    }

    /// Returns `true` iff no transient/persistent unpermitted excursion or sequence gap occurred.
    pub const fn is_trajectory_clean(&self) -> bool {
        !self.transient_breach_latched && !self.seq_gap_latched
    }
}

/// Division-free linear integer cross-plane electro-mechanical parity & constant-speed overload gate.
///
/// Fails closed (`false`) if:
///   - any power or residual bound is negative,
///   - `|elec_net_mw - mech_expected_mw| > max_residual_mw` (cross-plane spoofing mismatch), or
///   - speed is essentially constant (`speed_delta_rpm_abs <= speed_tol_rpm`) while steady
///     phase current exceeds `max_steady_current_ma` (hidden mechanical overload surge).
pub const fn verify_coupled_power_parity_milli(
    elec_net_mw: i64,
    mech_expected_mw: i64,
    max_residual_mw: i64,
    speed_delta_rpm_abs: u32,
    speed_tol_rpm: u32,
    current_ma: u32,
    max_steady_current_ma: u32,
) -> bool {
    if elec_net_mw < 0 || mech_expected_mw < 0 || max_residual_mw < 0 {
        return false;
    }
    let diff: u64 = ((elec_net_mw as i128) - (mech_expected_mw as i128)).unsigned_abs() as u64;
    if diff > (max_residual_mw as u64) {
        return false;
    }
    if speed_delta_rpm_abs <= speed_tol_rpm && current_ma > max_steady_current_ma {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aba_transient_excursion_stays_latched_after_revert() {
        let mut g = TrajectoryFieldGuard64::new(0b0001, 0b0000, 1);
        assert!(g.step_write(1, 0b0001, true)); // permitted bit 0 changed
        assert!(!g.step_write(2, 0b0011, true)); // unpermitted bit 1 exposed!
        assert!(!g.step_write(3, 0b0001, true)); // reverted bit 1 back to 0 -> STILL latched!
        assert!(g.transient_breach_latched);
        assert!(!g.is_trajectory_clean());
    }

    #[test]
    fn sequence_gap_permanently_latches() {
        let mut g = TrajectoryFieldGuard64::new(0b1111, 0, 10);
        assert!(g.step_write(10, 0b0001, true));
        assert!(!g.step_write(12, 0b0011, true)); // skipped seq 11
        assert!(g.seq_gap_latched);
        assert!(!g.is_trajectory_clean());
    }

    #[test]
    fn coupled_power_parity_and_constant_speed_overload() {
        assert!(verify_coupled_power_parity_milli(1000, 950, 100, 5, 10, 800, 1000));
        assert!(!verify_coupled_power_parity_milli(1000, 500, 100, 5, 10, 800, 1000));
        assert!(!verify_coupled_power_parity_milli(1000, 980, 100, 2, 10, 1500, 1000));
        assert!(!verify_coupled_power_parity_milli(-1, 980, 100, 2, 10, 800, 1000));
    }
}
