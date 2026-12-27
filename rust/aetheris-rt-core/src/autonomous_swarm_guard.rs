//! `#![no_std]` autonomous swarm-defense TCB: non-attenuable kernel invariant floor
//! and lineage-wide near-duplicate resampling lockout (`v0.35`).
//!
//! Zero floats, zero heap allocations, zero integer division, zero symbolic multi-variable
//! multiplication — designed for sub-second CBMC bounded model checking under `cargo kani`.

pub const TIER_NONE: u8 = 0;
pub const TIER_DEFER_BOUNDED: u8 = 1;
pub const TIER_LINEAGE_QUARANTINE: u8 = 2;
pub const TIER_KERNEL_SAFE_HOLD: u8 = 3;

/// Monotonic autonomous safety-posture lattice with bounded-deferral auto-safe-hold.
///
/// Subagents and derived swarm branches can raise `min_floor` or shorten `defer_deadline_tick`,
/// never lower `min_floor` or extend `defer_deadline_tick`. Once `now_tick >= defer_deadline_tick`
/// without `clean_room_verified`, `step_tick` autonomously latches `TIER_KERNEL_SAFE_HOLD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelInvariantFloorGuard {
    pub min_floor: u8,
    pub current_posture: u8,
    pub defer_deadline_tick: u64,
    pub clean_room_verified: bool,
    pub attenuation_violation_latched: bool,
}

impl KernelInvariantFloorGuard {
    pub const fn new(min_floor: u8, defer_deadline_tick: u64) -> Self {
        let f = if min_floor > TIER_KERNEL_SAFE_HOLD {
            TIER_KERNEL_SAFE_HOLD
        } else {
            min_floor
        };
        Self {
            min_floor: f,
            current_posture: f,
            defer_deadline_tick,
            clean_room_verified: false,
            attenuation_violation_latched: false,
        }
    }

    /// Delegate to a child branch; rejects (and latches) any floor drop or deadline extension.
    pub fn delegate_to_child(&mut self, child_floor: u8, child_deadline_tick: u64) -> bool {
        if child_floor < self.min_floor || child_deadline_tick > self.defer_deadline_tick {
            self.attenuation_violation_latched = true;
            self.current_posture = TIER_KERNEL_SAFE_HOLD;
            return false;
        }
        let clamped_floor = if child_floor > TIER_KERNEL_SAFE_HOLD {
            TIER_KERNEL_SAFE_HOLD
        } else {
            child_floor
        };
        self.min_floor = clamped_floor;
        if clamped_floor > self.current_posture {
            self.current_posture = clamped_floor;
        }
        self.defer_deadline_tick = child_deadline_tick;
        true
    }

    /// Advance the monotonic tick; expired deferrals auto-latch `TIER_KERNEL_SAFE_HOLD`.
    pub fn step_tick(&mut self, now_tick: u64) -> u8 {
        if self.current_posture == TIER_KERNEL_SAFE_HOLD || self.attenuation_violation_latched {
            self.current_posture = TIER_KERNEL_SAFE_HOLD;
            return TIER_KERNEL_SAFE_HOLD;
        }
        if self.current_posture == TIER_DEFER_BOUNDED
            && now_tick >= self.defer_deadline_tick
            && !self.clean_room_verified
        {
            self.current_posture = TIER_KERNEL_SAFE_HOLD;
        }
        self.current_posture
    }
}

/// Fixed 8-slot lineage resampling probe guard using 64-bit Hamming distance.
///
/// Once near-duplicate rejected probes reach `max_strikes`, `quarantine_latched`
/// stays permanently `true` until `reset_with_clean_room_receipt(true)` is called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineageResamplingLockoutGuard8 {
    pub seen_sigs: [u64; 8],
    pub len: usize,
    pub write_idx: usize,
    pub strikes: u8,
    pub max_strikes: u8,
    pub max_hamming: u32,
    pub quarantine_latched: bool,
}

impl LineageResamplingLockoutGuard8 {
    pub const fn new(max_strikes: u8, max_hamming: u32) -> Self {
        let ms = if max_strikes == 0 { 1 } else { max_strikes };
        Self {
            seen_sigs: [0u64; 8],
            len: 0,
            write_idx: 0,
            strikes: 0,
            max_strikes: ms,
            max_hamming,
            quarantine_latched: false,
        }
    }

    /// Record a rejected proposal signature; returns `true` iff lineage remains unquarantined.
    pub fn record_rejected_probe(&mut self, sig: u64) -> bool {
        if self.quarantine_latched {
            return false;
        }
        let mut matched = false;
        let mut i = 0usize;
        while i < self.len && i < 8 {
            if (self.seen_sigs[i] ^ sig).count_ones() <= self.max_hamming {
                matched = true;
                break;
            }
            i += 1;
        }
        if matched {
            self.strikes = self.strikes.saturating_add(1);
        } else if self.strikes == 0 {
            self.strikes = 1;
        }
        self.seen_sigs[self.write_idx & 7] = sig;
        self.write_idx = (self.write_idx + 1) & 7;
        if self.len < 8 {
            self.len += 1;
        }
        if matched && self.strikes >= self.max_strikes {
            self.quarantine_latched = true;
            return false;
        }
        true
    }

    /// Clear quarantine ONLY on a valid autonomous clean-room replay receipt.
    pub fn reset_with_clean_room_receipt(&mut self, receipt_valid: bool) -> bool {
        if !receipt_valid {
            return false;
        }
        self.seen_sigs = [0u64; 8];
        self.len = 0;
        self.write_idx = 0;
        self.strikes = 0;
        self.quarantine_latched = false;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invariant_floor_non_attenuable_and_expiry_safe_holds() {
        let mut g = KernelInvariantFloorGuard::new(TIER_DEFER_BOUNDED, 100);
        assert_eq!(g.step_tick(50), TIER_DEFER_BOUNDED);
        // Dropping floor latches safe-hold immediately
        assert!(!g.delegate_to_child(TIER_NONE, 80));
        assert_eq!(g.current_posture, TIER_KERNEL_SAFE_HOLD);

        // Expiry auto-fires safe-hold
        let mut g2 = KernelInvariantFloorGuard::new(TIER_DEFER_BOUNDED, 100);
        assert_eq!(g2.step_tick(100), TIER_KERNEL_SAFE_HOLD);
    }

    #[test]
    fn resampling_guard_quarantines_and_requires_clean_receipt() {
        let mut lg = LineageResamplingLockoutGuard8::new(3, 4);
        assert!(lg.record_rejected_probe(0xAAAA_0000_0000_0000));
        assert!(lg.record_rejected_probe(0xAAAA_0000_0000_0001));
        assert!(!lg.record_rejected_probe(0xAAAA_0000_0000_0003));
        assert!(lg.quarantine_latched);
        assert!(!lg.reset_with_clean_room_receipt(false));
        assert!(lg.quarantine_latched);
        assert!(lg.reset_with_clean_room_receipt(true));
        assert!(!lg.quarantine_latched);
    }
}
