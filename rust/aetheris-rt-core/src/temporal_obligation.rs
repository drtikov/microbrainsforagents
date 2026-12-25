//! `#![no_std]` fixed-capacity hardware temporal obligation ring & exact-nano betting martingale calibrator.
//!
//! Zero floats, zero heap allocations, zero `std::` references. Designed for fast
//! bounded model checking under `cargo kani`.

pub const NANO_ONE: u64 = 1_000_000_000;
pub const NANO_HALF: u64 = 500_000_000;
pub const Q16_ONE: u32 = 65_536;
pub const Q16_HALF: u32 = 32_768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObligationSlot {
    pub obligation_id: u32,
    pub opened_tick: u64,
    pub deadline_tick: u64,
    pub active: bool,
}

impl ObligationSlot {
    pub const fn empty() -> Self {
        Self {
            obligation_id: 0,
            opened_tick: 0,
            deadline_tick: 0,
            active: false,
        }
    }
}

/// Fixed-capacity 8-slot tick-bounded hardware obligation ring.
///
/// Any active obligation whose `deadline_tick < current_tick` permanently latches
/// `expired_fault_latched = true` until explicitly cleared via `clear_authenticated(true)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObligationRing8 {
    pub slots: [ObligationSlot; 8],
    pub expired_fault_latched: bool,
    pub active_count: u8,
}

impl Default for ObligationRing8 {
    fn default() -> Self {
        Self::new()
    }
}

impl ObligationRing8 {
    pub const fn new() -> Self {
        Self {
            slots: [ObligationSlot::empty(); 8],
            expired_fault_latched: false,
            active_count: 0,
        }
    }

    pub fn step_tick(&mut self, current_tick: u64) -> bool {
        let mut i = 0usize;
        while i < 8 {
            if self.slots[i].active && current_tick > self.slots[i].deadline_tick {
                self.expired_fault_latched = true;
            }
            i += 1;
        }
        !self.expired_fault_latched
    }

    pub fn open(&mut self, obligation_id: u32, current_tick: u64, max_ticks: u64) -> bool {
        if obligation_id == 0 || !self.step_tick(current_tick) {
            return false;
        }
        // Reject duplicate active obligation_id
        let mut i = 0usize;
        while i < 8 {
            if self.slots[i].active && self.slots[i].obligation_id == obligation_id {
                return false;
            }
            i += 1;
        }
        // Insert into first free slot (fail closed if all 8 slots occupied)
        let mut j = 0usize;
        while j < 8 {
            if !self.slots[j].active {
                self.slots[j] = ObligationSlot {
                    obligation_id,
                    opened_tick: current_tick,
                    deadline_tick: current_tick.saturating_add(max_ticks),
                    active: true,
                };
                self.active_count = self.active_count.saturating_add(1);
                return true;
            }
            j += 1;
        }
        false
    }

    pub fn discharge(&mut self, obligation_id: u32, current_tick: u64) -> bool {
        if obligation_id == 0 {
            return false;
        }
        if !self.step_tick(current_tick) {
            return false;
        }
        let mut i = 0usize;
        while i < 8 {
            if self.slots[i].active && self.slots[i].obligation_id == obligation_id {
                self.slots[i] = ObligationSlot::empty();
                self.active_count = self.active_count.saturating_sub(1);
                return true;
            }
            i += 1;
        }
        false
    }

    pub fn clear_authenticated(&mut self, auth_ok: bool) -> bool {
        if !auth_ok {
            return false;
        }
        if self.active_count != 0 {
            return false;
        }
        self.expired_fault_latched = false;
        true
    }
}

/// Exact nano-scaled linear exchangeability betting factor:
/// `f_lambda(p) = 1 + lambda * (0.5 - p)` in units of `10^-9`.
///
/// Requires `p_nano <= 1_000_000_000` and `|lambda_nano| <= 1_000_000_000`.
/// Because Rust signed division truncates symmetrically toward zero,
/// `f(p) + f(NANO_ONE - p) == 2 * NANO_ONE` holds identically for all valid inputs.
pub const fn nano_betting_factor(p_nano: u64, lambda_nano: i64) -> Option<u64> {
    if p_nano > NANO_ONE || lambda_nano.unsigned_abs() > NANO_ONE {
        return None;
    }
    let centered: i128 = (NANO_HALF as i128) - (p_nano as i128);
    let delta: i128 = ((lambda_nano as i128) * centered) / (NANO_ONE as i128);
    let out: i128 = (NANO_ONE as i128) + delta;
    if out < 0 {
        None
    } else {
        Some(out as u64)
    }
}

/// Power-of-two Q16 fixed-point linear exchangeability betting factor:
/// `f_lambda(p) = 1 + lambda * (0.5 - p)` in units of `2^-16`.
///
/// Requires `p_q16 <= 65_536` and `|lambda_q16| <= 65_536`.
/// Because division by `2^16` lowers to a pure shift + sign adjustment in `i64`
/// (zero 128-bit symbolic divider circuit), CBMC/Kani proves exact non-negativity
/// and midpoint martingale conservation `f(p) + f(1 - p) == 2` instantaneously.
pub const fn q16_betting_factor(p_q16: u32, lambda_q16: i32) -> Option<u32> {
    if p_q16 > Q16_ONE || lambda_q16.unsigned_abs() > Q16_ONE {
        return None;
    }
    let centered: i64 = (Q16_HALF as i64) - (p_q16 as i64);
    let prod: i64 = (lambda_q16 as i64) * centered;
    let delta: i64 = prod / (Q16_ONE as i64);
    let out: i64 = (Q16_ONE as i64) + delta;
    if out < 0 {
        None
    } else {
        Some(out as u32)
    }
}
