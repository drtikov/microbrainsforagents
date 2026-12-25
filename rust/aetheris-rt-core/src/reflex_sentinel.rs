//! Zero-heap `#![no_std]` Turing-bounded reflex sentinel tape evaluator (`v0.32`).
//!
//! Executes fixed-capacity priority-ordered sentinel nodes in Q16.16 fixed-point
//! arithmetic with saturating ops, guarded division, deterministic op-gas ceiling,
//! strict priority dominance (`TIER_0` dominates lower tiers), and Schmitt
//! dwell/cooldown hysteresis.

pub const MAX_REFLEX_NODES: usize = 32;
pub const MAX_REFLEX_INSTR: usize = 128;
pub const MAX_OBS_SLOTS: usize = 16;
pub const MAX_STACK: usize = 16;
pub const Q16_ONE: i32 = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SentinelOpcode {
    Nop = 0,
    PushConst = 1,
    LoadObs = 2,
    Add = 3,
    Sub = 4,
    MulQ16 = 5,
    DivQ16 = 6,
    Abs = 7,
    CmpGt = 8,
    CmpLt = 9,
    CmpGe = 10,
    CmpLe = 11,
    And = 12,
    Or = 13,
    Not = 14,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SentinelInstr {
    pub op: SentinelOpcode,
    pub imm: i32,
}

impl SentinelInstr {
    pub const fn nop() -> Self {
        Self {
            op: SentinelOpcode::Nop,
            imm: 0,
        }
    }
}

/// Evaluate a bounded linear instruction tape returning `Some(top_of_stack)` or `None` on fault.
pub fn eval_reflex_tape(
    instrs: &[SentinelInstr],
    obs: &[i32; MAX_OBS_SLOTS],
    max_ops: usize,
) -> Option<i32> {
    let limit = if max_ops > MAX_REFLEX_INSTR {
        MAX_REFLEX_INSTR
    } else {
        max_ops
    };
    if instrs.len() > limit {
        return None;
    }

    let mut stack = [0i32; MAX_STACK];
    let mut sp: usize = 0;
    let mut pc: usize = 0;
    while pc < instrs.len() {
        let ins = instrs[pc];
        match ins.op {
            SentinelOpcode::Nop => {}
            SentinelOpcode::PushConst => {
                if sp >= MAX_STACK {
                    return None;
                }
                stack[sp] = ins.imm;
                sp += 1;
            }
            SentinelOpcode::LoadObs => {
                if sp >= MAX_STACK {
                    return None;
                }
                let idx = if ins.imm < 0 {
                    return None;
                } else {
                    ins.imm as usize
                };
                if idx >= MAX_OBS_SLOTS {
                    return None;
                }
                stack[sp] = obs[idx];
                sp += 1;
            }
            SentinelOpcode::Add => {
                if sp < 2 {
                    return None;
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                stack[sp - 2] = a.saturating_add(b);
                sp -= 1;
            }
            SentinelOpcode::Sub => {
                if sp < 2 {
                    return None;
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                stack[sp - 2] = a.saturating_sub(b);
                sp -= 1;
            }
            SentinelOpcode::MulQ16 => {
                if sp < 2 {
                    return None;
                }
                let b = stack[sp - 1] as i64;
                let a = stack[sp - 2] as i64;
                let scaled = (a.saturating_mul(b)) >> 16;
                stack[sp - 2] = scaled.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                sp -= 1;
            }
            SentinelOpcode::DivQ16 => {
                if sp < 2 {
                    return None;
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2] as i64;
                if b == 0 {
                    return None;
                }
                let scaled = (a << 16) / (b as i64);
                stack[sp - 2] = scaled.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                sp -= 1;
            }
            SentinelOpcode::Abs => {
                if sp < 1 {
                    return None;
                }
                stack[sp - 1] = stack[sp - 1].saturating_abs();
            }
            SentinelOpcode::CmpGt => {
                if sp < 2 {
                    return None;
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                stack[sp - 2] = if a > b { 1 } else { 0 };
                sp -= 1;
            }
            SentinelOpcode::CmpLt => {
                if sp < 2 {
                    return None;
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                stack[sp - 2] = if a < b { 1 } else { 0 };
                sp -= 1;
            }
            SentinelOpcode::CmpGe => {
                if sp < 2 {
                    return None;
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                stack[sp - 2] = if a >= b { 1 } else { 0 };
                sp -= 1;
            }
            SentinelOpcode::CmpLe => {
                if sp < 2 {
                    return None;
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                stack[sp - 2] = if a <= b { 1 } else { 0 };
                sp -= 1;
            }
            SentinelOpcode::And => {
                if sp < 2 {
                    return None;
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                stack[sp - 2] = if a != 0 && b != 0 { 1 } else { 0 };
                sp -= 1;
            }
            SentinelOpcode::Or => {
                if sp < 2 {
                    return None;
                }
                let b = stack[sp - 1];
                let a = stack[sp - 2];
                stack[sp - 2] = if a != 0 || b != 0 { 1 } else { 0 };
                sp -= 1;
            }
            SentinelOpcode::Not => {
                if sp < 1 {
                    return None;
                }
                stack[sp - 1] = if stack[sp - 1] == 0 { 1 } else { 0 };
            }
        }
        pc += 1;
    }

    if sp == 0 {
        return None;
    }
    Some(stack[sp - 1])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SentinelNodeState {
    pub priority: u8, // 0 = TIER_0_CRITICAL_PERIL (highest), 3 = lowest
    pub min_dwell_ticks: u16,
    pub cooldown_ticks: u16,
    pub active: bool,
    pub dwell_remaining: u16,
    pub cooldown_remaining: u16,
}

impl SentinelNodeState {
    pub const fn new(priority: u8, min_dwell_ticks: u16, cooldown_ticks: u16) -> Self {
        let dwell = if min_dwell_ticks == 0 {
            1
        } else {
            min_dwell_ticks
        };
        Self {
            priority,
            min_dwell_ticks: dwell,
            cooldown_ticks,
            active: false,
            dwell_remaining: 0,
            cooldown_remaining: 0,
        }
    }

    /// Advance node hysteresis state given raw boolean trigger `triggered`.
    pub fn step(&mut self, triggered: bool) -> bool {
        if self.active {
            if self.dwell_remaining > 0 {
                self.dwell_remaining -= 1;
            } else if !triggered {
                self.active = false;
                self.cooldown_remaining = self.cooldown_ticks;
            }
        } else if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
        } else if triggered {
            self.active = true;
            self.dwell_remaining = self.min_dwell_ticks.saturating_sub(1);
        }
        self.active
    }
}

/// Arbitrate priority dominance across sentinel nodes: lowest `priority` integer wins.
pub fn arbitrate_sentinel_winner(states: &[(SentinelNodeState, bool)]) -> Option<usize> {
    let mut best_idx: Option<usize> = None;
    let mut best_prio: u8 = u8::MAX;
    let mut i = 0usize;
    while i < states.len() {
        let (st, is_active) = states[i];
        if is_active && st.priority < best_prio {
            best_prio = st.priority;
            best_idx = Some(i);
        }
        i += 1;
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eval_reflex_tape_force_threshold_and_div_zero_fault() {
        let mut obs = [0i32; MAX_OBS_SLOTS];
        obs[0] = 20 * Q16_ONE;
        let tape = [
            SentinelInstr {
                op: SentinelOpcode::LoadObs,
                imm: 0,
            },
            SentinelInstr {
                op: SentinelOpcode::PushConst,
                imm: 15 * Q16_ONE,
            },
            SentinelInstr {
                op: SentinelOpcode::CmpGt,
                imm: 0,
            },
        ];
        assert_eq!(eval_reflex_tape(&tape, &obs, 16), Some(1));
        obs[0] = 10 * Q16_ONE;
        assert_eq!(eval_reflex_tape(&tape, &obs, 16), Some(0));

        // Division by zero fails cleanly without panic
        let div0 = [
            SentinelInstr {
                op: SentinelOpcode::PushConst,
                imm: Q16_ONE,
            },
            SentinelInstr {
                op: SentinelOpcode::PushConst,
                imm: 0,
            },
            SentinelInstr {
                op: SentinelOpcode::DivQ16,
                imm: 0,
            },
        ];
        assert_eq!(eval_reflex_tape(&div0, &obs, 16), None);
    }

    #[test]
    fn test_sentinel_hysteresis_dwell_and_priority_dominance() {
        let mut n = SentinelNodeState::new(0, 3, 2);
        assert!(n.step(true));
        assert_eq!(n.dwell_remaining, 2);
        assert!(n.step(false)); // held by dwell
        assert!(n.step(false)); // held by dwell
        assert!(!n.step(false)); // released after dwell
        assert!(!n.step(true)); // cooldown blocks re-trigger

        let t0 = SentinelNodeState::new(0, 1, 0);
        let t2 = SentinelNodeState::new(2, 1, 0);
        assert_eq!(arbitrate_sentinel_winner(&[(t2, true), (t0, true)]), Some(1));
    }
}
