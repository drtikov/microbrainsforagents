//! `#![no_std]` C2 quintic minimum-jerk VLA action-chunk splicer and committed
//! Safe-Stop Braking Tail arbiter with zero heap allocation.

use crate::math::is_finite_f64;

pub const MAX_CHUNK_LEN: usize = 16;
pub const MAX_TAIL_LEN: usize = 16;

/// Quintic minimum-jerk blend kernel `alpha(s) = 10s^3 - 15s^4 + 6s^5` and its
/// first and second derivatives `(alpha, dalpha, ddalpha)` on `s in [0, 1]`.
///
/// Guarantees `alpha(0)=0, alpha(1)=1, dalpha(0)=dalpha(1)=0, ddalpha(0)=ddalpha(1)=0`.
pub fn quintic_blend_c2(s: f64) -> Option<(f64, f64, f64)> {
    if !is_finite_f64(s) || !(0.0..=1.0).contains(&s) {
        return None;
    }
    let s2 = s * s;
    let s3 = s2 * s;
    let alpha = s3 * (10.0 + s * (-15.0 + 6.0 * s));
    let one_m_s = 1.0 - s;
    let dalpha = 30.0 * s2 * one_m_s * one_m_s;
    let ddalpha = 60.0 * s * (1.0 - 3.0 * s + 2.0 * s2);
    Some((alpha, dalpha, ddalpha))
}

/// Smoothly splice 1D position/velocity from `(q_prev, dq_prev)` to `(q_new, dq_new)`.
pub fn splice_state_1d(
    q_prev: f64,
    dq_prev: f64,
    q_new: f64,
    dq_new: f64,
    s: f64,
) -> Option<(f64, f64)> {
    if !is_finite_f64(q_prev)
        || !is_finite_f64(dq_prev)
        || !is_finite_f64(q_new)
        || !is_finite_f64(dq_new)
    {
        return None;
    }
    let (alpha, _, _) = quintic_blend_c2(s)?;
    let q = q_prev + alpha * (q_new - q_prev);
    let dq = dq_prev + alpha * (dq_new - dq_prev);
    Some((q, dq))
}

/// Operating mode of the deterministic chunk + safe-stop tail arbiter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkArbiterMode {
    Idle = 0,
    ActiveChunk = 1,
    SafeStopTail = 2,
    HaltedSafeHold = 3,
}

/// Zero-heap 1D VLA action-chunk arbiter requiring a pre-verified zero-velocity braking tail.
#[derive(Debug, Clone, Copy)]
pub struct ChunkTailArbiter1D {
    pub active_q: [i32; MAX_CHUNK_LEN],
    pub active_dq: [i32; MAX_CHUNK_LEN],
    pub active_len: usize,
    pub tail_q: [i32; MAX_TAIL_LEN],
    pub tail_dq: [i32; MAX_TAIL_LEN],
    pub tail_len: usize,
    pub cursor: usize,
    pub mode: ChunkArbiterMode,
    pub hold_q_milli: i32,
}

impl ChunkTailArbiter1D {
    pub const fn new(initial_q_milli: i32) -> Self {
        Self {
            active_q: [0; MAX_CHUNK_LEN],
            active_dq: [0; MAX_CHUNK_LEN],
            active_len: 0,
            tail_q: [0; MAX_TAIL_LEN],
            tail_dq: [0; MAX_TAIL_LEN],
            tail_len: 0,
            cursor: 0,
            mode: ChunkArbiterMode::Idle,
            hold_q_milli: initial_q_milli,
        }
    }

    /// Atomically admit an active chunk only when paired with a bounded, zero-terminal-velocity tail.
    pub fn commit_chunk_with_tail(
        &mut self,
        active_q: &[i32],
        active_dq: &[i32],
        tail_q: &[i32],
        tail_dq: &[i32],
        q_limit_milli: i32,
        dq_limit_milli: i32,
    ) -> bool {
        if active_q.is_empty()
            || active_q.len() > MAX_CHUNK_LEN
            || active_q.len() != active_dq.len()
            || tail_q.is_empty()
            || tail_q.len() > MAX_TAIL_LEN
            || tail_q.len() != tail_dq.len()
            || q_limit_milli <= 0
            || dq_limit_milli <= 0
        {
            return false;
        }
        // Invariant: committed safe-stop tail MUST end at zero velocity.
        if tail_dq[tail_dq.len() - 1] != 0 {
            return false;
        }
        let mut i = 0usize;
        while i < active_q.len() {
            if active_q[i].saturating_abs() > q_limit_milli
                || active_dq[i].saturating_abs() > dq_limit_milli
            {
                return false;
            }
            i += 1;
        }
        let mut j = 0usize;
        while j < tail_q.len() {
            if tail_q[j].saturating_abs() > q_limit_milli
                || tail_dq[j].saturating_abs() > dq_limit_milli
            {
                return false;
            }
            j += 1;
        }
        i = 0;
        while i < active_q.len() {
            self.active_q[i] = active_q[i];
            self.active_dq[i] = active_dq[i];
            i += 1;
        }
        j = 0;
        while j < tail_q.len() {
            self.tail_q[j] = tail_q[j];
            self.tail_dq[j] = tail_dq[j];
            j += 1;
        }
        self.active_len = active_q.len();
        self.tail_len = tail_q.len();
        self.cursor = 0;
        self.mode = ChunkArbiterMode::ActiveChunk;
        self.hold_q_milli = tail_q[tail_q.len() - 1];
        true
    }

    /// Execute one deterministic servo tick, switching onto the committed tail on dropout or expiry.
    pub fn step_tick(&mut self, planner_alive: bool) -> (i32, i32, ChunkArbiterMode) {
        match self.mode {
            ChunkArbiterMode::ActiveChunk => {
                if planner_alive && self.cursor < self.active_len {
                    let q = self.active_q[self.cursor];
                    let dq = self.active_dq[self.cursor];
                    self.cursor += 1;
                    (q, dq, ChunkArbiterMode::ActiveChunk)
                } else {
                    self.mode = ChunkArbiterMode::SafeStopTail;
                    self.cursor = 0;
                    if self.tail_len > 0 {
                        let q = self.tail_q[0];
                        let dq = self.tail_dq[0];
                        self.cursor = 1;
                        if self.cursor >= self.tail_len {
                            self.mode = ChunkArbiterMode::HaltedSafeHold;
                        }
                        (q, dq, ChunkArbiterMode::SafeStopTail)
                    } else {
                        self.mode = ChunkArbiterMode::HaltedSafeHold;
                        (self.hold_q_milli, 0, ChunkArbiterMode::HaltedSafeHold)
                    }
                }
            }
            ChunkArbiterMode::SafeStopTail => {
                if self.cursor < self.tail_len {
                    let q = self.tail_q[self.cursor];
                    let dq = self.tail_dq[self.cursor];
                    self.cursor += 1;
                    if self.cursor >= self.tail_len {
                        self.mode = ChunkArbiterMode::HaltedSafeHold;
                    }
                    (q, dq, ChunkArbiterMode::SafeStopTail)
                } else {
                    self.mode = ChunkArbiterMode::HaltedSafeHold;
                    (self.hold_q_milli, 0, ChunkArbiterMode::HaltedSafeHold)
                }
            }
            ChunkArbiterMode::Idle => (self.hold_q_milli, 0, ChunkArbiterMode::Idle),
            ChunkArbiterMode::HaltedSafeHold => {
                (self.hold_q_milli, 0, ChunkArbiterMode::HaltedSafeHold)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quintic_blend_endpoints_and_rejection() {
        assert_eq!(quintic_blend_c2(0.0), Some((0.0, 0.0, 0.0)));
        assert_eq!(quintic_blend_c2(1.0), Some((1.0, 0.0, 0.0)));
        let (mid_a, mid_da, mid_dda) = quintic_blend_c2(0.5).unwrap();
        assert!((mid_a - 0.5).abs() < 1e-12);
        assert!(mid_da > 0.0);
        assert!(mid_dda.abs() < 1e-12);
        assert!(quintic_blend_c2(-0.01).is_none());
        assert!(quintic_blend_c2(1.01).is_none());
        assert!(quintic_blend_c2(f64::NAN).is_none());
    }

    #[test]
    fn arbiter_rejects_nonzero_tail_and_halts_on_dropout() {
        let mut arb = ChunkTailArbiter1D::new(0);
        // Non-zero terminal velocity in tail must fail closed.
        assert!(!arb.commit_chunk_with_tail(&[100, 200], &[100, 100], &[250, 260], &[50, 10], 1000, 500));
        // Bound violation in tail must fail closed.
        assert!(!arb.commit_chunk_with_tail(&[100], &[100], &[1200], &[0], 1000, 500));
        // Valid chunk + braking tail.
        assert!(arb.commit_chunk_with_tail(
            &[100, 200, 300],
            &[200, 200, 200],
            &[350, 380],
            &[100, 0],
            1000,
            500,
        ));
        assert_eq!(arb.step_tick(true), (100, 200, ChunkArbiterMode::ActiveChunk));
        // Planner hangs mid-swing -> immediate switch to SafeStopTail.
        assert_eq!(arb.step_tick(false), (350, 100, ChunkArbiterMode::SafeStopTail));
        assert_eq!(arb.step_tick(false), (380, 0, ChunkArbiterMode::SafeStopTail));
        assert_eq!(arb.step_tick(false), (380, 0, ChunkArbiterMode::HaltedSafeHold));
    }
}
