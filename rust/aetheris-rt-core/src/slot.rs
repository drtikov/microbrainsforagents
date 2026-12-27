//! In-process publication only. ASMB has a separate, externally synchronized wire layout.
use super::slot_atomic::{AtomicU64, AtomicU8, Ordering::SeqCst};

pub struct AtomicSeqlockSlot<const N: usize> {
    seq: AtomicU64,
    data: [AtomicU8; N],
}

impl<const N: usize> AtomicSeqlockSlot<N> {
    #[cfg(not(loom))]
    pub const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            data: [const { AtomicU8::new(0) }; N],
        }
    }

    #[cfg(loom)]
    pub fn new() -> Self {
        Self::with_initial([0; N])
    }

    pub fn with_initial(initial: [u8; N]) -> Self {
        Self {
            seq: AtomicU64::new(0),
            data: initial.map(AtomicU8::new),
        }
    }

    pub fn current_seq(&self) -> u64 {
        self.seq.load(SeqCst)
    }

    /// Single writer convenience API. Zero signals contention or exhausted sequence.
    pub fn write(&self, payload: &[u8; N]) -> u64 {
        self.write_slice(payload).unwrap_or(0)
    }

    /// Reserve exclusively. Never reuse a sequence, even across wrap.
    pub fn write_slice(&self, payload: &[u8]) -> Option<u64> {
        if payload.len() != N {
            return None;
        }
        let old = self.current_seq();
        let next = old.checked_add(2)?;
        if old & 1 != 0 {
            return None;
        }
        self.seq
            .compare_exchange(old, old + 1, SeqCst, SeqCst)
            .ok()?;
        for (dst, src) in self.data.iter().zip(payload) {
            dst.store(*src, SeqCst);
        }
        self.seq.store(next, SeqCst);
        Some(next)
    }

    /// In the sequentially consistent order, equal even samples exclude every
    /// overlapping publication. Failed attempts never modify the caller's buffer.
    pub fn read(&self, out: &mut [u8; N], max_retries: usize) -> Option<u64> {
        for _ in 0..max_retries.max(1) {
            let seq = self.current_seq();
            if seq & 1 != 0 {
                continue;
            }
            let mut tmp = [0; N];
            for (dst, src) in tmp.iter_mut().zip(&self.data) {
                *dst = src.load(SeqCst);
            }
            if self.current_seq() == seq {
                *out = tmp;
                return Some(seq);
            }
        }
        None
    }

    pub fn read_copy(&self, retries: usize) -> Option<(u64, [u8; N])> {
        let mut out = [0; N];
        Some((self.read(&mut out, retries)?, out))
    }

    #[cfg(test)]
    pub(crate) fn set_test_seq(&self, seq: u64) {
        self.seq.store(seq, SeqCst);
    }
}

impl<const N: usize> Default for AtomicSeqlockSlot<N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(test, not(loom)))]
#[test]
fn refusal_preserves_output() {
    let slot = AtomicSeqlockSlot::with_initial([1, 2]);
    let mut out = [9, 9];
    slot.set_test_seq(1);
    assert_eq!(slot.read(&mut out, 0), None);
    assert_eq!(out, [9, 9]);
    assert_eq!(slot.write_slice(&[0, 0]), None);
    slot.set_test_seq(u64::MAX - 1);
    assert_eq!(slot.write_slice(&[3, 4]), None);
    assert_eq!(slot.read_copy(0), Some((u64::MAX - 1, [1, 2])));
}
