//! Lock-free Seqlock primitives and ASMB shared-memory framing in pure `#![no_std]` `core`.

use core::cell::UnsafeCell;
use core::hint::spin_loop;
use core::mem::align_of;
use core::ptr::copy_nonoverlapping;
use core::sync::atomic::{fence, AtomicU64, Ordering};

use crate::math::is_finite_f64;

pub const ASMB_MAGIC: [u8; 4] = *b"ASMB";
pub const ASMB_VERSION: u32 = 1;
pub const ASMB_HEADER_SIZE: usize = 32;
pub const ASMB_SLOT_PREFIX_SIZE: usize = 48;
pub const ASMB_MAX_STATE_DIM: usize = 64;
pub const ASMB_MAX_CONTROL_DIM: usize = 64;

/// Lock-free single-writer, multi-reader Seqlock slot over a fixed-size `[u8; N]` payload.
#[repr(C)]
pub struct AtomicSeqlockSlot<const N: usize> {
    pub seq: AtomicU64,
    data: UnsafeCell<[u8; N]>,
}

// SAFETY: `seq` is atomic and `data` is synchronized by the odd/even Seqlock protocol
// under single-writer discipline (`fetch_add(1, Release)` -> copy -> `fence(Release)` ->
// `fetch_add(1, Release)`), while readers verify `s1 == s2 && (s1 & 1) == 0`.
unsafe impl<const N: usize> Sync for AtomicSeqlockSlot<N> {}

impl<const N: usize> AtomicSeqlockSlot<N> {
    /// Creates a zero-initialized Seqlock slot starting at sequence `0` (even).
    pub const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            data: UnsafeCell::new([0u8; N]),
        }
    }

    /// Creates a Seqlock slot initialized with `initial` at sequence `0` (even).
    pub const fn with_initial(initial: [u8; N]) -> Self {
        Self {
            seq: AtomicU64::new(0),
            data: UnsafeCell::new(initial),
        }
    }

    /// Returns the current sequence counter using `Acquire` ordering.
    #[inline]
    pub fn current_seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    /// Writes `payload` under single-writer discipline, returning the resulting even `seq`.
    pub fn write(&self, payload: &[u8; N]) -> u64 {
        self.seq.fetch_add(1, Ordering::Release);
        fence(Ordering::Release);
        // SAFETY: Single-writer discipline guarantees exclusive mutation while `seq` is odd.
        unsafe {
            let dst = (*self.data.get()).as_mut_ptr();
            copy_nonoverlapping(payload.as_ptr(), dst, N);
        }
        fence(Ordering::Release);
        let prev_odd = self.seq.fetch_add(1, Ordering::Release);
        prev_odd.wrapping_add(1)
    }

    /// Writes a runtime slice of length `N`, returning `None` if `payload.len() != N`.
    pub fn write_slice(&self, payload: &[u8]) -> Option<u64> {
        if payload.len() != N {
            return None;
        }
        self.seq.fetch_add(1, Ordering::Release);
        fence(Ordering::Release);
        // SAFETY: `payload.len() == N` is verified above and single-writer discipline holds.
        unsafe {
            let dst = (*self.data.get()).as_mut_ptr();
            copy_nonoverlapping(payload.as_ptr(), dst, N);
        }
        fence(Ordering::Release);
        let prev_odd = self.seq.fetch_add(1, Ordering::Release);
        Some(prev_odd.wrapping_add(1))
    }

    /// Reads a consistent snapshot into `out` in a bounded retry loop.
    ///
    /// Returns `Some(seq)` when `s1 == s2 && (s1 & 1) == 0`, or `None` if `max_retries`
    /// is exhausted.
    pub fn read(&self, out: &mut [u8; N], max_retries: usize) -> Option<u64> {
        let limit = if max_retries == 0 { 1 } else { max_retries };
        let mut attempt = 0usize;
        while attempt < limit {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                spin_loop();
                attempt += 1;
                continue;
            }
            // SAFETY: Data races are detected post-copy via `s1 == s2 && (s1 & 1) == 0`
            // across `Acquire` loads and an `Acquire` fence.
            unsafe {
                let src = (*self.data.get()).as_ptr();
                copy_nonoverlapping(src, out.as_mut_ptr(), N);
            }
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 && (s1 & 1) == 0 {
                return Some(s1);
            }
            spin_loop();
            attempt += 1;
        }
        None
    }

    /// Reads and returns a consistent `(seq, [u8; N])` snapshot.
    pub fn read_copy(&self, max_retries: usize) -> Option<(u64, [u8; N])> {
        let mut buf = [0u8; N];
        let seq = self.read(&mut buf, max_retries)?;
        Some((seq, buf))
    }
}

impl<const N: usize> Default for AtomicSeqlockSlot<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Decoded ASMB ring-buffer header (`32` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsmbHeader {
    pub version: u32,
    pub state_dim: u32,
    pub control_dim: u32,
    pub capacity: u32,
    pub head_index: u64,
}

/// Decoded ASMB sensorimotor slot frame with fixed-capacity stack storage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsmbFrame {
    pub seq: u64,
    pub frame_index: u64,
    pub timestamp_ns: u64,
    pub min_barrier_slack: f64,
    pub tank_energy: f64,
    pub watchdog_scale: f64,
    pub state_dim: usize,
    pub control_dim: usize,
    pub state: [f64; ASMB_MAX_STATE_DIM],
    pub u_nominal: [f64; ASMB_MAX_CONTROL_DIM],
    pub u_filtered: [f64; ASMB_MAX_CONTROL_DIM],
}

/// Returns the exact byte size of one ASMB slot: `48 + (state_dim + 2 * control_dim) * 8`.
#[inline]
pub fn asmb_slot_size(state_dim: usize, control_dim: usize) -> Option<usize> {
    if state_dim == 0
        || control_dim == 0
        || state_dim > ASMB_MAX_STATE_DIM
        || control_dim > ASMB_MAX_CONTROL_DIM
    {
        return None;
    }
    let vec_elems = state_dim.checked_add(control_dim.checked_mul(2)?)?;
    let vec_bytes = vec_elems.checked_mul(8)?;
    ASMB_SLOT_PREFIX_SIZE.checked_add(vec_bytes)
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    if end > buf.len() {
        return None;
    }
    Some(u32::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
    ]))
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    if end > buf.len() {
        return None;
    }
    Some(u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ]))
}

#[inline]
fn read_f64_le(buf: &[u8], off: usize) -> Option<f64> {
    Some(f64::from_bits(read_u64_le(buf, off)?))
}

#[inline]
fn write_u32_le(buf: &mut [u8], off: usize, val: u32) {
    let bytes = val.to_le_bytes();
    buf[off..off + 4].copy_from_slice(&bytes);
}

#[inline]
fn write_u64_le(buf: &mut [u8], off: usize, val: u64) {
    let bytes = val.to_le_bytes();
    buf[off..off + 8].copy_from_slice(&bytes);
}

#[inline]
fn write_f64_le(buf: &mut [u8], off: usize, val: f64) {
    write_u64_le(buf, off, val.to_bits());
}

#[inline]
fn atomic_u64_at(buf: &[u8], byte_off: usize) -> Option<&AtomicU64> {
    let align = align_of::<AtomicU64>();
    let end = byte_off.checked_add(8)?;
    if end > buf.len() || (byte_off % align) != 0 {
        return None;
    }
    let ptr = buf.as_ptr();
    if (ptr as usize % align) != 0 {
        return None;
    }
    // SAFETY: `ptr` is aligned to `align_of::<AtomicU64>()`, `byte_off` is a multiple
    // of `align`, and `byte_off + 8 <= buf.len()`.
    Some(unsafe { &*(ptr.add(byte_off) as *const AtomicU64) })
}

/// Initializes an ASMB shared-memory ring buffer header and zeroes the slot region.
pub fn init_asmb_header(
    shm_buf: &mut [u8],
    state_dim: u32,
    control_dim: u32,
    capacity: u32,
) -> bool {
    if capacity == 0 {
        return false;
    }
    let Some(slot_size) = asmb_slot_size(state_dim as usize, control_dim as usize) else {
        return false;
    };
    let Some(slots_bytes) = (capacity as usize).checked_mul(slot_size) else {
        return false;
    };
    let Some(total_bytes) = ASMB_HEADER_SIZE.checked_add(slots_bytes) else {
        return false;
    };
    if shm_buf.len() < total_bytes {
        return false;
    }
    let mut i = 0usize;
    while i < total_bytes {
        shm_buf[i] = 0;
        i += 1;
    }
    shm_buf[0..4].copy_from_slice(&ASMB_MAGIC);
    write_u32_le(shm_buf, 4, ASMB_VERSION);
    write_u32_le(shm_buf, 8, state_dim);
    write_u32_le(shm_buf, 12, control_dim);
    write_u32_le(shm_buf, 16, capacity);
    write_u32_le(shm_buf, 20, 0);
    write_u64_le(shm_buf, 24, 0);
    true
}

/// Parses and validates an ASMB header from `buf`.
pub fn parse_asmb_header(buf: &[u8]) -> Option<AsmbHeader> {
    if buf.len() < ASMB_HEADER_SIZE || buf[0..4] != ASMB_MAGIC {
        return None;
    }
    let version = read_u32_le(buf, 4)?;
    let state_dim = read_u32_le(buf, 8)?;
    let control_dim = read_u32_le(buf, 12)?;
    let capacity = read_u32_le(buf, 16)?;
    let head_index = read_u64_le(buf, 24)?;
    if version != ASMB_VERSION || capacity == 0 {
        return None;
    }
    let slot_size = asmb_slot_size(state_dim as usize, control_dim as usize)?;
    let needed = ASMB_HEADER_SIZE.checked_add((capacity as usize).checked_mul(slot_size)?)?;
    if buf.len() < needed {
        return None;
    }
    Some(AsmbHeader {
        version,
        state_dim,
        control_dim,
        capacity,
        head_index,
    })
}

fn validate_finite_slice(vals: &[f64]) -> bool {
    let mut i = 0usize;
    while i < vals.len() {
        if !is_finite_f64(vals[i]) {
            return false;
        }
        i += 1;
    }
    true
}

fn encode_asmb_payload_at(
    slot_buf: &mut [u8],
    frame_index: u64,
    timestamp_ns: u64,
    min_barrier_slack: f64,
    tank_energy: f64,
    watchdog_scale: f64,
    state: &[f64],
    u_nominal: &[f64],
    u_filtered: &[f64],
) -> Option<usize> {
    if u_nominal.len() != u_filtered.len() {
        return None;
    }
    let slot_size = asmb_slot_size(state.len(), u_nominal.len())?;
    if slot_buf.len() < slot_size {
        return None;
    }
    if !is_finite_f64(min_barrier_slack)
        || !is_finite_f64(tank_energy)
        || !is_finite_f64(watchdog_scale)
        || !validate_finite_slice(state)
        || !validate_finite_slice(u_nominal)
        || !validate_finite_slice(u_filtered)
    {
        return None;
    }

    write_u64_le(slot_buf, 8, frame_index);
    write_u64_le(slot_buf, 16, timestamp_ns);
    write_f64_le(slot_buf, 24, min_barrier_slack);
    write_f64_le(slot_buf, 32, tank_energy);
    write_f64_le(slot_buf, 40, watchdog_scale);

    let mut off = ASMB_SLOT_PREFIX_SIZE;
    let mut i = 0usize;
    while i < state.len() {
        write_f64_le(slot_buf, off, state[i]);
        off += 8;
        i += 1;
    }
    i = 0;
    while i < u_nominal.len() {
        write_f64_le(slot_buf, off, u_nominal[i]);
        off += 8;
        i += 1;
    }
    i = 0;
    while i < u_filtered.len() {
        write_f64_le(slot_buf, off, u_filtered[i]);
        off += 8;
        i += 1;
    }
    Some(slot_size)
}

fn decode_asmb_payload_at(
    slot_buf: &[u8],
    seq: u64,
    state_dim: usize,
    control_dim: usize,
) -> Option<AsmbFrame> {
    let slot_size = asmb_slot_size(state_dim, control_dim)?;
    if slot_buf.len() < slot_size {
        return None;
    }
    let frame_index = read_u64_le(slot_buf, 8)?;
    let timestamp_ns = read_u64_le(slot_buf, 16)?;
    let min_barrier_slack = read_f64_le(slot_buf, 24)?;
    let tank_energy = read_f64_le(slot_buf, 32)?;
    let watchdog_scale = read_f64_le(slot_buf, 40)?;
    if !is_finite_f64(min_barrier_slack)
        || !is_finite_f64(tank_energy)
        || !is_finite_f64(watchdog_scale)
    {
        return None;
    }

    let mut state = [0.0_f64; ASMB_MAX_STATE_DIM];
    let mut u_nominal = [0.0_f64; ASMB_MAX_CONTROL_DIM];
    let mut u_filtered = [0.0_f64; ASMB_MAX_CONTROL_DIM];

    let mut off = ASMB_SLOT_PREFIX_SIZE;
    let mut i = 0usize;
    while i < state_dim {
        let v = read_f64_le(slot_buf, off)?;
        if !is_finite_f64(v) {
            return None;
        }
        state[i] = v;
        off += 8;
        i += 1;
    }
    i = 0;
    while i < control_dim {
        let v = read_f64_le(slot_buf, off)?;
        if !is_finite_f64(v) {
            return None;
        }
        u_nominal[i] = v;
        off += 8;
        i += 1;
    }
    i = 0;
    while i < control_dim {
        let v = read_f64_le(slot_buf, off)?;
        if !is_finite_f64(v) {
            return None;
        }
        u_filtered[i] = v;
        off += 8;
        i += 1;
    }

    Some(AsmbFrame {
        seq,
        frame_index,
        timestamp_ns,
        min_barrier_slack,
        tank_energy,
        watchdog_scale,
        state_dim,
        control_dim,
        state,
        u_nominal,
        u_filtered,
    })
}

/// Encodes one ASMB slot (`seq` + payload) into `slot_buf`, returning total bytes written.
pub fn encode_asmb_slot(
    slot_buf: &mut [u8],
    seq: u64,
    frame_index: u64,
    timestamp_ns: u64,
    min_barrier_slack: f64,
    tank_energy: f64,
    watchdog_scale: f64,
    state: &[f64],
    u_nominal: &[f64],
    u_filtered: &[f64],
) -> Option<usize> {
    let written = encode_asmb_payload_at(
        slot_buf,
        frame_index,
        timestamp_ns,
        min_barrier_slack,
        tank_energy,
        watchdog_scale,
        state,
        u_nominal,
        u_filtered,
    )?;
    write_u64_le(slot_buf, 0, seq);
    Some(written)
}

/// Decodes one ASMB slot from `slot_buf`, rejecting odd or zero `seq` and non-finite floats.
pub fn decode_asmb_slot(
    slot_buf: &[u8],
    state_dim: usize,
    control_dim: usize,
) -> Option<AsmbFrame> {
    let slot_size = asmb_slot_size(state_dim, control_dim)?;
    if slot_buf.len() < slot_size {
        return None;
    }
    let seq = read_u64_le(slot_buf, 0)?;
    if seq == 0 || (seq & 1) != 0 {
        return None;
    }
    decode_asmb_payload_at(slot_buf, seq, state_dim, control_dim)
}

/// Writes a sensorimotor frame into an 8-byte-aligned ASMB shared-memory buffer using
/// atomic `AtomicU64` Seqlock transitions (`odd` -> payload -> `even` -> `head_index`).
pub fn atomic_asmb_write_frame(
    shm_buf: &mut [u8],
    timestamp_ns: u64,
    min_barrier_slack: f64,
    tank_energy: f64,
    watchdog_scale: f64,
    state: &[f64],
    u_nominal: &[f64],
    u_filtered: &[f64],
) -> Option<u64> {
    if (shm_buf.as_ptr() as usize % align_of::<AtomicU64>()) != 0 {
        return None;
    }
    let hdr = parse_asmb_header(shm_buf)?;
    let state_dim = hdr.state_dim as usize;
    let control_dim = hdr.control_dim as usize;
    if state.len() != state_dim
        || u_nominal.len() != control_dim
        || u_filtered.len() != control_dim
    {
        return None;
    }
    let slot_size = asmb_slot_size(state_dim, control_dim)?;
    let capacity = hdr.capacity as usize;

    let prev_head = atomic_u64_at(shm_buf, 24)?.load(Ordering::Acquire);
    let next_head = prev_head.checked_add(1)?;
    let slot_idx = ((next_head - 1) as usize) % capacity;
    let slot_off = ASMB_HEADER_SIZE.checked_add(slot_idx.checked_mul(slot_size)?)?;
    if slot_off.checked_add(slot_size)? > shm_buf.len() {
        return None;
    }

    let (odd_seq, even_seq) = {
        let seq_atom = atomic_u64_at(shm_buf, slot_off)?;
        let cur_seq = seq_atom.load(Ordering::Relaxed);
        let odd = if (cur_seq & 1) == 0 {
            cur_seq.wrapping_add(1)
        } else {
            cur_seq.wrapping_add(2)
        };
        let even = odd.wrapping_add(1);
        seq_atom.store(odd, Ordering::Release);
        (odd, even)
    };
    let _ = odd_seq;
    fence(Ordering::Release);

    encode_asmb_payload_at(
        &mut shm_buf[slot_off..slot_off + slot_size],
        next_head,
        timestamp_ns,
        min_barrier_slack,
        tank_energy,
        watchdog_scale,
        state,
        u_nominal,
        u_filtered,
    )?;

    fence(Ordering::Release);
    atomic_u64_at(shm_buf, slot_off)?.store(even_seq, Ordering::Release);
    atomic_u64_at(shm_buf, 24)?.store(next_head, Ordering::Release);
    Some(even_seq)
}

/// Reads the latest consistent sensorimotor frame from an 8-byte-aligned ASMB buffer
/// using bounded `AtomicU64` Seqlock retries.
pub fn atomic_asmb_read_frame(shm_buf: &[u8], max_retries: usize) -> Option<AsmbFrame> {
    if (shm_buf.as_ptr() as usize % align_of::<AtomicU64>()) != 0 {
        return None;
    }
    let hdr = parse_asmb_header(shm_buf)?;
    let state_dim = hdr.state_dim as usize;
    let control_dim = hdr.control_dim as usize;
    let capacity = hdr.capacity as usize;
    let slot_size = asmb_slot_size(state_dim, control_dim)?;
    let head_atom = atomic_u64_at(shm_buf, 24)?;

    let limit = if max_retries == 0 { 1 } else { max_retries };
    let mut attempt = 0usize;
    while attempt < limit {
        let head_before = head_atom.load(Ordering::Acquire);
        if head_before == 0 {
            return None;
        }
        let slot_idx = ((head_before - 1) as usize) % capacity;
        let slot_off = ASMB_HEADER_SIZE.checked_add(slot_idx.checked_mul(slot_size)?)?;
        let slot_end = slot_off.checked_add(slot_size)?;
        if slot_end > shm_buf.len() {
            return None;
        }
        let seq_atom = atomic_u64_at(shm_buf, slot_off)?;
        let seq1 = seq_atom.load(Ordering::Acquire);
        if seq1 == 0 || (seq1 & 1) != 0 {
            spin_loop();
            attempt += 1;
            continue;
        }

        let decoded = decode_asmb_payload_at(
            &shm_buf[slot_off..slot_end],
            seq1,
            state_dim,
            control_dim,
        );
        fence(Ordering::Acquire);
        let seq2 = seq_atom.load(Ordering::Acquire);
        let head_after = head_atom.load(Ordering::Acquire);
        if seq1 == seq2 && (seq1 & 1) == 0 && head_after == head_before {
            if let Some(frame) = decoded {
                return Some(frame);
            }
            return None;
        }
        spin_loop();
        attempt += 1;
    }
    None
}
