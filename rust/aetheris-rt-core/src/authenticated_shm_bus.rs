//! `#![no_std]` ASMB v2 authenticated 1 kHz sensorimotor shared-memory slot verifier.
//!
//! Zero heap, zero floats, division-free. Reuses `crate::security_tcb::hmac_sha256_zero_heap`.

use crate::security_tcb::hmac_sha256_zero_heap;

/// Fixed metadata authenticating a single 1 kHz ASMB v2 Seqlock slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsmbV2FrameMeta {
    pub bus_epoch: u32,
    pub lease_generation: u32,
    pub slot_seq: u64,
    pub frame_index: u64,
    pub deadline_mono_ns: u64,
    pub taint_mask: u32,
    pub payload_digest: [u8; 32],
}

/// Fail-closed rejection reason for ASMB v2 authentication and freshness checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmbV2RejectReason {
    OddOrZeroSeq,
    EpochMismatch,
    StaleLeaseGeneration,
    FrameReplayOrOutOfOrder,
    DeadlineExpired,
    MacInvalid,
}

/// Constant-time 16-byte tag equality comparison.
#[inline]
pub fn ct_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    let mut i = 0usize;
    while i < 16 {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    diff == 0
}

/// Compute truncated 128-bit HMAC-SHA256 authentication tag over canonical 68-byte frame metadata.
pub fn compute_asmb_v2_tag16(key: &[u8; 32], meta: &AsmbV2FrameMeta) -> [u8; 16] {
    let mut buf = [0u8; 68];
    buf[0..4].copy_from_slice(&meta.bus_epoch.to_le_bytes());
    buf[4..8].copy_from_slice(&meta.lease_generation.to_le_bytes());
    buf[8..16].copy_from_slice(&meta.slot_seq.to_le_bytes());
    buf[16..24].copy_from_slice(&meta.frame_index.to_le_bytes());
    buf[24..32].copy_from_slice(&meta.deadline_mono_ns.to_le_bytes());
    buf[32..36].copy_from_slice(&meta.taint_mask.to_le_bytes());
    buf[36..68].copy_from_slice(&meta.payload_digest);
    let mac = hmac_sha256_zero_heap(key, &buf);
    let mut tag = [0u8; 16];
    tag.copy_from_slice(&mac[..16]);
    tag
}

/// Monotonic anti-replay and lease-fenced receiver state for ASMB v2 slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsmbV2ReceiverState {
    pub expected_epoch: u32,
    pub min_lease_generation: u32,
    pub last_frame_index: u64,
}

impl AsmbV2ReceiverState {
    pub const fn new(expected_epoch: u32, min_lease_generation: u32) -> Self {
        Self {
            expected_epoch,
            min_lease_generation,
            last_frame_index: 0,
        }
    }

    /// Authenticate and advance receiver watermarks strictly monotonically.
    pub fn verify_and_advance(
        &mut self,
        key: &[u8; 32],
        meta: &AsmbV2FrameMeta,
        tag16: &[u8; 16],
        now_mono_ns: u64,
    ) -> Result<(), AsmbV2RejectReason> {
        if meta.slot_seq == 0 || (meta.slot_seq & 1) != 0 {
            return Err(AsmbV2RejectReason::OddOrZeroSeq);
        }
        if meta.bus_epoch != self.expected_epoch {
            return Err(AsmbV2RejectReason::EpochMismatch);
        }
        if meta.lease_generation < self.min_lease_generation {
            return Err(AsmbV2RejectReason::StaleLeaseGeneration);
        }
        if meta.frame_index <= self.last_frame_index {
            return Err(AsmbV2RejectReason::FrameReplayOrOutOfOrder);
        }
        if now_mono_ns > meta.deadline_mono_ns {
            return Err(AsmbV2RejectReason::DeadlineExpired);
        }
        let expected_tag = compute_asmb_v2_tag16(key, meta);
        if !ct_eq_16(&expected_tag, tag16) {
            return Err(AsmbV2RejectReason::MacInvalid);
        }
        self.last_frame_index = meta.frame_index;
        self.min_lease_generation = meta.lease_generation;
        Ok(())
    }
}
