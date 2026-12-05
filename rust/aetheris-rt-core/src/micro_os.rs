//! Zero-heap `#![no_std]` Micro-OS kernel primitives (`Tier 1-3`):
//! - `DevLeaseArbiter`: exclusive single-writer actuator/device lease & priority mux (`devfs`)
//! - `RevocationRing`: deterministic expiry/FIFO capability revocation table
//! - `CriticalityScheduler`: `RT-0` / `SYSCALL-1` / `BATCH-2` multi-criticality admission gate
//! - `SyscallRing`: lock-free `AtomicSeqlockSlot`-backed zero-copy syscall ring
//! - `wal_aead_encrypt` / `wal_aead_decrypt`: zero-heap Encrypt-then-MAC (HMAC-SHA256)

use crate::security_tcb::{ct_eq_32, hmac_sha256_zero_heap, sha256_zero_heap, Sha256};
use crate::seqlock::AtomicSeqlockSlot;

pub const PRIO_SUBAGENT: u8 = 10;
pub const PRIO_VLA_POLICY: u8 = 40;
pub const PRIO_SAFETY_SUPERVISOR: u8 = 70;
pub const PRIO_TELEOP_SHIELD: u8 = 90;
pub const PRIO_ESTOP: u8 = 255;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeaseOutcome {
    Granted,
    PreemptedPrevious,
    Renewed,
    DeniedLowerPriority,
    DeniedEstopLatched,
    TableFull,
    InvalidTtl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteAuth {
    Allowed,
    DeniedNoDevice,
    DeniedEstopLatched,
    DeniedLeaseExpired,
    DeniedNotOwner,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceSlot {
    pub active: bool,
    pub device_hash: u64,
    pub owner_hash: u64,
    pub priority: u8,
    pub lease_expires_ms: u64,
    pub estop_latched: bool,
    pub safe_harbor_engaged: bool,
    pub generation: u64,
}

impl DeviceSlot {
    pub const fn empty() -> Self {
        Self {
            active: false,
            device_hash: 0,
            owner_hash: 0,
            priority: 0,
            lease_expires_ms: 0,
            estop_latched: false,
            safe_harbor_engaged: true,
            generation: 0,
        }
    }
}

/// Fixed-capacity `#![no_std]` exclusive-writer device lease arbiter (`devfs`).
#[derive(Debug)]
pub struct DevLeaseArbiter<const N: usize> {
    slots: [DeviceSlot; N],
}

impl<const N: usize> Default for DevLeaseArbiter<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> DevLeaseArbiter<N> {
    pub const fn new() -> Self {
        Self {
            slots: [DeviceSlot::empty(); N],
        }
    }

    /// Deterministic 64-bit SHA-256 prefix hash of a device or session name.
    pub fn hash_id(bytes: &[u8]) -> u64 {
        let d = sha256_zero_heap(bytes);
        u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
    }

    fn find_slot(&self, device_hash: u64) -> Option<usize> {
        let mut i = 0usize;
        while i < N {
            if self.slots[i].active && self.slots[i].device_hash == device_hash {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Register a virtual device slot (idempotent if already registered).
    pub fn register_device(&mut self, device_hash: u64) -> bool {
        if self.find_slot(device_hash).is_some() {
            return true;
        }
        let mut i = 0usize;
        while i < N {
            if !self.slots[i].active {
                self.slots[i] = DeviceSlot {
                    active: true,
                    device_hash,
                    owner_hash: 0,
                    priority: 0,
                    lease_expires_ms: 0,
                    estop_latched: false,
                    safe_harbor_engaged: true,
                    generation: 1,
                };
                return true;
            }
            i += 1;
        }
        false
    }

    /// Acquire or preempt an exclusive writer lease on `device_hash`.
    pub fn acquire_lease(
        &mut self,
        device_hash: u64,
        owner_hash: u64,
        priority: u8,
        now_ms: u64,
        ttl_ms: u64,
    ) -> LeaseOutcome {
        if ttl_ms == 0 {
            return LeaseOutcome::InvalidTtl;
        }
        let idx = match self.find_slot(device_hash) {
            Some(i) => i,
            None => {
                if !self.register_device(device_hash) {
                    return LeaseOutcome::TableFull;
                }
                match self.find_slot(device_hash) {
                    Some(i) => i,
                    None => return LeaseOutcome::TableFull,
                }
            }
        };

        let slot = &mut self.slots[idx];
        if slot.estop_latched && priority < PRIO_ESTOP {
            return LeaseOutcome::DeniedEstopLatched;
        }
        let lease_live = slot.owner_hash != 0 && now_ms <= slot.lease_expires_ms;
        if lease_live {
            if slot.owner_hash == owner_hash {
                slot.priority = priority;
                slot.lease_expires_ms = now_ms.saturating_add(ttl_ms);
                slot.safe_harbor_engaged = false;
                return LeaseOutcome::Renewed;
            }
            if priority <= slot.priority {
                return LeaseOutcome::DeniedLowerPriority;
            }
            slot.owner_hash = owner_hash;
            slot.priority = priority;
            slot.lease_expires_ms = now_ms.saturating_add(ttl_ms);
            slot.safe_harbor_engaged = false;
            slot.generation = slot.generation.wrapping_add(1);
            return LeaseOutcome::PreemptedPrevious;
        }

        slot.owner_hash = owner_hash;
        slot.priority = priority;
        slot.lease_expires_ms = now_ms.saturating_add(ttl_ms);
        slot.safe_harbor_engaged = false;
        slot.generation = slot.generation.wrapping_add(1);
        LeaseOutcome::Granted
    }

    /// Renew an active lease held by `owner_hash`.
    pub fn heartbeat(&mut self, device_hash: u64, owner_hash: u64, now_ms: u64, ttl_ms: u64) -> bool {
        if ttl_ms == 0 {
            return false;
        }
        let Some(idx) = self.find_slot(device_hash) else {
            return false;
        };
        let slot = &mut self.slots[idx];
        if slot.estop_latched || slot.owner_hash != owner_hash || now_ms > slot.lease_expires_ms {
            return false;
        }
        slot.lease_expires_ms = now_ms.saturating_add(ttl_ms);
        slot.safe_harbor_engaged = false;
        true
    }

    /// Check whether `owner_hash` is currently authorized to write to `device_hash`.
    /// Transitions expired devices to `safe_harbor_engaged = true`.
    pub fn authorize_write(&mut self, device_hash: u64, owner_hash: u64, now_ms: u64) -> WriteAuth {
        let Some(idx) = self.find_slot(device_hash) else {
            return WriteAuth::DeniedNoDevice;
        };
        let slot = &mut self.slots[idx];
        if slot.estop_latched {
            slot.safe_harbor_engaged = true;
            return WriteAuth::DeniedEstopLatched;
        }
        if slot.owner_hash == 0 || now_ms > slot.lease_expires_ms {
            slot.safe_harbor_engaged = true;
            return WriteAuth::DeniedLeaseExpired;
        }
        if slot.owner_hash != owner_hash {
            return WriteAuth::DeniedNotOwner;
        }
        WriteAuth::Allowed
    }

    /// Latch hardware/software E-Stop on `device_hash`, engaging safe harbor immediately.
    pub fn trigger_estop(&mut self, device_hash: u64) -> bool {
        let Some(idx) = self.find_slot(device_hash) else {
            return false;
        };
        let slot = &mut self.slots[idx];
        slot.estop_latched = true;
        slot.safe_harbor_engaged = true;
        slot.owner_hash = 0;
        slot.priority = 0;
        slot.lease_expires_ms = 0;
        slot.generation = slot.generation.wrapping_add(1);
        true
    }

    /// Clear E-Stop latch (device remains in safe harbor until a new lease is granted).
    pub fn clear_estop(&mut self, device_hash: u64) -> bool {
        let Some(idx) = self.find_slot(device_hash) else {
            return false;
        };
        self.slots[idx].estop_latched = false;
        true
    }

    /// Immediately revoke all leases held by `owner_hash`, engaging safe harbor on affected devices.
    pub fn revoke_owner(&mut self, owner_hash: u64) -> usize {
        if owner_hash == 0 {
            return 0;
        }
        let mut count = 0usize;
        let mut i = 0usize;
        while i < N {
            if self.slots[i].active && self.slots[i].owner_hash == owner_hash {
                self.slots[i].owner_hash = 0;
                self.slots[i].priority = 0;
                self.slots[i].lease_expires_ms = 0;
                self.slots[i].safe_harbor_engaged = true;
                self.slots[i].generation = self.slots[i].generation.wrapping_add(1);
                count += 1;
            }
            i += 1;
        }
        count
    }

    pub fn slot(&self, device_hash: u64) -> Option<DeviceSlot> {
        self.find_slot(device_hash).map(|i| self.slots[i])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RevokedEntry {
    active: bool,
    token_hash: [u8; 32],
    expires_at_ms: u64,
    seq: u64,
}

impl RevokedEntry {
    const fn empty() -> Self {
        Self {
            active: false,
            token_hash: [0u8; 32],
            expires_at_ms: 0,
            seq: 0,
        }
    }
}

/// Deterministic `#![no_std]` capability revocation table (expiry-first, then FIFO by `seq`).
#[derive(Debug)]
pub struct RevocationRing<const N: usize> {
    entries: [RevokedEntry; N],
    next_seq: u64,
}

impl<const N: usize> Default for RevocationRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> RevocationRing<N> {
    pub const fn new() -> Self {
        Self {
            entries: [RevokedEntry::empty(); N],
            next_seq: 1,
        }
    }

    pub fn is_revoked(&self, token_id: &[u8]) -> bool {
        let h = sha256_zero_heap(token_id);
        let mut i = 0usize;
        while i < N {
            if self.entries[i].active && ct_eq_32(&self.entries[i].token_hash, &h) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Insert `token_id` into the revocation table. If full, evicts an expired entry first
    /// (`expires_at_ms != 0 && expires_at_ms <= now_ms`), otherwise deterministically evicts the lowest `seq`.
    pub fn revoke(&mut self, token_id: &[u8], now_ms: u64, expires_at_ms: u64) -> u64 {
        let h = sha256_zero_heap(token_id);
        let mut free_idx: Option<usize> = None;
        let mut expired_idx: Option<usize> = None;
        let mut oldest_idx = 0usize;
        let mut oldest_seq = u64::MAX;

        let mut i = 0usize;
        while i < N {
            let e = &self.entries[i];
            if e.active && ct_eq_32(&e.token_hash, &h) {
                return e.seq;
            }
            if !e.active {
                if free_idx.is_none() {
                    free_idx = Some(i);
                }
            } else {
                if expired_idx.is_none() && e.expires_at_ms != 0 && e.expires_at_ms <= now_ms {
                    expired_idx = Some(i);
                }
                if e.seq < oldest_seq {
                    oldest_seq = e.seq;
                    oldest_idx = i;
                }
            }
            i += 1;
        }

        let target = if let Some(idx) = free_idx {
            idx
        } else if let Some(idx) = expired_idx {
            idx
        } else {
            oldest_idx
        };

        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.entries[target] = RevokedEntry {
            active: true,
            token_hash: h,
            expires_at_ms,
            seq,
        };
        seq
    }

    pub fn active_count(&self) -> usize {
        let mut c = 0usize;
        let mut i = 0usize;
        while i < N {
            if self.entries[i].active {
                c += 1;
            }
            i += 1;
        }
        c
    }
}

/// Multi-criticality scheduling tiers (`RT-0` > `SYSCALL-1` > `BATCH-2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SchedClass {
    Rt0 = 0,
    Syscall1 = 1,
    Batch2 = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedDecision {
    Admit,
    YieldBackpressure,
}

/// Zero-heap multi-criticality admission controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CriticalityScheduler {
    pub rt0_active: u32,
    pub syscall1_active: u32,
    pub batch2_active: u32,
    pub rt_pressure_pct: u8,
    pub batch_yield_threshold_pct: u8,
    pub syscall_yield_threshold_pct: u8,
}

impl Default for CriticalityScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl CriticalityScheduler {
    pub const fn new() -> Self {
        Self {
            rt0_active: 0,
            syscall1_active: 0,
            batch2_active: 0,
            rt_pressure_pct: 0,
            batch_yield_threshold_pct: 70,
            syscall_yield_threshold_pct: 95,
        }
    }

    /// Evaluate whether work of `class` should run immediately or yield to higher-criticality tiers.
    /// `SchedClass::Rt0` is never starved.
    #[inline]
    pub const fn admit(&self, class: SchedClass) -> SchedDecision {
        match class {
            SchedClass::Rt0 => SchedDecision::Admit,
            SchedClass::Syscall1 => {
                if self.rt_pressure_pct >= self.syscall_yield_threshold_pct {
                    SchedDecision::YieldBackpressure
                } else {
                    SchedDecision::Admit
                }
            }
            SchedClass::Batch2 => {
                if self.rt0_active > 0 || self.rt_pressure_pct >= self.batch_yield_threshold_pct {
                    SchedDecision::YieldBackpressure
                } else {
                    SchedDecision::Admit
                }
            }
        }
    }
}

/// Fixed 64-byte zero-copy Micro-OS syscall frame for lock-free Seqlock ring transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SyscallFrame {
    pub op: u16,
    pub flags: u16,
    pub sched_class: u8,
    pub reserved: [u8; 3],
    pub session_hash: u64,
    pub arg0: u64,
    pub arg1: u64,
    pub arg2: u64,
    pub arg3: u64,
    pub result: i64,
    pub seq_tag: u64,
}

impl SyscallFrame {
    pub const BYTE_LEN: usize = 64;

    pub fn encode(&self) -> [u8; 64] {
        let mut buf = [0u8; 64];
        buf[0..2].copy_from_slice(&self.op.to_le_bytes());
        buf[2..4].copy_from_slice(&self.flags.to_le_bytes());
        buf[4] = self.sched_class;
        buf[5..8].copy_from_slice(&self.reserved);
        buf[8..16].copy_from_slice(&self.session_hash.to_le_bytes());
        buf[16..24].copy_from_slice(&self.arg0.to_le_bytes());
        buf[24..32].copy_from_slice(&self.arg1.to_le_bytes());
        buf[32..40].copy_from_slice(&self.arg2.to_le_bytes());
        buf[40..48].copy_from_slice(&self.arg3.to_le_bytes());
        buf[48..56].copy_from_slice(&self.result.to_le_bytes());
        buf[56..64].copy_from_slice(&self.seq_tag.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8; 64]) -> Self {
        Self {
            op: u16::from_le_bytes([buf[0], buf[1]]),
            flags: u16::from_le_bytes([buf[2], buf[3]]),
            sched_class: buf[4],
            reserved: [buf[5], buf[6], buf[7]],
            session_hash: u64::from_le_bytes([
                buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
            ]),
            arg0: u64::from_le_bytes([
                buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
            ]),
            arg1: u64::from_le_bytes([
                buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
            ]),
            arg2: u64::from_le_bytes([
                buf[32], buf[33], buf[34], buf[35], buf[36], buf[37], buf[38], buf[39],
            ]),
            arg3: u64::from_le_bytes([
                buf[40], buf[41], buf[42], buf[43], buf[44], buf[45], buf[46], buf[47],
            ]),
            result: i64::from_le_bytes([
                buf[48], buf[49], buf[50], buf[51], buf[52], buf[53], buf[54], buf[55],
            ]),
            seq_tag: u64::from_le_bytes([
                buf[56], buf[57], buf[58], buf[59], buf[60], buf[61], buf[62], buf[63],
            ]),
        }
    }
}

/// Lock-free multi-slot `#![no_std]` syscall ring backed by `AtomicSeqlockSlot<64>`.
pub struct SyscallRing<const SLOTS: usize> {
    slots: [AtomicSeqlockSlot<64>; SLOTS],
}

impl<const SLOTS: usize> core::fmt::Debug for SyscallRing<SLOTS> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SyscallRing").field("slots", &SLOTS).finish()
    }
}

impl<const SLOTS: usize> SyscallRing<SLOTS> {
    pub const fn new() -> Self {
        Self {
            slots: [const { AtomicSeqlockSlot::<64>::new() }; SLOTS],
        }
    }

    pub fn write_slot(&self, slot_idx: usize, frame: &SyscallFrame) -> Option<u64> {
        if slot_idx >= SLOTS {
            return None;
        }
        let raw = frame.encode();
        Some(self.slots[slot_idx].write(&raw))
    }

    pub fn read_slot(&self, slot_idx: usize, max_retries: usize) -> Option<(u64, SyscallFrame)> {
        if slot_idx >= SLOTS {
            return None;
        }
        let mut raw = [0u8; 64];
        let seq = self.slots[slot_idx].read(&mut raw, max_retries)?;
        Some((seq, SyscallFrame::decode(&raw)))
    }
}

impl<const SLOTS: usize> Default for SyscallRing<SLOTS> {
    fn default() -> Self {
        Self::new()
    }
}

/// Zero-heap Encrypt-then-MAC (HMAC-SHA256 CTR keystream + 32-byte HMAC tag) for WAL secrets.
/// Writes ciphertext into `out` (must have `out.len() == plaintext.len()`) and returns the 32-byte MAC tag.
pub fn wal_aead_encrypt(
    key: &[u8],
    nonce: &[u8],
    aad: &[u8],
    plaintext: &[u8],
    out: &mut [u8],
) -> Option<[u8; 32]> {
    if out.len() != plaintext.len() || nonce.is_empty() {
        return None;
    }
    let enc_key = hmac_sha256_zero_heap(key, b"aetheris-wal-aead-enc-v1");
    let mac_key = hmac_sha256_zero_heap(key, b"aetheris-wal-aead-mac-v1");

    let mut offset = 0usize;
    let mut blk_idx: u32 = 0;
    while offset < plaintext.len() {
        let mut ctr_buf = [0u8; 68];
        let nlen = if nonce.len() > 64 { 64 } else { nonce.len() };
        ctr_buf[..nlen].copy_from_slice(&nonce[..nlen]);
        ctr_buf[nlen..nlen + 4].copy_from_slice(&blk_idx.to_be_bytes());
        let pad = hmac_sha256_zero_heap(&enc_key, &ctr_buf[..nlen + 4]);
        let rem = plaintext.len() - offset;
        let take = if rem < 32 { rem } else { 32 };
        let mut i = 0usize;
        while i < take {
            out[offset + i] = plaintext[offset + i] ^ pad[i];
            i += 1;
        }
        offset += take;
        blk_idx = blk_idx.wrapping_add(1);
    }

    let mut tag_in_hash = Sha256::new();
    tag_in_hash.update(&(nonce.len() as u32).to_be_bytes());
    tag_in_hash.update(nonce);
    tag_in_hash.update(&(aad.len() as u32).to_be_bytes());
    tag_in_hash.update(aad);
    tag_in_hash.update(&(out.len() as u32).to_be_bytes());
    tag_in_hash.update(out);
    let digest = tag_in_hash.finalize();
    Some(hmac_sha256_zero_heap(&mac_key, &digest))
}

/// Zero-heap authenticated decryption matching `wal_aead_encrypt`. Returns `false` if MAC verification fails.
pub fn wal_aead_decrypt(
    key: &[u8],
    nonce: &[u8],
    aad: &[u8],
    ciphertext: &[u8],
    expected_tag: &[u8; 32],
    out: &mut [u8],
) -> bool {
    if out.len() != ciphertext.len() || nonce.is_empty() {
        return false;
    }
    let enc_key = hmac_sha256_zero_heap(key, b"aetheris-wal-aead-enc-v1");
    let mac_key = hmac_sha256_zero_heap(key, b"aetheris-wal-aead-mac-v1");

    let mut tag_in_hash = Sha256::new();
    tag_in_hash.update(&(nonce.len() as u32).to_be_bytes());
    tag_in_hash.update(nonce);
    tag_in_hash.update(&(aad.len() as u32).to_be_bytes());
    tag_in_hash.update(aad);
    tag_in_hash.update(&(ciphertext.len() as u32).to_be_bytes());
    tag_in_hash.update(ciphertext);
    let digest = tag_in_hash.finalize();
    let computed_tag = hmac_sha256_zero_heap(&mac_key, &digest);
    if !ct_eq_32(&computed_tag, expected_tag) {
        let mut z = 0usize;
        while z < out.len() {
            out[z] = 0;
            z += 1;
        }
        return false;
    }

    let mut offset = 0usize;
    let mut blk_idx: u32 = 0;
    while offset < ciphertext.len() {
        let mut ctr_buf = [0u8; 68];
        let nlen = if nonce.len() > 64 { 64 } else { nonce.len() };
        ctr_buf[..nlen].copy_from_slice(&nonce[..nlen]);
        ctr_buf[nlen..nlen + 4].copy_from_slice(&blk_idx.to_be_bytes());
        let pad = hmac_sha256_zero_heap(&enc_key, &ctr_buf[..nlen + 4]);
        let rem = ciphertext.len() - offset;
        let take = if rem < 32 { rem } else { 32 };
        let mut i = 0usize;
        while i < take {
            out[offset + i] = ciphertext[offset + i] ^ pad[i];
            i += 1;
        }
        offset += take;
        blk_idx = blk_idx.wrapping_add(1);
    }
    true
}
