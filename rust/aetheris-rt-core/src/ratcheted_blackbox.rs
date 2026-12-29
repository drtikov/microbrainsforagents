//! `#![no_std]` Bellare-Yee forward-secure key-ratcheting flight blackbox authenticator.
//!
//! Each sealed frame authenticates `(prev_chain, tick, payload_digest)` under `key_t`,
//! immediately derives `key_{t+1} = SHA256(key_t || "aetheris-fs-ratchet-v1")`, and
//! explicitly overwrites the old key bytes with zero so a post-compromise root attacker
//! cannot rewrite pre-compromise history.

use crate::security_tcb::{ct_eq_32, hmac_sha256_zero_heap, sha256_zero_heap, Sha256};

const RATCHET_DOMAIN: &[u8] = b"aetheris-fs-ratchet-v1";

/// Derive `key_{t+1}` from `key_t`.
pub fn ratchet_key(key_t: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(key_t);
    h.update(RATCHET_DOMAIN);
    h.finalize()
}

/// Compute hash-chain step `chain_next = SHA256(prev_chain || tick_le || payload_digest)`.
pub fn compute_chain_step(prev_chain: &[u8; 32], tick: u64, payload_digest: &[u8; 32]) -> [u8; 32] {
    let mut buf = [0u8; 72];
    buf[0..32].copy_from_slice(prev_chain);
    buf[32..40].copy_from_slice(&tick.to_le_bytes());
    buf[40..72].copy_from_slice(payload_digest);
    sha256_zero_heap(&buf)
}

/// Zero-heap key-evolving blackbox signer.
#[derive(Clone, Copy, Debug)]
pub struct RatchetedBlackboxSigner {
    key: [u8; 32],
    pub head_chain: [u8; 32],
    pub tick: u64,
}

impl RatchetedBlackboxSigner {
    pub const fn new(boot_seed: [u8; 32]) -> Self {
        Self {
            key: boot_seed,
            head_chain: [0u8; 32],
            tick: 0,
        }
    }

    /// Seal one frame and immediately ratchet + zeroize the previous key.
    pub fn seal_frame(&mut self, payload_digest: &[u8; 32]) -> (u64, [u8; 32], [u8; 32]) {
        let cur_tick = self.tick;
        let chain_next = compute_chain_step(&self.head_chain, cur_tick, payload_digest);
        let tag = hmac_sha256_zero_heap(&self.key, &chain_next);
        let next_key = ratchet_key(&self.key);
        // Volatile-style zeroization of previous epoch key bytes before replacement.
        let mut i = 0usize;
        while i < 32 {
            self.key[i] = 0u8;
            i += 1;
        }
        self.key = next_key;
        self.head_chain = chain_next;
        self.tick = self.tick.wrapping_add(1);
        (cur_tick, chain_next, tag)
    }

    /// Inspect current evolved key (for tests proving forward secrecy only).
    #[cfg(any(test, kani))]
    pub const fn current_key_for_test(&self) -> [u8; 32] {
        self.key
    }
}

/// Verify one sealed log step and return `Some(key_{t+1})` iff both chain and HMAC tag match.
pub fn verify_ratcheted_log_step(
    key_t: &[u8; 32],
    prev_chain: &[u8; 32],
    tick: u64,
    payload_digest: &[u8; 32],
    expected_chain: &[u8; 32],
    expected_tag: &[u8; 32],
) -> Option<[u8; 32]> {
    let chain = compute_chain_step(prev_chain, tick, payload_digest);
    if !ct_eq_32(&chain, expected_chain) {
        return None;
    }
    let tag = hmac_sha256_zero_heap(key_t, &chain);
    if !ct_eq_32(&tag, expected_tag) {
        return None;
    }
    Some(ratchet_key(key_t))
}
