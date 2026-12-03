//! Zero-heap `#![no_std]` security primitives: streaming SHA-256 / HMAC-SHA256,
//! IFC taint bitmask lattice, and fail-closed quota accumulator (`Mini-OS 10`).

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Stack-only streaming SHA-256 hasher (zero heap allocation).
#[derive(Clone, Copy)]
pub struct Sha256 {
    h: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub const fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0u8; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    fn compress(h: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        let mut i = 0usize;
        while i < 16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
            i += 1;
        }
        while i < 64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
            i += 1;
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        let mut r = 0usize;
        while r < 64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[r])
                .wrapping_add(w[r]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
            r += 1;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    pub fn update(&mut self, data: &[u8]) {
        let mut offset = 0usize;
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let need = 64 - self.block_len;
            let take = if data.len() < need { data.len() } else { need };
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            offset += take;
            if self.block_len == 64 {
                let blk = self.block;
                Self::compress(&mut self.h, &blk);
                self.block_len = 0;
            }
        }
        while offset + 64 <= data.len() {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[offset..offset + 64]);
            Self::compress(&mut self.h, &blk);
            offset += 64;
        }
        let rem = data.len() - offset;
        if rem > 0 {
            self.block[..rem].copy_from_slice(&data[offset..]);
            self.block_len = rem;
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            let mut z = self.block_len;
            while z < 64 {
                self.block[z] = 0;
                z += 1;
            }
            let blk = self.block;
            Self::compress(&mut self.h, &blk);
            self.block_len = 0;
        }
        let mut z = self.block_len;
        while z < 56 {
            self.block[z] = 0;
            z += 1;
        }
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        Self::compress(&mut self.h, &blk);

        let mut out = [0u8; 32];
        let mut i = 0usize;
        while i < 8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&self.h[i].to_be_bytes());
            i += 1;
        }
        out
    }
}

/// Zero-heap SHA-256 digest.
pub fn sha256_zero_heap(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Zero-heap HMAC-SHA256.
pub fn hmac_sha256_zero_heap(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k_pad = [0u8; 64];
    if key.len() > 64 {
        let kh = sha256_zero_heap(key);
        k_pad[..32].copy_from_slice(&kh);
    } else {
        k_pad[..key.len()].copy_from_slice(key);
    }
    let mut i_key = [0x36u8; 64];
    let mut o_key = [0x5cu8; 64];
    let mut i = 0usize;
    while i < 64 {
        i_key[i] ^= k_pad[i];
        o_key[i] ^= k_pad[i];
        i += 1;
    }
    let mut inner = Sha256::new();
    inner.update(&i_key);
    inner.update(data);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&o_key);
    outer.update(&inner_hash);
    outer.finalize()
}

/// Constant-time 32-byte equality check.
#[inline]
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    let mut i = 0usize;
    while i < 32 {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    diff == 0
}

pub const TAINT_UNTRUSTED_WEB: u32 = 1 << 0;
pub const TAINT_UNTRUSTED_MCP: u32 = 1 << 1;
pub const TAINT_SECRET_READ: u32 = 1 << 2;
pub const TAINT_PII_READ: u32 = 1 << 3;
pub const TAINT_EXTERNAL_REPO: u32 = 1 << 4;

/// Zero-heap Information Flow Control (IFC) taint bitmask lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IfcTaintMask(pub u32);

impl IfcTaintMask {
    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn observe(self, bits: u32) -> Self {
        Self(self.0 | bits)
    }

    #[inline]
    pub const fn propagate_from(self, parent_or_sender: Self) -> Self {
        Self(self.0 | parent_or_sender.0)
    }

    #[inline]
    pub const fn declassify(self, clear_bits: u32) -> Self {
        Self(self.0 & !clear_bits)
    }

    #[inline]
    pub const fn has_untrusted_input(self) -> bool {
        (self.0 & (TAINT_UNTRUSTED_WEB | TAINT_UNTRUSTED_MCP | TAINT_EXTERNAL_REPO)) != 0
    }

    #[inline]
    pub const fn has_sensitive_data(self) -> bool {
        (self.0 & (TAINT_SECRET_READ | TAINT_PII_READ)) != 0
    }

    #[inline]
    pub const fn is_lethal_trifecta_egress(self) -> bool {
        self.has_untrusted_input() && self.has_sensitive_data()
    }

    #[inline]
    pub const fn allows_egress(self) -> bool {
        !self.is_lethal_trifecta_egress()
    }
}

/// Zero-heap, NaN-fail-closed resource quota accumulator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuotaAccumulator {
    pub max_cpu_ms: f64,
    pub max_memory_mb: f64,
    pub max_tokens: u64,
    pub max_spend_usd: f64,
    pub deadline_ms: f64,
    pub used_cpu_ms: f64,
    pub peak_memory_mb: f64,
    pub used_tokens: u64,
    pub used_spend_usd: f64,
    pub elapsed_ms: f64,
    pub preempted: bool,
}

impl QuotaAccumulator {
    pub const fn new(
        max_cpu_ms: f64,
        max_memory_mb: f64,
        max_tokens: u64,
        max_spend_usd: f64,
        deadline_ms: f64,
    ) -> Self {
        Self {
            max_cpu_ms,
            max_memory_mb,
            max_tokens,
            max_spend_usd,
            deadline_ms,
            used_cpu_ms: 0.0,
            peak_memory_mb: 0.0,
            used_tokens: 0,
            used_spend_usd: 0.0,
            elapsed_ms: 0.0,
            preempted: false,
        }
    }

    /// Charge deltas; any non-finite or negative input or budget exceedance latches `preempted = true`.
    /// Returns `true` iff execution remains allowed (`!preempted`).
    pub fn charge_and_check(
        &mut self,
        cpu_ms: f64,
        memory_mb: f64,
        tokens: u64,
        spend_usd: f64,
        elapsed_ms: f64,
    ) -> bool {
        if !cpu_ms.is_finite()
            || !memory_mb.is_finite()
            || !spend_usd.is_finite()
            || !elapsed_ms.is_finite()
            || cpu_ms < 0.0
            || memory_mb < 0.0
            || spend_usd < 0.0
            || elapsed_ms < 0.0
            || !self.max_cpu_ms.is_finite()
            || !self.max_memory_mb.is_finite()
            || !self.max_spend_usd.is_finite()
            || !self.deadline_ms.is_finite()
        {
            self.preempted = true;
            return false;
        }
        self.used_cpu_ms += cpu_ms;
        if memory_mb > self.peak_memory_mb {
            self.peak_memory_mb = memory_mb;
        }
        self.used_tokens = self.used_tokens.saturating_add(tokens);
        self.used_spend_usd += spend_usd;
        if elapsed_ms > self.elapsed_ms {
            self.elapsed_ms = elapsed_ms;
        }
        if self.used_cpu_ms > self.max_cpu_ms
            || self.peak_memory_mb > self.max_memory_mb
            || self.used_tokens > self.max_tokens
            || self.used_spend_usd > self.max_spend_usd
            || self.elapsed_ms > self.deadline_ms
        {
            self.preempted = true;
        }
        !self.preempted
    }
}
