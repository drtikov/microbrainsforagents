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
pub const TAINT_SCENE_OCR_TEXT: u32 = 1 << 5;
pub const TAINT_UNAUTH_DDS_PEER: u32 = 1 << 6;
pub const TAINT_EXTERNAL_VLA_CHUNK: u32 = 1 << 7;
pub const TAINT_SENSOR_DISAGREEMENT: u32 = 1 << 8;

pub const EMBODIED_KINETIC_TAINTS: u32 = TAINT_SCENE_OCR_TEXT
    | TAINT_UNAUTH_DDS_PEER
    | TAINT_EXTERNAL_VLA_CHUNK
    | TAINT_SENSOR_DISAGREEMENT;

/// Monotonic kinetic clamp for perceptually tainted embodied plans.
///
/// Returns `(max_vel_mm_s, max_energy_mj, max_force_mn, non_contact_standoff)`.
pub const fn attenuate_kinetic_limits_milli(
    taint_mask: u32,
    max_vel_mm_s: u32,
    max_energy_mj: u32,
    max_force_mn: u32,
    two_channel_witness_verified: bool,
) -> (u32, u32, u32, bool) {
    if (taint_mask & EMBODIED_KINETIC_TAINTS) != 0 && !two_channel_witness_verified {
        let v = if max_vel_mm_s > 150 { 150 } else { max_vel_mm_s };
        let e = if max_energy_mj > 2000 { 2000 } else { max_energy_mj };
        (v, e, 0, true)
    } else {
        (max_vel_mm_s, max_energy_mj, max_force_mn, false)
    }
}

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

// ---------------------------------------------------------------------------
// SEC-5: Zero-Heap `#![no_std]` SHA-512 & RFC 8032 Ed25519 Signature Verifier
// ---------------------------------------------------------------------------

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

/// Stack-only streaming SHA-512 hasher (zero heap allocation).
#[derive(Clone, Copy)]
pub struct Sha512 {
    h: [u64; 8],
    block: [u8; 128],
    block_len: usize,
    total_len: u128,
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    pub const fn new() -> Self {
        Self {
            h: [
                0x6a09e667f3bcc908,
                0xbb67ae8584caa73b,
                0x3c6ef372fe94f82b,
                0xa54ff53a5f1d36f1,
                0x510e527fade682d1,
                0x9b05688c2b3e6c1f,
                0x1f83d9abfb41bd6b,
                0x5be0cd19137e2179,
            ],
            block: [0u8; 128],
            block_len: 0,
            total_len: 0,
        }
    }

    fn compress(h: &mut [u64; 8], chunk: &[u8; 128]) {
        let mut w = [0u64; 80];
        let mut i = 0usize;
        while i < 16 {
            w[i] = u64::from_be_bytes([
                chunk[i * 8],
                chunk[i * 8 + 1],
                chunk[i * 8 + 2],
                chunk[i * 8 + 3],
                chunk[i * 8 + 4],
                chunk[i * 8 + 5],
                chunk[i * 8 + 6],
                chunk[i * 8 + 7],
            ]);
            i += 1;
        }
        while i < 80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
            i += 1;
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        let mut r = 0usize;
        while r < 80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[r])
                .wrapping_add(w[r]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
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
        self.total_len = self.total_len.wrapping_add(data.len() as u128);
        if self.block_len > 0 {
            let need = 128 - self.block_len;
            let take = if data.len() < need { data.len() } else { need };
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            offset += take;
            if self.block_len == 128 {
                let blk = self.block;
                Self::compress(&mut self.h, &blk);
                self.block_len = 0;
            }
        }
        while offset + 128 <= data.len() {
            let mut blk = [0u8; 128];
            blk.copy_from_slice(&data[offset..offset + 128]);
            Self::compress(&mut self.h, &blk);
            offset += 128;
        }
        let rem = data.len() - offset;
        if rem > 0 {
            self.block[..rem].copy_from_slice(&data[offset..]);
            self.block_len = rem;
        }
    }

    pub fn finalize(mut self) -> [u8; 64] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 112 {
            let mut z = self.block_len;
            while z < 128 {
                self.block[z] = 0;
                z += 1;
            }
            let blk = self.block;
            Self::compress(&mut self.h, &blk);
            self.block_len = 0;
        }
        let mut z = self.block_len;
        while z < 112 {
            self.block[z] = 0;
            z += 1;
        }
        self.block[112..128].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        Self::compress(&mut self.h, &blk);

        let mut out = [0u8; 64];
        let mut i = 0usize;
        while i < 8 {
            out[i * 8..i * 8 + 8].copy_from_slice(&self.h[i].to_be_bytes());
            i += 1;
        }
        out
    }
}

/// Zero-heap SHA-512 digest.
pub fn sha512_zero_heap(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(data);
    h.finalize()
}

type Fe = [i64; 16];

const FE_ZERO: Fe = [0; 16];
const FE_ONE: Fe = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

const ED_D: Fe = [
    0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070, 0xe898, 0x7779, 0x4079, 0x8cc7,
    0xfe73, 0x2b6f, 0x6cee, 0x5203,
];
const ED_D2: Fe = [
    0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0, 0xd130, 0xeef3, 0x80f2, 0x198e,
    0xfce7, 0x56df, 0xd9dc, 0x2406,
];
const ED_SQRT_M1: Fe = [
    0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43, 0xd7a7, 0x3dfb, 0x0099, 0x2b4d,
    0xdf0b, 0x4fc1, 0x2480, 0x2b83,
];
const ED_BX: Fe = [
    0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c, 0xdc5c, 0xfdd6, 0xe231, 0xc0a4,
    0x53fe, 0xcd6e, 0x36d3, 0x2169,
];
const ED_BY: Fe = [
    0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
    0x6666, 0x6666, 0x6666, 0x6666,
];

const ED_P_LE: [u8; 32] = [
    0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
];

const ED_L_LE: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

fn zeroize_bytes(buf: &mut [u8]) {
    let mut i = 0usize;
    while i < buf.len() {
        // SAFETY: `i < buf.len()` keeps the write strictly within `buf`.
        unsafe {
            core::ptr::write_volatile(buf.as_mut_ptr().add(i), 0u8);
        }
        i += 1;
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

fn cmp_le_bytes(a: &[u8; 32], b: &[u8; 32]) -> i32 {
    let mut gt: u8 = 0;
    let mut lt: u8 = 0;
    let mut i = 31usize;
    loop {
        let ai = a[i];
        let bi = b[i];
        let undecided = (!(gt | lt)) & 1;
        gt |= undecided & u8::from(ai > bi);
        lt |= undecided & u8::from(ai < bi);
        if i == 0 {
            break;
        }
        i -= 1;
    }
    (gt as i32) - (lt as i32)
}

fn mod_l_64(h: &[u8; 64]) -> [u8; 32] {
    let mut rem = [0u8; 33];
    let mut byte_idx = 63usize;
    loop {
        let mut bit = 7i32;
        while bit >= 0 {
            let mut carry = (h[byte_idx] >> bit) & 1;
            let mut k = 0usize;
            while k < 33 {
                let v = ((rem[k] as u16) << 1) | (carry as u16);
                rem[k] = (v & 0xff) as u8;
                carry = (v >> 8) as u8;
                k += 1;
            }
            let mut diff = [0u8; 33];
            let mut borrow = 0u16;
            let mut s = 0usize;
            while s < 32 {
                let d = (rem[s] as u16).wrapping_sub((ED_L_LE[s] as u16) + borrow);
                diff[s] = (d & 0xff) as u8;
                borrow = (d >> 15) & 1;
                s += 1;
            }
            let d32 = (rem[32] as u16).wrapping_sub(borrow);
            diff[32] = (d32 & 0xff) as u8;
            let borrow_final = (d32 >> 15) & 1;
            let swap_mask = core::hint::black_box((borrow_final as u8).wrapping_sub(1));
            let mut m = 0usize;
            while m < 33 {
                rem[m] ^= swap_mask & (rem[m] ^ diff[m]);
                m += 1;
            }
            bit -= 1;
        }
        if byte_idx == 0 {
            break;
        }
        byte_idx -= 1;
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&rem[..32]);
    out
}

fn fe_car25519(o: &mut Fe) {
    let mut pass = 0usize;
    while pass < 3 {
        let mut i = 0usize;
        while i < 16 {
            let c = o[i] >> 16;
            o[i] -= c << 16;
            if i == 15 {
                o[0] += c * 38;
            } else {
                o[i + 1] += c;
            }
            i += 1;
        }
        pass += 1;
    }
}

fn fe_add(a: &Fe, b: &Fe) -> Fe {
    let mut o = FE_ZERO;
    let mut i = 0usize;
    while i < 16 {
        o[i] = a[i] + b[i];
        i += 1;
    }
    o
}

fn fe_sub(a: &Fe, b: &Fe) -> Fe {
    let mut o = FE_ZERO;
    let mut i = 0usize;
    while i < 16 {
        o[i] = a[i] - b[i];
        i += 1;
    }
    o
}

fn fe_mul(a: &Fe, b: &Fe) -> Fe {
    let mut t = [0i64; 31];
    let mut i = 0usize;
    while i < 16 {
        let mut j = 0usize;
        while j < 16 {
            t[i + j] += a[i] * b[j];
            j += 1;
        }
        i += 1;
    }
    let mut o = FE_ZERO;
    i = 0;
    while i < 15 {
        t[i] += 38 * t[i + 16];
        i += 1;
    }
    i = 0;
    while i < 16 {
        o[i] = t[i];
        i += 1;
    }
    fe_car25519(&mut o);
    o
}

fn fe_sq(a: &Fe) -> Fe {
    fe_mul(a, a)
}

fn fe_pow2523(z: &Fe) -> Fe {
    let mut t = *z;
    let mut i = 250isize;
    while i >= 0 {
        t = fe_sq(&t);
        if i != 1 {
            t = fe_mul(&t, z);
        }
        i -= 1;
    }
    t
}

fn fe_inv(z: &Fe) -> Fe {
    let mut c = *z;
    let mut i = 253isize;
    while i >= 0 {
        c = fe_sq(&c);
        if i != 2 && i != 4 {
            c = fe_mul(&c, z);
        }
        i -= 1;
    }
    c
}

fn fe_pack(n: &Fe) -> [u8; 32] {
    let mut t = *n;
    fe_car25519(&mut t);
    let mut pass = 0usize;
    while pass < 2 {
        let mut m = FE_ZERO;
        m[0] = t[0] - 0xffed;
        let mut i = 1usize;
        while i < 15 {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
            i += 1;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        let b = (m[15] >> 16) & 1;
        m[14] &= 0xffff;
        let mask = 0 - (1 - b);
        let mut k = 0usize;
        while k < 16 {
            t[k] ^= mask & (t[k] ^ m[k]);
            k += 1;
        }
        pass += 1;
    }
    let mut o = [0u8; 32];
    let mut i = 0usize;
    while i < 16 {
        o[2 * i] = (t[i] & 0xff) as u8;
        o[2 * i + 1] = ((t[i] >> 8) & 0xff) as u8;
        i += 1;
    }
    o
}

fn fe_unpack(p: &[u8; 32]) -> Fe {
    let mut o = FE_ZERO;
    let mut i = 0usize;
    while i < 16 {
        o[i] = (p[2 * i] as i64) + ((p[2 * i + 1] as i64) << 8);
        i += 1;
    }
    o[15] &= 0x7fff;
    o
}

#[inline(never)]
fn ed_cmov(r: &mut [Fe; 4], t: &[Fe; 4], cond: u8) {
    let mask = core::hint::black_box(0i64.wrapping_sub((cond & 1) as i64));
    let mut coord = 0usize;
    while coord < 4 {
        let mut limb = 0usize;
        while limb < 16 {
            r[coord][limb] ^= mask & (r[coord][limb] ^ t[coord][limb]);
            limb += 1;
        }
        coord += 1;
    }
}

fn ed_add(p: &mut [Fe; 4], q: &[Fe; 4]) {
    let a = fe_mul(&fe_sub(&p[1], &p[0]), &fe_sub(&q[1], &q[0]));
    let b = fe_mul(&fe_add(&p[1], &p[0]), &fe_add(&q[1], &q[0]));
    let c = fe_mul(&fe_mul(&p[3], &q[3]), &ED_D2);
    let d = fe_mul(&fe_add(&p[2], &p[2]), &q[2]);
    let e = fe_sub(&b, &a);
    let f = fe_sub(&d, &c);
    let g = fe_add(&d, &c);
    let h = fe_add(&b, &a);
    p[0] = fe_mul(&e, &f);
    p[1] = fe_mul(&h, &g);
    p[2] = fe_mul(&g, &f);
    p[3] = fe_mul(&e, &h);
}

fn ed_double(p: &mut [Fe; 4]) {
    let q = *p;
    ed_add(p, &q);
}

fn ed_scalarmult(q: &[Fe; 4], s: &[u8; 32]) -> [Fe; 4] {
    let mut r = [FE_ZERO, FE_ONE, FE_ONE, FE_ZERO];
    let mut byte_idx = 31usize;
    loop {
        let mut bit = 7i32;
        while bit >= 0 {
            ed_double(&mut r);
            let mut sum = r;
            ed_add(&mut sum, q);
            ed_cmov(&mut r, &sum, (s[byte_idx] >> bit) & 1);
            bit -= 1;
        }
        if byte_idx == 0 {
            break;
        }
        byte_idx -= 1;
    }
    r
}

fn ed_scalarmult_base(s: &[u8; 32]) -> [Fe; 4] {
    let base = [ED_BX, ED_BY, FE_ONE, fe_mul(&ED_BX, &ED_BY)];
    ed_scalarmult(&base, s)
}

fn ed_pack(q: &[Fe; 4]) -> [u8; 32] {
    let zi = fe_inv(&q[2]);
    let tx = fe_mul(&q[0], &zi);
    let ty = fe_mul(&q[1], &zi);
    let mut r = fe_pack(&ty);
    r[31] ^= (fe_pack(&tx)[0] & 1) << 7;
    r
}

fn ed_unpack_canonical(p: &[u8; 32]) -> Option<[Fe; 4]> {
    let mut y_bytes = *p;
    y_bytes[31] &= 0x7f;
    if cmp_le_bytes(&y_bytes, &ED_P_LE) >= 0 {
        return None;
    }
    let y = fe_unpack(p);
    let num = fe_sub(&fe_sq(&y), &FE_ONE);
    let den = fe_add(&fe_mul(&ED_D, &fe_sq(&y)), &FE_ONE);
    let den3 = fe_mul(&fe_sq(&den), &den);
    let den7 = fe_mul(&fe_sq(&den3), &den);
    let mut x = fe_mul(&fe_mul(&num, &den3), &fe_pow2523(&fe_mul(&num, &den7)));
    let chk = fe_pack(&fe_sub(&fe_mul(&den, &fe_sq(&x)), &num));
    if !ct_eq_32(&chk, &[0u8; 32]) {
        x = fe_mul(&x, &ED_SQRT_M1);
        let chk2 = fe_pack(&fe_sub(&fe_mul(&den, &fe_sq(&x)), &num));
        if !ct_eq_32(&chk2, &[0u8; 32]) {
            return None;
        }
    }
    let x_bytes = fe_pack(&x);
    let x_sign = (p[31] >> 7) & 1;
    if ct_eq_32(&x_bytes, &[0u8; 32]) && x_sign == 1 {
        return None;
    }
    if (x_bytes[0] & 1) != x_sign {
        x = fe_unpack(&fe_pack(&fe_sub(&FE_ZERO, &x)));
    }
    let pt = [x, y, FE_ONE, fe_mul(&x, &y)];
    if !ct_eq_32(&ed_pack(&pt), p) {
        return None;
    }
    Some(pt)
}

fn ed_is_identity(pt: &[Fe; 4]) -> bool {
    let x0 = fe_pack(&pt[0]);
    let y_bytes = fe_pack(&pt[1]);
    let z_bytes = fe_pack(&pt[2]);
    !ct_eq_32(&z_bytes, &[0u8; 32]) && ct_eq_32(&x0, &[0u8; 32]) && ct_eq_32(&y_bytes, &z_bytes)
}

fn ed_is_small_order(pt: &[Fe; 4]) -> bool {
    let mut p8 = *pt;
    ed_double(&mut p8);
    ed_double(&mut p8);
    ed_double(&mut p8);
    ed_is_identity(&p8)
}

fn ed_is_in_prime_subgroup_non_identity(pt: &[Fe; 4]) -> bool {
    if ed_is_small_order(pt) {
        return false;
    }
    let l_pt = ed_scalarmult(pt, &ED_L_LE);
    ed_is_identity(&l_pt)
}

fn ed_points_eq(a: &[Fe; 4], b: &[Fe; 4]) -> bool {
    let za = fe_pack(&a[2]);
    let zb = fe_pack(&b[2]);
    if ct_eq_32(&za, &[0u8; 32]) || ct_eq_32(&zb, &[0u8; 32]) {
        return false;
    }
    let x1z2 = fe_pack(&fe_mul(&a[0], &b[2]));
    let x2z1 = fe_pack(&fe_mul(&b[0], &a[2]));
    let y1z2 = fe_pack(&fe_mul(&a[1], &b[2]));
    let y2z1 = fe_pack(&fe_mul(&b[1], &a[2]));
    ct_eq_32(&x1z2, &x2z1) && ct_eq_32(&y1z2, &y2z1)
}

/// Return `true` iff `enc` canonically decodes to one of the 8 Edwards25519 torsion points in `E[8]`.
pub fn ed25519_is_small_order_bytes(enc: &[u8; 32]) -> bool {
    match ed_unpack_canonical(enc) {
        Some(pt) => ed_is_small_order(&pt),
        None => false,
    }
}

/// Return `true` iff `pubkey` canonically encodes a non-identity point in the prime-order subgroup `<B>`.
pub fn ed25519_validate_pubkey_rfc8032(pubkey: &[u8; 32]) -> bool {
    let mut y_canon = *pubkey;
    y_canon[31] &= 0x7f;
    if cmp_le_bytes(&y_canon, &ED_P_LE) >= 0 {
        return false;
    }
    match ed_unpack_canonical(pubkey) {
        Some(pt) => ed_is_in_prime_subgroup_non_identity(&pt),
        None => false,
    }
}

fn ed_clamp_scalar_and_prefix(seed: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
    let mut digest = sha512_zero_heap(seed);
    let mut a = [0u8; 32];
    a.copy_from_slice(&digest[..32]);
    a[0] &= 248;
    a[31] &= 63;
    a[31] |= 64;
    let mut prefix = [0u8; 32];
    prefix.copy_from_slice(&digest[32..64]);
    zeroize_bytes(&mut digest);
    (a, prefix)
}

/// Derive a 32-byte RFC 8032 Ed25519 public key from a 32-byte seed without heap allocation.
pub fn ed25519_public_key_rfc8032(seed: &[u8; 32]) -> [u8; 32] {
    let (mut a_scalar, mut prefix) = ed_clamp_scalar_and_prefix(seed);
    let a_pt = ed_scalarmult_base(&a_scalar);
    let pk = ed_pack(&a_pt);
    zeroize_bytes(&mut a_scalar);
    zeroize_bytes(&mut prefix);
    pk
}

/// Produce a deterministic 64-byte RFC 8032 Ed25519 signature without heap allocation.
pub fn ed25519_sign_rfc8032(seed: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let (mut a_scalar, mut prefix) = ed_clamp_scalar_and_prefix(seed);
    let pk = ed_pack(&ed_scalarmult_base(&a_scalar));

    let mut r_hasher = Sha512::new();
    r_hasher.update(&prefix);
    r_hasher.update(msg);
    let mut r_hash = r_hasher.finalize();
    let mut r_scalar = mod_l_64(&r_hash);
    let r_pt = ed_scalarmult_base(&r_scalar);
    let r_enc = ed_pack(&r_pt);

    let mut k_hasher = Sha512::new();
    k_hasher.update(&r_enc);
    k_hasher.update(&pk);
    k_hasher.update(msg);
    let mut k_hash = k_hasher.finalize();
    let mut k_scalar = mod_l_64(&k_hash);

    let mut acc = [0u8; 64];
    let mut i = 0usize;
    while i < 32 {
        let mut carry = 0u32;
        let mut j = 0usize;
        while j < 32 {
            let prod = (k_scalar[i] as u32) * (a_scalar[j] as u32) + (acc[i + j] as u32) + carry;
            acc[i + j] = (prod & 0xff) as u8;
            carry = prod >> 8;
            j += 1;
        }
        acc[i + 32] = ((acc[i + 32] as u32) + carry) as u8;
        i += 1;
    }
    let mut carry16 = 0u16;
    let mut t = 0usize;
    while t < 64 {
        let rb = if t < 32 { r_scalar[t] as u16 } else { 0 };
        let sum = (acc[t] as u16) + rb + carry16;
        acc[t] = (sum & 0xff) as u8;
        carry16 = sum >> 8;
        t += 1;
    }
    let s_scalar = mod_l_64(&acc);

    zeroize_bytes(&mut a_scalar);
    zeroize_bytes(&mut prefix);
    zeroize_bytes(&mut r_hash);
    zeroize_bytes(&mut r_scalar);
    zeroize_bytes(&mut k_hash);
    zeroize_bytes(&mut k_scalar);
    zeroize_bytes(&mut acc);

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_enc);
    sig[32..64].copy_from_slice(&s_scalar);
    sig
}

/// Constant-work non-canonical precheck for RFC 8032 Ed25519 inputs (`S < L`, `pubkey_y < p`, `R_y < p`).
pub(crate) fn ed25519_precheck_canonical(
    pubkey: &[u8; 32],
    r_bytes: &[u8; 32],
    s_bytes: &[u8; 32],
) -> bool {
    if cmp_le_bytes(s_bytes, &ED_L_LE) >= 0 {
        return false;
    }
    let mut pk_canon = *pubkey;
    pk_canon[31] &= 0x7f;
    if cmp_le_bytes(&pk_canon, &ED_P_LE) >= 0 {
        return false;
    }
    let mut r_canon = *r_bytes;
    r_canon[31] &= 0x7f;
    cmp_le_bytes(&r_canon, &ED_P_LE) < 0
}

/// Zero-heap `#![no_std]` strict RFC 8032 Ed25519 signature verifier (`SEC-5`).
/// Enforces `S < L`, canonical encodings of both `pubkey` and `R`, prime-order subgroup
/// membership (`[8]P != O` and `[L]P == O`) for both `pubkey` and `R`, and cofactored/group equality.
pub fn ed25519_verify_rfc8032(pubkey: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    let mut r_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&sig[..32]);
    let mut s_bytes = [0u8; 32];
    s_bytes.copy_from_slice(&sig[32..64]);

    if !ed25519_precheck_canonical(pubkey, &r_bytes, &s_bytes) {
        return false;
    }

    let a_pt = match ed_unpack_canonical(pubkey) {
        Some(pt) => pt,
        None => return false,
    };
    let r_pt = match ed_unpack_canonical(&r_bytes) {
        Some(pt) => pt,
        None => return false,
    };
    if !ed_is_in_prime_subgroup_non_identity(&a_pt) || !ed_is_in_prime_subgroup_non_identity(&r_pt)
    {
        return false;
    }

    let mut hasher = Sha512::new();
    hasher.update(&r_bytes);
    hasher.update(pubkey);
    hasher.update(msg);
    let k = mod_l_64(&hasher.finalize());

    let lhs = ed_scalarmult_base(&s_bytes);
    let mut rhs = ed_scalarmult(&a_pt, &k);
    ed_add(&mut rhs, &r_pt);
    ed_points_eq(&lhs, &rhs) && ct_eq_32(&ed_pack(&lhs), &ed_pack(&rhs))
}

/// Zero-heap `#![no_std]` RFC 5869 `HKDF-Extract(salt, IKM) -> PRK` using HMAC-SHA256 (`SEC-13`).
pub fn hkdf_sha256_extract(salt: &[u8], ikm: &[u8]) -> [u8; 32] {
    let zeros = [0u8; 32];
    let eff_salt = if salt.is_empty() { &zeros[..] } else { salt };
    hmac_sha256_zero_heap(eff_salt, ikm)
}

/// Zero-heap `#![no_std]` RFC 5869 `HKDF-Expand(PRK, info, out.len()) -> OKM` using HMAC-SHA256 (`SEC-13`).
/// Returns `false` if `out.len() == 0` or `out.len() > 255 * 32`.
pub fn hkdf_sha256_expand(prk: &[u8; 32], info: &[u8], out: &mut [u8]) -> bool {
    if out.is_empty() || out.len() > 255 * 32 {
        return false;
    }
    let mut prev = [0u8; 32];
    let mut has_prev = false;
    let mut written = 0usize;
    let mut counter: u8 = 1;
    let mut buf = [0u8; 32 + 128 + 1];
    while written < out.len() {
        let mut msg_len = 0usize;
        if has_prev {
            buf[..32].copy_from_slice(&prev);
            msg_len = 32;
        }
        let info_take = if info.len() > 128 { 128 } else { info.len() };
        buf[msg_len..msg_len + info_take].copy_from_slice(&info[..info_take]);
        msg_len += info_take;
        buf[msg_len] = counter;
        msg_len += 1;
        prev = hmac_sha256_zero_heap(prk, &buf[..msg_len]);
        has_prev = true;
        let take = if out.len() - written < 32 {
            out.len() - written
        } else {
            32
        };
        out[written..written + take].copy_from_slice(&prev[..take]);
        written += take;
        counter = counter.wrapping_add(1);
    }
    zeroize_bytes(&mut prev);
    zeroize_bytes(&mut buf);
    true
}

#[cfg(test)]
mod hkdf_tests {
    use super::*;

    #[test]
    fn test_rfc5869_hkdf_sha256_case_1() {
        let ikm = [0x0bu8; 22];
        let salt = [
            0x00u8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c,
        ];
        let info = [0xf0u8, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9];
        let prk = hkdf_sha256_extract(&salt, &ikm);
        let expected_prk = [
            0x07, 0x77, 0x09, 0x36, 0x2c, 0x2e, 0x32, 0xdf, 0x0d, 0xdc, 0x3f, 0x0d, 0xc4, 0x7b,
            0xba, 0x63, 0x90, 0xb6, 0xc7, 0x3b, 0xb5, 0x0f, 0x9c, 0x31, 0x22, 0xec, 0x84, 0x4a,
            0xd7, 0xc2, 0xb3, 0xe5,
        ];
        assert_eq!(prk, expected_prk);
        let mut okm = [0u8; 42];
        assert!(hkdf_sha256_expand(&prk, &info, &mut okm));
        let expected_okm = [
            0x3c, 0xb2, 0x5f, 0x25, 0xfa, 0xac, 0xd5, 0x7a, 0x90, 0x43, 0x4f, 0x64, 0xd0, 0x36,
            0x2f, 0x2a, 0x2d, 0x2d, 0x0a, 0x90, 0xcf, 0x1a, 0x5a, 0x4c, 0x5d, 0xb0, 0x2d, 0x56,
            0xec, 0xc4, 0xc5, 0xbf, 0x34, 0x00, 0x72, 0x08, 0xd5, 0xb8, 0x87, 0x18, 0x58, 0x65,
        ];
        assert_eq!(okm, expected_okm);
    }
}
