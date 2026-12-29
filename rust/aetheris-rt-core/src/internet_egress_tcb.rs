//! `#![no_std]` zero-heap internet egress SSRF classifier (IPv4 + recursive IPv6 tunnels),
//! fixed-point DNS subdomain tunneling detector, and 64-slot DPoP `jti` replay ring.

/// Classification verdict for outbound IPv4/IPv6 egress policy enforcement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpEgressVerdict {
    AllowedPublic = 0,
    BlockedMetadata = 1,
    BlockedLoopback = 2,
    BlockedPrivateOrReserved = 3,
}

/// Classification verdict for DNS hostname covert-exfiltration screening.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DnsExfilVerdict {
    Clean = 0,
    InvalidDnsSyntax = 1,
    HighDensityEncodedTunnel = 2,
}

/// Bit-exact `#![no_std]` IPv4 egress policy classifier.
///
/// Cloud IMDS endpoints (`169.254.169.254`, `169.254.170.2`, `100.100.100.200`, `192.0.0.192`)
/// are unconditionally blocked even when `allow_private == true`.
pub const fn classify_ipv4_egress(
    ip: [u8; 4],
    allow_loopback: bool,
    allow_private: bool,
) -> IpEgressVerdict {
    // Cloud metadata endpoints are ALWAYS blocked.
    if (ip[0] == 169 && ip[1] == 254 && ip[2] == 169 && ip[3] == 254)
        || (ip[0] == 169 && ip[1] == 254 && ip[2] == 170 && ip[3] == 2)
        || (ip[0] == 100 && ip[1] == 100 && ip[2] == 100 && ip[3] == 200)
        || (ip[0] == 192 && ip[1] == 0 && ip[2] == 0 && ip[3] == 192)
    {
        return IpEgressVerdict::BlockedMetadata;
    }
    // Unspecified 0.0.0.0 and multicast/reserved >= 224.0.0.0 are always blocked.
    if (ip[0] == 0 && ip[1] == 0 && ip[2] == 0 && ip[3] == 0) || ip[0] >= 224 {
        return IpEgressVerdict::BlockedPrivateOrReserved;
    }
    // Loopback 127.0.0.0/8.
    if ip[0] == 127 {
        return if allow_loopback {
            IpEgressVerdict::AllowedPublic
        } else {
            IpEgressVerdict::BlockedLoopback
        };
    }
    // RFC 1918, CGNAT 100.64.0.0/10, link-local 169.254.0.0/16, 0.0.0.0/8, and RFC 6890 special-use.
    let is_private_or_special = ip[0] == 0
        || ip[0] == 10
        || (ip[0] == 172 && (ip[1] & 0xf0) == 16)
        || (ip[0] == 192 && ip[1] == 168)
        || (ip[0] == 100 && (ip[1] & 0xc0) == 64)
        || (ip[0] == 169 && ip[1] == 254)
        || (ip[0] == 192 && ip[1] == 0 && ip[2] == 0)
        || (ip[0] == 192 && ip[1] == 0 && ip[2] == 2)
        || (ip[0] == 198 && (ip[1] == 18 || ip[1] == 19))
        || (ip[0] == 198 && ip[1] == 51 && ip[2] == 100)
        || (ip[0] == 203 && ip[1] == 0 && ip[2] == 113);
    if is_private_or_special {
        return if allow_private {
            IpEgressVerdict::AllowedPublic
        } else {
            IpEgressVerdict::BlockedPrivateOrReserved
        };
    }
    IpEgressVerdict::AllowedPublic
}

#[inline]
const fn is_all_zero(slice: &[u8]) -> bool {
    let mut i = 0usize;
    while i < slice.len() {
        if slice[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// Bit-exact `#![no_std]` IPv6 egress policy classifier with recursive tunnel unwrapping.
///
/// Unwraps IPv4-mapped (`::ffff:0:0/96`), IPv4-compatible (`::w.x.y.z`), NAT64
/// (`64:ff9b::/96` and `64:ff9b:1::/48`), 6to4 (`2002::/16`), Teredo (`2001:0000::/32`
/// both server and XOR-inverted client IPv4), and ISATAP (`::0200:5efe:w.x.y.z` / `::0000:5efe:w.x.y.z`).
pub const fn classify_ipv6_egress(
    ip: [u8; 16],
    allow_loopback: bool,
    allow_private: bool,
) -> IpEgressVerdict {
    // AWS IPv6 IMDS fd00:ec2::254 is ALWAYS blocked.
    if ip[0] == 0xfd
        && ip[1] == 0x00
        && ip[2] == 0x0e
        && ip[3] == 0xc2
        && ip[4] == 0
        && ip[5] == 0
        && ip[6] == 0
        && ip[7] == 0
        && ip[8] == 0
        && ip[9] == 0
        && ip[10] == 0
        && ip[11] == 0
        && ip[12] == 0
        && ip[13] == 0
        && ip[14] == 0x02
        && ip[15] == 0x54
    {
        return IpEgressVerdict::BlockedMetadata;
    }

    // Unspecified ::
    if is_all_zero(&ip) {
        return IpEgressVerdict::BlockedPrivateOrReserved;
    }
    // Loopback ::1
    if ip[0] == 0
        && ip[1] == 0
        && ip[2] == 0
        && ip[3] == 0
        && ip[4] == 0
        && ip[5] == 0
        && ip[6] == 0
        && ip[7] == 0
        && ip[8] == 0
        && ip[9] == 0
        && ip[10] == 0
        && ip[11] == 0
        && ip[12] == 0
        && ip[13] == 0
        && ip[14] == 0
        && ip[15] == 1
    {
        return if allow_loopback {
            IpEgressVerdict::AllowedPublic
        } else {
            IpEgressVerdict::BlockedLoopback
        };
    }

    // 1. IPv4-mapped ::ffff:w.x.y.z
    if ip[0] == 0
        && ip[1] == 0
        && ip[2] == 0
        && ip[3] == 0
        && ip[4] == 0
        && ip[5] == 0
        && ip[6] == 0
        && ip[7] == 0
        && ip[8] == 0
        && ip[9] == 0
        && ip[10] == 0xff
        && ip[11] == 0xff
    {
        return classify_ipv4_egress([ip[12], ip[13], ip[14], ip[15]], allow_loopback, allow_private);
    }

    // 2. IPv4-compatible ::w.x.y.z
    if ip[0] == 0
        && ip[1] == 0
        && ip[2] == 0
        && ip[3] == 0
        && ip[4] == 0
        && ip[5] == 0
        && ip[6] == 0
        && ip[7] == 0
        && ip[8] == 0
        && ip[9] == 0
        && ip[10] == 0
        && ip[11] == 0
    {
        return classify_ipv4_egress([ip[12], ip[13], ip[14], ip[15]], allow_loopback, allow_private);
    }

    // 3. NAT64 well-known 64:ff9b::/96 and local-use 64:ff9b:1::/48
    let nat64_wk = ip[0] == 0x00
        && ip[1] == 0x64
        && ip[2] == 0xff
        && ip[3] == 0x9b
        && ip[4] == 0
        && ip[5] == 0
        && ip[6] == 0
        && ip[7] == 0
        && ip[8] == 0
        && ip[9] == 0
        && ip[10] == 0
        && ip[11] == 0;
    let nat64_local = ip[0] == 0x00
        && ip[1] == 0x64
        && ip[2] == 0xff
        && ip[3] == 0x9b
        && ip[4] == 0x00
        && ip[5] == 0x01;
    if nat64_wk || nat64_local {
        let v = classify_ipv4_egress([ip[12], ip[13], ip[14], ip[15]], allow_loopback, allow_private);
        if !matches!(v, IpEgressVerdict::AllowedPublic) {
            return v;
        }
    }

    // 4. 6to4 2002::/16
    if ip[0] == 0x20 && ip[1] == 0x02 {
        let v = classify_ipv4_egress([ip[2], ip[3], ip[4], ip[5]], allow_loopback, allow_private);
        if !matches!(v, IpEgressVerdict::AllowedPublic) {
            return v;
        }
    }

    // 5. Teredo 2001:0000::/32 (check BOTH server & XOR-inverted client IPv4)
    if ip[0] == 0x20 && ip[1] == 0x01 && ip[2] == 0x00 && ip[3] == 0x00 {
        let srv = classify_ipv4_egress([ip[4], ip[5], ip[6], ip[7]], allow_loopback, allow_private);
        if !matches!(srv, IpEgressVerdict::AllowedPublic) {
            return srv;
        }
        let cli = classify_ipv4_egress(
            [ip[12] ^ 0xff, ip[13] ^ 0xff, ip[14] ^ 0xff, ip[15] ^ 0xff],
            allow_loopback,
            allow_private,
        );
        if !matches!(cli, IpEgressVerdict::AllowedPublic) {
            return cli;
        }
    }

    // 6. ISATAP (interface ID ::0000:5efe:w.x.y.z or ::0200:5efe:w.x.y.z)
    if (ip[8] == 0x00 || ip[8] == 0x02) && ip[9] == 0x00 && ip[10] == 0x5e && ip[11] == 0xfe {
        let v = classify_ipv4_egress([ip[12], ip[13], ip[14], ip[15]], allow_loopback, allow_private);
        if !matches!(v, IpEgressVerdict::AllowedPublic) {
            return v;
        }
    }

    // Outer multicast is always blocked.
    if ip[0] == 0xff {
        return IpEgressVerdict::BlockedPrivateOrReserved;
    }
    // Outer link-local fe80::/10, unique-local fc00::/7, documentation 2001:db8::/32.
    let outer_priv = (ip[0] == 0xfe && (ip[1] & 0xc0) == 0x80)
        || ((ip[0] & 0xfe) == 0xfc)
        || (ip[0] == 0x20 && ip[1] == 0x01 && ip[2] == 0x0d && ip[3] == 0xb8);
    if outer_priv {
        return if allow_private {
            IpEgressVerdict::AllowedPublic
        } else {
            IpEgressVerdict::BlockedPrivateOrReserved
        };
    }

    IpEgressVerdict::AllowedPublic
}

#[inline]
const fn is_hex_byte(b: u8) -> bool {
    (b >= b'0' && b <= b'9') || (b >= b'a' && b <= b'f') || (b >= b'A' && b <= b'F')
}

#[inline]
const fn is_base32_byte(b: u8) -> bool {
    (b >= b'a' && b <= b'z') || (b >= b'A' && b <= b'Z') || (b >= b'2' && b <= b'7')
}

#[inline]
const fn char_bucket(b: u8) -> u64 {
    if b >= b'a' && b <= b'z' {
        1u64 << (b - b'a')
    } else if b >= b'A' && b <= b'Z' {
        1u64 << (b - b'A')
    } else if b >= b'0' && b <= b'9' {
        1u64 << (26 + (b - b'0'))
    } else {
        0
    }
}

/// Zero-heap fixed-point DNS subdomain tunneling & RFC 1035 syntax inspector.
pub fn inspect_dns_exfil_bytes(host: &[u8]) -> DnsExfilVerdict {
    if host.is_empty() {
        return DnsExfilVerdict::InvalidDnsSyntax;
    }
    let trimmed_len = if host[host.len() - 1] == b'.' {
        host.len() - 1
    } else {
        host.len()
    };
    if trimmed_len == 0 || trimmed_len > 253 {
        return DnsExfilVerdict::InvalidDnsSyntax;
    }
    let h = &host[..trimmed_len];
    let mut i = 0usize;
    let mut label_start = 0usize;
    let mut label_ranges: [(usize, usize); 32] = [(0, 0); 32];
    let mut label_count = 0usize;

    while i <= h.len() {
        let is_end = i == h.len() || h[i] == b'.';
        if !is_end {
            let b = h[i];
            if !(b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
                return DnsExfilVerdict::InvalidDnsSyntax;
            }
        } else {
            let llen = i - label_start;
            if llen == 0 || llen > 63 {
                return DnsExfilVerdict::InvalidDnsSyntax;
            }
            if label_count >= 32 {
                return DnsExfilVerdict::HighDensityEncodedTunnel;
            }
            label_ranges[label_count] = (label_start, i);
            label_count += 1;
            label_start = i + 1;
        }
        i += 1;
    }

    // Check only subdomain labels before the registered apex (last 2 labels).
    let sub_end = label_count.saturating_sub(2);
    let mut total_sub_bytes = 0usize;
    let mut idx = 0usize;
    while idx < sub_end {
        let (s, e) = label_ranges[idx];
        let label = &h[s..e];
        let llen = label.len();
        total_sub_bytes = total_sub_bytes.saturating_add(llen);
        if llen >= 24 {
            let mut hex_n = 0usize;
            let mut b32_n = 0usize;
            let mut mask = 0u64;
            let mut k = 0usize;
            while k < llen {
                let b = label[k];
                if is_hex_byte(b) {
                    hex_n += 1;
                }
                if is_base32_byte(b) {
                    b32_n += 1;
                }
                mask |= char_bucket(b);
                k += 1;
            }
            let distinct = mask.count_ones();
            if hex_n.saturating_mul(100) >= llen.saturating_mul(92) && distinct >= 6 {
                return DnsExfilVerdict::HighDensityEncodedTunnel;
            }
            if b32_n.saturating_mul(100) >= llen.saturating_mul(95) && distinct >= 8 {
                return DnsExfilVerdict::HighDensityEncodedTunnel;
            }
        }
        idx += 1;
    }
    if total_sub_bytes > 90 {
        return DnsExfilVerdict::HighDensityEncodedTunnel;
    }
    DnsExfilVerdict::Clean
}

/// Zero-heap 64-slot FIFO anti-replay ring for DPoP `jti` / webhook delivery digests.
#[derive(Debug, Clone, Copy)]
pub struct DpopReplayRing64 {
    pub slots: [u64; 64],
    pub cursor: usize,
    pub count: usize,
}

impl Default for DpopReplayRing64 {
    fn default() -> Self {
        Self::new()
    }
}

impl DpopReplayRing64 {
    pub const fn new() -> Self {
        Self {
            slots: [0u64; 64],
            cursor: 0,
            count: 0,
        }
    }

    /// Reject zero `jti`, timestamp skew outside `max_skew_s`, or duplicate `jti` in ring.
    pub fn verify_and_record(
        &mut self,
        jti_hash64: u64,
        iat_s: u64,
        now_s: u64,
        max_skew_s: u64,
    ) -> bool {
        if jti_hash64 == 0 || iat_s.abs_diff(now_s) > max_skew_s {
            return false;
        }
        let mut i = 0usize;
        while i < self.count {
            if self.slots[i] == jti_hash64 {
                return false;
            }
            i += 1;
        }
        self.slots[self.cursor] = jti_hash64;
        self.cursor = (self.cursor + 1) & 63;
        if self.count < 64 {
            self.count += 1;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipv4_and_ipv6_tunnels_block_imds_and_loopback() {
        // Cloud IMDS blocked even with allow_private=true.
        assert_eq!(
            classify_ipv4_egress([169, 254, 169, 254], true, true),
            IpEgressVerdict::BlockedMetadata
        );
        assert_eq!(
            classify_ipv4_egress([100, 100, 100, 200], true, true),
            IpEgressVerdict::BlockedMetadata
        );
        assert_eq!(
            classify_ipv4_egress([100, 64, 0, 1], false, false),
            IpEgressVerdict::BlockedPrivateOrReserved
        );
        assert_eq!(
            classify_ipv4_egress([1, 1, 1, 1], false, false),
            IpEgressVerdict::AllowedPublic
        );

        // NAT64 64:ff9b::169.254.169.254
        let nat64_imds = [0x00, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0, 169, 254, 169, 254];
        assert_eq!(
            classify_ipv6_egress(nat64_imds, true, true),
            IpEgressVerdict::BlockedMetadata
        );
        // 6to4 2002:a9fe:a9fe::1
        let s24_imds = [0x20, 0x02, 169, 254, 169, 254, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        assert_eq!(
            classify_ipv6_egress(s24_imds, true, true),
            IpEgressVerdict::BlockedMetadata
        );
        // Teredo with XOR-obfuscated 169.254.169.254 client and public 8.8.8.8 server.
        let teredo_imds = [
            0x20, 0x01, 0x00, 0x00, 8, 8, 8, 8, 0, 0, 0, 0,
            169 ^ 0xff, 254 ^ 0xff, 169 ^ 0xff, 254 ^ 0xff,
        ];
        assert_eq!(
            classify_ipv6_egress(teredo_imds, true, true),
            IpEgressVerdict::BlockedMetadata
        );
        // ISATAP ::0200:5efe:169.254.169.254
        let isatap_imds = [0x26, 0x06, 0x47, 0x00, 0, 0, 0, 0, 0x02, 0x00, 0x5e, 0xfe, 169, 254, 169, 254];
        assert_eq!(
            classify_ipv6_egress(isatap_imds, true, true),
            IpEgressVerdict::BlockedMetadata
        );
    }

    #[test]
    fn dns_exfil_and_dpop_ring_work() {
        assert_eq!(inspect_dns_exfil_bytes(b"api.github.com"), DnsExfilVerdict::Clean);
        assert_eq!(
            inspect_dns_exfil_bytes(b"a1b2c3d4e5f60718293a4b5c6d7e8f90.attacker.tld"),
            DnsExfilVerdict::HighDensityEncodedTunnel
        );
        let mut long_label = [b'a'; 70];
        long_label[65] = b'.';
        long_label[66] = b'c';
        long_label[67] = b'o';
        long_label[68] = b'm';
        assert_eq!(inspect_dns_exfil_bytes(&long_label[..69]), DnsExfilVerdict::InvalidDnsSyntax);

        let mut ring = DpopReplayRing64::new();
        assert!(ring.verify_and_record(42, 1000, 1010, 60));
        assert!(!ring.verify_and_record(42, 1010, 1010, 60)); // replay
        assert!(!ring.verify_and_record(99, 1000, 1200, 60)); // skew
        assert!(!ring.verify_and_record(0, 1000, 1000, 60)); // zero jti
    }
}
