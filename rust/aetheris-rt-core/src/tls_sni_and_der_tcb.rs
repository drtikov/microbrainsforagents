//! `#![no_std]` zero-heap wire-level TLS `ClientHello` SNI/ALPN verifier,
//! canonical ITU-T X.690 ASN.1 DER `SubjectPublicKeyInfo` locator,
//! monotonic tunnel byte-quota latch, and constant-time HTTP signature window/digest check.

/// Classification verdict for plaintext TLS `ClientHello` SNI & ALPN inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsSniVerdict {
    AllowedMatch = 0,
    NonTlsRecord = 1,
    MalformedClientHello = 2,
    LegacyTlsVersion = 3,
    MissingSni = 4,
    SniMismatch = 5,
    DisallowedAlpn = 6,
}

/// Strict canonical ASN.1 DER parsing error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DerError {
    Truncated = 1,
    IndefiniteLength = 2,
    NonMinimalLength = 3,
    UnexpectedTag = 4,
    TrailingBytes = 5,
}

/// Parsed ASN.1 DER TLV bounds within the caller's slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DerTlv {
    pub tag: u8,
    pub header_len: usize,
    pub value_start: usize,
    pub value_end: usize,
}

#[inline]
const fn ascii_lower(b: u8) -> u8 {
    if b >= b'A' && b <= b'Z' {
        b + 32
    } else {
        b
    }
}

fn trim_trailing_dot(mut s: &[u8]) -> &[u8] {
    while !s.is_empty() && s[s.len() - 1] == b'.' {
        s = &s[..s.len() - 1];
    }
    s
}

fn is_valid_dns_hostname(host: &[u8]) -> bool {
    let h = trim_trailing_dot(host);
    if h.is_empty() || h.len() > 253 {
        return false;
    }
    let mut i = 0usize;
    let mut label_len = 0usize;
    while i < h.len() {
        let b = h[i];
        if b == b'.' {
            if label_len == 0 || label_len > 63 {
                return false;
            }
            label_len = 0;
        } else if b.is_ascii_alphanumeric() || b == b'-' {
            label_len += 1;
            if label_len > 63 {
                return false;
            }
        } else {
            return false;
        }
        i += 1;
    }
    label_len > 0 && label_len <= 63
}

fn dns_eq_ignore_ascii_case(a: &[u8], b: &[u8]) -> bool {
    let ta = trim_trailing_dot(a);
    let tb = trim_trailing_dot(b);
    if ta.len() != tb.len() {
        return false;
    }
    let mut i = 0usize;
    while i < ta.len() {
        if ascii_lower(ta[i]) != ascii_lower(tb[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Inspect a plaintext TLS `ClientHello` record to defeat CDN domain fronting
/// and non-TLS protocol smuggling on `CONNECT <host>:443` tunnels without MITM.
pub fn verify_tls_client_hello_sni(buf: &[u8], expected_host: &[u8]) -> TlsSniVerdict {
    if !is_valid_dns_hostname(expected_host) {
        return TlsSniVerdict::SniMismatch;
    }
    if buf.is_empty() {
        return TlsSniVerdict::MalformedClientHello;
    }
    if buf[0] != 0x16 {
        return TlsSniVerdict::NonTlsRecord;
    }
    if buf.len() < 9 {
        return TlsSniVerdict::MalformedClientHello;
    }
    if buf[1] != 0x03 || buf[2] == 0x00 {
        return TlsSniVerdict::LegacyTlsVersion;
    }
    if buf[2] > 0x04 {
        return TlsSniVerdict::MalformedClientHello;
    }
    let rec_len = u16::from_be_bytes([buf[3], buf[4]]) as usize;
    let rec_end = match 5usize.checked_add(rec_len) {
        Some(v) if v <= buf.len() && rec_len >= 4 => v,
        _ => return TlsSniVerdict::MalformedClientHello,
    };
    let rec = &buf[5..rec_end];
    if rec[0] != 0x01 {
        return TlsSniVerdict::MalformedClientHello;
    }
    let hs_len = ((rec[1] as usize) << 16) | ((rec[2] as usize) << 8) | (rec[3] as usize);
    let hs_end = match 4usize.checked_add(hs_len) {
        Some(v) if v <= rec.len() && hs_len >= 38 => v,
        _ => return TlsSniVerdict::MalformedClientHello,
    };
    let ch = &rec[4..hs_end];
    let client_version = u16::from_be_bytes([ch[0], ch[1]]);
    let mut off = 34usize; // version (2) + random (32)

    // session_id
    if off >= ch.len() {
        return TlsSniVerdict::MalformedClientHello;
    }
    let sid_len = ch[off] as usize;
    off += 1;
    if sid_len > 32 {
        return TlsSniVerdict::MalformedClientHello;
    }
    off = match off.checked_add(sid_len) {
        Some(v) if v <= ch.len() => v,
        _ => return TlsSniVerdict::MalformedClientHello,
    };

    // cipher_suites
    if off + 2 > ch.len() {
        return TlsSniVerdict::MalformedClientHello;
    }
    let cs_len = u16::from_be_bytes([ch[off], ch[off + 1]]) as usize;
    off += 2;
    if cs_len < 2 || (cs_len & 1) != 0 {
        return TlsSniVerdict::MalformedClientHello;
    }
    off = match off.checked_add(cs_len) {
        Some(v) if v <= ch.len() => v,
        _ => return TlsSniVerdict::MalformedClientHello,
    };

    // compression_methods
    if off >= ch.len() {
        return TlsSniVerdict::MalformedClientHello;
    }
    let cm_len = ch[off] as usize;
    off += 1;
    if cm_len < 1 {
        return TlsSniVerdict::MalformedClientHello;
    }
    off = match off.checked_add(cm_len) {
        Some(v) if v <= ch.len() => v,
        _ => return TlsSniVerdict::MalformedClientHello,
    };

    // Extensions block
    if off + 2 > ch.len() {
        if client_version < 0x0303 {
            return TlsSniVerdict::LegacyTlsVersion;
        }
        return TlsSniVerdict::MissingSni;
    }
    let ext_total = u16::from_be_bytes([ch[off], ch[off + 1]]) as usize;
    off += 2;
    let ext_end = match off.checked_add(ext_total) {
        Some(v) if v <= ch.len() => v,
        _ => return TlsSniVerdict::MalformedClientHello,
    };

    let mut saw_sni = false;
    let mut sni_matched = false;
    let mut saw_supported_versions = false;
    let mut max_supported_ver: u16 = 0;

    while off < ext_end {
        if off + 4 > ext_end {
            return TlsSniVerdict::MalformedClientHello;
        }
        let ext_type = u16::from_be_bytes([ch[off], ch[off + 1]]);
        let ext_len = u16::from_be_bytes([ch[off + 2], ch[off + 3]]) as usize;
        off += 4;
        let data_end = match off.checked_add(ext_len) {
            Some(v) if v <= ext_end => v,
            _ => return TlsSniVerdict::MalformedClientHello,
        };
        let ext_data = &ch[off..data_end];
        off = data_end;

        if ext_type == 0x0000 {
            // server_name
            if ext_data.len() < 2 {
                return TlsSniVerdict::MalformedClientHello;
            }
            let list_len = u16::from_be_bytes([ext_data[0], ext_data[1]]) as usize;
            if 2 + list_len != ext_data.len() {
                return TlsSniVerdict::MalformedClientHello;
            }
            let mut p = 2usize;
            while p < ext_data.len() {
                if p + 3 > ext_data.len() {
                    return TlsSniVerdict::MalformedClientHello;
                }
                let name_type = ext_data[p];
                let name_len = u16::from_be_bytes([ext_data[p + 1], ext_data[p + 2]]) as usize;
                p += 3;
                let name_end = match p.checked_add(name_len) {
                    Some(v) if v <= ext_data.len() => v,
                    _ => return TlsSniVerdict::MalformedClientHello,
                };
                if name_type == 0x00 {
                    if saw_sni {
                        // Duplicate host_name entries are ambiguous; reject.
                        return TlsSniVerdict::MalformedClientHello;
                    }
                    let name = &ext_data[p..name_end];
                    if !is_valid_dns_hostname(name) {
                        return TlsSniVerdict::SniMismatch;
                    }
                    saw_sni = true;
                    sni_matched = dns_eq_ignore_ascii_case(name, expected_host);
                }
                p = name_end;
            }
        } else if ext_type == 0x002b {
            // supported_versions
            if ext_data.is_empty() {
                return TlsSniVerdict::MalformedClientHello;
            }
            let list_len = ext_data[0] as usize;
            if list_len < 2 || (list_len & 1) != 0 || 1 + list_len != ext_data.len() {
                return TlsSniVerdict::MalformedClientHello;
            }
            saw_supported_versions = true;
            let mut p = 1usize;
            while p < ext_data.len() {
                let ver = u16::from_be_bytes([ext_data[p], ext_data[p + 1]]);
                if ver > max_supported_ver {
                    max_supported_ver = ver;
                }
                p += 2;
            }
        } else if ext_type == 0x0010 {
            // ALPN: allow only HTTP protocols ("h2" or "http/1.1")
            if ext_data.len() < 2 {
                return TlsSniVerdict::MalformedClientHello;
            }
            let list_len = u16::from_be_bytes([ext_data[0], ext_data[1]]) as usize;
            if list_len == 0 || 2 + list_len != ext_data.len() {
                return TlsSniVerdict::MalformedClientHello;
            }
            let mut p = 2usize;
            while p < ext_data.len() {
                let plen = ext_data[p] as usize;
                p += 1;
                let pend = match p.checked_add(plen) {
                    Some(v) if v <= ext_data.len() && plen > 0 => v,
                    _ => return TlsSniVerdict::MalformedClientHello,
                };
                let proto = &ext_data[p..pend];
                if proto != b"h2" && proto != b"http/1.1" {
                    return TlsSniVerdict::DisallowedAlpn;
                }
                p = pend;
            }
        }
    }

    if saw_supported_versions {
        if max_supported_ver < 0x0303 {
            return TlsSniVerdict::LegacyTlsVersion;
        }
    } else if client_version < 0x0303 {
        return TlsSniVerdict::LegacyTlsVersion;
    }

    if !saw_sni {
        return TlsSniVerdict::MissingSni;
    }
    if !sni_matched {
        return TlsSniVerdict::SniMismatch;
    }
    TlsSniVerdict::AllowedMatch
}

/// Strictly parse one canonical ITU-T X.690 DER TLV at `offset`.
pub fn read_der_tlv(buf: &[u8], offset: usize) -> Result<DerTlv, DerError> {
    if offset >= buf.len() {
        return Err(DerError::Truncated);
    }
    let tag = buf[offset];
    if offset + 1 >= buf.len() {
        return Err(DerError::Truncated);
    }
    let len_byte = buf[offset + 1];
    let (header_len, value_len) = if len_byte < 0x80 {
        (2usize, len_byte as usize)
    } else if len_byte == 0x80 {
        return Err(DerError::IndefiniteLength);
    } else {
        let num_bytes = (len_byte & 0x7f) as usize;
        if num_bytes == 0 || num_bytes > 4 {
            return Err(DerError::NonMinimalLength);
        }
        let hdr_len = 2usize.checked_add(num_bytes).ok_or(DerError::Truncated)?;
        let len_end = offset.checked_add(hdr_len).ok_or(DerError::Truncated)?;
        if len_end > buf.len() {
            return Err(DerError::Truncated);
        }
        if buf[offset + 2] == 0 {
            return Err(DerError::NonMinimalLength);
        }
        let mut val = 0usize;
        let mut i = 0usize;
        while i < num_bytes {
            val = (val << 8) | (buf[offset + 2 + i] as usize);
            i += 1;
        }
        if val < 128 {
            return Err(DerError::NonMinimalLength);
        }
        (hdr_len, val)
    };
    let value_start = offset.checked_add(header_len).ok_or(DerError::Truncated)?;
    let value_end = value_start.checked_add(value_len).ok_or(DerError::Truncated)?;
    if value_end > buf.len() {
        return Err(DerError::Truncated);
    }
    Ok(DerTlv {
        tag,
        header_len,
        value_start,
        value_end,
    })
}

/// Locate the exact canonical `SubjectPublicKeyInfo` DER TLV byte slice `(start, end)`
/// inside an X.509 certificate for RFC 7469 `pin-sha256` pinning without external crypto libs.
pub fn extract_x509_spki_der_range(cert_der: &[u8]) -> Result<(usize, usize), DerError> {
    let outer = read_der_tlv(cert_der, 0)?;
    if outer.tag != 0x30 {
        return Err(DerError::UnexpectedTag);
    }
    if outer.value_end != cert_der.len() {
        return Err(DerError::TrailingBytes);
    }
    let tbs = read_der_tlv(cert_der, outer.value_start)?;
    if tbs.tag != 0x30 || tbs.value_end > outer.value_end {
        return Err(DerError::UnexpectedTag);
    }
    let tbs_end = tbs.value_end;
    let mut cur = tbs.value_start;

    // Optional version [0] EXPLICIT
    if cur < tbs_end && cert_der[cur] == 0xa0 {
        let ver = read_der_tlv(cert_der, cur)?;
        if ver.value_end > tbs_end {
            return Err(DerError::Truncated);
        }
        cur = ver.value_end;
    }

    // serialNumber (INTEGER 0x02)
    let serial = read_der_tlv(cert_der, cur)?;
    if serial.tag != 0x02 || serial.value_end > tbs_end {
        return Err(DerError::UnexpectedTag);
    }
    cur = serial.value_end;

    // signature, issuer, validity, subject (each SEQUENCE 0x30)
    let mut step = 0usize;
    while step < 4 {
        let field = read_der_tlv(cert_der, cur)?;
        if field.tag != 0x30 || field.value_end > tbs_end {
            return Err(DerError::UnexpectedTag);
        }
        cur = field.value_end;
        step += 1;
    }

    // subjectPublicKeyInfo (SEQUENCE 0x30 containing AlgorithmIdentifier + BIT STRING)
    let spki_start = cur;
    let spki = read_der_tlv(cert_der, spki_start)?;
    if spki.tag != 0x30 || spki.value_end > tbs_end {
        return Err(DerError::UnexpectedTag);
    }
    let alg = read_der_tlv(cert_der, spki.value_start)?;
    if alg.tag != 0x30 || alg.value_end > spki.value_end {
        return Err(DerError::UnexpectedTag);
    }
    let pk_bits = read_der_tlv(cert_der, alg.value_end)?;
    if pk_bits.tag != 0x03 || pk_bits.value_end > spki.value_end {
        return Err(DerError::UnexpectedTag);
    }
    Ok((spki_start, spki.value_end))
}

/// Saturating, permanently latching per-tunnel / per-token upload & download byte quota.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TunnelQuotaState {
    pub tx_bytes: u64,
    pub rx_bytes: u64,
    pub max_tx_bytes: u64,
    pub max_rx_bytes: u64,
    pub max_total_bytes: u64,
    pub exceeded_latched: bool,
}

impl TunnelQuotaState {
    pub const fn new(max_tx_bytes: u64, max_rx_bytes: u64, max_total_bytes: u64) -> Self {
        Self {
            tx_bytes: 0,
            rx_bytes: 0,
            max_tx_bytes,
            max_rx_bytes,
            max_total_bytes,
            exceeded_latched: false,
        }
    }

    /// Charge outbound (`tx_delta`) and inbound (`rx_delta`) bytes monotonically.
    /// Permanently latches `exceeded_latched = true` once any cap is crossed.
    pub fn charge(&mut self, tx_delta: u64, rx_delta: u64) -> bool {
        self.tx_bytes = self.tx_bytes.saturating_add(tx_delta);
        self.rx_bytes = self.rx_bytes.saturating_add(rx_delta);
        let total = self.tx_bytes.saturating_add(self.rx_bytes);
        if self.exceeded_latched
            || self.tx_bytes > self.max_tx_bytes
            || self.rx_bytes > self.max_rx_bytes
            || total > self.max_total_bytes
        {
            self.exceeded_latched = true;
            return false;
        }
        true
    }
}

/// Constant-time SHA-256 digest match plus RFC 9421 timestamp validity window verification.
pub fn verify_http_sig_window_and_digest32(
    expected_sha256: &[u8; 32],
    actual_sha256: &[u8; 32],
    created_s: u64,
    expires_s: u64,
    now_s: u64,
    max_ttl_s: u64,
    skew_s: u64,
) -> bool {
    let mut diff = 0u8;
    let mut i = 0usize;
    while i < 32 {
        diff |= expected_sha256[i] ^ actual_sha256[i];
        i += 1;
    }
    let window_ok = expires_s >= created_s
        && (expires_s - created_s) <= max_ttl_s
        && now_s.saturating_add(skew_s) >= created_s
        && now_s <= expires_s.saturating_add(skew_s);
    diff == 0 && window_ok
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_client_hello(sni: &[u8], alpn: Option<&[u8]>, tls_ver: u16) -> std::vec::Vec<u8> {
        let mut exts = std::vec::Vec::new();
        if !sni.is_empty() {
            let entry_len = 3 + sni.len();
            exts.extend_from_slice(&0x0000u16.to_be_bytes());
            exts.extend_from_slice(&((2 + entry_len) as u16).to_be_bytes());
            exts.extend_from_slice(&(entry_len as u16).to_be_bytes());
            exts.push(0x00);
            exts.extend_from_slice(&(sni.len() as u16).to_be_bytes());
            exts.extend_from_slice(sni);
        }
        // supported_versions
        exts.extend_from_slice(&0x002bu16.to_be_bytes());
        exts.extend_from_slice(&3u16.to_be_bytes());
        exts.push(2);
        exts.extend_from_slice(&tls_ver.to_be_bytes());
        if let Some(proto) = alpn {
            let list_len = 1 + proto.len();
            exts.extend_from_slice(&0x0010u16.to_be_bytes());
            exts.extend_from_slice(&((2 + list_len) as u16).to_be_bytes());
            exts.extend_from_slice(&(list_len as u16).to_be_bytes());
            exts.push(proto.len() as u8);
            exts.extend_from_slice(proto);
        }

        let mut ch = std::vec::Vec::new();
        ch.extend_from_slice(&0x0303u16.to_be_bytes());
        ch.extend_from_slice(&[0x11u8; 32]);
        ch.push(0); // session_id len
        ch.extend_from_slice(&2u16.to_be_bytes());
        ch.extend_from_slice(&[0x13, 0x01]);
        ch.push(1);
        ch.push(0);
        ch.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        ch.extend_from_slice(&exts);

        let mut hs = std::vec::Vec::new();
        hs.push(0x01);
        let hl = ch.len();
        hs.push(((hl >> 16) & 0xff) as u8);
        hs.push(((hl >> 8) & 0xff) as u8);
        hs.push((hl & 0xff) as u8);
        hs.extend_from_slice(&ch);

        let mut rec = std::vec::Vec::new();
        rec.push(0x16);
        rec.extend_from_slice(&[0x03, 0x01]);
        rec.extend_from_slice(&(hs.len() as u16).to_be_bytes());
        rec.extend_from_slice(&hs);
        rec
    }

    fn der_wrap(tag: u8, body: &[u8]) -> std::vec::Vec<u8> {
        let mut out = std::vec::Vec::new();
        out.push(tag);
        if body.len() < 128 {
            out.push(body.len() as u8);
        } else if body.len() <= 255 {
            out.push(0x81);
            out.push(body.len() as u8);
        } else {
            out.push(0x82);
            out.push(((body.len() >> 8) & 0xff) as u8);
            out.push((body.len() & 0xff) as u8);
        }
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn tls_sni_alpn_and_legacy_checks() {
        let ch_ok = build_client_hello(b"Api.Example.COM", Some(b"h2"), 0x0304);
        assert_eq!(verify_tls_client_hello_sni(&ch_ok, b"api.example.com"), TlsSniVerdict::AllowedMatch);
        assert_eq!(verify_tls_client_hello_sni(&ch_ok, b"evil.example.com"), TlsSniVerdict::SniMismatch);

        let ch_ssh = build_client_hello(b"api.example.com", Some(b"ssh"), 0x0304);
        assert_eq!(verify_tls_client_hello_sni(&ch_ssh, b"api.example.com"), TlsSniVerdict::DisallowedAlpn);

        let ch_old = build_client_hello(b"api.example.com", None, 0x0301);
        assert_eq!(verify_tls_client_hello_sni(&ch_old, b"api.example.com"), TlsSniVerdict::LegacyTlsVersion);

        let ch_nosni = build_client_hello(b"", None, 0x0304);
        assert_eq!(verify_tls_client_hello_sni(&ch_nosni, b"api.example.com"), TlsSniVerdict::MissingSni);

        assert_eq!(verify_tls_client_hello_sni(b"SSH-2.0-OpenSSH", b"api.example.com"), TlsSniVerdict::NonTlsRecord);
    }

    #[test]
    fn der_tlv_and_spki_locator() {
        assert_eq!(read_der_tlv(&[0x30, 0x80, 0x00, 0x00], 0), Err(DerError::IndefiniteLength));
        assert_eq!(read_der_tlv(&[0x30, 0x81, 0x05, 0, 0, 0, 0, 0], 0), Err(DerError::NonMinimalLength));
        assert_eq!(read_der_tlv(&[0x30, 0x82, 0x00, 0x80], 0), Err(DerError::NonMinimalLength));

        let spki = der_wrap(0x30, &[&der_wrap(0x30, &[0x06, 0x01, 0x01])[..], &der_wrap(0x03, &[0x00, 1, 2, 3, 4])[..]].concat());
        let tbs = der_wrap(
            0x30,
            &[
                &der_wrap(0xa0, &der_wrap(0x02, &[2]))[..],
                &der_wrap(0x02, &[1])[..],
                &der_wrap(0x30, &[])[..],
                &der_wrap(0x30, &[])[..],
                &der_wrap(0x30, &[])[..],
                &der_wrap(0x30, &[])[..],
                &spki[..],
            ]
            .concat(),
        );
        let cert = der_wrap(0x30, &[&tbs[..], &der_wrap(0x30, &[])[..], &der_wrap(0x03, &[0])[..]].concat());
        let (s, e) = extract_x509_spki_der_range(&cert).unwrap();
        assert_eq!(&cert[s..e], spki.as_slice());
    }

    #[test]
    fn quota_latch_and_http_sig_window() {
        let mut q = TunnelQuotaState::new(100, 200, 250);
        assert!(q.charge(60, 100));
        assert!(!q.charge(50, 0));
        assert!(q.exceeded_latched);
        assert!(!q.charge(0, 0));

        let d = [0x42u8; 32];
        let mut d_bad = d;
        d_bad[31] ^= 1;
        assert!(verify_http_sig_window_and_digest32(&d, &d, 1000, 1060, 1020, 300, 5));
        assert!(!verify_http_sig_window_and_digest32(&d, &d_bad, 1000, 1060, 1020, 300, 5));
        assert!(!verify_http_sig_window_and_digest32(&d, &d, 1000, 1060, 1100, 300, 5));
    }
}
