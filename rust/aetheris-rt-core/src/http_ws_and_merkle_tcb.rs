//! `#![no_std]` zero-heap HTTP/1.1 anti-smuggling framing verifier (RFC 9112),
//! RFC 6455 WebSocket frame header & continuation quota state machine,
//! RFC 6962 / RFC 9162 SHA-256 Merkle inclusion verifier, and OAuth 2.1 callback
//! invariant gate (`v0.41.0`).

use crate::security_tcb::{ct_eq_32, Sha256};

/// Maximum RFC 6962 Merkle audit proof depth supported in constant stack space.
pub const MAX_MERKLE_PROOF_DEPTH: usize = 64;

/// Verdict for raw HTTP/1.1 request/response header framing (RFC 9112 §5 & §6.3).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Http11FramingVerdict {
    Ok = 0,
    MalformedOrEmpty = 1,
    BareLfOrControlByte = 2,
    ObsFoldOrSpaceBeforeColon = 3,
    ClAndTeConflict = 4,
    DuplicateOrInvalidContentLength = 5,
    UnsupportedTransferEncoding = 6,
}

#[inline]
const fn eq_ascii_icase(a: &[u8], lower_b: &[u8]) -> bool {
    if a.len() != lower_b.len() {
        return false;
    }
    let mut i = 0usize;
    while i < a.len() {
        let mut ch = a[i];
        if ch >= b'A' && ch <= b'Z' {
            ch += 32;
        }
        if ch != lower_b[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
fn trim_ows(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first == b' ' || first == b'\t' {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last == b' ' || last == b'\t' {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

#[inline]
fn parse_strict_content_length(val: &[u8]) -> Option<u64> {
    if val.is_empty() {
        return None;
    }
    let mut acc: u64 = 0;
    let mut i = 0usize;
    while i < val.len() {
        let b = val[i];
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
        i += 1;
    }
    Some(acc)
}

/// Strictly validates a raw HTTP/1.1 start-line + header block against framing desync attacks.
///
/// Enforces:
/// - CRLF-only line endings (no bare `\n` or standalone `\r`, no NUL/CTL bytes)
/// - No RFC 9112 §5.2 obs-fold leading whitespace and no whitespace before `:`
/// - Mutual exclusion of `Content-Length` and `Transfer-Encoding` (RFC 9112 §6.3)
/// - No duplicate or malformed `Content-Length` headers
/// - Only canonical `Transfer-Encoding: chunked` is accepted
pub fn verify_http11_framing_no_smuggling(hdr_block: &[u8]) -> Http11FramingVerdict {
    if hdr_block.is_empty() || hdr_block.len() > 65_536 {
        return Http11FramingVerdict::MalformedOrEmpty;
    }

    // First verify every `\r` is followed by `\n` and every `\n` is preceded by `\r`.
    let mut idx = 0usize;
    while idx < hdr_block.len() {
        let b = hdr_block[idx];
        if b == b'\r' {
            if idx + 1 >= hdr_block.len() || hdr_block[idx + 1] != b'\n' {
                return Http11FramingVerdict::BareLfOrControlByte;
            }
            idx += 2;
            continue;
        }
        if b == b'\n' {
            return Http11FramingVerdict::BareLfOrControlByte;
        }
        idx += 1;
    }

    let mut pos = 0usize;
    let mut line_no = 0usize;
    let mut saw_cl = false;
    let mut saw_te = false;

    while pos < hdr_block.len() {
        let start = pos;
        let mut end = pos;
        let mut found_crlf = false;
        while end < hdr_block.len() {
            if hdr_block[end] == b'\r' {
                found_crlf = true;
                break;
            }
            end += 1;
        }
        if !found_crlf {
            return Http11FramingVerdict::MalformedOrEmpty;
        }
        let line = &hdr_block[start..end];
        pos = end + 2;

        if line_no == 0 {
            if line.is_empty() {
                return Http11FramingVerdict::MalformedOrEmpty;
            }
            let mut j = 0usize;
            while j < line.len() {
                let ch = line[j];
                if ch < 0x20 || ch == 0x7f {
                    return Http11FramingVerdict::BareLfOrControlByte;
                }
                j += 1;
            }
            line_no = 1;
            continue;
        }

        // Empty CRLF terminates the header block.
        if line.is_empty() {
            break;
        }

        // Reject RFC 9112 §5.2 obs-fold continuation lines.
        if line[0] == b' ' || line[0] == b'\t' {
            return Http11FramingVerdict::ObsFoldOrSpaceBeforeColon;
        }

        let mut colon: Option<usize> = None;
        let mut j = 0usize;
        while j < line.len() {
            if line[j] == b':' {
                colon = Some(j);
                break;
            }
            j += 1;
        }
        let colon_idx = match colon {
            Some(c) if c > 0 => c,
            _ => return Http11FramingVerdict::MalformedOrEmpty,
        };

        let name = &line[..colon_idx];
        let mut k = 0usize;
        while k < name.len() {
            let ch = name[k];
            if ch == b' ' || ch == b'\t' {
                return Http11FramingVerdict::ObsFoldOrSpaceBeforeColon;
            }
            if !(0x21..=0x7e).contains(&ch) {
                return Http11FramingVerdict::BareLfOrControlByte;
            }
            k += 1;
        }

        let raw_val = &line[colon_idx + 1..];
        let mut v_i = 0usize;
        while v_i < raw_val.len() {
            let ch = raw_val[v_i];
            if ch != b'\t' && (ch < 0x20 || ch == 0x7f) {
                return Http11FramingVerdict::BareLfOrControlByte;
            }
            v_i += 1;
        }
        let val = trim_ows(raw_val);

        if eq_ascii_icase(name, b"content-length") {
            if saw_cl || parse_strict_content_length(val).is_none() {
                return Http11FramingVerdict::DuplicateOrInvalidContentLength;
            }
            saw_cl = true;
        } else if eq_ascii_icase(name, b"transfer-encoding") {
            if saw_te || !eq_ascii_icase(val, b"chunked") {
                return Http11FramingVerdict::UnsupportedTransferEncoding;
            }
            saw_te = true;
        }

        if saw_cl && saw_te {
            return Http11FramingVerdict::ClAndTeConflict;
        }
        line_no += 1;
    }

    if line_no == 0 {
        return Http11FramingVerdict::MalformedOrEmpty;
    }
    Http11FramingVerdict::Ok
}

/// Verdict for RFC 6455 WebSocket frame header and continuation-stream validation.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WsFrameVerdict {
    Ok = 0,
    NeedMoreBytes = 1,
    ReservedBitsNonZero = 2,
    InvalidOpcode = 3,
    MaskPolicyViolation = 4,
    ControlFrameFragmentedOrOversize = 5,
    NonMinimalOrNegativeLength = 6,
    InvalidFragmentInterleaving = 7,
    MessageQuotaExceeded = 8,
}

/// Parsed metadata for a validated RFC 6455 WebSocket frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WsFrameMeta {
    pub fin: bool,
    pub opcode: u8,
    pub masked: bool,
    pub header_len: usize,
    pub payload_len: u64,
}

#[inline]
const fn is_valid_ws_opcode(opcode: u8) -> bool {
    matches!(opcode, 0x0 | 0x1 | 0x2 | 0x8 | 0x9 | 0xA)
}

/// Validates an RFC 6455 WebSocket frame header without allocation or panics.
pub fn validate_ws_frame_header(
    hdr: &[u8],
    expect_masked: bool,
) -> Result<WsFrameMeta, WsFrameVerdict> {
    if hdr.len() < 2 {
        return Err(WsFrameVerdict::NeedMoreBytes);
    }
    let b0 = hdr[0];
    let b1 = hdr[1];
    let fin = (b0 & 0x80) != 0;
    if (b0 & 0x70) != 0 {
        return Err(WsFrameVerdict::ReservedBitsNonZero);
    }
    let opcode = b0 & 0x0f;
    if !is_valid_ws_opcode(opcode) {
        return Err(WsFrameVerdict::InvalidOpcode);
    }
    let masked = (b1 & 0x80) != 0;
    if masked != expect_masked {
        return Err(WsFrameVerdict::MaskPolicyViolation);
    }
    let len7 = (b1 & 0x7f) as u64;
    if opcode >= 0x8 && (!fin || len7 > 125) {
        return Err(WsFrameVerdict::ControlFrameFragmentedOrOversize);
    }

    let (ext_len, payload_len) = if len7 <= 125 {
        (0usize, len7)
    } else if len7 == 126 {
        if hdr.len() < 4 {
            return Err(WsFrameVerdict::NeedMoreBytes);
        }
        let raw16 = u16::from_be_bytes([hdr[2], hdr[3]]) as u64;
        if raw16 < 126 {
            return Err(WsFrameVerdict::NonMinimalOrNegativeLength);
        }
        (2usize, raw16)
    } else {
        if hdr.len() < 10 {
            return Err(WsFrameVerdict::NeedMoreBytes);
        }
        let raw64 = u64::from_be_bytes([
            hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7], hdr[8], hdr[9],
        ]);
        if (raw64 & (1u64 << 63)) != 0 || raw64 < 65_536 {
            return Err(WsFrameVerdict::NonMinimalOrNegativeLength);
        }
        (8usize, raw64)
    };

    let header_len = 2usize + ext_len + if masked { 4usize } else { 0usize };
    if hdr.len() < header_len {
        return Err(WsFrameVerdict::NeedMoreBytes);
    }

    Ok(WsFrameMeta {
        fin,
        opcode,
        masked,
        header_len,
        payload_len,
    })
}

/// Monotonic, permanently-latching RFC 6455 fragmentation & message-size quota guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WsFragmentState {
    pub in_fragment: bool,
    pub current_msg_bytes: u64,
    pub max_msg_bytes: u64,
    pub fault_latched: bool,
}

impl WsFragmentState {
    pub const fn new(max_msg_bytes: u64) -> Self {
        Self {
            in_fragment: false,
            current_msg_bytes: 0,
            max_msg_bytes,
            fault_latched: false,
        }
    }

    /// Processes one validated frame header against fragmentation rules and quota.
    pub fn step_frame(
        &mut self,
        opcode: u8,
        fin: bool,
        payload_len: u64,
    ) -> Result<(), WsFrameVerdict> {
        if self.fault_latched {
            return Err(WsFrameVerdict::MessageQuotaExceeded);
        }
        if !is_valid_ws_opcode(opcode) {
            self.fault_latched = true;
            return Err(WsFrameVerdict::InvalidOpcode);
        }
        if opcode >= 0x8 {
            if !fin || payload_len > 125 {
                self.fault_latched = true;
                return Err(WsFrameVerdict::ControlFrameFragmentedOrOversize);
            }
            if payload_len > self.max_msg_bytes {
                self.fault_latched = true;
                return Err(WsFrameVerdict::MessageQuotaExceeded);
            }
            return Ok(());
        }
        if opcode == 0x0 && !self.in_fragment {
            self.fault_latched = true;
            return Err(WsFrameVerdict::InvalidFragmentInterleaving);
        }
        if (opcode == 0x1 || opcode == 0x2) && self.in_fragment {
            self.fault_latched = true;
            return Err(WsFrameVerdict::InvalidFragmentInterleaving);
        }
        let next_bytes = self.current_msg_bytes.saturating_add(payload_len);
        if next_bytes > self.max_msg_bytes {
            self.fault_latched = true;
            return Err(WsFrameVerdict::MessageQuotaExceeded);
        }
        if fin {
            self.in_fragment = false;
            self.current_msg_bytes = 0;
        } else {
            self.in_fragment = true;
            self.current_msg_bytes = next_bytes;
        }
        Ok(())
    }
}

/// RFC 6962 / RFC 9162 domain-separated leaf hash: `SHA-256(0x00 || leaf_data)`.
pub fn merkle_leaf_hash_sha256(leaf_data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&[0x00u8]);
    h.update(leaf_data);
    h.finalize()
}

/// RFC 6962 / RFC 9162 domain-separated interior hash: `SHA-256(0x01 || left || right)`.
pub fn merkle_node_hash_sha256(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&[0x01u8]);
    h.update(left);
    h.update(right);
    h.finalize()
}

/// RFC 9162 §2.1.3.2 Merkle inclusion proof verifier with pluggable node combiner (used by Kani).
pub fn verify_rfc6962_inclusion_with_combiner<F>(
    leaf_hash32: &[u8; 32],
    leaf_index: u64,
    tree_size: u64,
    proof_nodes: &[[u8; 32]],
    expected_root32: &[u8; 32],
    combine_node: F,
) -> bool
where
    F: Fn(&[u8; 32], &[u8; 32]) -> [u8; 32],
{
    if tree_size == 0 || leaf_index >= tree_size || proof_nodes.len() > MAX_MERKLE_PROOF_DEPTH {
        return false;
    }
    let mut fn_idx = leaf_index;
    let mut sn = tree_size - 1;
    let mut r = *leaf_hash32;
    let mut i = 0usize;
    while i < proof_nodes.len() {
        if sn == 0 {
            return false;
        }
        let p = &proof_nodes[i];
        if (fn_idx & 1) == 1 || fn_idx == sn {
            r = combine_node(p, &r);
            while (fn_idx & 1) == 0 && fn_idx != 0 {
                fn_idx >>= 1;
                sn >>= 1;
            }
        } else {
            r = combine_node(&r, p);
        }
        fn_idx >>= 1;
        sn >>= 1;
        i += 1;
    }
    sn == 0 && fn_idx == 0 && ct_eq_32(&r, expected_root32)
}

/// Verifies an RFC 6962 / RFC 9162 SHA-256 Merkle inclusion proof in constant time.
pub fn verify_rfc6962_inclusion_root32(
    leaf_hash32: &[u8; 32],
    leaf_index: u64,
    tree_size: u64,
    proof_nodes: &[[u8; 32]],
    expected_root32: &[u8; 32],
) -> bool {
    verify_rfc6962_inclusion_with_combiner(
        leaf_hash32,
        leaf_index,
        tree_size,
        proof_nodes,
        expected_root32,
        merkle_node_hash_sha256,
    )
}

/// Verdict for OAuth 2.1 callback security invariants (RFC 9700 / RFC 9207).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuth21Verdict {
    Allowed = 0,
    PkceS256Required = 1,
    AlreadyConsumedReplay = 2,
    StateMismatch = 3,
    IssuerMixUpDetected = 4,
    ExpiredOrFutureTimestamp = 5,
}

#[inline]
fn ct_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    let mut i = 0usize;
    while i < 16 {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    diff == 0
}

/// Constant-time OAuth 2.1 callback invariant gate enforcing S256 PKCE, single-use state,
/// RFC 9207 issuer mix-up binding, and overflow-safe TTL window.
#[allow(clippy::too_many_arguments)]
pub fn verify_oauth21_callback_invariants(
    is_s256: bool,
    already_consumed: bool,
    state_expected: &[u8; 16],
    state_got: &[u8; 16],
    iss_expected32: &[u8; 32],
    iss_got32: &[u8; 32],
    issued_at_s: u64,
    now_s: u64,
    max_ttl_s: u64,
) -> OAuth21Verdict {
    let state_ok = ct_eq_16(state_expected, state_got);
    let iss_ok = ct_eq_32(iss_expected32, iss_got32);
    if !is_s256 {
        return OAuth21Verdict::PkceS256Required;
    }
    if already_consumed {
        return OAuth21Verdict::AlreadyConsumedReplay;
    }
    if !state_ok {
        return OAuth21Verdict::StateMismatch;
    }
    if !iss_ok {
        return OAuth21Verdict::IssuerMixUpDetected;
    }
    if max_ttl_s == 0 || now_s < issued_at_s || (now_s - issued_at_s) > max_ttl_s {
        return OAuth21Verdict::ExpiredOrFutureTimestamp;
    }
    OAuth21Verdict::Allowed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    fn split_largest_pow2_lt(n: usize) -> usize {
        let mut k = 1usize;
        while (k << 1) < n {
            k <<= 1;
        }
        k
    }

    fn mth(leaves: &[[u8; 32]]) -> [u8; 32] {
        if leaves.len() == 1 {
            return leaves[0];
        }
        let k = split_largest_pow2_lt(leaves.len());
        let l = mth(&leaves[..k]);
        let r = mth(&leaves[k..]);
        merkle_node_hash_sha256(&l, &r)
    }

    fn path(m: usize, leaves: &[[u8; 32]], out: &mut Vec<[u8; 32]>) {
        let n = leaves.len();
        if n <= 1 {
            return;
        }
        let k = split_largest_pow2_lt(n);
        if m < k {
            path(m, &leaves[..k], out);
            out.push(mth(&leaves[k..]));
        } else {
            path(m - k, &leaves[k..], out);
            out.push(mth(&leaves[..k]));
        }
    }

    #[test]
    fn http11_framing_blocks_smuggling_and_accepts_valid() {
        assert_eq!(
            verify_http11_framing_no_smuggling(
                b"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4\r\n\r\n"
            ),
            Http11FramingVerdict::Ok
        );
        assert_eq!(
            verify_http11_framing_no_smuggling(
                b"POST /mcp HTTP/1.1\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n"
            ),
            Http11FramingVerdict::ClAndTeConflict
        );
        assert_eq!(
            verify_http11_framing_no_smuggling(
                b"POST /mcp HTTP/1.1\r\nContent-Length: 4\r\nContent-Length: 4\r\n\r\n"
            ),
            Http11FramingVerdict::DuplicateOrInvalidContentLength
        );
        assert_eq!(
            verify_http11_framing_no_smuggling(b"GET / HTTP/1.1\r\nContent-Length : 4\r\n\r\n"),
            Http11FramingVerdict::ObsFoldOrSpaceBeforeColon
        );
        assert_eq!(
            verify_http11_framing_no_smuggling(b"GET / HTTP/1.1\nHost: a\r\n\r\n"),
            Http11FramingVerdict::BareLfOrControlByte
        );
        assert_eq!(
            verify_http11_framing_no_smuggling(
                b"POST / HTTP/1.1\r\nTransfer-Encoding: xchunked\r\n\r\n"
            ),
            Http11FramingVerdict::UnsupportedTransferEncoding
        );
        assert_eq!(
            verify_http11_framing_no_smuggling(b"GET / HTTP/1.1\r\nHost: a\r\n folded\r\n\r\n"),
            Http11FramingVerdict::ObsFoldOrSpaceBeforeColon
        );
    }

    #[test]
    fn ws_frame_header_and_fragment_quota_work() {
        let valid_masked = [0x81u8, 0x85, 1, 2, 3, 4];
        let meta = validate_ws_frame_header(&valid_masked, true).unwrap();
        assert_eq!(meta.opcode, 1);
        assert_eq!(meta.payload_len, 5);
        assert_eq!(meta.header_len, 6);

        assert_eq!(
            validate_ws_frame_header(&[0xC1, 0x80, 0, 0, 0, 0], true),
            Err(WsFrameVerdict::ReservedBitsNonZero)
        );
        assert_eq!(
            validate_ws_frame_header(&[0x09, 0x80, 0, 0, 0, 0], true),
            Err(WsFrameVerdict::ControlFrameFragmentedOrOversize)
        );
        assert_eq!(
            validate_ws_frame_header(&[0x81, 0xFE, 0x00, 0x10, 0, 0, 0, 0], true),
            Err(WsFrameVerdict::NonMinimalOrNegativeLength)
        );
        assert_eq!(
            validate_ws_frame_header(&[0x81, 0x01], true),
            Err(WsFrameVerdict::MaskPolicyViolation)
        );

        let mut st = WsFragmentState::new(100);
        assert!(st.step_frame(0x1, false, 60).is_ok());
        assert!(st.step_frame(0x9, true, 0).is_ok()); // Ping mid-fragment legal
        assert!(st.step_frame(0x0, true, 40).is_ok());
        assert!(st.step_frame(0x1, false, 60).is_ok());
        assert_eq!(
            st.step_frame(0x0, true, 41),
            Err(WsFrameVerdict::MessageQuotaExceeded)
        );
        assert_eq!(
            st.step_frame(0x1, true, 0),
            Err(WsFrameVerdict::MessageQuotaExceeded)
        );
    }

    #[test]
    fn rfc6962_merkle_inclusion_all_sizes_1_to_9() {
        for size in 1..=9usize {
            let mut leaves: Vec<[u8; 32]> = Vec::new();
            for i in 0..size {
                leaves.push(merkle_leaf_hash_sha256(&[i as u8, (size as u8) ^ 0x5a]));
            }
            let root = mth(&leaves);
            for idx in 0..size {
                let mut prf = Vec::new();
                path(idx, &leaves, &mut prf);
                assert!(verify_rfc6962_inclusion_root32(
                    &leaves[idx],
                    idx as u64,
                    size as u64,
                    &prf,
                    &root
                ));
                let mut bad_root = root;
                bad_root[0] ^= 1;
                assert!(!verify_rfc6962_inclusion_root32(
                    &leaves[idx],
                    idx as u64,
                    size as u64,
                    &prf,
                    &bad_root
                ));
            }
        }
    }

    #[test]
    fn oauth21_invariants_enforce_s256_mixup_and_replay() {
        let st = [0x11u8; 16];
        let iss = [0x22u8; 32];
        assert_eq!(
            verify_oauth21_callback_invariants(true, false, &st, &st, &iss, &iss, 100, 150, 300),
            OAuth21Verdict::Allowed
        );
        assert_eq!(
            verify_oauth21_callback_invariants(false, false, &st, &st, &iss, &iss, 100, 150, 300),
            OAuth21Verdict::PkceS256Required
        );
        assert_eq!(
            verify_oauth21_callback_invariants(true, true, &st, &st, &iss, &iss, 100, 150, 300),
            OAuth21Verdict::AlreadyConsumedReplay
        );
        let bad_iss = [0x23u8; 32];
        assert_eq!(
            verify_oauth21_callback_invariants(true, false, &st, &st, &iss, &bad_iss, 100, 150, 300),
            OAuth21Verdict::IssuerMixUpDetected
        );
    }
}
