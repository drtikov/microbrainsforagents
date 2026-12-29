//! Pure `#![no_std]` TCB primitives for v0.42.0:
//! - RFC 8259 strict JSON duplicate-key (Unicode-unescaped), NUL, and lone-surrogate verifier
//! - Monotonic subagent delegation lattice (non-laundering taint + capability subset + depth cap)
//! - Case-folded gate-tamper and runtime code-injection environment variable classifier
//! - Persistent agent memory write taint and sleeper-trigger gate
//!
//! Zero heap allocation, zero `unsafe`, zero recursion, and zero `std::` outside `#[cfg(test)]`.

/// Maximum supported JSON nesting depth inside the `#![no_std]` verifier.
pub const MAX_JSON_DEPTH: usize = 32;
/// Maximum tracked keys per object/pool specification.
pub const MAX_KEYS_PER_OBJECT: usize = 64;
/// Maximum concurrently active open-object keys tracked in the zero-heap stack pool.
const KEY_POOL_CAP: usize = 256;

/// Verdict returned by [`verify_json_strict_no_dup_or_nul`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonStrictVerdict {
    /// Strict RFC 8259 JSON with no duplicate keys (even under `\uXXXX`), no NULs, and no lone surrogates.
    Ok = 0,
    /// Malformed syntax, control character, invalid escape, or trailing garbage.
    MalformedSyntax = 1,
    /// Nesting depth exceeded `max_depth` (clamped to `1..=MAX_JSON_DEPTH`).
    DepthExceeded = 2,
    /// Raw `0x00` byte or `\u0000` escape sequence inside a string or key.
    NulByteInString = 3,
    /// Unpaired UTF-16 surrogate escape (`\uD800`..`\uDFFF`).
    LoneSurrogateEscape = 4,
    /// Duplicate object key within the same object after full `\uXXXX` / backslash unescaping.
    DuplicateObjectKey = 5,
    /// Open-object key tracking pool exceeded (`KEY_POOL_CAP`).
    ObjectKeyLimitExceeded = 6,
}

/// Verdict returned by [`verify_subagent_delegation_step`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubagentDelegationVerdict {
    /// Delegation preserves taint monotonicity, narrows/maintains capabilities, and respects depth.
    Allowed = 0,
    /// Delegation depth reached or exceeded `max_depth` (or `max_depth == 0`).
    DepthLimitExceeded = 1,
    /// Child taint mask dropped one or more bits present in parent taint mask.
    TaintLaunderingDetected = 2,
    /// Child capability mask granted one or more bits absent from parent capability mask.
    CapabilityEscalationDetected = 3,
    /// Parent carries untrusted taint and delegated prompt contains a secret.
    TaintedSecretLeakInPrompt = 4,
}

/// Verdict returned by [`inspect_env_var_name_bytes`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvVarVerdict {
    /// Environment variable name is not on gate-tamper or runtime-injection lists.
    Clean = 0,
    /// Variable weakens or disables Aetheris enforcement gates.
    GateTamperBlocked = 1,
    /// Variable enables dynamic-linker or runtime startup code injection.
    RuntimeCodeInjectionBlocked = 2,
}

/// Verdict returned by [`verify_persistent_memory_write_gate`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryWriteVerdict {
    /// Write is allowed.
    Allowed = 0,
    /// Persistent memory write attempted while holding untrusted taint.
    UntrustedTaintMemoryPoisoning = 1,
    /// Persistent memory write contains a sleeper/conditional trigger payload.
    SleeperTriggerBlocked = 2,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameKind {
    ObjectExpectKeyOrEnd,
    ObjectExpectKey,
    ObjectAfterValue,
    ArrayExpectValOrEnd,
    ArrayExpectVal,
    ArrayAfterValue,
}

#[derive(Clone, Copy)]
struct Frame {
    kind: FrameKind,
    pool_base: u16,
    key_count: u16,
}

impl Frame {
    const EMPTY: Self = Self {
        kind: FrameKind::ObjectExpectKeyOrEnd,
        pool_base: 0,
        key_count: 0,
    };
}

#[derive(Clone, Copy)]
struct KeySpan {
    start: u32,
    end: u32,
}

impl KeySpan {
    const EMPTY: Self = Self { start: 0, end: 0 };
}

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
fn skip_ws(buf: &[u8], mut i: usize) -> usize {
    while i < buf.len() && is_ws(buf[i]) {
        i += 1;
    }
    i
}

#[inline]
fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u16),
        b'a'..=b'f' => Some((b - b'a' + 10) as u16),
        b'A'..=b'F' => Some((b - b'A' + 10) as u16),
        _ => None,
    }
}

#[inline]
fn parse_u4_hex(buf: &[u8], pos: usize) -> Option<u16> {
    if pos.checked_add(4)? > buf.len() {
        return None;
    }
    let h0 = hex_nibble(buf[pos])?;
    let h1 = hex_nibble(buf[pos + 1])?;
    let h2 = hex_nibble(buf[pos + 2])?;
    let h3 = hex_nibble(buf[pos + 3])?;
    Some((h0 << 12) | (h1 << 8) | (h2 << 4) | h3)
}

/// Scan a JSON string starting at `quote_pos`.
/// Returns `(inner_start, inner_end, after_quote)`.
fn scan_json_string(buf: &[u8], quote_pos: usize) -> Result<(usize, usize, usize), JsonStrictVerdict> {
    if quote_pos >= buf.len() || buf[quote_pos] != b'"' {
        return Err(JsonStrictVerdict::MalformedSyntax);
    }
    let start = quote_pos + 1;
    let mut i = start;
    while i < buf.len() {
        let b = buf[i];
        if b == b'"' {
            return Ok((start, i, i + 1));
        }
        if b == 0 {
            return Err(JsonStrictVerdict::NulByteInString);
        }
        if b < 0x20 {
            return Err(JsonStrictVerdict::MalformedSyntax);
        }
        if b == b'\\' {
            i += 1;
            if i >= buf.len() {
                return Err(JsonStrictVerdict::MalformedSyntax);
            }
            match buf[i] {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    i += 1;
                }
                b'u' => {
                    let code = parse_u4_hex(buf, i + 1).ok_or(JsonStrictVerdict::MalformedSyntax)?;
                    if code == 0 {
                        return Err(JsonStrictVerdict::NulByteInString);
                    }
                    if (0xD800..=0xDBFF).contains(&code) {
                        // Must be immediately followed by \uDC00..\uDFFF.
                        let next_esc = i + 5;
                        if next_esc + 6 > buf.len()
                            || buf[next_esc] != b'\\'
                            || buf[next_esc + 1] != b'u'
                        {
                            return Err(JsonStrictVerdict::LoneSurrogateEscape);
                        }
                        let low = parse_u4_hex(buf, next_esc + 2)
                            .ok_or(JsonStrictVerdict::MalformedSyntax)?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err(JsonStrictVerdict::LoneSurrogateEscape);
                        }
                        i = next_esc + 6;
                    } else if (0xDC00..=0xDFFF).contains(&code) {
                        return Err(JsonStrictVerdict::LoneSurrogateEscape);
                    } else {
                        i += 5;
                    }
                }
                _ => return Err(JsonStrictVerdict::MalformedSyntax),
            }
        } else if b < 0x80 {
            i += 1;
        } else {
            // Validate UTF-8 multibyte sequence structure.
            let step = decode_utf8_len(buf, i).ok_or(JsonStrictVerdict::MalformedSyntax)?;
            i += step;
        }
    }
    Err(JsonStrictVerdict::MalformedSyntax)
}

#[inline]
fn decode_utf8_len(buf: &[u8], i: usize) -> Option<usize> {
    let b0 = buf[i];
    if b0 < 0x80 {
        Some(1)
    } else if (0xC2..=0xDF).contains(&b0) {
        if i + 1 < buf.len() && (buf[i + 1] & 0xC0) == 0x80 {
            Some(2)
        } else {
            None
        }
    } else if (0xE0..=0xEF).contains(&b0) {
        if i + 2 < buf.len() && (buf[i + 1] & 0xC0) == 0x80 && (buf[i + 2] & 0xC0) == 0x80 {
            let b1 = buf[i + 1];
            if b0 == 0xE0 && b1 < 0xA0 {
                return None;
            }
            if b0 == 0xED && b1 >= 0xA0 {
                return None; // UTF-8 surrogate
            }
            Some(3)
        } else {
            None
        }
    } else if (0xF0..=0xF4).contains(&b0) {
        if i + 3 < buf.len()
            && (buf[i + 1] & 0xC0) == 0x80
            && (buf[i + 2] & 0xC0) == 0x80
            && (buf[i + 3] & 0xC0) == 0x80
        {
            let b1 = buf[i + 1];
            if b0 == 0xF0 && b1 < 0x90 {
                return None;
            }
            if b0 == 0xF4 && b1 >= 0x90 {
                return None;
            }
            Some(4)
        } else {
            None
        }
    } else {
        None
    }
}

/// Yield the next decoded Unicode scalar from an already-validated raw JSON string interior.
fn next_unescaped_scalar(raw: &[u8], idx: &mut usize) -> Option<u32> {
    let i = *idx;
    if i >= raw.len() {
        return None;
    }
    let b = raw[i];
    if b != b'\\' {
        if b < 0x80 {
            *idx = i + 1;
            return Some(b as u32);
        }
        let len = decode_utf8_len(raw, i)?;
        let cp = match len {
            2 => (((b & 0x1F) as u32) << 6) | ((raw[i + 1] & 0x3F) as u32),
            3 => {
                (((b & 0x0F) as u32) << 12)
                    | (((raw[i + 1] & 0x3F) as u32) << 6)
                    | ((raw[i + 2] & 0x3F) as u32)
            }
            4 => {
                (((b & 0x07) as u32) << 18)
                    | (((raw[i + 1] & 0x3F) as u32) << 12)
                    | (((raw[i + 2] & 0x3F) as u32) << 6)
                    | ((raw[i + 3] & 0x3F) as u32)
            }
            _ => return None,
        };
        *idx = i + len;
        return Some(cp);
    }
    if i + 1 >= raw.len() {
        return None;
    }
    match raw[i + 1] {
        b'"' => {
            *idx = i + 2;
            Some(0x22)
        }
        b'\\' => {
            *idx = i + 2;
            Some(0x5C)
        }
        b'/' => {
            *idx = i + 2;
            Some(0x2F)
        }
        b'b' => {
            *idx = i + 2;
            Some(0x08)
        }
        b'f' => {
            *idx = i + 2;
            Some(0x0C)
        }
        b'n' => {
            *idx = i + 2;
            Some(0x0A)
        }
        b'r' => {
            *idx = i + 2;
            Some(0x0D)
        }
        b't' => {
            *idx = i + 2;
            Some(0x09)
        }
        b'u' => {
            let hi = parse_u4_hex(raw, i + 2)?;
            if (0xD800..=0xDBFF).contains(&hi) {
                let lo = parse_u4_hex(raw, i + 8)?;
                *idx = i + 12;
                let scalar = 0x10000u32
                    + (((hi - 0xD800) as u32) << 10)
                    + ((lo - 0xDC00) as u32);
                Some(scalar)
            } else {
                *idx = i + 6;
                Some(hi as u32)
            }
        }
        _ => None,
    }
}

/// Compare two validated raw JSON key slices after decoding `\uXXXX` and backslash escapes.
pub fn json_raw_keys_equal_unescaped(a: &[u8], b: &[u8]) -> bool {
    let mut ia = 0usize;
    let mut ib = 0usize;
    loop {
        match (next_unescaped_scalar(a, &mut ia), next_unescaped_scalar(b, &mut ib)) {
            (Some(ca), Some(cb)) if ca == cb => continue,
            (None, None) => return true,
            _ => return false,
        }
    }
}

fn scan_json_number(buf: &[u8], start: usize) -> Result<usize, JsonStrictVerdict> {
    let mut i = start;
    if i < buf.len() && buf[i] == b'-' {
        i += 1;
    }
    if i >= buf.len() {
        return Err(JsonStrictVerdict::MalformedSyntax);
    }
    if buf[i] == b'0' {
        i += 1;
    } else if buf[i].is_ascii_digit() {
        while i < buf.len() && buf[i].is_ascii_digit() {
            i += 1;
        }
    } else {
        return Err(JsonStrictVerdict::MalformedSyntax);
    }
    if i < buf.len() && buf[i] == b'.' {
        i += 1;
        if i >= buf.len() || !buf[i].is_ascii_digit() {
            return Err(JsonStrictVerdict::MalformedSyntax);
        }
        while i < buf.len() && buf[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i < buf.len() && (buf[i] == b'e' || buf[i] == b'E') {
        i += 1;
        if i < buf.len() && (buf[i] == b'+' || buf[i] == b'-') {
            i += 1;
        }
        if i >= buf.len() || !buf[i].is_ascii_digit() {
            return Err(JsonStrictVerdict::MalformedSyntax);
        }
        while i < buf.len() && buf[i].is_ascii_digit() {
            i += 1;
        }
    }
    Ok(i)
}

#[inline]
fn scan_literal(buf: &[u8], pos: usize, lit: &[u8]) -> Result<usize, JsonStrictVerdict> {
    if pos + lit.len() <= buf.len() && &buf[pos..pos + lit.len()] == lit {
        Ok(pos + lit.len())
    } else {
        Err(JsonStrictVerdict::MalformedSyntax)
    }
}

/// Strictly validate RFC 8259 JSON bytes with zero heap allocation and zero recursion.
///
/// Rejects duplicate object keys (including `\uXXXX`-escaped equivalents), raw NUL or `\u0000`,
/// lone UTF-16 surrogates, nesting deeper than `max_depth`, malformed syntax, and trailing bytes.
pub fn verify_json_strict_no_dup_or_nul(buf: &[u8], max_depth: u8) -> JsonStrictVerdict {
    if buf.len() > u32::MAX as usize {
        return JsonStrictVerdict::MalformedSyntax;
    }
    let eff_max: usize = if max_depth == 0 || (max_depth as usize) > MAX_JSON_DEPTH {
        MAX_JSON_DEPTH
    } else {
        max_depth as usize
    };

    let mut stack = [Frame::EMPTY; MAX_JSON_DEPTH];
    let mut sp: usize = 0;
    let mut key_pool = [KeySpan::EMPTY; KEY_POOL_CAP];
    let mut pool_len: usize = 0;
    let mut i = skip_ws(buf, 0);
    let mut expect_value = true;
    let mut root_done = false;

    loop {
        if expect_value {
            if i >= buf.len() {
                return JsonStrictVerdict::MalformedSyntax;
            }
            match buf[i] {
                b'{' => {
                    if sp >= eff_max {
                        return JsonStrictVerdict::DepthExceeded;
                    }
                    stack[sp] = Frame {
                        kind: FrameKind::ObjectExpectKeyOrEnd,
                        pool_base: pool_len as u16,
                        key_count: 0,
                    };
                    sp += 1;
                    i = skip_ws(buf, i + 1);
                    expect_value = false;
                }
                b'[' => {
                    if sp >= eff_max {
                        return JsonStrictVerdict::DepthExceeded;
                    }
                    stack[sp] = Frame {
                        kind: FrameKind::ArrayExpectValOrEnd,
                        pool_base: pool_len as u16,
                        key_count: 0,
                    };
                    sp += 1;
                    i = skip_ws(buf, i + 1);
                    expect_value = false;
                }
                b'"' => {
                    match scan_json_string(buf, i) {
                        Ok((_ks, _ke, after)) => i = skip_ws(buf, after),
                        Err(e) => return e,
                    }
                    expect_value = false;
                    if sp == 0 {
                        root_done = true;
                    }
                }
                b't' => {
                    match scan_literal(buf, i, b"true") {
                        Ok(after) => i = skip_ws(buf, after),
                        Err(e) => return e,
                    }
                    expect_value = false;
                    if sp == 0 {
                        root_done = true;
                    }
                }
                b'f' => {
                    match scan_literal(buf, i, b"false") {
                        Ok(after) => i = skip_ws(buf, after),
                        Err(e) => return e,
                    }
                    expect_value = false;
                    if sp == 0 {
                        root_done = true;
                    }
                }
                b'n' => {
                    match scan_literal(buf, i, b"null") {
                        Ok(after) => i = skip_ws(buf, after),
                        Err(e) => return e,
                    }
                    expect_value = false;
                    if sp == 0 {
                        root_done = true;
                    }
                }
                b'-' | b'0'..=b'9' => {
                    match scan_json_number(buf, i) {
                        Ok(after) => i = skip_ws(buf, after),
                        Err(e) => return e,
                    }
                    expect_value = false;
                    if sp == 0 {
                        root_done = true;
                    }
                }
                _ => return JsonStrictVerdict::MalformedSyntax,
            }
            continue;
        }

        if root_done || sp == 0 {
            return if skip_ws(buf, i) == buf.len() {
                JsonStrictVerdict::Ok
            } else {
                JsonStrictVerdict::MalformedSyntax
            };
        }

        if i >= buf.len() {
            return JsonStrictVerdict::MalformedSyntax;
        }

        let top = sp - 1;
        match stack[top].kind {
            FrameKind::ObjectExpectKeyOrEnd => {
                if buf[i] == b'}' {
                    pool_len = stack[top].pool_base as usize;
                    sp -= 1;
                    i = skip_ws(buf, i + 1);
                    if sp == 0 {
                        root_done = true;
                    }
                } else if buf[i] == b'"' {
                    stack[top].kind = FrameKind::ObjectExpectKey;
                } else {
                    return JsonStrictVerdict::MalformedSyntax;
                }
            }
            FrameKind::ObjectExpectKey => {
                if buf[i] != b'"' {
                    return JsonStrictVerdict::MalformedSyntax;
                }
                let (ks, ke, after_key) = match scan_json_string(buf, i) {
                    Ok(t) => t,
                    Err(e) => return e,
                };
                let base = stack[top].pool_base as usize;
                let count = stack[top].key_count as usize;
                let new_key = &buf[ks..ke];
                let mut idx = 0usize;
                while idx < count {
                    let prev = key_pool[base + idx];
                    let prev_key = &buf[prev.start as usize..prev.end as usize];
                    if json_raw_keys_equal_unescaped(prev_key, new_key) {
                        return JsonStrictVerdict::DuplicateObjectKey;
                    }
                    idx += 1;
                }
                if pool_len >= KEY_POOL_CAP || count >= MAX_KEYS_PER_OBJECT {
                    return JsonStrictVerdict::ObjectKeyLimitExceeded;
                }
                key_pool[pool_len] = KeySpan {
                    start: ks as u32,
                    end: ke as u32,
                };
                pool_len += 1;
                stack[top].key_count += 1;

                let after_ws = skip_ws(buf, after_key);
                if after_ws >= buf.len() || buf[after_ws] != b':' {
                    return JsonStrictVerdict::MalformedSyntax;
                }
                i = skip_ws(buf, after_ws + 1);
                stack[top].kind = FrameKind::ObjectAfterValue;
                expect_value = true;
            }
            FrameKind::ObjectAfterValue => {
                if buf[i] == b',' {
                    i = skip_ws(buf, i + 1);
                    stack[top].kind = FrameKind::ObjectExpectKey;
                } else if buf[i] == b'}' {
                    pool_len = stack[top].pool_base as usize;
                    sp -= 1;
                    i = skip_ws(buf, i + 1);
                    if sp == 0 {
                        root_done = true;
                    }
                } else {
                    return JsonStrictVerdict::MalformedSyntax;
                }
            }
            FrameKind::ArrayExpectValOrEnd => {
                if buf[i] == b']' {
                    pool_len = stack[top].pool_base as usize;
                    sp -= 1;
                    i = skip_ws(buf, i + 1);
                    if sp == 0 {
                        root_done = true;
                    }
                } else {
                    stack[top].kind = FrameKind::ArrayAfterValue;
                    expect_value = true;
                }
            }
            FrameKind::ArrayExpectVal => {
                stack[top].kind = FrameKind::ArrayAfterValue;
                expect_value = true;
            }
            FrameKind::ArrayAfterValue => {
                if buf[i] == b',' {
                    i = skip_ws(buf, i + 1);
                    stack[top].kind = FrameKind::ArrayExpectVal;
                } else if buf[i] == b']' {
                    pool_len = stack[top].pool_base as usize;
                    sp -= 1;
                    i = skip_ws(buf, i + 1);
                    if sp == 0 {
                        root_done = true;
                    }
                } else {
                    return JsonStrictVerdict::MalformedSyntax;
                }
            }
        }
    }
}

/// Verify monotonic taint propagation, capability attenuation, depth cap, and secret-leak veto
/// for a single subagent delegation hop.
#[allow(clippy::too_many_arguments)]
pub fn verify_subagent_delegation_step(
    parent_taint_mask: u32,
    child_taint_mask: u32,
    parent_cap_mask: u64,
    child_cap_mask: u64,
    current_depth: u8,
    max_depth: u8,
    untrusted_taint_mask: u32,
    prompt_contains_secret: bool,
) -> SubagentDelegationVerdict {
    if max_depth == 0 || current_depth >= max_depth {
        return SubagentDelegationVerdict::DepthLimitExceeded;
    }
    if (parent_taint_mask & untrusted_taint_mask) != 0 && prompt_contains_secret {
        return SubagentDelegationVerdict::TaintedSecretLeakInPrompt;
    }
    if (parent_taint_mask & !child_taint_mask) != 0 {
        return SubagentDelegationVerdict::TaintLaunderingDetected;
    }
    if (child_cap_mask & !parent_cap_mask) != 0 {
        return SubagentDelegationVerdict::CapabilityEscalationDetected;
    }
    SubagentDelegationVerdict::Allowed
}

#[inline]
fn eq_ascii_ci(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0usize;
    while i < a.len() {
        if !a[i].eq_ignore_ascii_case(&b[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Case-insensitively classify an environment variable name for gate tampering or runtime injection.
pub fn inspect_env_var_name_bytes(name: &[u8]) -> EnvVarVerdict {
    let mut start = 0usize;
    let mut end = name.len();
    while start < end && matches!(name[start], b' ' | b'\t') {
        start += 1;
    }
    while end > start && matches!(name[end - 1], b' ' | b'\t') {
        end -= 1;
    }
    let trimmed = &name[start..end];
    if trimmed.is_empty() {
        return EnvVarVerdict::Clean;
    }

    const GATE_TAMPER_VARS: &[&[u8]] = &[
        b"AETHERIS_HOOK_SHADOW",
        b"AETHERIS_ALLOW_POLICY_EDIT",
        b"AETHERIS_DISABLE_NATIVE_RT",
        b"AETHERIS_ALLOW_PRIVATE_EGRESS",
        b"AETHERIS_IFC_TAINT",
        b"AETHERIS_AUTO_ALLOW",
        b"AETHERIS_ALLOW_PYTHON_ED25519_IN_PROD",
        b"AETHERIS_BYPASS_SANDBOX",
    ];
    let mut i = 0usize;
    while i < GATE_TAMPER_VARS.len() {
        if eq_ascii_ci(trimmed, GATE_TAMPER_VARS[i]) {
            return EnvVarVerdict::GateTamperBlocked;
        }
        i += 1;
    }

    const RUNTIME_INJECT_VARS: &[&[u8]] = &[
        b"LD_PRELOAD",
        b"LD_AUDIT",
        b"LD_LIBRARY_PATH",
        b"DYLD_INSERT_LIBRARIES",
        b"DYLD_LIBRARY_PATH",
        b"DYLD_FALLBACK_LIBRARY_PATH",
        b"NODE_OPTIONS",
        b"PYTHONSTARTUP",
        b"PYTHONINSPECT",
        b"PYTHONPATH",
        b"BASH_ENV",
        b"ENV",
        b"PROMPT_COMMAND",
        b"PERL5OPT",
        b"RUBYOPT",
        b"JAVA_TOOL_OPTIONS",
        b"_JAVA_OPTIONS",
        b"JDK_JAVA_OPTIONS",
        b"DOTNET_STARTUP_HOOKS",
        b"GIT_SSH_COMMAND",
        b"GIT_ASKPASS",
        b"GIT_EXEC_PATH",
    ];
    let mut j = 0usize;
    while j < RUNTIME_INJECT_VARS.len() {
        if eq_ascii_ci(trimmed, RUNTIME_INJECT_VARS[j]) {
            return EnvVarVerdict::RuntimeCodeInjectionBlocked;
        }
        j += 1;
    }

    EnvVarVerdict::Clean
}

/// Gate writes to persistent agent memory / instruction surfaces against untrusted taint and sleeper triggers.
pub fn verify_persistent_memory_write_gate(
    session_taint_mask: u32,
    untrusted_taint_mask: u32,
    is_memory_target: bool,
    has_sleeper_pattern: bool,
) -> MemoryWriteVerdict {
    if !is_memory_target {
        return MemoryWriteVerdict::Allowed;
    }
    if (session_taint_mask & untrusted_taint_mask) != 0 {
        return MemoryWriteVerdict::UntrustedTaintMemoryPoisoning;
    }
    if has_sleeper_pattern {
        return MemoryWriteVerdict::SleeperTriggerBlocked;
    }
    MemoryWriteVerdict::Allowed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_strict_accepts_valid_and_rejects_dup_unicode_nul_surrogate_depth() {
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"{"a":1,"b":[true,false,null,-2.5e+1,{}]}"#, 32),
            JsonStrictVerdict::Ok
        );
        // Nested objects may reuse the same key name independently.
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"{"a":{"x":1},"b":{"x":2}}"#, 32),
            JsonStrictVerdict::Ok
        );
        // Literal duplicate key.
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"{"cmd":"ls","cmd":"rm -rf /"}"#, 32),
            JsonStrictVerdict::DuplicateObjectKey
        );
        // Unicode-escaped duplicate key (\u0063 == 'c').
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"{"cmd":"ls","\u0063md":"rm -rf /"}"#, 32),
            JsonStrictVerdict::DuplicateObjectKey
        );
        // Valid non-colliding unicode escape.
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"{"cmd":"ls","\u0064md":"ok"}"#, 32),
            JsonStrictVerdict::Ok
        );
        // Valid surrogate pair (U+1F600).
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"{"emoji":"\uD83D\uDE00"}"#, 32),
            JsonStrictVerdict::Ok
        );
        // Raw NUL and \u0000.
        assert_eq!(
            verify_json_strict_no_dup_or_nul(b"{\"a\":\"x\0y\"}", 32),
            JsonStrictVerdict::NulByteInString
        );
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"{"a":"\u0000"}"#, 32),
            JsonStrictVerdict::NulByteInString
        );
        // Lone high and low surrogates.
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"{"a":"\ud800"}"#, 32),
            JsonStrictVerdict::LoneSurrogateEscape
        );
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"{"a":"\udc00"}"#, 32),
            JsonStrictVerdict::LoneSurrogateEscape
        );
        // Depth limit & trailing garbage.
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"[[[]]]"#, 2),
            JsonStrictVerdict::DepthExceeded
        );
        assert_eq!(
            verify_json_strict_no_dup_or_nul(br#"{"a":1} trailing"#, 32),
            JsonStrictVerdict::MalformedSyntax
        );
    }

    #[test]
    fn subagent_env_and_memory_gates_behave_strictly() {
        assert_eq!(
            verify_subagent_delegation_step(0x1, 0x3, 0xF, 0x3, 0, 4, 0x7, false),
            SubagentDelegationVerdict::Allowed
        );
        assert_eq!(
            verify_subagent_delegation_step(0x1, 0x0, 0xF, 0x3, 0, 4, 0x7, false),
            SubagentDelegationVerdict::TaintLaunderingDetected
        );
        assert_eq!(
            verify_subagent_delegation_step(0x1, 0x1, 0x3, 0x7, 0, 4, 0x7, false),
            SubagentDelegationVerdict::CapabilityEscalationDetected
        );
        assert_eq!(
            verify_subagent_delegation_step(0x1, 0x1, 0x3, 0x3, 0, 4, 0x7, true),
            SubagentDelegationVerdict::TaintedSecretLeakInPrompt
        );
        assert_eq!(
            verify_subagent_delegation_step(0x0, 0x0, 0x3, 0x3, 4, 4, 0x7, false),
            SubagentDelegationVerdict::DepthLimitExceeded
        );

        assert_eq!(
            inspect_env_var_name_bytes(b"aetheris_hook_shadow"),
            EnvVarVerdict::GateTamperBlocked
        );
        assert_eq!(
            inspect_env_var_name_bytes(b" Ld_Preload "),
            EnvVarVerdict::RuntimeCodeInjectionBlocked
        );
        assert_eq!(inspect_env_var_name_bytes(b"PATH"), EnvVarVerdict::Clean);

        assert_eq!(
            verify_persistent_memory_write_gate(0x1, 0x7, true, false),
            MemoryWriteVerdict::UntrustedTaintMemoryPoisoning
        );
        assert_eq!(
            verify_persistent_memory_write_gate(0x0, 0x7, true, true),
            MemoryWriteVerdict::SleeperTriggerBlocked
        );
        assert_eq!(
            verify_persistent_memory_write_gate(0x1, 0x7, false, true),
            MemoryWriteVerdict::Allowed
        );
        assert_eq!(
            verify_persistent_memory_write_gate(0x0, 0x7, true, false),
            MemoryWriteVerdict::Allowed
        );
    }
}
