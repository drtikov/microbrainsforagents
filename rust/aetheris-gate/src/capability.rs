//! Pure-Rust HMAC-SHA256 Macaroon capability verifier matching `capability_tokens.py`.

use std::fmt::Write as _;

use crate::json::{obj, parse_json, JsonValue};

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

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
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
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k_pad = [0u8; 64];
    if key.len() > 64 {
        let kh = sha256(key);
        k_pad[..32].copy_from_slice(&kh);
    } else {
        k_pad[..key.len()].copy_from_slice(key);
    }
    let mut i_key = [0x36u8; 64];
    let mut o_key = [0x5cu8; 64];
    for i in 0..64 {
        i_key[i] ^= k_pad[i];
        o_key[i] ^= k_pad[i];
    }
    let mut inner = Vec::with_capacity(64 + data.len());
    inner.extend_from_slice(&i_key);
    inner.extend_from_slice(data);
    let inner_hash = sha256(&inner);

    let mut outer = Vec::with_capacity(64 + 32);
    outer.extend_from_slice(&o_key);
    outer.extend_from_slice(&inner_hash);
    sha256(&outer)
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn hex_decode_32(hex: &str) -> Option<[u8; 32]> {
    let s = hex.trim();
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let bytes = s.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn write_canonical_ascii_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if (c as u32) > 0x7e => {
                let cp = c as u32;
                if cp <= 0xFFFF {
                    let _ = write!(out, "\\u{:04x}", cp);
                } else {
                    let u = cp - 0x1_0000;
                    let hi = 0xD800 + (u >> 10);
                    let lo = 0xDC00 + (u & 0x3FF);
                    let _ = write!(out, "\\u{:04x}\\u{:04x}", hi, lo);
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_py_float(n: f64, out: &mut String) {
    if !n.is_finite() {
        out.push_str("null");
        return;
    }
    let s = if n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{:.1}", n)
    } else {
        let mut raw = format!("{}", n);
        if !raw.contains('.') && !raw.contains('e') && !raw.contains('E') {
            raw.push_str(".0");
        }
        raw
    };
    out.push_str(&s);
}

fn write_canonical_value(val: &JsonValue, float_fields: &[&str], field_name: &str, out: &mut String) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => {
            if float_fields.contains(&field_name) {
                write_py_float(*n, out);
            } else if n.fract() == 0.0 && n.abs() < (i64::MAX as f64) {
                let _ = write!(out, "{}", *n as i64);
            } else {
                write_py_float(*n, out);
            }
        }
        JsonValue::Str(s) => write_canonical_ascii_str(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_value(item, float_fields, field_name, out);
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            let mut sorted: Vec<(&String, &JsonValue)> = entries.iter().map(|(k, v)| (k, v)).collect();
            sorted.sort_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (i, (k, v)) in sorted.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_ascii_str(k, out);
                out.push(':');
                write_canonical_value(v, float_fields, k.as_str(), out);
            }
            out.push('}');
        }
    }
}

fn canonical_header_bytes(token_id: &str, subject: &str, issued_at: f64) -> String {
    let hdr = obj(vec![
        ("issued_at", JsonValue::Number(issued_at)),
        ("subject", JsonValue::Str(subject.to_string())),
        ("token_id", JsonValue::Str(token_id.to_string())),
    ]);
    let mut out = String::new();
    write_canonical_value(&hdr, &["issued_at"], "", &mut out);
    out
}

fn canonical_caveat_bytes(cav: &JsonValue) -> String {
    let get_or_null = |k: &str| -> JsonValue { cav.get(k).cloned().unwrap_or(JsonValue::Null) };
    let mut entries: Vec<(&str, JsonValue)> = vec![
        ("allow_shell", get_or_null("allow_shell")),
        ("allowed_domains", get_or_null("allowed_domains")),
        ("allowed_secrets", get_or_null("allowed_secrets")),
        ("allowed_tools", get_or_null("allowed_tools")),
        ("depth_remaining", get_or_null("depth_remaining")),
        ("expires_at", get_or_null("expires_at")),
        ("read_globs", get_or_null("read_globs")),
        ("subagent_id", get_or_null("subagent_id")),
        ("write_globs", get_or_null("write_globs")),
    ];
    for opt_key in [
        "max_linear_vel_mps",
        "max_kinetic_energy_j",
        "max_contact_force_n",
        "allowed_actuators",
        "geofence_polytope",
    ] {
        if let Some(v) = cav.get(opt_key) {
            if !v.is_null() {
                entries.push((opt_key, v.clone()));
            }
        }
    }
    let obj_val = obj(entries);
    let mut out = String::new();
    write_canonical_value(
        &obj_val,
        &[
            "expires_at",
            "max_linear_vel_mps",
            "max_kinetic_energy_j",
            "max_contact_force_n",
            "geofence_polytope",
        ],
        "",
        &mut out,
    );
    out
}

fn wildcard_match(text: &str, pat: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pat.chars().collect();
    let (mut ti, mut pi) = (0usize, 0usize);
    let (mut star, mut match_idx) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            ti += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn normalize_rel_path(raw: &str) -> String {
    let s = raw.trim().replace('\\', "/");
    s.trim_start_matches("./").to_string()
}

fn match_glob(path: &str, pat: &str) -> bool {
    let norm_p = normalize_rel_path(path);
    let norm_pat = normalize_rel_path(pat);
    if norm_pat.is_empty() {
        return false;
    }
    if wildcard_match(&norm_p, &norm_pat) {
        return true;
    }
    if let Some(prefix) = norm_pat.strip_suffix("/**") {
        if norm_p == prefix || norm_p.starts_with(&format!("{prefix}/")) {
            return true;
        }
    }
    if norm_pat.contains("/**/") {
        let collapsed = norm_pat.replace("/**/", "/");
        if wildcard_match(&norm_p, &collapsed) {
            return true;
        }
    }
    false
}

fn auth_json(authorized: bool, reason: &str, token_id: &str, chain_depth: usize) -> String {
    let res = obj(vec![
        ("authorized", JsonValue::Bool(authorized)),
        (
            "decision",
            JsonValue::Str(if authorized { "allow" } else { "deny" }.to_string()),
        ),
        ("reason", JsonValue::Str(reason.to_string())),
        ("token_id", JsonValue::Str(token_id.to_string())),
        ("chain_depth", JsonValue::Number(chain_depth as f64)),
    ]);
    crate::json::to_json_string(&res)
}

/// Verify HMAC-SHA256 Macaroon chain & caveats in pure Rust matching `capability_tokens.py`.
pub fn verify_macaroon_json(req_json: &str) -> String {
    let req = match parse_json(req_json.trim()) {
        Ok(v) if v.as_object().is_some() => v,
        _ => return auth_json(false, "invalid_request_json", "", 0),
    };
    let root_secret = match req.get("root_secret").and_then(|v| v.as_str()) {
        Some(s) if !s.is_empty() => s,
        _ => return auth_json(false, "missing_root_secret", "", 0),
    };
    let token = match req.get("token") {
        Some(t) if t.as_object().is_some() => t,
        _ => return auth_json(false, "missing_token", "", 0),
    };

    let token_id = token.get("token_id").and_then(|v| v.as_str()).unwrap_or("");
    let subject = token.get("subject").and_then(|v| v.as_str()).unwrap_or("");
    let issued_at = match token.get("issued_at") {
        Some(JsonValue::Number(n)) if n.is_finite() => *n,
        _ => return auth_json(false, "invalid_issued_at", token_id, 0),
    };
    let sig_hex = match token.get("signature").and_then(|v| v.as_str()) {
        Some(s) => s,
        _ => return auth_json(false, "missing_signature", token_id, 0),
    };
    let sig_bytes = match hex_decode_32(sig_hex) {
        Some(b) => b,
        None => return auth_json(false, "invalid_signature_hex", token_id, 0),
    };
    let caveats = match token.get("caveats") {
        Some(JsonValue::Array(items)) => items.as_slice(),
        None => &[],
        _ => return auth_json(false, "invalid_caveats", token_id, 0),
    };

    let hdr = canonical_header_bytes(token_id, subject, issued_at);
    let mut cur = hmac_sha256(root_secret.as_bytes(), hdr.as_bytes());
    for cav in caveats {
        if cav.as_object().is_none() {
            return auth_json(false, "invalid_caveat_item", token_id, caveats.len());
        }
        let cav_bytes = canonical_caveat_bytes(cav);
        cur = hmac_sha256(&cur, cav_bytes.as_bytes());
    }
    if !ct_eq(&cur, &sig_bytes) {
        return auth_json(false, "invalid_signature", token_id, caveats.len());
    }

    let tool_low = req
        .get("tool_name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let path_str = req.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
    let is_write = req.get("is_write").and_then(|v| v.as_bool()).unwrap_or(false);
    let is_shell = req.get("is_shell").and_then(|v| v.as_bool()).unwrap_or(false);
    let now_opt = match req.get("now") {
        Some(JsonValue::Number(n)) if n.is_finite() => Some(*n),
        _ => None,
    };

    let mut min_depth: Option<i64> = None;
    for (idx, cav) in caveats.iter().enumerate() {
        if idx > 0 {
            if let Some(d) = min_depth.as_mut() {
                *d -= 1;
            }
        }
        if let Some(d) = cav.get("depth_remaining").and_then(|v| v.as_i64()) {
            min_depth = Some(min_depth.map_or(d, |cur_d| cur_d.min(d)));
        }
        if matches!(min_depth, Some(d) if d < 0) {
            return auth_json(false, "delegation_depth_exceeded", token_id, caveats.len());
        }
        if let (Some(now), Some(JsonValue::Number(exp))) = (now_opt, cav.get("expires_at")) {
            if now > *exp {
                return auth_json(false, "token_expired", token_id, caveats.len());
            }
        }
        if is_shell && matches!(cav.get("allow_shell").and_then(|v| v.as_bool()), Some(false)) {
            return auth_json(false, "shell_not_allowed", token_id, caveats.len());
        }
        if !tool_low.is_empty() {
            if let Some(JsonValue::Array(tools)) = cav.get("allowed_tools") {
                let matched = tools.iter().any(|item| {
                    item.as_str()
                        .map(|pat| wildcard_match(&tool_low, &pat.trim().to_ascii_lowercase()))
                        .unwrap_or(false)
                });
                if !matched {
                    return auth_json(false, "tool_not_allowed", token_id, caveats.len());
                }
            }
        }
        if !path_str.is_empty() {
            if is_write {
                if let Some(JsonValue::Array(globs)) = cav.get("write_globs") {
                    if !globs
                        .iter()
                        .any(|g| g.as_str().map(|p| match_glob(path_str, p)).unwrap_or(false))
                    {
                        return auth_json(false, "write_path_not_allowed", token_id, caveats.len());
                    }
                }
            } else if let Some(JsonValue::Array(globs)) = cav.get("read_globs") {
                if !globs
                    .iter()
                    .any(|g| g.as_str().map(|p| match_glob(path_str, p)).unwrap_or(false))
                {
                    return auth_json(false, "read_path_not_allowed", token_id, caveats.len());
                }
            }
        }
    }

    auth_json(true, "authorized", token_id, caveats.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_and_hmac_match_rfc_vectors() {
        let h = sha256(b"abc");
        assert_eq!(h[0], 0xba);
        assert_eq!(h[31], 0xad);
        let mac = hmac_sha256(b"key", b"The quick brown fox jumps over the lazy dog");
        let hex: String = mac.iter().map(|b| format!("{:02x}", b)).collect();
        assert_eq!(
            hex,
            "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8"
        );
    }
}
