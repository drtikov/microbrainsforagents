//! Pure-Rust HMAC-SHA256 Macaroon capability verifier matching `capability_tokens.py`.

use std::fmt::Write as _;

use crate::json::{obj, parse_json, JsonValue};

pub fn sha256(data: &[u8]) -> [u8; 32] {
    aetheris_rt_core::security_tcb::sha256_zero_heap(data)
}

pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    aetheris_rt_core::security_tcb::hmac_sha256_zero_heap(key, data)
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

fn write_canonical_value(
    val: &JsonValue,
    float_fields: &[&str],
    field_name: &str,
    out: &mut String,
) {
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
            let mut sorted: Vec<(&String, &JsonValue)> =
                entries.iter().map(|(k, v)| (k, v)).collect();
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
    let path_str = req
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let is_write = req
        .get("is_write")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let is_shell = req
        .get("is_shell")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let now_opt = match req.get("now") {
        Some(JsonValue::Number(n)) if n.is_finite() => Some(*n),
        Some(JsonValue::Null) | None => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .ok()
                    .map(|d| d.as_secs_f64())
            }
            #[cfg(target_arch = "wasm32")]
            {
                None
            }
        }
        _ => return auth_json(false, "invalid_now_timestamp", token_id, caveats.len()),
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
        if is_shell
            && matches!(
                cav.get("allow_shell").and_then(|v| v.as_bool()),
                Some(false)
            )
        {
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
