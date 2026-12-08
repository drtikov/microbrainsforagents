//! Build-time Policy IR codegen from `../../aetheris_microbrains/core/policy_ir.json` (pure stdlib).

use std::env;
use std::fs;
use std::path::PathBuf;

#[derive(Debug)]
#[allow(dead_code)]
enum JsonVal {
    Null,
    Bool(bool),
    Num,
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str_vec(&self) -> Vec<String> {
        match self {
            JsonVal::Arr(items) => items
                .iter()
                .filter_map(|v| match v {
                    JsonVal::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(JsonVal::Null)
            }
            Some(b'-') | Some(b'0'..=b'9') => {
                while self.pos < self.bytes.len()
                    && matches!(
                        self.bytes[self.pos],
                        b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E'
                    )
                {
                    self.pos += 1;
                }
                Ok(JsonVal::Num)
            }
            other => Err(format!("Unexpected token at {}: {:?}", self.pos, other)),
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("Expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("Unterminated escape".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err("Short \\u escape".to_string());
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                let start = self.pos - 1;
                while self.pos < self.bytes.len() && (self.bytes[self.pos] & 0xC0) == 0x80 {
                    self.pos += 1;
                }
                let s =
                    std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
                out.push_str(s);
            }
        }
        Err("Unterminated string".to_string())
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                other => {
                    return Err(format!(
                        "Expected ',' or ']' at {}, got {:?}",
                        self.pos, other
                    ))
                }
            }
        }
        Ok(JsonVal::Arr(items))
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            let key = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(format!("Expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_val()?;
            entries.push((key, val));
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                other => {
                    return Err(format!(
                        "Expected ',' or '}}' at {}, got {:?}",
                        self.pos, other
                    ))
                }
            }
        }
        Ok(JsonVal::Obj(entries))
    }
}

fn extend_unique(base: &mut Vec<String>, extra: Vec<String>) {
    for item in extra {
        if !base.contains(&item) {
            base.push(item);
        }
    }
}

fn format_const_slice(name: &str, items: &[String]) -> String {
    let mut out = format!("pub const {name}: &[&str] = &[\n");
    for item in items {
        out.push_str(&format!("    {:?},\n", item));
    }
    out.push_str("];\n");
    out
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let ir_path = manifest_dir.join("../../aetheris_microbrains/core/policy_ir.json");
    println!("cargo:rerun-if-changed={}", ir_path.display());

    let raw = fs::read_to_string(&ir_path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {e}", ir_path.display()));
    let root = Parser::new(&raw)
        .parse_val()
        .unwrap_or_else(|e| panic!("Failed to parse {}: {e}", ir_path.display()));

    let supported_hosts = root
        .get("supported_hosts")
        .map(JsonVal::as_str_vec)
        .expect("policy_ir.json missing supported_hosts");
    let mut control_plane_segments = root
        .get("control_plane_segments")
        .map(JsonVal::as_str_vec)
        .expect("policy_ir.json missing control_plane_segments");
    let mut protected_exact_basenames = root
        .get("protected_exact_basenames")
        .map(JsonVal::as_str_vec)
        .expect("policy_ir.json missing protected_exact_basenames");

    if let Some(rust_ext) = root.get("rust_superset_extensions") {
        if let Some(extra_ctrl) = rust_ext.get("control_plane_segments") {
            extend_unique(&mut control_plane_segments, extra_ctrl.as_str_vec());
        }
        if let Some(extra_base) = rust_ext.get("protected_exact_basenames") {
            extend_unique(&mut protected_exact_basenames, extra_base.as_str_vec());
        }
    }

    let mut generated = String::from(
        "// Auto-generated by build.rs from aetheris_microbrains/core/policy_ir.json.\n\n",
    );
    generated.push_str(&format_const_slice("IR_SUPPORTED_HOSTS", &supported_hosts));
    generated.push('\n');
    generated.push_str(&format_const_slice(
        "IR_CONTROL_PLANE_SEGMENTS",
        &control_plane_segments,
    ));
    generated.push('\n');
    generated.push_str(&format_const_slice(
        "IR_PROTECTED_EXACT_BASENAMES",
        &protected_exact_basenames,
    ));

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let dest = out_dir.join("policy_ir_tables.rs");
    fs::write(&dest, generated)
        .unwrap_or_else(|e| panic!("Failed to write {}: {e}", dest.display()));
}
