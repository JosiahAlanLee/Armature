//! Bounded, zero-dependency structural JSON parser and safe relative path validator (`W4-S6`).

use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

pub const MAX_JSON_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_JSON_DEPTH: usize = 20;
pub const MAX_JSON_STRING_BYTES: usize = 4096;
pub const MAX_JSON_COLLECTION_LEN: usize = 65_536;

#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_obj(&self) -> Result<&BTreeMap<String, JsonValue>, String> {
        match self {
            Self::Object(m) => Ok(m),
            _ => Err("expected JSON object".into()),
        }
    }

    pub fn as_arr(&self) -> Result<&[JsonValue], String> {
        match self {
            Self::Array(v) => Ok(v),
            _ => Err("expected JSON array".into()),
        }
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            Self::Str(s) => Ok(s),
            _ => Err("expected JSON string".into()),
        }
    }

    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            Self::Number(n) => Ok(*n),
            _ => Err("expected JSON number".into()),
        }
    }

    pub fn as_u32(&self) -> Result<u32, String> {
        let n = self.as_f64()?;
        if !n.is_finite() || n < 0.0 || n > f64::from(u32::MAX) || n.fract() != 0.0 {
            return Err(format!("expected non-negative u32 integer, got {n}"));
        }
        Ok(n as u32)
    }

    pub fn as_bool(&self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err("expected JSON boolean".into()),
        }
    }

    pub fn req_str<'a>(&'a self, key: &str) -> Result<&'a str, String> {
        self.as_obj()?
            .get(key)
            .ok_or_else(|| format!("missing required JSON field '{key}'"))?
            .as_str()
    }

    pub fn req_u32(&self, key: &str) -> Result<u32, String> {
        self.as_obj()?
            .get(key)
            .ok_or_else(|| format!("missing required JSON field '{key}'"))?
            .as_u32()
    }

    pub fn req_f64(&self, key: &str) -> Result<f64, String> {
        self.as_obj()?
            .get(key)
            .ok_or_else(|| format!("missing required JSON field '{key}'"))?
            .as_f64()
    }

    pub fn req_vec3(&self, key: &str) -> Result<[f32; 3], String> {
        let arr = self
            .as_obj()?
            .get(key)
            .ok_or_else(|| format!("missing required JSON vec3 field '{key}'"))?
            .as_arr()?;
        if arr.len() != 3 {
            return Err(format!("field '{key}' must be a 3-element array"));
        }
        Ok([
            arr[0].as_f64()? as f32,
            arr[1].as_f64()? as f32,
            arr[2].as_f64()? as f32,
        ])
    }
}

pub(crate) fn read_json_text(path: &Path, max_bytes: usize) -> Result<String, String> {
    let limit = max_bytes.min(MAX_JSON_BYTES);
    let file =
        File::open(path).map_err(|err| format!("failed to open '{}': {err}", path.display()))?;
    let mut text = String::new();
    file.take(limit as u64 + 1)
        .read_to_string(&mut text)
        .map_err(|err| format!("failed to read '{}': {err}", path.display()))?;
    if text.len() > limit {
        return Err(format!("JSON '{}' exceeds {limit} bytes", path.display()));
    }
    Ok(text)
}

pub fn parse_json_bounded(src: &str) -> Result<JsonValue, String> {
    if src.len() > MAX_JSON_BYTES {
        return Err(format!(
            "JSON input ({} bytes) exceeds maximum limit ({MAX_JSON_BYTES} bytes)",
            src.len()
        ));
    }
    let mut parser = Parser {
        bytes: src.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "unexpected trailing characters in JSON at byte {}",
            parser.pos
        ));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth limit exceeded".into());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => {
                self.expect_kw(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_kw(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.expect_kw(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(ch) => Err(format!(
                "unexpected JSON token '{}' at byte {}",
                ch as char, self.pos
            )),
            None => Err("unexpected EOF while parsing JSON".into()),
        }
    }

    fn expect_kw(&mut self, kw: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + kw.len()) == Some(kw) {
            self.pos += kw.len();
            Ok(())
        } else {
            Err(format!("invalid keyword at byte {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("expected opening quote".into());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if out.len() >= MAX_JSON_STRING_BYTES {
                return Err("JSON string exceeds maximum bounded length".into());
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape sequence in JSON string".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = self
                            .bytes
                            .get(self.pos..self.pos + 4)
                            .ok_or("short \\uXXXX escape in JSON")?;
                        let hex_s =
                            std::str::from_utf8(hex).map_err(|_| "non-ASCII \\uXXXX escape")?;
                        let code = u32::from_str_radix(hex_s, 16)
                            .map_err(|_| "invalid hex in \\uXXXX escape")?;
                        let ch = char::from_u32(code).ok_or("surrogate/invalid \\uXXXX scalar")?;
                        out.push(ch);
                        self.pos += 4;
                    }
                    _ => return Err(format!("unsupported JSON escape '\\{}'", esc as char)),
                }
            } else if b < 0x20 {
                return Err("unescaped control character in JSON string".into());
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                // Decode multi-byte UTF-8 sequence starting at self.pos - 1
                let start = self.pos - 1;
                let rem = std::str::from_utf8(&self.bytes[start..])
                    .map_err(|_| "invalid UTF-8 in JSON string")?;
                let ch = rem.chars().next().ok_or("empty UTF-8 sequence")?;
                out.push(ch);
                self.pos = start + ch.len_utf8();
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E'
            )
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number token")?;
        let val: f64 = s
            .parse()
            .map_err(|_| format!("invalid JSON number '{s}'"))?;
        if !val.is_finite() {
            return Err("non-finite JSON number".into());
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            if items.len() >= MAX_JSON_COLLECTION_LEN {
                return Err("JSON array exceeds maximum bounded length".into());
            }
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' in JSON array at {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            if map.len() >= MAX_JSON_COLLECTION_LEN {
                return Err("JSON object exceeds maximum bounded entries".into());
            }
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key '{key}'"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.insert(key.clone(), val).is_some() {
                return Err(format!("duplicate JSON object key '{key}'"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in JSON object at {}",
                        self.pos
                    ))
                }
            }
        }
    }
}

/// Validate a relative subpath from a manifest (rejects absolute paths, `..`, backslashes, or empty components).
pub fn validate_safe_rel_path(rel: &str) -> Result<(), String> {
    if rel.is_empty() || rel.len() > 256 {
        return Err("empty or overly long relative path in manifest".into());
    }
    if rel.starts_with('/') || rel.contains('\\') || rel.contains(':') {
        return Err(format!(
            "unsafe path '{rel}': must be a clean relative path"
        ));
    }
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!("unsafe path traversal component in '{rel}'"));
        }
        if !seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            return Err(format!("disallowed character in relative path '{rel}'"));
        }
    }
    Ok(())
}
