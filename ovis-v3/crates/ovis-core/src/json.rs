//! Minimal, dependency-free JSON codec with canonical output.
//!
//! Design points that matter for OVIS:
//!
//! * Objects are `BTreeMap`s, so serialisation emits keys in sorted order.
//!   The canonical form of any value is therefore deterministic, which the
//!   identity hashes, fingerprints and ledger comparisons rely on.
//! * Numbers keep an integer lane (`i64`) and a float lane (`f64`).  Both
//!   lanes coerce through `as_f64`; floats are printed with Rust's shortest
//!   round-trip formatting.
//! * Parsing is a recursive-descent scanner with a depth limit; malformed
//!   input is an error, never a panic.
use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::{OvisError, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
}

impl Value {
    pub fn object() -> Value {
        Value::Object(BTreeMap::new())
    }

    /// Generic array constructor (avoids conflicting blanket From impls).
    pub fn array<I: Into<Value>>(items: impl IntoIterator<Item = I>) -> Value {
        Value::Array(items.into_iter().map(Into::into).collect())
    }

    /// Builder-style insert for objects; no-op on other variants.
    pub fn set(mut self, key: &str, value: impl Into<Value>) -> Value {
        if let Value::Object(map) = &mut self {
            map.insert(key.to_string(), value.into());
        }
        self
    }

    /// In-place insert for objects; no-op on other variants.
    pub fn insert(&mut self, key: &str, value: impl Into<Value>) {
        if let Value::Object(map) = self {
            map.insert(key.to_string(), value.into());
        }
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Sorted key list of an object; empty for other variants.
    pub fn keys(&self) -> Vec<&str> {
        match self {
            Value::Object(map) => map.keys().map(String::as_str).collect(),
            _ => Vec::new(),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(value) => Some(*value),
            Value::Float(value) if value.fract() == 0.0 && value.is_finite() => {
                Some(*value as i64)
            }
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self.as_i64() {
            Some(value) if value >= 0 => Some(value as u64),
            _ => match self {
                Value::Float(value)
                    if value.fract() == 0.0 && *value >= 0.0 && value.is_finite() =>
                {
                    Some(*value as u64)
                }
                _ => None,
            },
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(value) => Some(*value as f64),
            Value::Float(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|value| value as f32)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(value) => Some(value),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    /// Compact canonical JSON text.  Keys are sorted (BTreeMap iteration),
    /// floats use the shortest round-trip form, no insignificant whitespace.
    pub fn to_json(&self) -> Result<String> {
        let mut out = String::new();
        self.write(&mut out)?;
        Ok(out)
    }

    fn write(&self, out: &mut String) -> Result<()> {
        match self {
            Value::Null => out.push_str("null"),
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            Value::Int(value) => {
                let _ = write!(out, "{value}");
            }
            Value::Float(value) => {
                if !value.is_finite() {
                    return Err(OvisError::Storage(format!(
                        "non-finite number cannot be serialised: {value}"
                    )));
                }
                let _ = write!(out, "{value}");
            }
            Value::Str(value) => write_string(out, value),
            Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    item.write(out)?;
                }
                out.push(']');
            }
            Value::Object(map) => {
                out.push('{');
                for (index, (key, value)) in map.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write_string(out, key);
                    out.push(':');
                    value.write(out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
}

impl From<bool> for Value {
    fn from(value: bool) -> Value {
        Value::Bool(value)
    }
}
impl From<i64> for Value {
    fn from(value: i64) -> Value {
        Value::Int(value)
    }
}
impl From<i32> for Value {
    fn from(value: i32) -> Value {
        Value::Int(value as i64)
    }
}
impl From<u64> for Value {
    fn from(value: u64) -> Value {
        Value::Int(value as i64)
    }
}
impl From<u32> for Value {
    fn from(value: u32) -> Value {
        Value::Int(value as i64)
    }
}
impl From<u16> for Value {
    fn from(value: u16) -> Value {
        Value::Int(value as i64)
    }
}
impl From<u8> for Value {
    fn from(value: u8) -> Value {
        Value::Int(value as i64)
    }
}
impl From<usize> for Value {
    fn from(value: usize) -> Value {
        Value::Int(value as i64)
    }
}
impl From<f64> for Value {
    fn from(value: f64) -> Value {
        Value::Float(value)
    }
}
impl From<f32> for Value {
    fn from(value: f32) -> Value {
        Value::Float(value as f64)
    }
}
impl From<&str> for Value {
    fn from(value: &str) -> Value {
        Value::Str(value.to_string())
    }
}
impl From<String> for Value {
    fn from(value: String) -> Value {
        Value::Str(value)
    }
}
impl From<Vec<Value>> for Value {
    fn from(value: Vec<Value>) -> Value {
        Value::Array(value)
    }
}

fn write_string(out: &mut String, value: &str) {
    out.push('"');
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

const MAX_DEPTH: usize = 64;

pub fn parse(text: &str) -> Result<Value> {
    let bytes: Vec<char> = text.chars().collect();
    let mut parser = Parser { text: &bytes, position: 0 };
    parser.skip_whitespace();
    let value = parser.parse_value(0)?;
    parser.skip_whitespace();
    if parser.position != parser.text.len() {
        return Err(OvisError::Storage("trailing characters after JSON value".into()));
    }
    Ok(value)
}

struct Parser<'a> {
    text: &'a [char],
    position: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<char> {
        self.text.get(self.position).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let character = self.peek();
        if character.is_some() {
            self.position += 1;
        }
        character
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(' ') | Some('\t') | Some('\n') | Some('\r')) {
            self.position += 1;
        }
    }

    fn expect(&mut self, expected: char) -> Result<()> {
        if self.bump() == Some(expected) {
            Ok(())
        } else {
            Err(OvisError::Storage(format!(
                "expected '{expected}' at position {}",
                self.position
            )))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value> {
        if depth > MAX_DEPTH {
            return Err(OvisError::Storage("JSON nesting too deep".into()));
        }
        match self.peek() {
            None => Err(OvisError::Storage("unexpected end of JSON input".into())),
            Some('{') => self.parse_object(depth),
            Some('[') => self.parse_array(depth),
            Some('"') => Ok(Value::Str(self.parse_string()?)),
            Some('t') => self.parse_literal("true", Value::Bool(true)),
            Some('f') => self.parse_literal("false", Value::Bool(false)),
            Some('n') => self.parse_literal("null", Value::Null),
            Some(c) if c == '-' || c.is_ascii_digit() => self.parse_number(),
            Some(c) => Err(OvisError::Storage(format!(
                "unexpected character '{c}' at position {}",
                self.position
            ))),
        }
    }

    fn parse_literal(&mut self, word: &str, value: Value) -> Result<Value> {
        for expected in word.chars() {
            if self.bump() != Some(expected) {
                return Err(OvisError::Storage(format!(
                    "invalid literal near position {}",
                    self.position
                )));
            }
        }
        Ok(value)
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value> {
        self.expect('{')?;
        let mut map = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some('}') {
            self.position += 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect(':')?;
            self.skip_whitespace();
            let value = self.parse_value(depth + 1)?;
            map.insert(key, value);
            self.skip_whitespace();
            match self.bump() {
                Some(',') => continue,
                Some('}') => return Ok(Value::Object(map)),
                _ => {
                    return Err(OvisError::Storage(format!(
                        "expected ',' or '}}' at position {}",
                        self.position
                    )))
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value> {
        self.expect('[')?;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(']') {
            self.position += 1;
            return Ok(Value::Array(items));
        }
        loop {
            self.skip_whitespace();
            items.push(self.parse_value(depth + 1)?);
            self.skip_whitespace();
            match self.bump() {
                Some(',') => continue,
                Some(']') => return Ok(Value::Array(items)),
                _ => {
                    return Err(OvisError::Storage(format!(
                        "expected ',' or ']' at position {}",
                        self.position
                    )))
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        self.expect('"')?;
        let mut out = String::new();
        loop {
            match self.bump() {
                None => return Err(OvisError::Storage("unterminated string".into())),
                Some('"') => return Ok(out),
                Some('\\') => match self.bump() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('b') => out.push('\u{08}'),
                    Some('f') => out.push('\u{0c}'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('u') => {
                        let high = self.parse_hex4()?;
                        let code = if (0xD800..0xDC00).contains(&high) {
                            if self.bump() != Some('\\') || self.bump() != Some('u') {
                                return Err(OvisError::Storage(
                                    "unpaired surrogate in string".into(),
                                ));
                            }
                            let low = self.parse_hex4()?;
                            if !(0xDC00..0xE000).contains(&low) {
                                return Err(OvisError::Storage(
                                    "invalid low surrogate in string".into(),
                                ));
                            }
                            0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
                        } else if (0xDC00..0xE000).contains(&high) {
                            return Err(OvisError::Storage("unpaired surrogate".into()));
                        } else {
                            high
                        };
                        match char::from_u32(code) {
                            Some(character) => out.push(character),
                            None => {
                                return Err(OvisError::Storage("invalid unicode escape".into()))
                            }
                        }
                    }
                    _ => return Err(OvisError::Storage("invalid escape".into())),
                },
                Some(c) if (c as u32) < 0x20 => {
                    return Err(OvisError::Storage("raw control character in string".into()))
                }
                Some(c) => out.push(c),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32> {
        let mut value = 0u32;
        for _ in 0..4 {
            let digit = self
                .bump()
                .and_then(|c| c.to_digit(16))
                .ok_or_else(|| OvisError::Storage("invalid \\u escape".into()))?;
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Value> {
        let start = self.position;
        if self.peek() == Some('-') {
            self.position += 1;
        }
        while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
            self.position += 1;
        }
        let mut is_float = false;
        if self.peek() == Some('.') {
            is_float = true;
            self.position += 1;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.position += 1;
            }
        }
        if matches!(self.peek(), Some('e') | Some('E')) {
            is_float = true;
            self.position += 1;
            if matches!(self.peek(), Some('+') | Some('-')) {
                self.position += 1;
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.position += 1;
            }
        }
        let text: String = self.text[start..self.position].iter().collect();
        if text.is_empty() || text == "-" {
            return Err(OvisError::Storage("invalid number".into()));
        }
        if !is_float {
            if let Ok(value) = text.parse::<i64>() {
                return Ok(Value::Int(value));
            }
        }
        text.parse::<f64>()
            .map(Value::Float)
            .map_err(|_| OvisError::Storage(format!("invalid number '{text}'")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_document() {
        let document = Value::object()
            .set("tick", 12u64)
            .set("energy", 3.5f64)
            .set("name", "canary")
            .set("flags", Value::array([true, false]))
            .set("nested", Value::object().set("x", 1i64));
        let text = document.to_json().unwrap();
        let parsed = parse(&text).unwrap();
        assert_eq!(document, parsed);
    }

    #[test]
    fn keys_are_sorted_so_output_is_canonical() {
        let a = Value::object().set("b", 1i64).set("a", 2i64);
        let b = Value::object().set("a", 2i64).set("b", 1i64);
        assert_eq!(a.to_json().unwrap(), b.to_json().unwrap());
        assert_eq!(a.to_json().unwrap(), "{\"a\":2,\"b\":1}");
    }

    #[test]
    fn float_roundtrip_is_exact() {
        for value in [0.1f64, 1.0 / 3.0, 12345.6789, 1e-8, 42.0] {
            let text = Value::Float(value).to_json().unwrap();
            let parsed = parse(&text).unwrap();
            assert_eq!(parsed.as_f64(), Some(value));
        }
    }

    #[test]
    fn string_escapes_roundtrip() {
        let nasty = "quote\" back\\slash\nnewline\ttab\u{1}\u{4e2d}\u{1F600}";
        let text = Value::Str(nasty.to_string()).to_json().unwrap();
        let parsed = parse(&text).unwrap();
        assert_eq!(parsed.as_str(), Some(nasty));
    }

    #[test]
    fn surrogate_pairs_parse() {
        let parsed = parse("\"\\ud83d\\ude00\"").unwrap();
        assert_eq!(parsed.as_str(), Some("\u{1F600}"));
    }

    #[test]
    fn malformed_input_is_rejected() {
        for bad in [
            "{", "[1,", "\"unterminated", "{\"a\":}", "tru", "01x", "--1", "{\"a\":1}x",
            "[1 2]",
        ] {
            assert!(parse(bad).is_err(), "should reject {bad:?}");
        }
    }

    #[test]
    fn non_finite_numbers_are_refused() {
        assert!(Value::Float(f64::NAN).to_json().is_err());
        assert!(Value::Float(f64::INFINITY).to_json().is_err());
    }

    #[test]
    fn deep_nesting_is_bounded() {
        let mut text = String::new();
        for _ in 0..200 {
            text.push('[');
        }
        for _ in 0..200 {
            text.push(']');
        }
        assert!(parse(&text).is_err());
    }

    #[test]
    fn int_and_float_lanes() {
        assert_eq!(parse("3").unwrap().as_u64(), Some(3));
        assert_eq!(parse("3.0").unwrap().as_u64(), Some(3));
        assert_eq!(parse("-3").unwrap().as_i64(), Some(-3));
        assert_eq!(parse("3.5").unwrap().as_u64(), None);
    }
}
