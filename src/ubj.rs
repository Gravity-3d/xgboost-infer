//! Internal reader for XGBoost's binary UBJSON (`save_model`) dumps.
//!
//! The module is private: it decodes the binary dialect into a
//! `serde_json::Value` tree that `Model::from_value` consumes, so UBJSON
//! dumps go through the exact same field-extraction and validation path as
//! text JSON and produce bit-identical predictions.
//!
//! Dialect handled (what `Booster.save_model(format='ubj')` writes):
//! - all integers are big-endian;
//! - object keys are `[length-marker][length][bytes]` with no string marker;
//! - values use the markers `U i I l L d D S C T F Z { [`;
//! - strings, lengths and counts accept the length markers `U i I l L`
//!   (`L` = int64 is what XGBoost writes in the wild);
//! - arrays appear as `[` `$` type `#` count followed by raw elements
//!   (strongly typed, no closing `]`) or as `[` `#` count followed by
//!   fully marked elements; the untyped `[` value* `]` form is tolerated.

use serde_json::{Map, Number, Value};

use crate::{Error, Result};

/// Parse a complete XGBoost UBJSON document into a JSON value tree.
///
/// The entire input must be consumed (trailing bytes are rejected) and the
/// root value must be an object. Malformed or truncated input reports
/// [`Error::InvalidModel`] with the byte offset where parsing failed and
/// never panics: every read is bounds-checked.
pub(crate) fn parse_ubjson(bytes: &[u8]) -> Result<Value> {
    let mut reader = Reader {
        data: bytes,
        pos: 0,
    };
    let root = reader.value()?;
    if reader.pos != bytes.len() {
        return Err(reader.err(format!(
            "{} trailing bytes after the root object",
            bytes.len() - reader.pos
        )));
    }
    if !root.is_object() {
        return Err(Error::InvalidModel(
            "UBJSON at byte 0: the root value must be an object".to_string(),
        ));
    }
    Ok(root)
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    /// Build an `InvalidModel` error tagged with the current byte offset.
    fn err(&self, msg: impl std::fmt::Display) -> Error {
        Error::InvalidModel(format!("UBJSON at byte {}: {msg}", self.pos))
    }

    /// Read one marker byte.
    fn next(&mut self) -> Result<u8> {
        match self.data.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                Ok(b)
            }
            None => Err(self.err("unexpected end of input")),
        }
    }

    /// Look at the next byte without consuming it.
    fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    /// Advance over `n` bytes, bounds-checked.
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = match self.pos.checked_add(n) {
            Some(end) if end <= self.data.len() => end,
            _ => return Err(self.err("unexpected end of input")),
        };
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// Decode the big-endian integer introduced by `marker`: `U` is an
    /// unsigned 8-bit value, `i`/`I`/`l`/`L` are signed 8/16/32/64-bit.
    fn int_value(&mut self, marker: u8) -> Result<i64> {
        let size = match marker {
            b'i' | b'U' => 1,
            b'I' => 2,
            b'l' => 4,
            b'L' => 8,
            _ => {
                return Err(self.err(format!(
                    "expected an integer marker (U i I l L), found 0x{marker:02X}"
                )))
            }
        };
        let bytes = self.take(size)?;
        if marker == b'U' {
            return Ok(bytes[0] as i64);
        }
        // Sign-extend from the first byte.
        let mut value = if bytes[0] & 0x80 != 0 { -1i64 } else { 0i64 };
        for &b in bytes {
            value = (value << 8) | b as i64;
        }
        Ok(value)
    }

    /// Turn the length already led by `marker` into a non-negative `usize`.
    fn length(&mut self, marker: u8) -> Result<usize> {
        let value = self.int_value(marker)?;
        usize::try_from(value).map_err(|_| self.err(format!("length {value} is negative")))
    }

    /// Read a `length-marker + length` pair (counts and string lengths).
    fn count(&mut self) -> Result<usize> {
        let marker = self.next()?;
        self.length(marker)
    }

    /// Read a string value: `length-marker + length + UTF-8 bytes`.
    fn string(&mut self) -> Result<Value> {
        let marker = self.next()?;
        let len = self.length(marker)?;
        let bytes = self.take(len)?;
        match std::str::from_utf8(bytes) {
            Ok(s) => Ok(Value::String(s.to_owned())),
            Err(_) => Err(self.err("string value is not valid UTF-8")),
        }
    }

    /// Read one float: `d` is a big-endian float32, `D` a big-endian float64.
    fn float_value(&mut self, marker: u8) -> Result<Number> {
        let value = match marker {
            b'd' => {
                let bytes = self.take(4)?;
                let raw = bytes
                    .try_into()
                    .map_err(|_| self.err("short float32 value"))?;
                f32::from_be_bytes(raw) as f64
            }
            b'D' => {
                let bytes = self.take(8)?;
                let raw = bytes
                    .try_into()
                    .map_err(|_| self.err("short float64 value"))?;
                f64::from_be_bytes(raw)
            }
            _ => {
                return Err(self.err(format!(
                    "expected a float marker (d/D), found 0x{marker:02X}"
                )))
            }
        };
        Number::from_f64(value).ok_or_else(|| self.err("float value is not finite"))
    }

    /// Read one value whose leading marker byte has been consumed.
    fn value_marker(&mut self, marker: u8) -> Result<Value> {
        match marker {
            b'{' => self.object(),
            b'[' => self.array(),
            b'T' => Ok(Value::Bool(true)),
            b'F' => Ok(Value::Bool(false)),
            b'Z' => Ok(Value::Null),
            b'C' => {
                let byte = self.next()?;
                match std::str::from_utf8(std::slice::from_ref(&byte)) {
                    Ok(s) => Ok(Value::String(s.to_owned())),
                    Err(_) => Err(self.err("char value is not valid UTF-8")),
                }
            }
            b'S' => self.string(),
            b'U' => {
                let value = self.int_value(marker)?;
                Ok(Value::Number(Number::from(value as u64)))
            }
            b'i' | b'I' | b'l' | b'L' => {
                let value = self.int_value(marker)?;
                Ok(Value::Number(Number::from(value)))
            }
            b'd' | b'D' => Ok(Value::Number(self.float_value(marker)?)),
            _ => Err(self.err(format!("unknown value marker 0x{marker:02X}"))),
        }
    }

    /// Read one value with its leading marker.
    fn value(&mut self) -> Result<Value> {
        let marker = self.next()?;
        self.value_marker(marker)
    }

    /// Read an object: `{` then `[length-marker][length][key][value]`*
    /// terminated by `}`. An empty object is `{}`.
    fn object(&mut self) -> Result<Value> {
        let mut map = Map::new();
        loop {
            let marker = match self.peek() {
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Object(map));
                }
                Some(m) => {
                    self.pos += 1;
                    m
                }
                None => return Err(self.err("unterminated object")),
            };
            if !matches!(marker, b'U' | b'i' | b'I' | b'l' | b'L') {
                return Err(self.err(format!(
                    "expected a key length marker (U i I l L), found 0x{marker:02X}"
                )));
            }
            let len = self.length(marker)?;
            let key_bytes = self.take(len)?;
            let key = match std::str::from_utf8(key_bytes) {
                Ok(k) => k.to_owned(),
                Err(_) => return Err(self.err("object key is not valid UTF-8")),
            };
            let value = self.value()?;
            map.insert(key, value);
        }
    }

    /// Read an array. The strongly typed form (`$type #count` followed by
    /// raw elements, no closing `]`), the counted form (`#count` followed by
    /// fully marked elements) and the untyped `[` value* `]` form are all
    /// accepted; element order is preserved.
    fn array(&mut self) -> Result<Value> {
        let mut items = Vec::new();
        match self.peek() {
            Some(b'$') => {
                self.pos += 1;
                let elem = self.next()?;
                let hash = self.next()?;
                if hash != b'#' {
                    return Err(self.err("expected '#' after the typed array element marker"));
                }
                let len = self.count()?;
                for _ in 0..len {
                    match elem {
                        b'U' | b'i' | b'I' | b'l' | b'L' | b'd' | b'D' | b'S' | b'C' => {
                            items.push(self.value_marker(elem)?);
                        }
                        _ => {
                            return Err(self.err(format!(
                                "unsupported typed array element marker 0x{elem:02X}"
                            )))
                        }
                    }
                }
            }
            Some(b'#') => {
                self.pos += 1;
                let len = self.count()?;
                for _ in 0..len {
                    items.push(self.value()?);
                }
            }
            Some(b']') => {
                self.pos += 1; // empty untyped array
            }
            _ => loop {
                match self.peek() {
                    Some(b']') => {
                        self.pos += 1;
                        break;
                    }
                    Some(_) => items.push(self.value()?),
                    None => return Err(self.err("unterminated array")),
                }
            },
        }
        Ok(Value::Array(items))
    }
}
