//! Order-preserving encoding of ordered-index components, and the opaque
//! page cursor built from it.
//!
//! A component is one field's value in an index key: a tag byte, then the
//! value's sortable bytes.
//!
//! * `TAG_NULL` (absent field, `Null`, or a value of no ordered kind) has no
//!   payload. It sorts before every value, so an ascending order puts nulls
//!   first and a descending one puts them last.
//! * `TAG_VALUE` is followed by the value's bytes: integers and `DateTime` as
//!   8 bytes through [`encode_int_for_zone`], floats widened to `f64` (with
//!   `-0.0` folded into `0.0`, so equal numbers share one key) through
//!   [`encode_f64_for_index`], `Bool` as one byte, `String` / `Bytes`
//!   escape-encoded and `\x00\x00`-terminated through
//!   [`encode_bytes_for_index`].
//!
//! Every component is self-delimiting, so a sequence of them, followed by an
//! 8-byte object id, is a prefix-free key, which the LSM's bounded scans
//! require. A `desc` component is the bitwise complement of its ascending
//! form. Complementing every byte reverses the order of prefix-free strings,
//! and the result is still prefix-free.
//!
//! The ordering here is the single definition of `order_by`. The index scan
//! and the in-memory sort ([`super::page`]) both compare these bytes, so the
//! two paths agree on every tie, null and float edge case.

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;

use crate::database::index_encoding::encode_f64_for_index;
use crate::database::{encode_bytes_for_index, encode_int_for_zone};
use crate::error::{EngineError, EngineResult};
use crate::object::Value;

const TAG_NULL: u8 = 0x01;
const TAG_VALUE: u8 = 0x02;

/// Append `value`'s ascending component to `out`.
pub(crate) fn push_component(out: &mut Vec<u8>, value: Option<&Value>) {
    let Some(value) = value else {
        out.push(TAG_NULL);
        return;
    };
    match value {
        Value::U32(_) | Value::U64(_) | Value::I32(_) | Value::I64(_) | Value::DateTime(_) => {
            out.push(TAG_VALUE);
            out.extend_from_slice(&encode_int_for_zone(value).expect("integer kinds encode"));
        }
        Value::F32(f) => push_float(out, *f as f64),
        Value::F64(f) => push_float(out, *f),
        Value::Bool(b) => {
            out.push(TAG_VALUE);
            out.push(u8::from(*b));
        }
        Value::String(s) => {
            out.push(TAG_VALUE);
            out.extend_from_slice(&encode_bytes_for_index(s.as_bytes()));
        }
        Value::Bytes(b) => {
            out.push(TAG_VALUE);
            out.extend_from_slice(&encode_bytes_for_index(b));
        }
        // `Null`, and kinds the schema never lets into an index (`Json`):
        // the null group.
        _ => out.push(TAG_NULL),
    }
}

fn push_float(out: &mut Vec<u8>, f: f64) {
    // `-0.0 == 0.0`; give them one encoding so equality on the index means
    // numeric equality, as the in-memory filter has it.
    let f = if f == 0.0 { 0.0 } else { f };
    out.push(TAG_VALUE);
    out.extend_from_slice(&encode_f64_for_index(f));
}

/// Append `bytes`, complemented when `descending`.
pub(crate) fn push_directed(out: &mut Vec<u8>, bytes: &[u8], descending: bool) {
    if descending {
        out.extend(bytes.iter().map(|b| !b));
    } else {
        out.extend_from_slice(bytes);
    }
}

/// The ascending component of `value`, on its own.
pub(crate) fn component(value: Option<&Value>) -> Vec<u8> {
    let mut out = Vec::new();
    push_component(&mut out, value);
    out
}

/// The sort position of one row under an ordering: its order-field
/// component then its id, both in the ordering's direction. Rows compare by
/// these bytes; an index key ends with exactly them.
pub(crate) fn sort_position(order_component: &[u8], object_id: u64, descending: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(order_component.len() + 8);
    push_directed(&mut out, order_component, descending);
    push_directed(&mut out, &object_id.to_be_bytes(), descending);
    out
}

/// Whether `bytes` has the shape of one ascending component: a null tag
/// alone, or a value tag with a payload. A cursor is only a position, so a
/// forged one with a well-formed shape is harmless: it pages from wherever it
/// points.
fn is_component(bytes: &[u8]) -> bool {
    match bytes.first() {
        Some(&TAG_NULL) => bytes.len() == 1,
        Some(&TAG_VALUE) => bytes.len() > 1,
        _ => false,
    }
}

/// An opaque position in an ordering: "after this row". Built from the last
/// row of a page, it carries that row's order-field component and id, and
/// what it orders by (type, field and direction), so a cursor handed to a
/// different ordering is refused instead of silently paging the wrong list.
///
/// A cursor names a position, not a row: the row it came from may be
/// updated or deleted before the next page is read, and the next page still
/// starts right after where that row was. Rows inserted before the position
/// are not seen; rows inserted after it are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageCursor {
    pub(crate) type_id: u64,
    pub(crate) order_field_id: u64,
    pub(crate) descending: bool,
    pub(crate) order_component: Vec<u8>,
    pub(crate) object_id: u64,
}

const CURSOR_VERSION: u8 = 1;
/// Version, type id, field id, direction, object id.
const CURSOR_HEADER_LEN: usize = 1 + 8 + 8 + 1 + 8;

impl PageCursor {
    /// The cursor as an opaque URL-safe string.
    pub fn encode(&self) -> String {
        let mut raw = Vec::with_capacity(CURSOR_HEADER_LEN + self.order_component.len());
        raw.push(CURSOR_VERSION);
        raw.extend_from_slice(&self.type_id.to_be_bytes());
        raw.extend_from_slice(&self.order_field_id.to_be_bytes());
        raw.push(u8::from(self.descending));
        raw.extend_from_slice(&self.object_id.to_be_bytes());
        raw.extend_from_slice(&self.order_component);
        B64.encode(raw)
    }

    /// Parse a string from [`encode`](Self::encode). Anything else is
    /// [`EngineError::InvalidPageCursor`].
    pub fn decode(text: &str) -> EngineResult<Self> {
        let bad = |why: &str| EngineError::InvalidPageCursor(why.to_string());
        let raw = B64.decode(text).map_err(|_| bad("not a cursor this server issued"))?;
        if raw.len() <= CURSOR_HEADER_LEN || raw[0] != CURSOR_VERSION {
            return Err(bad("not a cursor this server issued"));
        }
        let u64_at = |at: usize| u64::from_be_bytes(raw[at..at + 8].try_into().unwrap());
        let descending = match raw[17] {
            0 => false,
            1 => true,
            _ => return Err(bad("not a cursor this server issued")),
        };
        let order_component = raw[CURSOR_HEADER_LEN..].to_vec();
        if !is_component(&order_component) {
            return Err(bad("not a cursor this server issued"));
        }
        Ok(Self {
            type_id: u64_at(1),
            order_field_id: u64_at(9),
            descending,
            order_component,
            object_id: u64_at(18),
        })
    }

    /// This cursor's sort position (see [`sort_position`]).
    pub(crate) fn position(&self) -> Vec<u8> {
        sort_position(&self.order_component, self.object_id, self.descending)
    }

    /// Refuse a cursor issued for another ordering.
    pub(crate) fn check_ordering(
        &self,
        type_id: u64,
        order_field_id: u64,
        descending: bool,
    ) -> EngineResult<()> {
        if self.type_id != type_id
            || self.order_field_id != order_field_id
            || self.descending != descending
        {
            return Err(EngineError::InvalidPageCursor(
                "the cursor belongs to a different ordering (type, field or direction)".into(),
            ));
        }
        Ok(())
    }
}

impl std::fmt::Display for PageCursor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.encode())
    }
}
