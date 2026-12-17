//! Measuring one secondary-index range: how many `i:` entries match a
//! single-field comparison, counted from the index keys alone, a bounded
//! number at a time.
//!
//! The query planner uses this to pick which conjunct of an `AND` drives the
//! scan: it advances a counter per candidate range in step, by a growing
//! budget, until one range runs out. That range is the smallest, and finding
//! it read about as many keys per candidate as the smallest range holds,
//! however large the others are. No object is decoded here: the covering
//! payload of each entry is never deserialized.

use bytes::Bytes;
use rhypedb_schema::{FieldType, ScalarType};
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::zone::CompareOp;

use crate::error::EngineResult;
use crate::object::Value;

use super::index_encoding::{
    encode_bool_for_index, encode_bytes_for_index, encode_f64_for_index, encode_int_for_zone,
    encode_str_for_index,
};
use super::{DatabaseCore, IndexedKind};

/// The value side of a comparison whose index range is to be counted. Each
/// variant reaches the index of the matching kind only, encoded exactly as
/// the `filter_scan_*` entry points encode it.
#[derive(Debug, Clone, Copy)]
pub enum IndexProbe<'a> {
    /// An integer or `DateTime` field (`DateTime` as epoch milliseconds).
    Int(i64),
    /// A `Bool` field.
    Bool(bool),
    /// An `f32` / `f64` field.
    Float(f64),
    /// A `String` field.
    Str(&'a str),
    /// A `Bytes` field.
    Bytes(&'a [u8]),
}

/// A resumable count of one index range, from
/// [`DatabaseCore::index_range_counter`]. Each [`advance`](Self::advance)
/// counts up to a budget of further entries, resuming where the last stopped.
#[derive(Debug, Clone)]
pub struct IndexRangeCounter {
    range: KeyRange,
    /// Length of the field's `i:<type>:<field>:` prefix, where values start.
    plen: usize,
    /// Inclusive start of the next advance.
    next: Bytes,
    matches: usize,
    entries_read: usize,
    exhausted: bool,
}

impl IndexRangeCounter {
    /// Entries counted so far. Once [`is_exhausted`](Self::is_exhausted), the
    /// size of the range: the number of rows an unbounded `filter_scan_*`
    /// index walk returns for the same comparison.
    pub fn matches(&self) -> usize {
        self.matches
    }

    /// Whether the whole range has been counted.
    pub fn is_exhausted(&self) -> bool {
        self.exhausted
    }

    /// Live index entries read so far, matching or not: each advance also
    /// reads one entry past what it counts, to learn whether the range goes on.
    pub fn entries_read(&self) -> usize {
        self.entries_read
    }

    /// Count up to `budget` more entries of the range at `snapshot` (use the
    /// same snapshot for every advance), reading at most `budget + 1` live
    /// entries plus any tombstones walked past. Afterwards either the range
    /// is exhausted, or exactly `budget` more entries were counted and at
    /// least one more remains.
    pub fn advance(&mut self, db: &DatabaseCore, snapshot: &ReadSnapshot, budget: usize) -> EngineResult<()> {
        if self.exhausted || budget == 0 {
            return Ok(());
        }
        let want = budget.saturating_add(1);
        let entries =
            db.storage
                .scan_from_at_limited(snapshot, &self.range.prefix, &self.next, want)?;
        for (i, (key, _)) in entries.iter().enumerate() {
            self.entries_read += 1;
            if let Some(end) = &self.range.end
                && !end.admits(key, self.plen)
            {
                // The ascending walk left the range: everything before was it.
                self.exhausted = true;
                return Ok(());
            }
            if i == budget {
                // The look-ahead entry: in the range, and the next start.
                self.next = key.clone();
                return Ok(());
            }
            self.matches += 1;
        }
        // Fewer than `budget + 1` live entries were left: all are counted.
        self.exhausted = true;
        Ok(())
    }
}

impl DatabaseCore {
    /// A counter over the live `i:` entries of `type_name.field_name` that
    /// satisfy `field <op> target`; nothing is read until it advances.
    ///
    /// Returns `Ok(None)` when no index serves this comparison: the field is
    /// not `@indexed`, the index's kind doesn't match `target` (an `Int`
    /// against a `String` index), an integer target doesn't fit the field's
    /// declared width, or `op` is `Ne` (never a narrowing term). These are
    /// exactly the cases where `filter_scan_*` would not take its index path.
    ///
    /// `Eq` walks only its value's keys; `Gt`/`Ge` seek to the first passing
    /// key; `Lt`/`Le` walk from the field's first key to the first failing
    /// one. A zero float target is bounded as `filter_scan_float_at` bounds it.
    pub fn index_range_counter(
        &self,
        type_name: &str,
        field_name: &str,
        op: CompareOp,
        target: IndexProbe<'_>,
    ) -> EngineResult<Option<IndexRangeCounter>> {
        let Some(field) = self
            .indexed_fields
            .get(type_name)
            .and_then(|fields| fields.iter().find(|f| f.name == field_name))
        else {
            return Ok(None);
        };
        let type_id = self.resolve_type_id(type_name)?;
        let field_prefix = KeyBuilder::field_index_prefix(type_id, field.field_id);
        let range = match (field.kind, target) {
            (IndexedKind::Integer, IndexProbe::Int(i)) => {
                let Some(value) = self.int_index_value(type_name, field_name, i) else {
                    return Ok(None);
                };
                let Some(encoded) = encode_int_for_zone(&value) else {
                    return Ok(None);
                };
                fixed_range(type_id, field.field_id, &field_prefix, op, encoded)
            }
            (IndexedKind::Bool, IndexProbe::Bool(b)) => {
                let Some(encoded) = encode_bool_for_index(&Value::Bool(b)) else {
                    return Ok(None);
                };
                fixed_range(type_id, field.field_id, &field_prefix, op, encoded)
            }
            (IndexedKind::Float, IndexProbe::Float(f)) => {
                float_range(type_id, field.field_id, &field_prefix, op, f)
            }
            (IndexedKind::String, IndexProbe::Str(s)) => {
                var_range(type_id, field.field_id, &field_prefix, op, encode_str_for_index(s))
            }
            (IndexedKind::Bytes, IndexProbe::Bytes(b)) => {
                var_range(type_id, field.field_id, &field_prefix, op, encode_bytes_for_index(b))
            }
            _ => None,
        };
        Ok(range.map(|range| IndexRangeCounter {
            next: range.start.clone(),
            range,
            plen: field_prefix.len(),
            matches: 0,
            entries_read: 0,
            exhausted: false,
        }))
    }

    /// The `Value` a raw integer target becomes for `field_name`'s declared
    /// type, as `filter_scan_at` casts it; `None` when the declared type
    /// can't represent it (that scan then leaves the index).
    fn int_index_value(&self, type_name: &str, field_name: &str, target: i64) -> Option<Value> {
        let field_def = self.schema.get_type(type_name)?.get_field(field_name)?;
        match &field_def.field_type {
            FieldType::Scalar(ScalarType::U32) if (0..=u32::MAX as i64).contains(&target) => {
                Some(Value::U32(target as u32))
            }
            FieldType::Scalar(ScalarType::U64) if target >= 0 => Some(Value::U64(target as u64)),
            FieldType::Scalar(ScalarType::I32)
                if (i32::MIN as i64..=i32::MAX as i64).contains(&target) =>
            {
                Some(Value::I32(target as i32))
            }
            FieldType::Scalar(ScalarType::I64) => Some(Value::I64(target)),
            FieldType::Scalar(ScalarType::DateTime) => Some(Value::DateTime(target)),
            _ => None,
        }
    }
}

/// Where a range starts, the prefix bounding the walk, and (for `Lt`/`Le`)
/// the upper bound that ends it.
#[derive(Debug, Clone)]
struct KeyRange {
    prefix: Bytes,
    start: Bytes,
    end: Option<UpperBound>,
}

/// The upper end of an `Lt`/`Le` range: the encoded target, compared with
/// each key's encoded value.
#[derive(Debug, Clone)]
struct UpperBound {
    /// Fixed-width (8-byte) encoding, or the variable-length encoding with
    /// its `\x00\x00` terminator.
    encoded: Vec<u8>,
    inclusive: bool,
    fixed: bool,
}

impl UpperBound {
    /// Whether the key (under a field prefix `plen` bytes long) is still in
    /// the range. A key too short to hold a value is counted, never treated
    /// as the end: the count only steers the planner, and overcounting can't
    /// end a range early.
    fn admits(&self, key: &[u8], plen: usize) -> bool {
        let Some(value) = encoded_value(key, plen, self.fixed) else {
            return true;
        };
        let ord = value.cmp(self.encoded.as_slice());
        if self.inclusive {
            ord.is_le()
        } else {
            ord.is_lt()
        }
    }
}

/// The encoded value inside an index key: the 8 bytes after the field
/// prefix (fixed width), or everything up to and including the first
/// `\x00\x00` terminator (variable width; an embedded NUL is escaped as
/// `\x00\x01`, so the first pair is the terminator).
fn encoded_value(key: &[u8], plen: usize, fixed: bool) -> Option<&[u8]> {
    let rest = key.get(plen..)?;
    if fixed {
        return rest.get(..8);
    }
    let term = rest.windows(2).position(|w| w == [0, 0])?;
    rest.get(..term + 2)
}

fn fixed_range(
    type_id: u64,
    field_id: u64,
    field_prefix: &Bytes,
    op: CompareOp,
    encoded: [u8; 8],
) -> Option<KeyRange> {
    let at = |bytes: &[u8]| {
        let mut start = field_prefix.to_vec();
        start.extend_from_slice(bytes);
        Bytes::from(start)
    };
    match op {
        CompareOp::Eq => {
            let prefix = KeyBuilder::field_index_value_prefix(type_id, field_id, &encoded);
            Some(KeyRange {
                start: prefix.clone(),
                prefix,
                end: None,
            })
        }
        CompareOp::Ge => Some(KeyRange {
            prefix: field_prefix.clone(),
            start: at(&encoded),
            end: None,
        }),
        CompareOp::Gt => {
            // The first value past the target; past u64::MAX nothing is left,
            // which a start key beyond every value of the field expresses.
            let start = match u64::from_be_bytes(encoded).checked_add(1) {
                Some(next) => at(&next.to_be_bytes()),
                None => at(&[0xFF; 9]),
            };
            Some(KeyRange {
                prefix: field_prefix.clone(),
                start,
                end: None,
            })
        }
        CompareOp::Lt | CompareOp::Le => Some(KeyRange {
            prefix: field_prefix.clone(),
            start: field_prefix.clone(),
            end: Some(UpperBound {
                encoded: encoded.to_vec(),
                inclusive: matches!(op, CompareOp::Le),
                fixed: true,
            }),
        }),
        // `Ne` matches nearly every row: never a narrowing term.
        CompareOp::Ne => None,
    }
}

/// A float range, with a zero target bounded the way `filter_scan_float_at`
/// bounds it: `-0.0` and `+0.0` compare equal but have adjacent, distinct keys.
fn float_range(
    type_id: u64,
    field_id: u64,
    field_prefix: &Bytes,
    op: CompareOp,
    target: f64,
) -> Option<KeyRange> {
    let fixed =
        |op, v: f64| fixed_range(type_id, field_id, field_prefix, op, encode_f64_for_index(v));
    if target != 0.0 {
        return fixed(op, target);
    }
    match op {
        CompareOp::Lt | CompareOp::Ge => fixed(op, -0.0),
        CompareOp::Le | CompareOp::Gt => fixed(op, 0.0),
        // Both zero keys: from `-0.0` up to and including `+0.0`.
        CompareOp::Eq => {
            let mut start = field_prefix.to_vec();
            start.extend_from_slice(&encode_f64_for_index(-0.0));
            Some(KeyRange {
                prefix: field_prefix.clone(),
                start: Bytes::from(start),
                end: Some(UpperBound {
                    encoded: encode_f64_for_index(0.0).to_vec(),
                    inclusive: true,
                    fixed: true,
                }),
            })
        }
        CompareOp::Ne => None,
    }
}

fn var_range(
    type_id: u64,
    field_id: u64,
    field_prefix: &Bytes,
    op: CompareOp,
    encoded: Vec<u8>,
) -> Option<KeyRange> {
    match op {
        CompareOp::Eq => {
            let prefix = KeyBuilder::field_index_var_value_prefix(type_id, field_id, &encoded);
            Some(KeyRange {
                start: prefix.clone(),
                prefix,
                end: None,
            })
        }
        CompareOp::Ge => {
            let mut start = field_prefix.to_vec();
            start.extend_from_slice(&encoded);
            Some(KeyRange {
                prefix: field_prefix.clone(),
                start: Bytes::from(start),
                end: None,
            })
        }
        CompareOp::Gt => {
            // Every key of the target value starts `<encoded>` (ending in the
            // `\x00\x00` terminator); bumping that final `\x00` to `\x01` gives
            // the smallest key past all of them — the next value up, which may
            // itself be the target followed by an escaped NUL (`\x00\x01`).
            let mut start = field_prefix.to_vec();
            start.extend_from_slice(&encoded);
            if let Some(last) = start.last_mut() {
                *last = 1;
            }
            Some(KeyRange {
                prefix: field_prefix.clone(),
                start: Bytes::from(start),
                end: None,
            })
        }
        CompareOp::Lt | CompareOp::Le => Some(KeyRange {
            prefix: field_prefix.clone(),
            start: field_prefix.clone(),
            end: Some(UpperBound {
                encoded,
                inclusive: matches!(op, CompareOp::Le),
                fixed: false,
            }),
        }),
        CompareOp::Ne => None,
    }
}
