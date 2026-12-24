//! Filter scans over bool, float, bytes and string fields, and the
//! variable-width index walk the bytes and string scans share.

use bytes::Bytes;
use rhypedb_schema::{FieldType, ScalarType};
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::{Object, Value};

use super::index_encoding::{
    encode_bool_for_index, encode_bytes_for_index, encode_f64_for_index, encode_str_for_index,
};
use super::zone_fields::{compare_bool, compare_ord, compare_partial};
use super::{DatabaseCore, IndexedKind};

impl DatabaseCore {
    /// Bool-valued filtered scan. Routes to the secondary index when the
    /// field is `@indexed`; otherwise falls back to a typed scan + per-row
    /// comparison.
    pub fn filter_scan_bool(
        &self,
        type_name: &str,
        field_name: &str,
        op: rhypedb_storage::zone::CompareOp,
        target: bool,
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        self.filter_scan_bool_at(
            &self.storage.read_snapshot(),
            type_name,
            field_name,
            op,
            target,
            limit,
        )
    }

    /// [`filter_scan_bool`](Self::filter_scan_bool) at a caller-supplied
    /// snapshot. See [`filter_scan_at`](Self::filter_scan_at).
    #[allow(clippy::too_many_arguments)]
    pub fn filter_scan_bool_at(
        &self,
        snapshot: &ReadSnapshot,
        type_name: &str,
        field_name: &str,
        op: rhypedb_storage::zone::CompareOp,
        target: bool,
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        let type_id = self.resolve_type_id(type_name)?;
        let type_def = self
            .schema
            .get_type(type_name)
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;
        // Validate the field exists (errors as Retired / NotFound). A non-bool
        // field never matches a bool literal: the fallback closure below
        // returns an empty set, not the whole table.
        type_def.get_field(field_name).ok_or_else(|| {
            self.field_retired_error(type_name, field_name)
                .unwrap_or_else(|| EngineError::FieldNotFound {
                    type_name: type_name.into(),
                    field: field_name.into(),
                })
        })?;

        if let Some(idx_fields) = self.indexed_fields.get(type_name)
            && let Some(ifd) = idx_fields.iter().find(|f| f.name == field_name)
            && ifd.kind == IndexedKind::Bool
        {
            let encoded = encode_bool_for_index(&Value::Bool(target)).unwrap();
            return self.filter_scan_via_index(
                snapshot,
                type_name,
                type_id,
                ifd.field_id,
                op,
                &encoded,
                limit,
            );
        }
        self.filter_scan_fallback(snapshot, type_name, field_name, limit, |v| match v {
            Value::Bool(b) => Some(compare_bool(*b, op, target)),
            _ => Some(false),
        })
    }

    /// Float-valued filtered scan. `target` is interpreted as `f64`; both
    /// `f32` and `f64` index entries share the same 8-byte sortable layout
    /// (`f32` values widen on write).
    pub fn filter_scan_float(
        &self,
        type_name: &str,
        field_name: &str,
        op: rhypedb_storage::zone::CompareOp,
        target: f64,
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        self.filter_scan_float_at(
            &self.storage.read_snapshot(),
            type_name,
            field_name,
            op,
            target,
            limit,
        )
    }

    /// [`filter_scan_float`](Self::filter_scan_float) at a caller-supplied
    /// snapshot. See [`filter_scan_at`](Self::filter_scan_at).
    #[allow(clippy::too_many_arguments)]
    pub fn filter_scan_float_at(
        &self,
        snapshot: &ReadSnapshot,
        type_name: &str,
        field_name: &str,
        op: rhypedb_storage::zone::CompareOp,
        target: f64,
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        let type_id = self.resolve_type_id(type_name)?;
        let type_def = self
            .schema
            .get_type(type_name)
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;
        let field_def = type_def.get_field(field_name).ok_or_else(|| {
            self.field_retired_error(type_name, field_name)
                .unwrap_or_else(|| EngineError::FieldNotFound {
                    type_name: type_name.into(),
                    field: field_name.into(),
                })
        })?;
        let is_float = matches!(
            field_def.field_type,
            FieldType::Scalar(ScalarType::F32 | ScalarType::F64)
        );

        // Float index fast path — only when the field actually is a float.
        if is_float
            && let Some(idx_fields) = self.indexed_fields.get(type_name)
            && let Some(ifd) = idx_fields.iter().find(|f| f.name == field_name)
            && ifd.kind == IndexedKind::Float
        {
            use rhypedb_storage::zone::CompareOp;
            let scan = |op, target: f64, limit| {
                let encoded = encode_f64_for_index(target);
                self.filter_scan_via_index(
                    snapshot,
                    type_name,
                    type_id,
                    ifd.field_id,
                    op,
                    &encoded,
                    limit,
                )
            };
            if target != 0.0 {
                return scan(op, target, limit);
            }
            // `-0.0 == 0.0` as values, but their index keys differ (`-0.0`
            // sorts just before `+0.0`, with nothing between). Bound each
            // range by the zero that makes the walk match the value
            // comparison: `< 0` and `>= 0` by `-0.0`, `<= 0` and `> 0` by
            // `+0.0`. `== 0` is both keys; `!= 0` is everything outside them.
            // `!= 0` concatenates its two walks in key order, as one index
            // walk over a range returns its rows.
            let concat = |first: (CompareOp, f64), second: (CompareOp, f64)| {
                let mut rows = scan(first.0, first.1, limit)?;
                let left = limit.map(|n| n.saturating_sub(rows.len()));
                if left != Some(0) {
                    rows.extend(scan(second.0, second.1, left)?);
                }
                Ok(rows)
            };
            // `== 0` is one value, so its rows come in id order, as an
            // equality walk over any other value returns them: merge the two
            // id-ordered walks, each read to the limit, and cut to it.
            let merge_by_id = || {
                let neg = scan(CompareOp::Eq, -0.0, limit)?;
                let pos = scan(CompareOp::Eq, 0.0, limit)?;
                let mut rows = Vec::with_capacity(neg.len() + pos.len());
                let (mut neg, mut pos) = (neg.into_iter().peekable(), pos.into_iter().peekable());
                loop {
                    let take_neg = match (neg.peek(), pos.peek()) {
                        (Some(n), Some(p)) => n.id < p.id,
                        (Some(_), None) => true,
                        (None, Some(_)) => false,
                        (None, None) => break,
                    };
                    rows.extend(if take_neg { neg.next() } else { pos.next() });
                }
                if let Some(n) = limit {
                    rows.truncate(n);
                }
                Ok(rows)
            };
            return match op {
                CompareOp::Lt | CompareOp::Ge => scan(op, -0.0, limit),
                CompareOp::Le | CompareOp::Gt => scan(op, 0.0, limit),
                CompareOp::Eq => merge_by_id(),
                CompareOp::Ne => concat((CompareOp::Lt, -0.0), (CompareOp::Gt, 0.0)),
            };
        }
        // Per-row fallback: compare ANY numeric field value against the f64
        // target, so an int field compared to a float literal filters
        // correctly. Non-numeric fields never match — an empty result, not the
        // whole table.
        self.filter_scan_fallback(snapshot, type_name, field_name, limit, |v| match v {
            Value::F64(f) => Some(compare_partial(*f, op, target)),
            Value::F32(f) => Some(compare_partial(*f as f64, op, target)),
            Value::U32(n) => Some(compare_partial(*n as f64, op, target)),
            Value::U64(n) => Some(compare_partial(*n as f64, op, target)),
            Value::I32(n) => Some(compare_partial(*n as f64, op, target)),
            Value::I64(n) => Some(compare_partial(*n as f64, op, target)),
            _ => Some(false),
        })
    }

    /// Bytes-valued filtered scan. Mirrors `filter_scan_str` but for the
    /// `Bytes` scalar — the encoder, key layout, and parsing are identical
    /// (variable-length escape + `\x00\x00` terminator).
    pub fn filter_scan_bytes(
        &self,
        type_name: &str,
        field_name: &str,
        op: rhypedb_storage::zone::CompareOp,
        target: &[u8],
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        let type_id = self.resolve_type_id(type_name)?;
        let type_def = self
            .schema
            .get_type(type_name)
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;
        // Validate the field exists (errors as Retired / NotFound). A non-bytes
        // field never matches a bytes literal: the fallback closure below
        // returns an empty set, not the whole table.
        type_def.get_field(field_name).ok_or_else(|| {
            self.field_retired_error(type_name, field_name)
                .unwrap_or_else(|| EngineError::FieldNotFound {
                    type_name: type_name.into(),
                    field: field_name.into(),
                })
        })?;

        let snapshot = self.storage.read_snapshot();
        if let Some(idx_fields) = self.indexed_fields.get(type_name)
            && let Some(ifd) = idx_fields.iter().find(|f| f.name == field_name)
            && ifd.kind == IndexedKind::Bytes
        {
            return self.filter_scan_via_index_var(
                &snapshot,
                type_name,
                type_id,
                ifd.field_id,
                op,
                &encode_bytes_for_index(target),
                limit,
            );
        }
        self.filter_scan_fallback(&snapshot, type_name, field_name, limit, |v| match v {
            Value::Bytes(b) => Some(compare_ord(b.as_ref(), op, target)),
            _ => Some(false),
        })
    }

    /// String-valued filtered scan. Mirrors `filter_scan` but for `String`
    /// scalars: pushes a single-field comparison against a string literal
    /// down to the secondary index when one is declared on the field. The
    /// fast path uses the variable-length encoded value layout
    /// (`KeyBuilder::field_index_var`).
    ///
    /// Falls back to `scan_type` + per-row comparison when the field isn't
    /// indexed or isn't a `String` scalar — strings have no zone-map
    /// acceleration today, so the non-indexed path is a full scan.
    pub fn filter_scan_str(
        &self,
        type_name: &str,
        field_name: &str,
        op: rhypedb_storage::zone::CompareOp,
        target: &str,
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        self.filter_scan_str_at(
            &self.storage.read_snapshot(),
            type_name,
            field_name,
            op,
            target,
            limit,
        )
    }

    /// [`filter_scan_str`](Self::filter_scan_str) at a caller-supplied snapshot.
    /// See [`filter_scan_at`](Self::filter_scan_at).
    #[allow(clippy::too_many_arguments)]
    pub fn filter_scan_str_at(
        &self,
        snapshot: &ReadSnapshot,
        type_name: &str,
        field_name: &str,
        op: rhypedb_storage::zone::CompareOp,
        target: &str,
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        let type_id = self.resolve_type_id(type_name)?;
        let type_def = self
            .schema
            .get_type(type_name)
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;
        // Validate the field exists (errors as Retired / NotFound). A
        // non-string field never matches a string literal: the fallback
        // closure below returns an empty set, not the whole table.
        type_def.get_field(field_name).ok_or_else(|| {
            self.field_retired_error(type_name, field_name)
                .unwrap_or_else(|| EngineError::FieldNotFound {
                    type_name: type_name.into(),
                    field: field_name.into(),
                })
        })?;

        // === Indexed fast path ===
        if let Some(idx_fields) = self.indexed_fields.get(type_name)
            && let Some(ifd) = idx_fields.iter().find(|f| f.name == field_name)
            && ifd.kind == IndexedKind::String
        {
            return self.filter_scan_via_index_var(
                snapshot,
                type_name,
                type_id,
                ifd.field_id,
                op,
                &encode_str_for_index(target),
                limit,
            );
        }

        // === Non-indexed fallback: full type scan, post-filter ===
        self.filter_scan_fallback(snapshot, type_name, field_name, limit, |v| match v {
            Value::String(s) => Some(compare_ord(s.as_str(), op, target)),
            _ => Some(false),
        })
    }

    /// Index-backed fast path for variable-length encoded values (String,
    /// Bytes). The on-disk key layout is
    /// `i:<type>:<field>:<escaped_value>\x00\x00<object_id>`. `target_encoded`
    /// is the caller's value run through the same encoder used at write
    /// time (`encode_bytes_for_index` / `encode_str_for_index`).
    ///
    /// Eq narrows to the value-prefix scan; range/Ne walk the field's full
    /// prefix and compare encoded value bytes (which preserve sort order).
    /// Covering payload semantics match the fixed-width variant — empty
    /// value falls back to per-id `get_many` for legacy entries.
    #[allow(clippy::too_many_arguments)]
    fn filter_scan_via_index_var(
        &self,
        snapshot: &ReadSnapshot,
        type_name: &str,
        type_id: u64,
        field_id: u64,
        op: rhypedb_storage::zone::CompareOp,
        target_encoded: &[u8],
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        use rhypedb_storage::zone::CompareOp;

        let cap = limit.unwrap_or(usize::MAX);

        // === Eq fast path — narrow value-prefix scan ===
        if matches!(op, CompareOp::Eq) {
            let prefix =
                KeyBuilder::field_index_var_value_prefix(type_id, field_id, target_encoded);
            let entries = if let Some(n) = limit {
                self.storage.scan_prefix_at_limited(snapshot, &prefix, n)?
            } else {
                self.storage.scan_prefix_at(snapshot, &prefix)?
            };
            let mut hits: Vec<(u64, Bytes)> = Vec::with_capacity(entries.len().min(cap));
            for (key, value) in entries {
                if hits.len() >= cap {
                    break;
                }
                if key.len() < 8 {
                    continue;
                }
                let id_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
                let object_id = u64::from_be_bytes(id_bytes);
                hits.push((object_id, value));
            }
            return self.materialize_index_hits(snapshot, type_name, hits);
        }

        // === Range/Ne path — scan the whole field prefix ===
        let prefix = KeyBuilder::field_index_prefix(type_id, field_id);
        let plen = prefix.len();
        let entries = self.storage.scan_prefix_at(snapshot, &prefix)?;

        let mut hits: Vec<(u64, Bytes)> = Vec::with_capacity(entries.len().min(cap));
        for (key, value) in entries {
            if hits.len() >= cap {
                break;
            }
            // Need plen + at least one 0x00 0x00 terminator + 8 byte id.
            if key.len() < plen + 2 + 8 {
                continue;
            }
            // Find the embedded `\x00\x00` terminator. Encoded values cannot
            // contain it (every embedded NUL is followed by 0x01), so the
            // first occurrence at or after `plen` is the boundary.
            let mut term_at: Option<usize> = None;
            let mut i = plen;
            while i + 1 < key.len() - 8 {
                if key[i] == 0 && key[i + 1] == 0 {
                    term_at = Some(i);
                    break;
                }
                i += 1;
            }
            let Some(term) = term_at else { continue };
            // Encoded value (with terminator) for byte-wise compare; range
            // checks compare against target_encoded which carries the same
            // shape, so sort order is preserved.
            let value_with_term = &key[plen..term + 2];
            let cmp = value_with_term.cmp(target_encoded);
            let pass = match op {
                CompareOp::Lt => cmp.is_lt(),
                CompareOp::Le => cmp.is_le(),
                CompareOp::Gt => cmp.is_gt(),
                CompareOp::Ge => cmp.is_ge(),
                CompareOp::Ne => cmp.is_ne(),
                CompareOp::Eq => unreachable!("Eq handled above"),
            };
            if !pass {
                // The scan is sorted ascending by encoded value, so once
                // Lt/Le starts failing we can stop. Gt/Ge fail at the
                // start until they begin passing — can't short-circuit.
                if matches!(op, CompareOp::Lt | CompareOp::Le) {
                    break;
                }
                continue;
            }
            let id_bytes: [u8; 8] = key[term + 2..term + 10].try_into().unwrap();
            let object_id = u64::from_be_bytes(id_bytes);
            hits.push((object_id, value));
        }

        self.materialize_index_hits(snapshot, type_name, hits)
    }
}
