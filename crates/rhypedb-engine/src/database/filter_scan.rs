//! Integer-predicate filter scans: `filter_scan` / `filter_scan_at`, served from
//! the field index when there is one and by a zone-pruned full scan otherwise.

use bytes::Bytes;
use rhypedb_schema::{FieldType, ScalarType};
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::{Object, Value, deserialize_fields, extract_field};

use super::DatabaseCore;
use super::index_encoding::encode_int_for_zone;
use super::zone_fields::{compare_partial, value_passes_int_predicate};

impl DatabaseCore {
    /// Filtered scan: pushes a single-field integer comparison down to storage.
    ///
    /// Two fast paths are layered:
    ///   1. **Secondary index (`@indexed` field)** — prefix scan on the
    ///      `i:<type>:<field>:` key range yields `(encoded_value, id)` pairs
    ///      directly from the key. For `Eq` we further narrow to the
    ///      value-specific prefix; for ranges we filter encoded_values from
    ///      the field prefix. No object decode happens for non-matching ids.
    ///   2. **Zone-map fallback** — the field isn't indexed. Walks the
    ///      object-key prefix and skips SST blocks whose per-field min/max
    ///      bounds rule out the predicate, then re-evaluates per entry.
    ///
    /// `target` is the raw query-level integer; this method looks up the
    /// field's schema type (U32 / U64 / I32 / I64) and re-encodes the target
    /// to match the on-disk byte-order encoding. Out-of-range targets (e.g.,
    /// negative literal against a U32 field with `<` op) fall back to a
    /// `scan_type` for safety.
    ///
    /// `limit` is best-effort early termination: once `limit` ids match, the
    /// per-entry walk stops. Storage still returns the full prefix-scan
    /// result set; the win is skipping object materialization beyond the limit.
    ///
    /// Returns `Err(FieldNotFound)` for unknown fields and falls back to
    /// `scan_type` for non-integer field types.
    pub fn filter_scan(
        &self,
        type_name: &str,
        field_name: &str,
        op: rhypedb_storage::zone::CompareOp,
        target: i64,
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        self.filter_scan_at(
            &self.storage.read_snapshot(),
            type_name,
            field_name,
            op,
            target,
            limit,
        )
    }

    /// [`filter_scan`](Self::filter_scan) reading at a CALLER-supplied snapshot
    /// instead of taking its own. The query planner pins one snapshot per filter
    /// and threads it through every scan in a multi-index intersection / union,
    /// so the combined result is a single point-in-time view (rather than a blend
    /// of several snapshots).
    #[allow(clippy::too_many_arguments)]
    pub fn filter_scan_at(
        &self,
        snapshot: &ReadSnapshot,
        type_name: &str,
        field_name: &str,
        op: rhypedb_storage::zone::CompareOp,
        target: i64,
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        use rhypedb_storage::zone::FieldPredicate;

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

        // Cast the raw query target to the field's actual integer type so the
        // encoding matches what's on disk. Bail out to `scan_type` (no perf
        // gain, but correct) for non-integer scalar fields.
        let target_value = match &field_def.field_type {
            FieldType::Scalar(ScalarType::U32) if (0..=u32::MAX as i64).contains(&target) => {
                Value::U32(target as u32)
            }
            FieldType::Scalar(ScalarType::U64) if target >= 0 => Value::U64(target as u64),
            FieldType::Scalar(ScalarType::I32)
                if (i32::MIN as i64..=i32::MAX as i64).contains(&target) =>
            {
                Value::I32(target as i32)
            }
            FieldType::Scalar(ScalarType::I64) => Value::I64(target),
            // DateTime is i64 epoch-millis; the caller (executor) has already
            // coerced an RFC 3339 / int literal to millis, so `target` IS the
            // millis to compare. Encodes like I64 via `encode_int_for_zone`.
            FieldType::Scalar(ScalarType::DateTime) => Value::DateTime(target),
            // Non-integer field, or an integer field whose declared type can't
            // represent `target` (out of range). The typed index/zone fast
            // path doesn't apply — compare per row so the answer stays correct
            // (and empty for non-numeric fields) instead of returning the whole
            // table.
            _ => {
                return self.filter_scan_fallback(snapshot, type_name, field_name, limit, |v| match v {
                    Value::U32(n) => Some(compare_partial(*n as i128, op, target as i128)),
                    Value::U64(n) => Some(compare_partial(*n as i128, op, target as i128)),
                    Value::I32(n) => Some(compare_partial(*n as i128, op, target as i128)),
                    Value::I64(n) => Some(compare_partial(*n as i128, op, target as i128)),
                    // Defensive: a DateTime value can only reach here under a
                    // non-DateTime declared field (impossible via the schema),
                    // but compare it as its i64 millis to keep parity rather
                    // than silently dropping it.
                    Value::DateTime(ms) => Some(compare_partial(*ms as i128, op, target as i128)),
                    Value::F64(f) => Some(compare_partial(*f, op, target as f64)),
                    Value::F32(f) => Some(compare_partial(*f as f64, op, target as f64)),
                    _ => Some(false),
                });
            }
        };

        let target_bytes = encode_int_for_zone(&target_value).unwrap();
        let target_u64 = u64::from_be_bytes(target_bytes);

        // === Secondary-index fast path ===
        if let Some(idx_fields) = self.indexed_fields.get(type_name)
            && let Some(ifd) = idx_fields.iter().find(|f| f.name == field_name)
        {
            return self.filter_scan_via_index(
                snapshot,
                type_name,
                type_id,
                ifd.field_id,
                op,
                &target_bytes,
                limit,
            );
        }

        // === Zone-map fallback ===
        // Resolve the field's stable catalog ID for the zone-map predicate.
        // The lookup table is the same one the extractor consulted at
        // write time, so producer and consumer agree by construction —
        // crucially, that agreement survives `rename_field` because
        // field_id is preserved (only the name in the catalog row
        // changes).
        let lookup_guard = self.zone_field_id_lookup.load();
        let field_id = lookup_guard
            .get(&type_id)
            .and_then(|entries| entries.iter().find(|(n, _)| n == field_name).map(|(_, id)| *id))
            // Field isn't enrolled (non-integer, retired, or never
            // existed) — predicate with an unmapped field is harmless:
            // `ZoneMap::bounds()` returns None and every block must scan.
            .unwrap_or(u32::MAX);
        let predicate = FieldPredicate {
            field_id,
            op,
            target: target_u64,
        };

        let prefix = KeyBuilder::object_prefix(type_id);
        let entries = self
            .storage
            .scan_prefix_filtered_at(snapshot, &prefix, &predicate)?;

        // Re-evaluate the predicate per entry (zone maps are block-level).
        // Stop accumulating once we've hit the caller's limit — the scan
        // can't terminate early but we can at least skip the object copy.
        //
        // Column projection: read only the predicate field to re-check the
        // coarse block filter; rows that fail never pay the full FieldMap
        // deserialize. The survivors (typically a small fraction) get the
        // full `deserialize_fields` so the returned Object is complete.
        //
        // The survivor path deliberately walks the blob twice — once in
        // `extract_field` (a partial walk that stops at the predicate field,
        // no allocation) and once in `deserialize_fields`. Folding both into a
        // single predicate-aware deserializer would only save the short prefix
        // re-walk on the *matching* rows, at the cost of coupling predicate
        // evaluation into the deserializer and losing `extract_field` as a
        // clean, reusable projection primitive — not worth it.
        let cap = limit.unwrap_or(usize::MAX);
        let mut objects = Vec::new();
        for (key, data) in entries {
            if objects.len() >= cap {
                break;
            }
            if key.len() < 8 {
                continue;
            }
            let passes = extract_field(&data, field_name)
                .map(|v| value_passes_int_predicate(&v, op, target_u64))
                .unwrap_or(false);
            if !passes {
                continue;
            }
            let id_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            let object_id = u64::from_be_bytes(id_bytes);

            let mut fields = deserialize_fields(&data);
            self.strip_tombstoned_fields(type_name, &mut fields);
            objects.push(Object {
                type_name: type_name.into(),
                id: object_id,
                fields,
                raw_fields: None,
            });
        }

        Ok(objects)
    }

    /// Walk the `i:<type>:<field>:` index range for a single integer-op
    /// predicate and emit up to `limit` matching objects, reading their
    /// fields straight from the covering index entry value — no per-id LSM
    /// probe for materialization.
    ///
    /// Three storage shapes, in increasing scan-size order:
    ///
    /// * **Eq** — narrow prefix scan on `i:<type>:<field>:<target>:`. Every
    ///   returned key is a match. O(matches).
    /// * **Ge/Gt with `limit`** — seek-then-scan from the smallest passing
    ///   key, bounded by the limit. O(limit).
    /// * **Lt/Le/Ne or no limit** — bounded prefix scan from the field's
    ///   natural start. Lt/Le's matches cluster at the start of the prefix,
    ///   so a bounded scan still serves the limit in O(limit) work. Without
    ///   a limit we fall through to the full prefix scan.
    ///
    /// **Covering index.** Each `i:` entry's value is the source object's
    /// serialized FieldMap, written at create/update time. The materialize
    /// step is just a per-entry `deserialize_fields` + Object construction —
    /// no `get_many` call into the LSM, no bloom probes, no per-id snapshot
    /// reads. Entries with empty values (legacy / non-covering) fall back to
    /// the historical id-collect + `get_many` path so older databases stay
    /// readable.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn filter_scan_via_index(
        &self,
        snapshot: &ReadSnapshot,
        type_name: &str,
        type_id: u64,
        field_id: u64,
        op: rhypedb_storage::zone::CompareOp,
        target_bytes: &[u8; 8],
        limit: Option<usize>,
    ) -> EngineResult<Vec<Object>> {
        use rhypedb_storage::zone::CompareOp;

        let cap = limit.unwrap_or(usize::MAX);
        let target_u64 = u64::from_be_bytes(*target_bytes);

        // === Eq fast path — narrow value-prefix scan ===
        if matches!(op, CompareOp::Eq) {
            let prefix = KeyBuilder::field_index_value_prefix(type_id, field_id, target_bytes);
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

        let prefix = KeyBuilder::field_index_prefix(type_id, field_id);
        let plen = prefix.len();

        // === Bounded range path: seek-then-scan for Gt/Ge, bounded prefix
        //     scan for Lt/Le. Skipped when no limit was pushed down. ===
        let entries = match (op, limit) {
            (CompareOp::Gt, Some(n)) => {
                if target_u64 == u64::MAX {
                    return Ok(Vec::new());
                }
                let seek_bytes = (target_u64 + 1).to_be_bytes();
                let mut start_key = bytes::BytesMut::with_capacity(prefix.len() + 8);
                start_key.extend_from_slice(&prefix);
                start_key.extend_from_slice(&seek_bytes);
                self.storage
                    .scan_from_at_limited(snapshot, &prefix, &start_key, n)?
            }
            (CompareOp::Ge, Some(n)) => {
                let mut start_key = bytes::BytesMut::with_capacity(prefix.len() + 8);
                start_key.extend_from_slice(&prefix);
                start_key.extend_from_slice(target_bytes);
                self.storage
                    .scan_from_at_limited(snapshot, &prefix, &start_key, n)?
            }
            (CompareOp::Lt, Some(n)) | (CompareOp::Le, Some(n)) => {
                self.storage.scan_prefix_at_limited(snapshot, &prefix, n)?
            }
            _ => self.storage.scan_prefix_at(snapshot, &prefix)?,
        };

        let mut hits: Vec<(u64, Bytes)> = Vec::with_capacity(entries.len().min(cap));
        for (key, value) in entries {
            if hits.len() >= cap {
                break;
            }
            if key.len() != plen + 8 + 1 + 8 {
                continue;
            }
            let value_slice = &key[plen..plen + 8];
            let value_u64 = u64::from_be_bytes(value_slice.try_into().unwrap());
            let pass = match op {
                CompareOp::Lt => value_u64 < target_u64,
                CompareOp::Le => value_u64 <= target_u64,
                CompareOp::Gt => value_u64 > target_u64,
                CompareOp::Ge => value_u64 >= target_u64,
                CompareOp::Ne => value_u64 != target_u64,
                CompareOp::Eq => unreachable!("Eq handled above"),
            };
            if !pass {
                if matches!(op, CompareOp::Lt | CompareOp::Le) {
                    break;
                }
                continue;
            }
            let id_bytes: [u8; 8] = key[plen + 9..plen + 17].try_into().unwrap();
            let object_id = u64::from_be_bytes(id_bytes);
            hits.push((object_id, value));
        }

        self.materialize_index_hits(snapshot, type_name, hits)
    }

    /// Per-row fallback when no index serves the predicate. Walks the object-
    /// key prefix and applies `predicate` to the field's value, capping at
    /// `limit` matches. `predicate` returns `Some(bool)` (pass / fail) per
    /// value; `None` is treated as fail.
    ///
    /// Column projection: the predicate is evaluated against *only* the named
    /// field, extracted in O(1)-skip fashion from each row's raw bytes. The
    /// full `deserialize_fields` (HashMap + every `Value`) runs only for rows
    /// that pass — so a selective filter over a wide type stops paying to
    /// materialize the columns it discards. `field_name` is always a live
    /// (non-retired) field here: every public `filter_scan_*` entry point
    /// validates it before falling through, so reading it pre-strip matches
    /// the post-strip value the old `scan_type` path saw.
    pub(super) fn filter_scan_fallback<F>(
        &self,
        snapshot: &ReadSnapshot,
        type_name: &str,
        field_name: &str,
        limit: Option<usize>,
        mut predicate: F,
    ) -> EngineResult<Vec<Object>>
    where
        F: FnMut(&Value) -> Option<bool>,
    {
        // Streamed in bounded chunks: peak memory is one chunk plus the
        // matches, not a merged copy of the whole type's key range.
        let cap = limit.unwrap_or(usize::MAX);
        let mut out = Vec::new();
        if cap == 0 {
            return Ok(out);
        }
        self.for_each_raw_object(type_name, snapshot, |object_id, data| {
            let pass = extract_field(data, field_name)
                .as_ref()
                .and_then(&mut predicate)
                .unwrap_or(false);
            if pass {
                out.push(self.decode_object(type_name, object_id, data));
            }
            Ok::<_, EngineError>(out.len() < cap)
        })?;
        Ok(out)
    }
}
