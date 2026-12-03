//! Keys of the persisted schema catalog (`c:`) and its migration and
//! index-build bookkeeping rows.

use bytes::{BufMut, Bytes, BytesMut};

use super::*;

impl KeyBuilder {
    // -------------------------------------------------------------------
    // Persisted schema catalog keys. Subtype is a single ASCII byte to
    // keep the keyspace tight; per-entry fields use `\x00` as the inner
    // separator since the schema validator rejects `\x00` and `:` in
    // identifier names. See `rhypedb-engine/src/catalog.rs`.
    // -------------------------------------------------------------------

    /// Catalog format-version sentinel: `c:F:` → 8-byte u64 BE.
    /// Read first on every open before any other catalog decode; a
    /// future-version binary refuses an unknown format cleanly.
    pub fn catalog_format() -> Bytes {
        let mut buf = BytesMut::with_capacity(3);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'F');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Catalog initialized marker: `c:I:` → 10-byte marker value
    /// (record header + unix-millis). Presence indicates the catalog is
    /// whole; absence (with other `c:` rows present) signals a torn write.
    pub fn catalog_initialized() -> Bytes {
        let mut buf = BytesMut::with_capacity(3);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'I');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Catalog metadata header: `c:M:` → TLV body (reserved for future
    /// per-deploy state and capability bits; phase 1 leaves this absent).
    pub fn catalog_metadata() -> Bytes {
        let mut buf = BytesMut::with_capacity(3);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'M');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Schema digest: `c:D:` → 32 bytes SHA-256 over canonical schema
    /// shape. Drives the fast-path reconcile skip on unchanged schemas.
    pub fn catalog_digest() -> Bytes {
        let mut buf = BytesMut::with_capacity(3);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'D');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Type catalog entry: `c:T:<type_name>` → encoded `IdEntry`.
    pub fn catalog_type(type_name: &str) -> Bytes {
        debug_assert!(
            !type_name.as_bytes().contains(&0) && !type_name.as_bytes().contains(&SEPARATOR),
            "type name must not contain NUL or ':'"
        );
        let mut buf = BytesMut::with_capacity(3 + type_name.len());
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'T');
        buf.put_u8(SEPARATOR);
        buf.put_slice(type_name.as_bytes());
        buf.freeze()
    }

    /// Field catalog entry: `c:E:<type>\x00<field>` → encoded `IdEntry`.
    /// `E` is for "fiEld" — `F` is taken by the format-version sentinel.
    pub fn catalog_field(type_name: &str, field_name: &str) -> Bytes {
        debug_assert!(
            !type_name.as_bytes().contains(&0) && !type_name.as_bytes().contains(&SEPARATOR),
            "type name must not contain NUL or ':'"
        );
        debug_assert!(
            !field_name.as_bytes().contains(&0) && !field_name.as_bytes().contains(&SEPARATOR),
            "field name must not contain NUL or ':'"
        );
        let mut buf = BytesMut::with_capacity(4 + type_name.len() + field_name.len());
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'E');
        buf.put_u8(SEPARATOR);
        buf.put_slice(type_name.as_bytes());
        buf.put_u8(0);
        buf.put_slice(field_name.as_bytes());
        buf.freeze()
    }

    /// Relation catalog entry: `c:R:<type>\x00<field>` → encoded `IdEntry`.
    pub fn catalog_rel(type_name: &str, field_name: &str) -> Bytes {
        debug_assert!(
            !type_name.as_bytes().contains(&0) && !type_name.as_bytes().contains(&SEPARATOR),
            "type name must not contain NUL or ':'"
        );
        debug_assert!(
            !field_name.as_bytes().contains(&0) && !field_name.as_bytes().contains(&SEPARATOR),
            "field name must not contain NUL or ':'"
        );
        let mut buf = BytesMut::with_capacity(4 + type_name.len() + field_name.len());
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'R');
        buf.put_u8(SEPARATOR);
        buf.put_slice(type_name.as_bytes());
        buf.put_u8(0);
        buf.put_slice(field_name.as_bytes());
        buf.freeze()
    }

    /// Next-type-id counter: `c:N:T` → encoded counter value.
    pub fn catalog_next_type() -> Bytes {
        let mut buf = BytesMut::with_capacity(5);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'N');
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'T');
        buf.freeze()
    }

    /// Next-field-id counter: `c:N:E`.
    pub fn catalog_next_field() -> Bytes {
        let mut buf = BytesMut::with_capacity(5);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'N');
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'E');
        buf.freeze()
    }

    /// Next-relation-id counter: `c:N:R`.
    pub fn catalog_next_rel() -> Bytes {
        let mut buf = BytesMut::with_capacity(5);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'N');
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'R');
        buf.freeze()
    }

    /// Scan prefix for all type catalog entries: `c:T:`.
    pub fn catalog_prefix_type() -> Bytes {
        let mut buf = BytesMut::with_capacity(3);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'T');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Scan prefix for all field catalog entries: `c:E:`.
    pub fn catalog_prefix_field() -> Bytes {
        let mut buf = BytesMut::with_capacity(3);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'E');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Scan prefix for all relation catalog entries: `c:R:`.
    pub fn catalog_prefix_rel() -> Bytes {
        let mut buf = BytesMut::with_capacity(3);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'R');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Scan prefix for the entire catalog keyspace: `c:`. Used by the
    /// torn-write recovery path to clear partial state before re-running
    /// deterministic backfill, and by debug dumps.
    pub fn catalog_prefix_all() -> Bytes {
        let mut buf = BytesMut::with_capacity(2);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Current applied migration count: `c:V:` → 8-byte u64 BE.
    /// Used by the migration-log driver (card 5/5): the next migration
    /// to apply is at ordinal `current_version`. Absent before any
    /// migration has been recorded; treated as 0 in that case.
    pub fn catalog_migration_version() -> Bytes {
        let mut buf = BytesMut::with_capacity(3);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'V');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Migration log entry for ordinal `n` (0-indexed):
    /// `c:G:<u64 BE ordinal>` → migration record value (utf8 name +
    /// u64 BE applied_at_unix_ms; framing documented in
    /// `rhypedb-engine/src/catalog.rs`).
    pub fn catalog_migration_log(ordinal: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(3 + 8);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'G');
        buf.put_u8(SEPARATOR);
        buf.put_u64(ordinal);
        buf.freeze()
    }

    /// Scan prefix for all migration log entries: `c:G:`.
    pub fn catalog_migration_log_prefix() -> Bytes {
        let mut buf = BytesMut::with_capacity(3);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'G');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Next-migration-id counter: `c:N:M` (parallel to `c:N:T/E/R`).
    /// Hands out monotonic `plan_id`s for chunked field-type migrations
    /// (shadow-field card 1/5). Absent before any migration is created
    /// (treated as 0 then) and self-healed at allocation time against the
    /// highest `c:P:` plan id, so a torn counter bump cannot reissue a
    /// live id. Distinct from the `c:M:` metadata header (3rd byte differs).
    pub fn catalog_next_migration() -> Bytes {
        let mut buf = BytesMut::with_capacity(5);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'N');
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'M');
        buf.freeze()
    }

    /// Migration plan record: `c:P:<u64 BE plan_id>` → encoded
    /// `MigrationPlan` (record header + TLV body; framing documented in
    /// `rhypedb-engine/src/catalog.rs`). One row per chunked field-type
    /// migration; survives restart to drive auto-resume.
    pub fn catalog_migration_plan(plan_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(4 + 8);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'P');
        buf.put_u8(SEPARATOR);
        buf.put_u64(plan_id);
        buf.freeze()
    }

    /// Scan prefix for all migration plan records: `c:P:`. Used by
    /// auto-resume, the migration-id self-heal, and the recovery-clear
    /// exemption (these rows must NOT be wiped by torn-write recovery).
    pub fn catalog_migration_plan_prefix() -> Bytes {
        let mut buf = BytesMut::with_capacity(4);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'P');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Per-partition migration cursor: `c:S:<u64 BE plan_id><u8 partition_idx>`
    /// (shadow-field card 3/5). Each parallel backfill worker advances ONLY its
    /// own partition's cursor, so workers never write the shared `c:P:` plan
    /// record on the hot path (which would WriteConflict every chunk). Like
    /// `c:P:`, these rows are NOT schema-derived and MUST be exempted from the
    /// torn-write recovery clear. Third byte `S` is distinct from every other
    /// `c:` subkey (P/T/E/R/F/I/M/D/N).
    pub fn catalog_partition_cursor(plan_id: u64, partition_idx: u8) -> Bytes {
        let mut buf = BytesMut::with_capacity(4 + 8 + 1);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'S');
        buf.put_u8(SEPARATOR);
        buf.put_u64(plan_id);
        buf.put_u8(partition_idx);
        buf.freeze()
    }

    /// Scan prefix for all partition cursors of ONE plan:
    /// `c:S:<u64 BE plan_id>`. Used to load a plan's partition state on resume
    /// and to delete them on a terminal cutover/cancel.
    pub fn catalog_partition_cursor_plan_prefix(plan_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(4 + 8);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'S');
        buf.put_u8(SEPARATOR);
        buf.put_u64(plan_id);
        buf.freeze()
    }

    /// Broad scan prefix for EVERY partition cursor: `c:S:`. Used only by the
    /// torn-write recovery clear to exempt this keyspace (see
    /// `catalog_migration_plan_prefix`).
    pub fn catalog_partition_cursor_prefix() -> Bytes {
        let mut buf = BytesMut::with_capacity(4);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'S');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Full-text index build marker: `c:X:<u64 BE type_id><u64 BE field_id>`.
    /// Records the field's live index generation, analyzer/positions identity,
    /// build state and resume cursor (see `rhypedb_engine::fulltext::build`).
    /// Like `c:P:`/`c:S:`/`c:Q:`, NOT schema-derived → MUST be exempted from
    /// the torn-write recovery clear. Third byte `X` is distinct from every
    /// other `c:` subkey.
    pub fn catalog_fulltext_marker(type_id: u64, field_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(4 + 8 + 8);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'X');
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u64(field_id);
        buf.freeze()
    }

    /// Cover-peer soundness marker: `c:C:` → 4-byte u32 BE format version.
    /// Present once every reverse-edge cover's to-one peer ids are known to
    /// match the edge index — from creation for a store written only by a
    /// rhypedb that keeps them in step, or after `rewrite_covers` repaired an
    /// older one. Readers trust a cover's peer ids only while it is present.
    /// NOT schema-derived → exempted from the torn-write recovery clear.
    pub fn catalog_cover_peers() -> Bytes {
        let mut buf = BytesMut::with_capacity(4);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'C');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Broad scan prefix for EVERY full-text build marker: `c:X:`.
    pub fn catalog_fulltext_marker_prefix() -> Bytes {
        let mut buf = BytesMut::with_capacity(4);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'X');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// `(type_id, field_id)` of a `catalog_fulltext_marker` key.
    pub fn catalog_fulltext_marker_ids(key: &[u8]) -> Option<(u64, u64)> {
        if key.len() != 4 + 8 + 8 {
            return None;
        }
        let t: [u8; 8] = key[4..12].try_into().ok()?;
        let f: [u8; 8] = key[12..20].try_into().ok()?;
        Some((u64::from_be_bytes(t), u64::from_be_bytes(f)))
    }

    /// The index generation carried by a `fulltext_posting` / `fulltext_doc`
    /// key (bytes 20..24 of the common head).
    pub fn fulltext_generation(key: &[u8]) -> Option<u32> {
        if key.len() < FULLTEXT_PREFIX_LEN {
            return None;
        }
        let g: [u8; 4] = key[20..24].try_into().ok()?;
        Some(u32::from_be_bytes(g))
    }

    /// Quarantine sidecar row: `c:Q:<u64 BE plan_id><u64 BE object_id>`
    /// (shadow-field card 4/5). Records a row whose converter failed under the
    /// Quarantine policy so the operator can triage + retry. Like `c:P:`/`c:S:`,
    /// NOT schema-derived → MUST be exempted from the torn-write recovery clear.
    /// Third byte `Q` is distinct from every other `c:` subkey.
    pub fn catalog_quarantine(plan_id: u64, object_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(4 + 8 + 8);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'Q');
        buf.put_u8(SEPARATOR);
        buf.put_u64(plan_id);
        buf.put_u64(object_id);
        buf.freeze()
    }

    /// Scan prefix for all quarantine rows of ONE plan: `c:Q:<u64 BE plan_id>`.
    /// Used by `list_quarantined` / the cutover gate / `clear_quarantine`.
    pub fn catalog_quarantine_plan_prefix(plan_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(4 + 8);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'Q');
        buf.put_u8(SEPARATOR);
        buf.put_u64(plan_id);
        buf.freeze()
    }

    /// Broad scan prefix for EVERY quarantine row: `c:Q:`. Used only by the
    /// torn-write recovery clear to exempt this keyspace.
    pub fn catalog_quarantine_prefix() -> Bytes {
        let mut buf = BytesMut::with_capacity(4);
        buf.put_u8(KeyPrefix::Catalog as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u8(b'Q');
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }
}
