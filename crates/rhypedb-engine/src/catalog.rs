//! Persisted schema catalog. See card 1/5.
//!
//! ## What this module solves
//!
//! Before this catalog existed, type/field/relation numeric IDs were assigned
//! at [`Database::open`] time by sorting `schema.types.keys()` alphabetically
//! and walking a single global counter. The IDs were baked into every storage
//! key (`o:<type_id>:<obj_id>`, `r:<obj_id>:<rel_id>:…`, index keys) but
//! never persisted. Any edit to the schema — adding a type, renaming a
//! field, dropping a relation — caused the sort order to shift, every ID
//! to renumber, and every existing object to silently decode as garbage.
//!
//! ## Keyspace
//!
//! All catalog rows live under [`KeyPrefix::Catalog`] (`b'c'`). The
//! subtype tag is a single ASCII byte followed by `:`; entry payloads
//! use `\x00` as the inner separator (NUL is rejected by the schema
//! validator, so it never collides with a real identifier).
//!
//! ```text
//! c:F:                              format-version sentinel
//! c:I:                              initialized marker (presence = catalog is whole)
//! c:M:                              metadata header (reserved for phases 2+)
//! c:D:                              schema digest (drives reconcile fast-path)
//!
//! c:T:<type>                        type id-entry
//! c:E:<type>\x00<field>             field id-entry
//! c:R:<type>\x00<field>             relation id-entry
//!
//! c:N:T  c:N:E  c:N:R               next-id counters
//! ```
//!
//! ## Value envelope
//!
//! Every catalog value carries a 2-byte prefix: byte 0 is the
//! record-format version (current = 0x01), byte 1 is a value-kind
//! discriminant (0x01 id-entry, 0x02 counter, 0x03 marker). Id-entry
//! bodies are TLV (tag, u16 BE len, value) so future cards can add
//! tombstone status / aliases / per-row metadata without a format
//! break. Decoders preserve unknown TLV tags so a future-binary's row
//! survives a phase-1 reopen-and-rewrite cycle byte-for-byte.
//!
//! Phase-1 TLV tags written and required for id-entries:
//!
//! | Tag  | Name          | Required | Notes                                                       |
//! |------|---------------|----------|-------------------------------------------------------------|
//! | 0x01 | `id`          | always   | u64 BE                                                      |
//! | 0x02 | `assigned_at` | always   | unix millis when first persisted                            |
//! | 0x03 | `assigned_by` | always   | 0 = backfill, 1 = fresh additive                            |
//! | 0x04 | `kind`        | for `E`/`R` only | discriminant per [`kind_byte`] — closes scalar↔relation flip |
//!
//! Reserved tags (decoder must preserve verbatim on rewrite): 0x10-0x1F
//! tombstones (card 2/5), 0x20-0x2F aliases (card 3/5), 0x30-0x3F type
//! details (card 4/5), 0xF0-0xFF experimental.
//!
//! ## Layout
//!
//! - `format`: the on-disk constants (format versions, value kinds, TLV
//!   tags) and [`kind_byte`].
//! - `model`: [`IdEntry`] and the in-memory [`Catalog`].
//! - `open`: [`load_or_initialize`], the deterministic backfill and loading
//!   an initialized catalog; `reconcile`: the schema diff and the schema
//!   digest.
//! - `codec`: id-entry, counter, marker and history-chain encoding;
//!   `plan_codec`: the migration-plan record and partition cursors.
//! - `migration_types`: the verbs, reports, statuses and [`MigrationPlan`].
//! - `rename` applies a plan of rename verbs, one per module in
//!   `rename_type`, `rename_field` and `rename_relation`; `type_change` is
//!   the offline field-type change.
//! - `migration_log`: named user migrations ([`Migration`]) and their log.
//! - `plans`, `migration_worker`, `parallel_backfill` and `quarantine`: the
//!   online field-type migration's plan lifecycle, chunked and partitioned
//!   backfill, and quarantine sidecar.
//! - `helpers`: kind-byte mappings and small shared helpers.

use parking_lot::Mutex;

/// Process-wide mutex serialising catalog open/reconcile operations.
///
/// The storage layer's `put_batch` makes writes visible to other
/// transactions at memtable-write time, before `commit` runs its
/// write-write conflict check. That means two concurrent reconcile
/// commits — even ones the conflict detector eventually rejects —
/// both leave their writes in the memtable, producing duplicate IDs
/// in the catalog. Until the storage layer adopts true rollback-on-
/// conflict, we serialise catalog work here.
///
/// Cost is negligible: catalog work happens once per `Database::open`,
/// and the lock is uncontended in single-Database deployments (the
/// overwhelming common case). The lock does NOT protect cross-process
/// races — the storage layer doesn't lock the data directory, so
/// multi-process opens of the same dir are already racy regardless.
static CATALOG_INIT_LOCK: Mutex<()> = Mutex::new(());

mod format;
mod model;
mod open;
mod migration_types;
mod rename;
mod rename_type;
mod rename_field;
mod rename_relation;
mod type_change;
mod migration_log;
mod reconcile;
mod codec;
mod plan_codec;
mod quarantine;
mod plans;
mod migration_worker;
mod parallel_backfill;
mod helpers;


pub use migration_types::{
    ErrorPolicy, FieldTypeChangePair, MigrationPhase, MigrationReport, MigrationStatus, RenamePair,
};
pub use migration_log::{AppliedMigration, Migration, MigrationContext, MigrationLogReport};

pub(crate) use format::{DEFAULT_MIGRATION_CHUNK_SIZE, MAX_PARALLEL_DEGREE};
pub(crate) use open::load_or_initialize;
pub(crate) use migration_types::{
    FieldTypeChangeVerb, MigrationPlan, RegisteredConverter, RenameVerb,
};
pub(crate) use rename::apply_migration_with_cover;
pub(crate) use type_change::{FieldCoverMaintainer, apply_field_type_change};
pub(crate) use migration_log::run_migrations;
pub(crate) use plan_codec::decode_partition_cursor;
pub(crate) use quarantine::{
    clear_quarantine, cutover_quarantine_gate, decode_quarantine_record, retry_quarantined,
};
pub(crate) use plans::{
    create_migration_plan, finalize_migration_cancelled, load_migration_plan, migration_plan_record,
    park_migration_failed_keep_cursors, park_migration_failed_rewind, partition_range,
    scan_migration_plans, set_plan_phase_rolling_back,
};
pub(crate) use migration_worker::{
    PartitionDriveOutcome, migration_control, run_migration_chunks, run_migration_partition,
};
pub(crate) use parallel_backfill::{
    BackfillDisposition, finalize_dry_run, finalize_migration_cutover, read_partition_progress,
    run_parallel_backfill,
};
pub(crate) use helpers::{
    kind_name_public, now_unix_millis, scalar_type_from_kind, schema_kind_byte_public,
    value_to_kind_byte_public,
};

use format::{
    ASSIGNED_BY_BACKFILL, ASSIGNED_BY_FRESH, CATALOG_FORMAT_CURRENT, CATALOG_FORMAT_V1,
    CATALOG_FORMAT_V2, CATALOG_FORMAT_V3, CATALOG_FORMAT_V4, CATALOG_FORMAT_V5, COMMIT_RETRY_BUDGET,
    DEFAULT_QUARANTINE_CAP, KIND_COUNTER, KIND_ID_ENTRY, KIND_MARKER, KIND_MIGRATION_PLAN,
    KIND_PARTITION_CURSOR, KIND_QUARANTINE, MAX_RENAME_HISTORY, MAX_TYPE_CHANGE_HISTORY,
    MP_ERROR_POLICY_QUARANTINE, MP_ERROR_POLICY_SKIP_AND_LOG, MP_ERROR_POLICY_STOP,
    MP_PHASE_CONVERTING, MP_PHASE_CUTTING_OVER, MP_PHASE_ROLLING_BACK, MP_STATUS_AWAITING_CONVERTER,
    MP_STATUS_CANCELLED, MP_STATUS_COMPLETED, MP_STATUS_DRY_RUN_COMPLETED, MP_STATUS_FAILED,
    MP_STATUS_PENDING, MP_STATUS_RUNNING, REASON_CASCADE_PARENT_RETIRED, REASON_EXPLICIT_SHRINK,
    RECORD_FORMAT_V1, STATUS_LIVE, STATUS_TOMBSTONED, TLV_ASSIGNED_AT, TLV_ASSIGNED_BY, TLV_ID,
    TLV_KIND, TLV_LAST_RENAMED_AT_MS, TLV_LAST_TYPE_CHANGE_AT_MS, TLV_MP_CHUNK_SIZE,
    TLV_MP_CONVERTER_NAME, TLV_MP_CONVERTER_VERSION, TLV_MP_CREATED_AT_MS, TLV_MP_CURSOR,
    TLV_MP_CUTOVER_CURSOR, TLV_MP_DRY_RUN, TLV_MP_ERROR_COUNT, TLV_MP_ERROR_POLICY, TLV_MP_FIELD_ID,
    TLV_MP_FIELD_NAME, TLV_MP_ID_UPPER_BOUND, TLV_MP_OBJECTS_CONVERTED, TLV_MP_PARALLEL_DEGREE,
    TLV_MP_PHASE, TLV_MP_QUARANTINE_CAP, TLV_MP_SRC_KIND, TLV_MP_STATUS, TLV_MP_TARGET_KIND,
    TLV_MP_TYPE_NAME, TLV_PREVIOUS_NAMES, TLV_RETIRED_AT_MS, TLV_RETIRED_REASON, TLV_STATUS,
    TLV_TYPE_CHANGE_HISTORY, kind_byte,
};
use model::{Catalog, IdEntry, RenameRecord, RetireReason, TombstoneStatus, TypeChangeRecord};
use open::load_existing;
use migration_types::FieldRenamePair;
#[cfg(test)]
use rename::apply_migration;
use rename::WriteOverlay;
use rename_type::apply_type_rename_verb;
use rename_field::apply_field_rename_verb;
use rename_relation::apply_relation_rename_verb;
use type_change::{stage_epoch_bump, validate_field_type_change, value_to_kind_byte};
use reconcile::{compute_schema_digest, reconcile_into_txn};
use codec::{
    decode_counter, decode_format_version, decode_id_entry, encode_counter, encode_format_version,
    encode_id_entry, encode_marker, write_tlv,
};
#[cfg(test)]
use codec::{decode_rename_chain, decode_type_change_chain};
use plan_codec::{
    PartitionCursor, decode_migration_plan, encode_migration_plan, encode_partition_cursor,
    read_migration_counter,
};
#[cfg(test)]
use plan_codec::PARTITION_CURSOR_LEN;
#[cfg(test)]
use quarantine::MAX_QUARANTINE_ERROR_MSG;
use quarantine::{encode_quarantine_record, is_policy_governed_error, single_field_value_blob};
#[cfg(test)]
use plans::next_migration_id;
use plans::{active_plan_for_type, require_migration_plan, resumable_plan_for_kind_change};
use migration_worker::{convert_row_for_backfill, object_id_from_key};
use helpers::{
    check_identifier, checked_bump, debug_key, kind_name, schema_kind_byte, split_qualified,
};

// =====================================================================
// TESTS
// =====================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{CatalogError, EngineError};
    use bytes::Bytes;
    use rhypedb_storage::key::KeyBuilder;
    use rhypedb_schema::{
        Directive, FieldDef, FieldType, RelationType, ScalarType, Schema, TypeDef,
    };
    use rhypedb_storage::lsm::{LsmConfig, LsmTree};
    use std::collections::HashMap;
    use tempfile::TempDir;

    // -----------------------------------------------------------------
    // Builders
    // -----------------------------------------------------------------

    fn schema_with(types: Vec<(&str, Vec<FieldDef>)>) -> Schema {
        let mut t = HashMap::new();
        for (name, fields) in types {
            t.insert(
                name.to_string(),
                TypeDef {
                    name: name.to_string(),
                    fields,
                    indexes: Vec::new(),
                },
            );
        }
        Schema { types: t }
    }

    fn scalar(name: &str, st: ScalarType) -> FieldDef {
        FieldDef {
            name: name.into(),
            field_type: FieldType::Scalar(st),
            directives: vec![],
        }
    }
    fn scalar_indexed(name: &str, st: ScalarType) -> FieldDef {
        FieldDef {
            name: name.into(),
            field_type: FieldType::Scalar(st),
            directives: vec![Directive::Indexed],
        }
    }
    fn relation(name: &str, target: &str, is_many: bool) -> FieldDef {
        FieldDef {
            name: name.into(),
            field_type: FieldType::Relation(RelationType {
                target_type: target.into(),
                is_many,
                edge_fields: vec![],
            }),
            directives: vec![],
        }
    }

    fn scalar_fulltext(name: &str, positions: bool) -> FieldDef {
        FieldDef {
            name: name.into(),
            field_type: FieldType::Scalar(ScalarType::String),
            directives: vec![Directive::Fulltext(rhypedb_schema::FulltextDef {
                analyzer: "simple".into(),
                positions,
            })],
        }
    }

    fn scalar_unique(name: &str, st: ScalarType) -> FieldDef {
        FieldDef {
            name: name.into(),
            field_type: FieldType::Scalar(st),
            directives: vec![Directive::Unique],
        }
    }

    fn vector_vectorize(name: &str, dimensions: u32, source: &str) -> FieldDef {
        FieldDef {
            name: name.into(),
            field_type: FieldType::Vector(rhypedb_schema::VectorType { dimensions }),
            directives: vec![Directive::Vectorize(rhypedb_schema::VectorizeDef {
                source_field: source.into(),
                model: "test-model".into(),
            })],
        }
    }

    fn open_lsm(dir: &TempDir) -> std::sync::Arc<LsmTree> {
        let config = LsmConfig::new(dir.path());
        LsmTree::open(config).unwrap()
    }

    // -----------------------------------------------------------------
    // 9.1 Encoding unit tests
    // -----------------------------------------------------------------

    #[test]
    fn encode_decode_id_entry_roundtrip() {
        let entry = IdEntry::fresh(42, kind_byte::SCALAR_I64, 1_700_000_000_000);
        let bytes = encode_id_entry(&entry);
        let back = decode_id_entry("c:T:X", &bytes).unwrap();
        assert_eq!(back, entry);
    }

    #[test]
    fn encode_decode_id_entry_preserves_unknown_tlvs() {
        let mut entry = IdEntry::fresh(7, kind_byte::SCALAR_STRING, 100);
        // Tag 0xF7 is in the experimental range; 0x16 is reserved in
        // the tombstone range for a future free-form retire-note. Both
        // must round-trip verbatim through a current binary.
        entry.unknown_tlvs = vec![
            (0xF7, Bytes::from_static(b"future")),
            (0x16, Bytes::from_static(b"note")),
        ];
        let first = encode_id_entry(&entry);
        let back = decode_id_entry("c:T:X", &first).unwrap();
        assert_eq!(back, entry);
        // Round-trip-future-tag: a current binary must rewrite byte-for-byte.
        let second = encode_id_entry(&back);
        assert_eq!(first, second);
    }

    #[test]
    fn decode_id_entry_rejects_unknown_record_format() {
        let mut bytes = vec![0x99, KIND_ID_ENTRY, 0, 0];
        bytes.extend_from_slice(&encode_id_entry(&IdEntry::fresh(1, 0, 0))[4..]);
        let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::UnsupportedRecordFormat { got: 0x99, .. })
        ));
    }

    #[test]
    fn decode_id_entry_rejects_unknown_value_kind() {
        let bytes = [RECORD_FORMAT_V1, 0x77, 0, 0];
        let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::UnknownValueKind { tag: 0x77, .. })
        ));
    }

    #[test]
    fn decode_id_entry_rejects_wrong_value_kind() {
        let counter = encode_counter(42);
        let err = decode_id_entry("c:T:X", &counter).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::WrongValueKind {
                expected: "IdEntry",
                ..
            })
        ));
    }

    #[test]
    fn decode_id_entry_rejects_truncated_body() {
        let mut bytes = encode_id_entry(&IdEntry::fresh(1, 0, 0)).to_vec();
        bytes.truncate(bytes.len() - 1);
        let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::Truncated { .. })
        ));
    }

    #[test]
    fn decode_id_entry_rejects_duplicate_tlv() {
        // Manually build a body with TLV_ID twice.
        let mut body: Vec<u8> = Vec::new();
        write_tlv(&mut body, TLV_ID, &1u64.to_be_bytes());
        write_tlv(&mut body, TLV_ID, &2u64.to_be_bytes());
        write_tlv(&mut body, TLV_ASSIGNED_AT, &0u64.to_be_bytes());
        write_tlv(&mut body, TLV_ASSIGNED_BY, &[0]);
        write_tlv(&mut body, TLV_KIND, &[0]);
        let mut bytes: Vec<u8> = vec![RECORD_FORMAT_V1, KIND_ID_ENTRY];
        bytes.extend_from_slice(&(body.len() as u16).to_be_bytes());
        bytes.extend_from_slice(&body);
        let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::DuplicateTlv { tag: TLV_ID, .. })
        ));
    }

    #[test]
    fn decode_id_entry_rejects_missing_required_tlv_id() {
        let mut body: Vec<u8> = Vec::new();
        write_tlv(&mut body, TLV_ASSIGNED_AT, &0u64.to_be_bytes());
        write_tlv(&mut body, TLV_ASSIGNED_BY, &[0]);
        write_tlv(&mut body, TLV_KIND, &[0]);
        let mut bytes: Vec<u8> = vec![RECORD_FORMAT_V1, KIND_ID_ENTRY];
        bytes.extend_from_slice(&(body.len() as u16).to_be_bytes());
        bytes.extend_from_slice(&body);
        let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::MissingRequiredTlv { tag: TLV_ID, .. })
        ));
    }

    #[test]
    fn encode_decode_counter_roundtrip() {
        for v in [0u64, 1, u64::MAX / 2, u64::MAX] {
            let bytes = encode_counter(v);
            let back = decode_counter("c:N:T", &bytes).unwrap();
            assert_eq!(back, v);
        }
    }

    #[test]
    fn decode_counter_rejects_truncated() {
        let err = decode_counter("c:N:T", &[1, 2, 3, 4]).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::Truncated { .. })
        ));
    }

    // --- Shadow-field migration plan codec (card 1/5) ---

    fn sample_plan() -> MigrationPlan {
        MigrationPlan {
            plan_id: 7,
            type_name: "User".to_string(),
            field_name: "age".to_string(),
            field_id: 42,
            src_kind: 0x04,
            target_kind: 0x05,
            status: MigrationStatus::Running,
            cursor: 1000,
            chunk_size: DEFAULT_MIGRATION_CHUNK_SIZE,
            created_at_ms: 1_700_000_000_000,
            converter_name: "widen_i32_to_i64".to_string(),
            converter_version: 1,
            objects_converted: 999,
            phase: MigrationPhase::Converting,
            cutover_cursor: 0,
            parallel_degree: None,
            id_upper_bound: 0,
            error_policy: ErrorPolicy::Stop,
            dry_run: false,
            error_count: 0,
            quarantine_cap: DEFAULT_QUARANTINE_CAP,
            unknown_tlvs: Vec::new(),
        }
    }

    /// Hand-rolled encoder so a test can plant a chosen raw status byte
    /// without searching the encoded bytes.
    fn encode_plan_with_raw_status(status_byte: u8) -> Vec<u8> {
        let mut body = Vec::new();
        write_tlv(&mut body, TLV_MP_TYPE_NAME, b"User");
        write_tlv(&mut body, TLV_MP_FIELD_NAME, b"age");
        write_tlv(&mut body, TLV_MP_FIELD_ID, &42u64.to_be_bytes());
        write_tlv(&mut body, TLV_MP_SRC_KIND, &[0x04]);
        write_tlv(&mut body, TLV_MP_TARGET_KIND, &[0x05]);
        write_tlv(&mut body, TLV_MP_STATUS, &[status_byte]);
        write_tlv(&mut body, TLV_MP_CURSOR, &0u64.to_be_bytes());
        write_tlv(&mut body, TLV_MP_CHUNK_SIZE, &1024u64.to_be_bytes());
        write_tlv(&mut body, TLV_MP_CREATED_AT_MS, &0u64.to_be_bytes());
        write_tlv(&mut body, TLV_MP_CONVERTER_NAME, b"c");
        write_tlv(&mut body, TLV_MP_CONVERTER_VERSION, &1u32.to_be_bytes());
        write_tlv(&mut body, TLV_MP_OBJECTS_CONVERTED, &0u64.to_be_bytes());
        let mut out = vec![RECORD_FORMAT_V1, KIND_MIGRATION_PLAN];
        out.extend_from_slice(&(body.len() as u16).to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn migration_plan_roundtrip() {
        let p = sample_plan();
        let bytes = encode_migration_plan(&p);
        let back = decode_migration_plan(p.plan_id, "c:P:7", &bytes).unwrap();
        assert_eq!(p, back);
    }

    #[test]
    fn migration_plan_roundtrip_parallel() {
        // Card 3: a parallel plan carries parallel_degree + id_upper_bound.
        let mut p = sample_plan();
        p.parallel_degree = Some(8);
        p.id_upper_bound = 1_000_000;
        p.cursor = 0; // parallel plans leave the legacy cursor at 0
        let bytes = encode_migration_plan(&p);
        let back = decode_migration_plan(p.plan_id, "c:P:7", &bytes).unwrap();
        assert_eq!(p, back);
        assert_eq!(back.parallel_degree, Some(8));
        assert_eq!(back.id_upper_bound, 1_000_000);
    }

    #[test]
    fn legacy_plan_decodes_as_non_parallel() {
        // A card-1/2 row (sample_plan has no parallel tags) decodes to None/0.
        let back = decode_migration_plan(7, "c:P:7", &encode_migration_plan(&sample_plan())).unwrap();
        assert_eq!(back.parallel_degree, None);
        assert_eq!(back.id_upper_bound, 0);
    }

    #[test]
    fn migration_plan_roundtrip_card4_fields() {
        // Card 4: non-default error_policy / dry_run / error_count / cap round-trip.
        let mut p = sample_plan();
        p.error_policy = ErrorPolicy::Quarantine;
        p.dry_run = true;
        p.error_count = 1234;
        p.quarantine_cap = 50_000;
        p.status = MigrationStatus::DryRunCompleted;
        let back = decode_migration_plan(p.plan_id, "c:P:7", &encode_migration_plan(&p)).unwrap();
        assert_eq!(p, back);
        assert_eq!(back.error_policy, ErrorPolicy::Quarantine);
        assert!(back.dry_run);
        assert_eq!(back.error_count, 1234);
        assert_eq!(back.quarantine_cap, 50_000);
        assert_eq!(back.status, MigrationStatus::DryRunCompleted);
    }

    #[test]
    fn card1_plan_decodes_card4_defaults() {
        // A pre-card-4 row (the hand-rolled encoder writes no 0x24-0x27 tags)
        // decodes to Stop / not-dry-run / 0 errors / the default cap.
        let raw = encode_plan_with_raw_status(MP_STATUS_RUNNING);
        let back = decode_migration_plan(7, "c:P:7", &raw).unwrap();
        assert_eq!(back.error_policy, ErrorPolicy::Stop);
        assert!(!back.dry_run);
        assert_eq!(back.error_count, 0);
        assert_eq!(back.quarantine_cap, DEFAULT_QUARANTINE_CAP);
    }

    #[test]
    fn quarantine_record_roundtrip_and_truncates_long_msg() {
        let src = b"\x00\x01some-serialized-value";
        let rec = decode_quarantine_record(
            "c:Q:1#2",
            &encode_quarantine_record(src, 1_700_000_000_000, "converter blew up", "widen"),
        )
        .unwrap();
        assert_eq!(&rec.source_value[..], &src[..]);
        assert_eq!(rec.errored_at_ms, 1_700_000_000_000);
        assert_eq!(rec.error_msg, "converter blew up");
        assert_eq!(rec.attempted_converter_name, "widen");
        // A >1 KiB message is truncated (on a char boundary).
        let long = "x".repeat(5000);
        let rec2 = decode_quarantine_record(
            "c:Q:1#2",
            &encode_quarantine_record(b"v", 0, &long, "c"),
        )
        .unwrap();
        assert_eq!(rec2.error_msg.len(), MAX_QUARANTINE_ERROR_MSG);
    }

    #[test]
    fn decode_migration_plan_rejects_out_of_range_parallel_degree() {
        // Hand-plant a parallel_degree TLV (0x22) with an illegal value 0.
        let mut p = sample_plan();
        p.parallel_degree = Some(8);
        p.id_upper_bound = 10;
        let mut bytes = encode_migration_plan(&p).to_vec();
        // Find the 0x22 TLV in the body (after the 4-byte record header) and
        // overwrite its 1-byte payload with 0. Body starts at offset 4; each TLV
        // is [tag u8][len u16 BE][payload].
        let body = &mut bytes[4..];
        let mut i = 0;
        let mut patched = false;
        while i + 3 <= body.len() {
            let tag = body[i];
            let len = u16::from_be_bytes([body[i + 1], body[i + 2]]) as usize;
            if tag == TLV_MP_PARALLEL_DEGREE {
                body[i + 3] = 0; // illegal degree
                patched = true;
                break;
            }
            i += 3 + len;
        }
        assert!(patched, "parallel_degree TLV not found");
        assert!(decode_migration_plan(7, "c:P:7", &bytes).is_err());
    }

    #[test]
    fn partition_cursor_roundtrip_and_rejects_corruption() {
        let pc = PartitionCursor {
            cursor: 123456,
            objects_converted: 789,
            errors: 12,
            done: true,
        };
        let bytes = encode_partition_cursor(&pc);
        assert_eq!(bytes.len(), PARTITION_CURSOR_LEN);
        assert_eq!(decode_partition_cursor("c:S:1#0", &bytes).unwrap(), pc);

        // Wrong length, wrong kind, bad done byte all fail cleanly.
        assert!(decode_partition_cursor("x", &bytes[..bytes.len() - 1]).is_err());
        let mut bad_kind = bytes.to_vec();
        bad_kind[1] = 0xFF;
        assert!(decode_partition_cursor("x", &bad_kind).is_err());
        let mut bad_done = bytes.to_vec();
        bad_done[PARTITION_CURSOR_LEN - 1] = 2;
        assert!(decode_partition_cursor("x", &bad_done).is_err());
    }

    #[test]
    fn partition_range_covers_domain_exactly_once() {
        // For several (n, U), every id in [1, U) lands in exactly one partition.
        for &u in &[1u64, 2, 7, 100, 1000, 1001, 4096] {
            for &n in &[1u8, 2, 3, 4, 8, 16, 64] {
                let ranges: Vec<(u64, u64)> =
                    (0..n).map(|i| partition_range(n, u, i)).collect();
                // Disjoint + ascending, and within the domain.
                for w in ranges.windows(2) {
                    assert!(w[0].1 <= w[1].0, "overlap at n={n} u={u}: {ranges:?}");
                }
                for &(lo, hi) in &ranges {
                    assert!(lo <= hi && hi <= u.max(1), "bad range n={n} u={u}: ({lo},{hi})");
                }
                // Every id in [1, U) covered exactly once.
                for id in 1..u {
                    let hits = ranges.iter().filter(|&&(lo, hi)| id >= lo && id < hi).count();
                    assert_eq!(hits, 1, "id {id} hit {hits}× at n={n} u={u}: {ranges:?}");
                }
            }
        }
    }

    #[test]
    fn migration_plan_preserves_unknown_tlvs_byte_identical() {
        // Simulate a future-card row carrying a reserved tag (0x30, still in
        // the unallocated 0x22-0x3F range) that this binary doesn't understand.
        // It must survive a decode→encode cycle verbatim so a reopen-and-rewrite
        // doesn't mangle a newer row.
        let mut p = sample_plan();
        p.unknown_tlvs.push((0x30, Bytes::from_static(&[0xAB, 0xCD])));
        let bytes = encode_migration_plan(&p);
        let back = decode_migration_plan(p.plan_id, "c:P:7", &bytes).unwrap();
        assert_eq!(
            back.unknown_tlvs,
            vec![(0x30u8, Bytes::from_static(&[0xAB, 0xCD]))]
        );
        assert_eq!(encode_migration_plan(&back), bytes);
    }

    #[test]
    fn decode_migration_plan_rejects_wrong_value_kind() {
        let counter = encode_counter(5); // KIND_COUNTER, not a plan
        let err = decode_migration_plan(1, "c:P:1", &counter).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::WrongValueKind { .. })
        ));
    }

    #[test]
    fn decode_id_entry_rejects_migration_plan_kind() {
        // A stray plan row landing where an id-entry is expected must error,
        // not be silently misread.
        let bytes = encode_migration_plan(&sample_plan());
        let err = decode_id_entry("c:E:User\0age", &bytes).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::WrongValueKind {
                expected: "IdEntry",
                ..
            })
        ));
    }

    #[test]
    fn decode_migration_plan_rejects_unknown_status() {
        let bytes = encode_plan_with_raw_status(0x7F);
        let err = decode_migration_plan(7, "c:P:7", &bytes).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::UnknownMigrationStatus { status: 0x7F, .. })
        ));
        // Sanity: a valid status byte decodes.
        let ok = decode_migration_plan(7, "c:P:7", &encode_plan_with_raw_status(MP_STATUS_RUNNING));
        assert_eq!(ok.unwrap().status, MigrationStatus::Running);
    }

    #[test]
    fn decode_migration_plan_rejects_missing_required_tlv() {
        let mut body: Vec<u8> = Vec::new();
        write_tlv(&mut body, TLV_MP_TYPE_NAME, b"User"); // only one of many
        let mut out = vec![RECORD_FORMAT_V1, KIND_MIGRATION_PLAN];
        out.extend_from_slice(&(body.len() as u16).to_be_bytes());
        out.extend_from_slice(&body);
        let err = decode_migration_plan(1, "c:P:1", &out).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::MissingRequiredTlv { .. })
        ));
    }

    #[test]
    fn migration_status_byte_roundtrips_and_semantics() {
        for s in [
            MigrationStatus::Pending,
            MigrationStatus::Running,
            MigrationStatus::Completed,
            MigrationStatus::Cancelled,
            MigrationStatus::Failed,
            MigrationStatus::AwaitingConverter,
        ] {
            assert_eq!(MigrationStatus::from_byte(s.to_byte()), Some(s));
        }
        assert_eq!(MigrationStatus::from_byte(0x7F), None);
        // Quiesce released ONLY by Completed + Cancelled; Failed holds it.
        assert!(!MigrationStatus::Completed.quiesces());
        assert!(!MigrationStatus::Cancelled.quiesces());
        assert!(MigrationStatus::Failed.quiesces());
        assert!(MigrationStatus::AwaitingConverter.quiesces());
        assert!(MigrationStatus::Running.quiesces());
        // Terminal: Completed, Cancelled, Failed (no auto-resume).
        assert!(MigrationStatus::Failed.is_terminal());
        assert!(!MigrationStatus::AwaitingConverter.is_terminal());
        assert!(MigrationStatus::Running.is_drivable());
        assert!(MigrationStatus::Pending.is_drivable());
        assert!(!MigrationStatus::Failed.is_drivable());
    }

    #[test]
    fn next_migration_id_self_heals_against_max_plan() {
        let mut p1 = sample_plan();
        p1.plan_id = 1;
        let mut p5 = sample_plan();
        p5.plan_id = 5;
        // Counter behind the real max plan id (torn counter bump) → heal to max+1.
        assert_eq!(next_migration_id(2, &[p1.clone(), p5.clone()]), 6);
        // Counter ahead of all plans → counter+1.
        assert_eq!(next_migration_id(10, &[p1, p5]), 11);
        // Fresh DB: no plans, no counter.
        assert_eq!(next_migration_id(0, &[]), 1);
    }

    #[test]
    fn active_plan_for_type_matches_unsettled_any_field() {
        let plan = |id: u64, field: &str, status: MigrationStatus| {
            let mut p = sample_plan();
            p.plan_id = id;
            p.type_name = "User".into();
            p.field_name = field.into();
            p.status = status;
            p
        };
        // Unsettled blocks the TYPE regardless of field (the worker rewrites
        // the whole blob); settled (Completed / Cancelled) does not.
        assert_eq!(
            active_plan_for_type(&[plan(1, "age", MigrationStatus::Running)], "User"),
            Some(("User.age".into(), 1))
        );
        // A different field of the same type still blocks.
        assert_eq!(
            active_plan_for_type(&[plan(2, "score", MigrationStatus::AwaitingConverter)], "User"),
            Some(("User.score".into(), 2))
        );
        assert_eq!(
            active_plan_for_type(&[plan(3, "age", MigrationStatus::Completed)], "User"),
            None
        );
        assert_eq!(
            active_plan_for_type(&[plan(4, "age", MigrationStatus::Cancelled)], "User"),
            None
        );
        // Different type → no match.
        assert_eq!(
            active_plan_for_type(&[plan(5, "age", MigrationStatus::Running)], "Post"),
            None
        );
    }

    #[test]
    fn resumable_plan_for_kind_change_licenses_unsettled_matching_direction() {
        let plan = |id: u64, status: MigrationStatus, src: u8, target: u8| {
            let mut p = sample_plan();
            p.plan_id = id;
            p.type_name = "User".into();
            p.field_name = "age".into();
            p.status = status;
            p.src_kind = src;
            p.target_kind = target;
            p
        };
        use kind_byte::{SCALAR_F64, SCALAR_I64};
        // Any unsettled status (incl. Failed/AwaitingConverter) licenses the
        // exact src->target mismatch — otherwise a Failed plan bricks the type
        // (can't reopen with target schema).
        for st in [
            MigrationStatus::Running,
            MigrationStatus::Pending,
            MigrationStatus::Failed,
            MigrationStatus::AwaitingConverter,
        ] {
            assert_eq!(
                resumable_plan_for_kind_change(
                    &[plan(1, st, SCALAR_I64, SCALAR_F64)],
                    "User",
                    "age",
                    SCALAR_I64,
                    SCALAR_F64
                ),
                Some(1),
                "{st:?} should license its own kind change"
            );
        }
        // Settled plan does not license.
        assert_eq!(
            resumable_plan_for_kind_change(
                &[plan(2, MigrationStatus::Completed, SCALAR_I64, SCALAR_F64)],
                "User",
                "age",
                SCALAR_I64,
                SCALAR_F64
            ),
            None
        );
        // Direction mismatch does not license (guards against masking a real
        // accidental kind change).
        assert_eq!(
            resumable_plan_for_kind_change(
                &[plan(3, MigrationStatus::Running, SCALAR_I64, SCALAR_F64)],
                "User",
                "age",
                SCALAR_I64,
                kind_byte::SCALAR_U32
            ),
            None
        );
    }

    #[test]
    fn schema_digest_is_stable_across_runs() {
        let s = schema_with(vec![(
            "User",
            vec![
                scalar("name", ScalarType::String),
                scalar("age", ScalarType::I64),
            ],
        )]);
        let a = compute_schema_digest(&s);
        let b = compute_schema_digest(&s);
        assert_eq!(a, b);
    }

    #[test]
    fn schema_digest_changes_when_field_type_changes() {
        let int_schema = schema_with(vec![("User", vec![scalar("age", ScalarType::I64)])]);
        let str_schema = schema_with(vec![("User", vec![scalar("age", ScalarType::String)])]);
        assert_ne!(
            compute_schema_digest(&int_schema),
            compute_schema_digest(&str_schema)
        );
    }

    #[test]
    fn schema_digest_changes_when_indexed_directive_added() {
        let plain = schema_with(vec![("User", vec![scalar("age", ScalarType::I64)])]);
        let indexed = schema_with(vec![("User", vec![scalar_indexed("age", ScalarType::I64)])]);
        assert_ne!(
            compute_schema_digest(&plain),
            compute_schema_digest(&indexed)
        );
    }

    #[test]
    fn schema_digest_changes_when_fulltext_directive_added_or_reconfigured() {
        let plain = schema_with(vec![("Post", vec![scalar("body", ScalarType::String)])]);
        let ft = schema_with(vec![("Post", vec![scalar_fulltext("body", true)])]);
        let ft_nopos = schema_with(vec![("Post", vec![scalar_fulltext("body", false)])]);
        assert_ne!(compute_schema_digest(&plain), compute_schema_digest(&ft));
        // The index identity (positions / analyzer) is part of the digest.
        assert_ne!(compute_schema_digest(&ft), compute_schema_digest(&ft_nopos));
        // Stable across runs for the same config.
        assert_eq!(compute_schema_digest(&ft), compute_schema_digest(&ft));
    }

    #[test]
    fn add_fulltext_directive_does_not_renumber_existing() {
        // Adding @fulltext to a populated catalog is a pure directive change:
        // reconcile runs (digest changed) but allocates nothing.
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let before = schema_with(vec![(
            "Post",
            vec![scalar("title", ScalarType::String), scalar("body", ScalarType::String)],
        )]);
        let cat1 = load_or_initialize(&storage, &before, false).unwrap();
        let title_id = cat1.field_ids["Post.title"];
        let body_id = cat1.field_ids["Post.body"];

        let after = schema_with(vec![(
            "Post",
            vec![scalar("title", ScalarType::String), scalar_fulltext("body", true)],
        )]);
        let cat2 = load_or_initialize(&storage, &after, false).unwrap();
        assert_eq!(cat2.field_ids["Post.title"], title_id);
        assert_eq!(cat2.field_ids["Post.body"], body_id);
        assert_eq!(cat2.type_ids["Post"], cat1.type_ids["Post"]);
        assert_eq!(cat2.next_field, cat1.next_field);
    }

    #[test]
    fn schema_digest_changes_when_relation_target_changes() {
        let to_user = schema_with(vec![
            ("User", vec![]),
            ("Movie", vec![]),
            ("Rating", vec![relation("user", "User", false)]),
        ]);
        let to_movie = schema_with(vec![
            ("User", vec![]),
            ("Movie", vec![]),
            ("Rating", vec![relation("user", "Movie", false)]),
        ]);
        assert_ne!(
            compute_schema_digest(&to_user),
            compute_schema_digest(&to_movie)
        );
    }

    // -----------------------------------------------------------------
    // 9.2 Backfill correctness
    // -----------------------------------------------------------------

    /// The single most important guarantee in this module: backfill
    /// must produce byte-identical IDs to the legacy alphabetical
    /// algorithm, otherwise every existing object on disk decodes as
    /// garbage. We replicate the legacy 4-line loop inline as the
    /// oracle.
    #[test]
    fn backfill_from_alphabetical_matches_legacy_ids() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = bench_like_schema();

        let cat = load_or_initialize(&storage, &schema, false).unwrap();

        let (legacy_type, legacy_field, legacy_rel) = legacy_assign(&schema);
        assert_eq!(cat.type_ids, legacy_type);
        assert_eq!(cat.field_ids, legacy_field);
        assert_eq!(cat.rel_ids, legacy_rel);
    }

    fn legacy_assign(
        schema: &Schema,
    ) -> (
        HashMap<String, u64>,
        HashMap<String, u64>,
        HashMap<String, u64>,
    ) {
        let mut type_ids = HashMap::new();
        let mut field_ids = HashMap::new();
        let mut rel_ids = HashMap::new();
        let mut next_field = 1u64;
        let mut next_rel = 1u64;
        let mut names: Vec<_> = schema.types.keys().cloned().collect();
        names.sort();
        for (type_id, name) in (1u64..).zip(names.iter()) {
            type_ids.insert(name.clone(), type_id);
            let td = &schema.types[name];
            for field in &td.fields {
                let qual = format!("{}.{}", name, field.name);
                field_ids.insert(qual.clone(), next_field);
                next_field += 1;
                if matches!(field.field_type, FieldType::Relation(_)) {
                    rel_ids.insert(qual, next_rel);
                    next_rel += 1;
                }
            }
        }
        (type_ids, field_ids, rel_ids)
    }

    fn bench_like_schema() -> Schema {
        schema_with(vec![
            (
                "User",
                vec![
                    scalar("name", ScalarType::String),
                    scalar_indexed("birth_year", ScalarType::I64),
                    relation("ratings", "Rating", true),
                ],
            ),
            (
                "Movie",
                vec![
                    scalar("title", ScalarType::String),
                    scalar("year", ScalarType::I64),
                    relation("ratings", "Rating", true),
                    relation("director", "Director", false),
                ],
            ),
            ("Director", vec![scalar("name", ScalarType::String)]),
            (
                "Rating",
                vec![
                    scalar("stars", ScalarType::I64),
                    relation("user", "User", false),
                    relation("movie", "Movie", false),
                ],
            ),
        ])
    }

    #[test]
    fn backfill_writes_format_initialized_digest_and_counters() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = bench_like_schema();
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let snap = storage.read_snapshot();

        assert!(
            storage
                .get_at(snap, &KeyBuilder::catalog_format())
                .unwrap()
                .is_some()
        );
        assert!(
            storage
                .get_at(snap, &KeyBuilder::catalog_initialized())
                .unwrap()
                .is_some()
        );
        assert!(
            storage
                .get_at(snap, &KeyBuilder::catalog_digest())
                .unwrap()
                .is_some()
        );
        assert!(
            storage
                .get_at(snap, &KeyBuilder::catalog_next_type())
                .unwrap()
                .is_some()
        );
        assert!(
            storage
                .get_at(snap, &KeyBuilder::catalog_next_field())
                .unwrap()
                .is_some()
        );
        assert!(
            storage
                .get_at(snap, &KeyBuilder::catalog_next_rel())
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn backfill_idempotent_on_repeat_open() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = bench_like_schema();

        let first = load_or_initialize(&storage, &schema, false).unwrap();
        let second = load_or_initialize(&storage, &schema, false).unwrap();
        assert_eq!(first.type_ids, second.type_ids);
        assert_eq!(first.field_ids, second.field_ids);
        assert_eq!(first.rel_ids, second.rel_ids);
        assert_eq!(first.next_type, second.next_type);
        assert_eq!(first.next_field, second.next_field);
        assert_eq!(first.next_rel, second.next_rel);
    }

    #[test]
    fn backfill_is_deterministic_modulo_timestamp() {
        let s = bench_like_schema();
        let d1 = TempDir::new().unwrap();
        let d2 = TempDir::new().unwrap();
        let s1 = open_lsm(&d1);
        let s2 = open_lsm(&d2);
        let c1 = load_or_initialize(&s1, &s, false).unwrap();
        let c2 = load_or_initialize(&s2, &s, false).unwrap();
        assert_eq!(c1.type_ids, c2.type_ids);
        assert_eq!(c1.field_ids, c2.field_ids);
        assert_eq!(c1.rel_ids, c2.rel_ids);
        assert_eq!(c1.field_kinds, c2.field_kinds);
    }

    // -----------------------------------------------------------------
    // 9.3 Additive drift — no renumbering
    // -----------------------------------------------------------------

    #[test]
    fn add_type_does_not_renumber_existing() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let base = schema_with(vec![
            ("Movie", vec![scalar("title", ScalarType::String)]),
            ("User", vec![scalar("name", ScalarType::String)]),
        ]);
        let before = load_or_initialize(&storage, &base, false).unwrap();
        let movie_id_before = before.type_ids["Movie"];
        let user_id_before = before.type_ids["User"];

        let extended = schema_with(vec![
            ("Movie", vec![scalar("title", ScalarType::String)]),
            ("User", vec![scalar("name", ScalarType::String)]),
            // 'Director' sorts before 'Movie' and 'User' alphabetically.
            // Pre-catalog code would renumber every existing type ID.
            ("Director", vec![scalar("name", ScalarType::String)]),
        ]);
        let after = load_or_initialize(&storage, &extended, false).unwrap();
        assert_eq!(after.type_ids["Movie"], movie_id_before);
        assert_eq!(after.type_ids["User"], user_id_before);
        assert!(after.type_ids["Director"] > movie_id_before.max(user_id_before));
    }

    #[test]
    fn add_field_does_not_renumber_existing() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let base = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let before = load_or_initialize(&storage, &base, false).unwrap();
        let name_id = before.field_ids["User.name"];

        let extended = schema_with(vec![(
            "User",
            vec![
                scalar("name", ScalarType::String),
                scalar("age", ScalarType::I64),
            ],
        )]);
        let after = load_or_initialize(&storage, &extended, false).unwrap();
        assert_eq!(after.field_ids["User.name"], name_id);
        assert!(after.field_ids["User.age"] > name_id);
    }

    #[test]
    fn add_relation_does_not_renumber_existing() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let base = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let before = load_or_initialize(&storage, &base, false).unwrap();
        let user_id = before.type_ids["User"];

        let extended = schema_with(vec![
            (
                "User",
                vec![
                    scalar("name", ScalarType::String),
                    relation("favourite", "Movie", false),
                ],
            ),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let after = load_or_initialize(&storage, &extended, false).unwrap();
        assert_eq!(after.type_ids["User"], user_id);
        assert!(after.field_ids.contains_key("User.favourite"));
        assert!(after.rel_ids.contains_key("User.favourite"));
    }

    #[test]
    fn add_indexed_directive_does_not_renumber_existing() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let base = schema_with(vec![("User", vec![scalar("age", ScalarType::I64)])]);
        let before = load_or_initialize(&storage, &base, false).unwrap();
        let age_id = before.field_ids["User.age"];

        let with_index = schema_with(vec![("User", vec![scalar_indexed("age", ScalarType::I64)])]);
        let after = load_or_initialize(&storage, &with_index, false).unwrap();
        assert_eq!(after.field_ids["User.age"], age_id);
    }

    // -----------------------------------------------------------------
    // 9.4 Shrink refusal
    // -----------------------------------------------------------------

    #[test]
    fn drop_type_refused_without_flag() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let big = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let _ = load_or_initialize(&storage, &big, false).unwrap();
        let smaller = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let err = load_or_initialize(&storage, &smaller, false).unwrap_err();
        let EngineError::Catalog(CatalogError::SchemaShrinkRequiresOptIn {
            dropped_types, ..
        }) = err
        else {
            panic!("expected SchemaShrinkRequiresOptIn, got {err}");
        };
        assert_eq!(dropped_types, vec!["Movie".to_string()]);
    }

    /// With `allow_schema_shrink: true`, dropping a type now writes
    /// tombstones rather than erroring. Phase 2 behavior — phase 1
    /// would have errored with SchemaShrinkNotYetSupported here.
    #[test]
    fn drop_type_with_flag_tombstones_the_type() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let big = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let _ = load_or_initialize(&storage, &big, false).unwrap();
        let smaller = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let cat = load_or_initialize(&storage, &smaller, true).unwrap();
        // Movie's id is still in type_ids (retired IDs are never removed
        // — only marked) AND is in the tombstoned set.
        assert!(cat.type_ids.contains_key("Movie"));
        assert!(cat.tombstoned_type_names.contains("Movie"));
        let movie_id = cat.type_ids["Movie"];
        assert!(cat.tombstoned_type_ids.contains(&movie_id));
        assert_eq!(cat.format_version, CATALOG_FORMAT_V2);
    }

    /// Dropping a type cascades to ALL of its fields and relations in
    /// the same commit. Each cascaded entry is tagged with reason
    /// `CascadeParentRetired` so observability tells the right story.
    #[test]
    fn drop_type_cascades_to_its_fields_and_relations() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let base = schema_with(vec![
            (
                "Movie",
                vec![
                    scalar("title", ScalarType::String),
                    scalar("year", ScalarType::I64),
                    relation("director", "Director", false),
                ],
            ),
            ("Director", vec![scalar("name", ScalarType::String)]),
        ]);
        let _ = load_or_initialize(&storage, &base, false).unwrap();
        let smaller = schema_with(vec![(
            "Director",
            vec![scalar("name", ScalarType::String)],
        )]);
        let cat = load_or_initialize(&storage, &smaller, true).unwrap();
        // Type tombstoned + all child fields + the relation tombstoned.
        assert!(cat.tombstoned_type_names.contains("Movie"));
        assert!(cat.tombstoned_field_quals.contains("Movie.title"));
        assert!(cat.tombstoned_field_quals.contains("Movie.year"));
        assert!(cat.tombstoned_field_quals.contains("Movie.director"));
        assert!(cat.tombstoned_rel_quals.contains("Movie.director"));
        // Director is still live.
        assert!(!cat.tombstoned_type_names.contains("Director"));
        assert!(!cat.tombstoned_field_quals.contains("Director.name"));
        // Cascade reason recorded.
        let movie_entry = &cat.type_entries["Movie"];
        assert_eq!(movie_entry.retired_reason, Some(RetireReason::ExplicitShrink));
        let title_entry = &cat.field_entries["Movie.title"];
        assert_eq!(
            title_entry.retired_reason,
            Some(RetireReason::CascadeParentRetired)
        );
    }

    /// Re-applying the same shrunk schema is idempotent — the second
    /// open is a no-op via the digest fast-path. Tombstone metadata
    /// (retired_at_ms etc.) is NOT re-stamped.
    #[test]
    fn reapplying_shrunk_schema_is_idempotent() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let big = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let _ = load_or_initialize(&storage, &big, false).unwrap();
        let smaller = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let first = load_or_initialize(&storage, &smaller, true).unwrap();
        let first_retired_at = first.type_entries["Movie"].retired_at_ms;
        // Sleep is forbidden; just open again and check the timestamp is unchanged.
        let second = load_or_initialize(&storage, &smaller, true).unwrap();
        assert_eq!(
            second.type_entries["Movie"].retired_at_ms,
            first_retired_at,
            "re-applying shrunk schema must not re-stamp retired_at_ms"
        );
    }

    /// Reusing the name of a retired type/field/relation in a fresh
    /// schema is refused with `NameReuseOfRetiredEntry`. The operator
    /// must pick a different name or restore from a backup.
    #[test]
    fn rebinding_retired_type_name_is_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let big = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let _ = load_or_initialize(&storage, &big, false).unwrap();
        // Retire Movie.
        let shrunk = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let _ = load_or_initialize(&storage, &shrunk, true).unwrap();
        // Operator tries to re-add Movie with the same name. Refuse.
        let resurrection = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let err = load_or_initialize(&storage, &resurrection, true).unwrap_err();
        let EngineError::Catalog(CatalogError::NameReuseOfRetiredEntry { kind, name, .. }) = err
        else {
            panic!("expected NameReuseOfRetiredEntry, got {err}");
        };
        assert_eq!(kind, "type");
        assert_eq!(name, "Movie");
    }

    /// The first tombstone write bumps the catalog format to v2. A
    /// v1-only binary must refuse to open the result.
    #[test]
    fn first_tombstone_bumps_catalog_format_to_v2() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let big = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let cat_pre = load_or_initialize(&storage, &big, false).unwrap();
        assert_eq!(cat_pre.format_version, CATALOG_FORMAT_V1);
        let smaller = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let cat_post = load_or_initialize(&storage, &smaller, true).unwrap();
        assert_eq!(cat_post.format_version, CATALOG_FORMAT_V2);
    }

    /// A v1 catalog whose row carries `status=Tombstoned` is internally
    /// inconsistent; the loader refuses rather than guessing.
    #[test]
    fn v1_catalog_with_tombstoned_row_is_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        // Seed a v1 catalog.
        let schema = schema_with(vec![("X", vec![scalar("a", ScalarType::I64)])]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        // Manually inject a tombstoned type row WITHOUT bumping c:F:.
        let now = 1_000_000_000_000u64;
        let mut bad = IdEntry::backfilled(99, kind_byte::UNSET, now);
        bad.tombstone(now, RetireReason::ExplicitShrink);
        let mut txn = storage.begin_txn();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_type("Bad"),
                encode_id_entry(&bad),
            )
            .unwrap();
        storage.commit(&mut txn).unwrap();
        let err = load_or_initialize(&storage, &schema, false).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::TombstoneOnV1Catalog { .. })
        ));
    }

    /// Tombstone TLVs round-trip through encode/decode.
    #[test]
    fn tombstone_tlvs_roundtrip() {
        let mut entry = IdEntry::fresh(5, kind_byte::SCALAR_I64, 100);
        entry.tombstone(1_700_000_000_000, RetireReason::CascadeParentRetired);
        let bytes = encode_id_entry(&entry);
        let back = decode_id_entry("c:T:X", &bytes).unwrap();
        assert_eq!(back, entry);
        assert_eq!(back.status, TombstoneStatus::Tombstoned);
        assert_eq!(back.retired_at_ms, Some(1_700_000_000_000));
        assert_eq!(
            back.retired_reason,
            Some(RetireReason::CascadeParentRetired)
        );
    }

    /// A live entry under V2 is byte-identical to a V1 entry — critical
    /// for the digest fast-path to stay hot across the format bump.
    #[test]
    fn live_entry_under_v2_is_byte_equal_to_v1() {
        let live = IdEntry::fresh(42, kind_byte::SCALAR_STRING, 99);
        let bytes_v1 = encode_id_entry(&live);
        // The encoder writes tombstone TLVs only when status == Tombstoned.
        // A live entry under V2 must encode to exactly the same bytes.
        let mut as_v2 = live.clone();
        as_v2.status = TombstoneStatus::Live; // unchanged
        let bytes_v2 = encode_id_entry(&as_v2);
        assert_eq!(bytes_v1, bytes_v2);
    }

    /// An unknown tombstone-status byte (e.g. `0x02` reserved) is
    /// refused rather than silently treated as live.
    #[test]
    fn decode_id_entry_rejects_unknown_tombstone_status() {
        // Hand-build a payload with TLV_STATUS=0x02.
        let mut body: Vec<u8> = Vec::new();
        write_tlv(&mut body, TLV_ID, &7u64.to_be_bytes());
        write_tlv(&mut body, TLV_ASSIGNED_AT, &0u64.to_be_bytes());
        write_tlv(&mut body, TLV_ASSIGNED_BY, &[0]);
        write_tlv(&mut body, TLV_KIND, &[kind_byte::SCALAR_I64]);
        write_tlv(&mut body, TLV_STATUS, &[0x02]);
        let mut bytes: Vec<u8> = vec![RECORD_FORMAT_V1, KIND_ID_ENTRY];
        bytes.extend_from_slice(&(body.len() as u16).to_be_bytes());
        bytes.extend_from_slice(&body);
        let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::UnknownTombstoneStatus { status: 0x02, .. })
        ));
    }

    // -----------------------------------------------------------------
    // Rename (card 3/5) — encoding + apply_migration tests
    // -----------------------------------------------------------------

    /// previous_names TLV roundtrips through encode/decode unchanged.
    #[test]
    fn rename_chain_roundtrip() {
        let mut entry = IdEntry::fresh(7, kind_byte::UNSET, 100);
        entry.previous_names = vec![
            RenameRecord { from: "User".into(), to: "Account".into(), wall_time_unix_ms: 1_700_000_000_000 },
            RenameRecord { from: "Person".into(), to: "User".into(), wall_time_unix_ms: 1_600_000_000_000 },
        ];
        entry.last_renamed_at_ms = Some(1_700_000_000_000);
        let bytes = encode_id_entry(&entry);
        let back = decode_id_entry("c:T:Account", &bytes).unwrap();
        assert_eq!(back, entry);
    }

    /// A never-renamed entry under v3 must encode byte-identical to a
    /// pre-rename entry — preserves digest fast-path locality.
    #[test]
    fn never_renamed_entry_under_v3_is_byte_equal_to_pre_v3() {
        let entry = IdEntry::fresh(42, kind_byte::SCALAR_STRING, 99);
        let bytes_a = encode_id_entry(&entry);
        let mut other = entry.clone();
        other.previous_names = Vec::new();
        other.last_renamed_at_ms = None;
        let bytes_b = encode_id_entry(&other);
        assert_eq!(bytes_a, bytes_b);
    }

    #[test]
    fn rename_type_preserves_type_id() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema_before = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let cat_before = load_or_initialize(&storage, &schema_before, false).unwrap();
        let user_id = cat_before.type_ids["User"];

        let report = apply_migration(
            &storage,
            &schema_before,
            &[RenameVerb::Type {
                old: "User".into(),
                new: "Account".into(),
            }],
        )
        .unwrap();
        assert_eq!(report.renamed_types.len(), 1);
        assert_eq!(report.renamed_types[0].id, user_id);
        assert_eq!(report.catalog_format_after, CATALOG_FORMAT_V3);

        // Reopen with post-rename schema. Account inherits User's ID.
        let schema_after = schema_with(vec![
            ("Account", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let cat_after = load_or_initialize(&storage, &schema_after, false).unwrap();
        assert_eq!(cat_after.type_ids["Account"], user_id);
        // Old name is gone from type_ids.
        assert!(!cat_after.type_ids.contains_key("User"));
    }

    #[test]
    fn rename_type_cascades_child_field_and_relation_rows() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema_before = schema_with(vec![
            (
                "User",
                vec![
                    scalar("name", ScalarType::String),
                    relation("favourite", "Movie", false),
                ],
            ),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let cat_before = load_or_initialize(&storage, &schema_before, false).unwrap();
        let name_id = cat_before.field_ids["User.name"];
        let fav_field_id = cat_before.field_ids["User.favourite"];
        let fav_rel_id = cat_before.rel_ids["User.favourite"];

        apply_migration(
            &storage,
            &schema_before,
            &[RenameVerb::Type {
                old: "User".into(),
                new: "Account".into(),
            }],
        )
        .unwrap();

        // Reopen with the post-rename schema. Field & relation IDs are
        // preserved under the new qualified names.
        let schema_after = schema_with(vec![
            (
                "Account",
                vec![
                    scalar("name", ScalarType::String),
                    relation("favourite", "Movie", false),
                ],
            ),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let cat_after = load_or_initialize(&storage, &schema_after, false).unwrap();
        assert_eq!(cat_after.field_ids["Account.name"], name_id);
        assert_eq!(cat_after.field_ids["Account.favourite"], fav_field_id);
        assert_eq!(cat_after.rel_ids["Account.favourite"], fav_rel_id);
        // Old qualified names are GONE — no orphaned children.
        assert!(!cat_after.field_ids.contains_key("User.name"));
        assert!(!cat_after.field_ids.contains_key("User.favourite"));
        assert!(!cat_after.rel_ids.contains_key("User.favourite"));
    }

    #[test]
    fn rename_type_records_audit_chain() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();

        apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Type {
                old: "User".into(),
                new: "Account".into(),
            }],
        )
        .unwrap();
        apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Type {
                old: "Account".into(),
                new: "Member".into(),
            }],
        )
        .unwrap();

        // Re-open. The Member row's previous_names chain shows the
        // full audit history.
        let schema_after =
            schema_with(vec![("Member", vec![scalar("name", ScalarType::String)])]);
        let cat = load_or_initialize(&storage, &schema_after, false).unwrap();
        let entry = &cat.type_entries["Member"];
        assert_eq!(entry.previous_names.len(), 2);
        // Most recent first.
        assert_eq!(entry.previous_names[0].from, "Account");
        assert_eq!(entry.previous_names[0].to, "Member");
        assert_eq!(entry.previous_names[1].from, "User");
        assert_eq!(entry.previous_names[1].to, "Account");
    }

    #[test]
    fn rename_type_source_not_found_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let err = apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Type {
                old: "Missing".into(),
                new: "Other".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameSourceNotFound { kind: "type", .. })
        ));
    }

    #[test]
    fn rename_type_target_collision_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let err = apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Type {
                old: "User".into(),
                new: "Movie".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameTargetCollision { kind: "type", .. })
        ));
    }

    #[test]
    fn rename_type_target_is_retired_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        // Retire Movie.
        let smaller =
            schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let _ = load_or_initialize(&storage, &smaller, true).unwrap();
        // Try to rename User → Movie (Movie is tombstoned).
        let err = apply_migration(
            &storage,
            &smaller,
            &[RenameVerb::Type {
                old: "User".into(),
                new: "Movie".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameTargetIsRetired { kind: "type", .. })
        ));
    }

    #[test]
    fn rename_type_no_op_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let err = apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Type {
                old: "User".into(),
                new: "User".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameNoOp { kind: "type", .. })
        ));
    }

    #[test]
    fn rename_type_first_rename_bumps_format_to_v3() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
        assert_eq!(cat_pre.format_version, CATALOG_FORMAT_V1);
        let report = apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Type {
                old: "User".into(),
                new: "Account".into(),
            }],
        )
        .unwrap();
        assert_eq!(report.catalog_format_before, CATALOG_FORMAT_V1);
        assert_eq!(report.catalog_format_after, CATALOG_FORMAT_V3);
    }

    /// Renaming a type after the source-type was retired refuses
    /// cleanly — retired entries cannot be renamed.
    #[test]
    fn rename_type_source_retired_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![
            ("User", vec![scalar("name", ScalarType::String)]),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let smaller =
            schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let _ = load_or_initialize(&storage, &smaller, true).unwrap();
        // Movie is tombstoned. Try to rename it.
        let err = apply_migration(
            &storage,
            &smaller,
            &[RenameVerb::Type {
                old: "Movie".into(),
                new: "Film".into(),
            }],
        )
        .unwrap_err();
        // The entry exists in type_entries but is tombstoned, so we
        // get RenameSourceRetired (not RenameSourceNotFound).
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameSourceRetired { kind: "type", .. })
        ));
    }

    /// After rename, the old name is FREE — operator can add a new
    /// type at the old name and it gets a fresh numeric id.
    #[test]
    fn old_name_is_free_after_rename_and_allocates_fresh_id_if_readded() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema_before =
            schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let cat_pre = load_or_initialize(&storage, &schema_before, false).unwrap();
        let original_user_id = cat_pre.type_ids["User"];

        apply_migration(
            &storage,
            &schema_before,
            &[RenameVerb::Type {
                old: "User".into(),
                new: "Account".into(),
            }],
        )
        .unwrap();

        // Re-open with a schema that has BOTH the renamed-to name AND
        // a fresh type at the old name.
        let schema_after = schema_with(vec![
            ("Account", vec![scalar("name", ScalarType::String)]),
            ("User", vec![scalar("name", ScalarType::String)]),
        ]);
        let cat_after = load_or_initialize(&storage, &schema_after, false).unwrap();
        assert_eq!(cat_after.type_ids["Account"], original_user_id);
        // The new User must have a fresh id, NOT the original.
        assert_ne!(cat_after.type_ids["User"], original_user_id);
        // No tombstone — rename doesn't tombstone.
        assert!(!cat_after.tombstoned_type_names.contains("User"));
    }

    // -----------------------------------------------------------------
    // rename_field (card 3/5 phase 2) — apply_migration tests
    // -----------------------------------------------------------------

    #[test]
    fn rename_field_preserves_field_id_and_bumps_format_to_v5() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema_before = schema_with(vec![(
            "User",
            vec![
                scalar("name", ScalarType::String),
                scalar("age", ScalarType::U32),
            ],
        )]);
        let cat_before = load_or_initialize(&storage, &schema_before, false).unwrap();
        let name_id = cat_before.field_ids["User.name"];

        let report = apply_migration(
            &storage,
            &schema_before,
            &[RenameVerb::Field {
                type_name: "User".into(),
                old: "name".into(),
                new: "handle".into(),
            }],
        )
        .unwrap();
        assert_eq!(report.renamed_fields.len(), 1);
        let rep = &report.renamed_fields[0];
        assert_eq!(rep.from, "name");
        assert_eq!(rep.to, "handle");
        assert_eq!(rep.field_id, name_id);
        assert_eq!(report.catalog_format_after, CATALOG_FORMAT_V5);

        // Reopen with the post-rename schema. Field ID is preserved under
        // the new qualified name; the old qualified name is gone.
        let schema_after = schema_with(vec![(
            "User",
            vec![
                scalar("handle", ScalarType::String),
                scalar("age", ScalarType::U32),
            ],
        )]);
        let cat_after = load_or_initialize(&storage, &schema_after, false).unwrap();
        assert_eq!(cat_after.field_ids["User.handle"], name_id);
        assert!(!cat_after.field_ids.contains_key("User.name"));
    }

    #[test]
    fn rename_field_records_audit_chain() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "User",
            vec![scalar("name", ScalarType::String)],
        )]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();

        apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "User".into(),
                old: "name".into(),
                new: "handle".into(),
            }],
        )
        .unwrap();
        apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "User".into(),
                old: "handle".into(),
                new: "username".into(),
            }],
        )
        .unwrap();

        // Re-open with the post-rename schema; the field's
        // previous_names chain shows the full audit history.
        let schema_after = schema_with(vec![(
            "User",
            vec![scalar("username", ScalarType::String)],
        )]);
        let cat = load_or_initialize(&storage, &schema_after, false).unwrap();
        let entry = &cat.field_entries["User.username"];
        assert_eq!(entry.previous_names.len(), 2);
        // Most recent first.
        assert_eq!(entry.previous_names[0].from, "handle");
        assert_eq!(entry.previous_names[0].to, "username");
        assert_eq!(entry.previous_names[1].from, "name");
        assert_eq!(entry.previous_names[1].to, "handle");
    }

    #[test]
    fn rename_field_source_not_found_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "User",
            vec![scalar("name", ScalarType::String)],
        )]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let err = apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "User".into(),
                old: "missing".into(),
                new: "other".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameSourceNotFound { kind: "field", .. })
        ));
    }

    #[test]
    fn rename_field_parent_type_not_found_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "User",
            vec![scalar("name", ScalarType::String)],
        )]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let err = apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "Missing".into(),
                old: "name".into(),
                new: "handle".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameSourceNotFound { kind: "type", .. })
        ));
    }

    #[test]
    fn rename_field_target_collision_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "User",
            vec![
                scalar("name", ScalarType::String),
                scalar("nickname", ScalarType::String),
            ],
        )]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let err = apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "User".into(),
                old: "name".into(),
                new: "nickname".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameTargetCollision { kind: "field", .. })
        ));
    }

    #[test]
    fn rename_field_no_op_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "User",
            vec![scalar("name", ScalarType::String)],
        )]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let err = apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "User".into(),
                old: "name".into(),
                new: "name".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameNoOp { kind: "field", .. })
        ));
    }

    #[test]
    fn rename_field_new_name_with_double_underscore_refused() {
        // `check_identifier` must reject `__` anywhere — otherwise
        // rename_field can mint a name that the schema parser will refuse
        // on the next open, locking the operator out. Regression for the
        // PR #6 adversarial-review finding.
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "User",
            vec![scalar("name", ScalarType::String)],
        )]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let err = apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "User".into(),
                old: "name".into(),
                new: "__internal".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::ReservedDoubleUnderscoreInIdentifier { .. })
        ));
    }

    #[test]
    fn rename_type_new_name_with_double_underscore_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "User",
            vec![scalar("name", ScalarType::String)],
        )]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let err = apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Type {
                old: "User".into(),
                new: "User__internal".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::ReservedDoubleUnderscoreInIdentifier { .. })
        ));
    }

    /// Chain of field renames in a single `apply_migration` plan must
    /// refuse the entire plan up front if the underlying field carries
    /// `@indexed` — even when the schema only shows the CHAIN-TERMINAL
    /// name (and so the OLD per-verb directive check would miss the
    /// intermediate verb whose `old`/`new` aren't in the schema).
    /// Regression for PR #6 adversarial-review finding #5.
    #[test]
    fn rename_field_chained_indexed_succeeds() {
        // Phase 3: a field can be renamed THROUGH a chain when each link is a
        // SEPARATE migration — the safe pattern, since each commits on its own
        // snapshot. (A single plan with both verbs is refused — see
        // `rename_plan_multi_verb_same_type_refused`.) field_id is preserved.
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let pre = schema_with(vec![(
            "Movie",
            vec![
                scalar("title", ScalarType::String),
                scalar_indexed("year", ScalarType::U32),
            ],
        )]);
        let cat_pre = load_or_initialize(&storage, &pre, false).unwrap();
        let orig_id = cat_pre.field_ids["Movie.year"];

        let mid = schema_with(vec![(
            "Movie",
            vec![
                scalar("title", ScalarType::String),
                scalar_indexed("released_in", ScalarType::U32),
            ],
        )]);
        let post = schema_with(vec![(
            "Movie",
            vec![
                scalar("title", ScalarType::String),
                scalar_indexed("year_released", ScalarType::U32),
            ],
        )]);
        apply_migration(
            &storage,
            &mid,
            &[RenameVerb::Field {
                type_name: "Movie".into(),
                old: "year".into(),
                new: "released_in".into(),
            }],
        )
        .unwrap();
        apply_migration(
            &storage,
            &post,
            &[RenameVerb::Field {
                type_name: "Movie".into(),
                old: "released_in".into(),
                new: "year_released".into(),
            }],
        )
        .unwrap();
        let cat_after = load_or_initialize(&storage, &post, false).unwrap();
        assert!(!cat_after.field_ids.contains_key("Movie.year"));
        assert!(!cat_after.field_ids.contains_key("Movie.released_in"));
        assert_eq!(cat_after.field_ids["Movie.year_released"], orig_id);
    }

    #[test]
    fn rename_plan_multi_verb_two_fields_same_type_succeeds() {
        // Overboard cmqgvlf6b: a single plan may now rename TWO fields of one
        // type. (Formerly refused with RenameMultiVerbSameType.) Both land and
        // each field_id is preserved. Catalog-only check (no objects/covers); the
        // object + @indexed-cover behaviour is exercised in the database tests.
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "Movie",
            vec![
                scalar("title", ScalarType::String),
                scalar("year", ScalarType::U32),
            ],
        )]);
        let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
        let year_id = cat_pre.field_ids["Movie.year"];
        let title_id = cat_pre.field_ids["Movie.title"];
        apply_migration(
            &storage,
            &schema,
            &[
                RenameVerb::Field {
                    type_name: "Movie".into(),
                    old: "year".into(),
                    new: "released_in".into(),
                },
                RenameVerb::Field {
                    type_name: "Movie".into(),
                    old: "title".into(),
                    new: "name".into(),
                },
            ],
        )
        .unwrap();
        // Load with the TERMINAL schema (the rename left the names re-keyed).
        let post = schema_with(vec![(
            "Movie",
            vec![
                scalar("name", ScalarType::String),
                scalar("released_in", ScalarType::U32),
            ],
        )]);
        let cat = load_or_initialize(&storage, &post, false).unwrap();
        assert!(!cat.field_ids.contains_key("Movie.year"));
        assert!(!cat.field_ids.contains_key("Movie.title"));
        assert_eq!(cat.field_ids["Movie.released_in"], year_id);
        assert_eq!(cat.field_ids["Movie.name"], title_id);
    }

    #[test]
    fn rename_type_and_field_same_type_one_plan_refused() {
        // Out of cmqgvlf6b's scope (field renames). A TYPE rename + a FIELD rename
        // of that type in ONE plan stays refused (either order): the field verb's
        // @indexed cover maintainer keys by the pre-rename type name, which the
        // same-plan type rename makes stale. Split into separate migrations.
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![("Movie", vec![scalar("year", ScalarType::U32)])]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();

        // Type first, field on the NEW type name.
        let err = apply_migration(
            &storage,
            &schema,
            &[
                RenameVerb::Type {
                    old: "Movie".into(),
                    new: "Film".into(),
                },
                RenameVerb::Field {
                    type_name: "Film".into(),
                    old: "year".into(),
                    new: "released_in".into(),
                },
            ],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameTypeWithFieldSamePlan { .. })
        ));

        // Field first (on the OLD type name), type second — also refused.
        let err2 = apply_migration(
            &storage,
            &schema,
            &[
                RenameVerb::Field {
                    type_name: "Movie".into(),
                    old: "year".into(),
                    new: "released_in".into(),
                },
                RenameVerb::Type {
                    old: "Movie".into(),
                    new: "Film".into(),
                },
            ],
        )
        .unwrap_err();
        assert!(matches!(
            err2,
            EngineError::Catalog(CatalogError::RenameTypeWithFieldSamePlan { .. })
        ));

        // Nothing committed: original names intact.
        let cat = load_or_initialize(&storage, &schema, false).unwrap();
        assert!(cat.type_ids.contains_key("Movie"));
        assert!(cat.field_ids.contains_key("Movie.year"));
    }

    #[test]
    fn write_overlay_layers_reads_and_net_sets() {
        // Unit test for the WriteOverlay mechanics, incl. the None-in-snap-scan
        // removal branch that the rename verbs don't otherwise exercise (object/
        // cover/rev-edge keys are put-only).
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        // Seed three keys under a common prefix at a snapshot.
        let pfx: &[u8] = b"o:test:";
        let k1 = Bytes::from_static(b"o:test:1");
        let k2 = Bytes::from_static(b"o:test:2");
        let k3 = Bytes::from_static(b"o:test:3");
        let mut txn = storage.begin_txn();
        storage
            .put_batch(
                &mut txn,
                &[
                    (k1.clone(), Bytes::from_static(b"v1")),
                    (k2.clone(), Bytes::from_static(b"v2")),
                    (k3.clone(), Bytes::from_static(b"v3")),
                ],
            )
            .unwrap();
        storage.commit(&mut txn).unwrap();
        let snap = storage.begin_txn().snapshot();

        let mut overlay = WriteOverlay::new();
        // verb-1-style writes: override k1, tombstone k2, leave k3, add k4.
        let k4 = Bytes::from_static(b"o:test:4");
        overlay.absorb(
            &[
                (k1.clone(), Bytes::from_static(b"v1b")),
                (k4.clone(), Bytes::from_static(b"v4")),
            ],
            std::slice::from_ref(&k2),
        );

        // get_at: override wins, tombstone reads None, untouched falls through.
        assert_eq!(
            overlay.get_at(&storage, snap, &k1).unwrap().as_deref(),
            Some(&b"v1b"[..])
        );
        assert_eq!(overlay.get_at(&storage, snap, &k2).unwrap(), None);
        assert_eq!(
            overlay.get_at(&storage, snap, &k3).unwrap().as_deref(),
            Some(&b"v3"[..])
        );
        assert_eq!(
            overlay.get_at(&storage, snap, &k4).unwrap().as_deref(),
            Some(&b"v4"[..])
        );

        // scan_prefix_at: k1 overridden, k2 removed (tombstone branch), k3 base,
        // k4 added — sorted by key.
        let scanned = overlay.scan_prefix_at(&storage, snap, pfx).unwrap();
        assert_eq!(
            scanned,
            vec![
                (k1.clone(), Bytes::from_static(b"v1b")),
                (k3.clone(), Bytes::from_static(b"v3")),
                (k4.clone(), Bytes::from_static(b"v4")),
            ]
        );

        // net_sets: puts sorted, the tombstoned key in deletes.
        let (puts, deletes) = overlay.net_sets();
        assert_eq!(
            puts,
            vec![
                (k1, Bytes::from_static(b"v1b")),
                (k4, Bytes::from_static(b"v4")),
            ]
        );
        assert_eq!(deletes, vec![k2]);
    }

    #[test]
    fn rename_field_indexed_succeeds() {
        // Phase 3: renaming an @indexed field is allowed. The i: keys are
        // field_id-keyed (preserved); covering payloads are refreshed by the
        // Database maintainer (exercised end-to-end in the database tests). At
        // the catalog layer there are no objects, so assert the catalog re-key.
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "Movie",
            vec![
                scalar("title", ScalarType::String),
                scalar_indexed("year", ScalarType::U32),
            ],
        )]);
        let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
        let orig_id = cat_pre.field_ids["Movie.year"];
        apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "Movie".into(),
                old: "year".into(),
                new: "released_in".into(),
            }],
        )
        .unwrap();
        let post = schema_with(vec![(
            "Movie",
            vec![
                scalar("title", ScalarType::String),
                scalar_indexed("released_in", ScalarType::U32),
            ],
        )]);
        let cat_after = load_or_initialize(&storage, &post, false).unwrap();
        assert!(!cat_after.field_ids.contains_key("Movie.year"));
        assert_eq!(cat_after.field_ids["Movie.released_in"], orig_id);
    }

    #[test]
    fn rename_field_unique_succeeds() {
        // Phase 3: renaming a @unique field is allowed. u: keys are field_id-
        // keyed with the object_id as value — nothing on disk references the
        // name, so it's a pure catalog re-key.
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "User",
            vec![
                scalar("name", ScalarType::String),
                scalar_unique("email", ScalarType::String),
            ],
        )]);
        let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
        let orig_id = cat_pre.field_ids["User.email"];
        apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "User".into(),
                old: "email".into(),
                new: "email_addr".into(),
            }],
        )
        .unwrap();
        let post = schema_with(vec![(
            "User",
            vec![
                scalar("name", ScalarType::String),
                scalar_unique("email_addr", ScalarType::String),
            ],
        )]);
        let cat_after = load_or_initialize(&storage, &post, false).unwrap();
        assert!(!cat_after.field_ids.contains_key("User.email"));
        assert_eq!(cat_after.field_ids["User.email_addr"], orig_id);
    }

    #[test]
    fn rename_field_vectorize_succeeds() {
        // Phase 3: renaming a Vector field carrying @vectorize is allowed.
        // v:/s: keys are field_id-keyed (stable); the directive's `source`
        // ref points at another field by name and is unchanged. Pure re-key.
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "Doc",
            vec![
                scalar("body", ScalarType::String),
                vector_vectorize("embedding", 8, "body"),
            ],
        )]);
        let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
        let orig_id = cat_pre.field_ids["Doc.embedding"];
        apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "Doc".into(),
                old: "embedding".into(),
                new: "embedding_v2".into(),
            }],
        )
        .unwrap();
        let post = schema_with(vec![(
            "Doc",
            vec![
                scalar("body", ScalarType::String),
                vector_vectorize("embedding_v2", 8, "body"),
            ],
        )]);
        let cat_after = load_or_initialize(&storage, &post, false).unwrap();
        assert!(!cat_after.field_ids.contains_key("Doc.embedding"));
        assert_eq!(cat_after.field_ids["Doc.embedding_v2"], orig_id);
    }

    #[test]
    fn rename_field_relation_succeeds() {
        // Phase 3: relation fields can be renamed (routed to
        // apply_relation_rename_verb). rel_id is preserved; old name freed.
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![
            (
                "User",
                vec![
                    scalar("name", ScalarType::String),
                    relation("favourite", "Movie", false),
                ],
            ),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
        let orig_rel_id = cat_pre.rel_ids["User.favourite"];
        apply_migration(
            &storage,
            &schema,
            &[RenameVerb::Field {
                type_name: "User".into(),
                old: "favourite".into(),
                new: "pick".into(),
            }],
        )
        .unwrap();
        let post = schema_with(vec![
            (
                "User",
                vec![
                    scalar("name", ScalarType::String),
                    relation("pick", "Movie", false),
                ],
            ),
            ("Movie", vec![scalar("title", ScalarType::String)]),
        ]);
        let cat_after = load_or_initialize(&storage, &post, false).unwrap();
        assert!(!cat_after.rel_ids.contains_key("User.favourite"));
        assert_eq!(cat_after.rel_ids["User.pick"], orig_rel_id);
    }

    #[test]
    fn rename_field_old_name_freed_for_reuse() {
        // After rename, the old name should be free to allocate a fresh
        // field at — same precedent as type rename. We don't tombstone.
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema_before = schema_with(vec![(
            "User",
            vec![scalar("name", ScalarType::String)],
        )]);
        let cat_pre = load_or_initialize(&storage, &schema_before, false).unwrap();
        let orig_field_id = cat_pre.field_ids["User.name"];

        apply_migration(
            &storage,
            &schema_before,
            &[RenameVerb::Field {
                type_name: "User".into(),
                old: "name".into(),
                new: "handle".into(),
            }],
        )
        .unwrap();

        // Re-open with a schema that has BOTH the renamed-to name AND
        // a fresh field at the old name.
        let schema_after = schema_with(vec![(
            "User",
            vec![
                scalar("handle", ScalarType::String),
                scalar("name", ScalarType::String),
            ],
        )]);
        let cat_after = load_or_initialize(&storage, &schema_after, false).unwrap();
        assert_eq!(cat_after.field_ids["User.handle"], orig_field_id);
        // The new `name` must have a fresh id, NOT the original.
        assert_ne!(cat_after.field_ids["User.name"], orig_field_id);
    }

    #[test]
    fn rename_chain_cap_overflow_refused() {
        // Hand-construct an entry whose chain is already at the cap.
        let mut entry = IdEntry::fresh(1, kind_byte::UNSET, 0);
        entry.previous_names = (0..MAX_RENAME_HISTORY)
            .map(|i| RenameRecord {
                from: format!("Name{i}"),
                to: format!("Name{}", i + 1),
                wall_time_unix_ms: i as u64,
            })
            .collect();
        // Build a Catalog with this one type at name "Name32" (the last `to`).
        let mut cat = Catalog::empty();
        cat.format_version = CATALOG_FORMAT_V3;
        cat.insert_type("Name32".to_string(), entry);
        let mut puts: Vec<(Bytes, Bytes)> = Vec::new();
        let mut deletes: Vec<Bytes> = Vec::new();
        let mut report = MigrationReport::default();
        let err = apply_type_rename_verb(
            &mut cat,
            "Name32",
            "Name33",
            999,
            &mut puts,
            &mut deletes,
            &mut report,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameHistoryCapExceeded {
                kind: "type",
                cap: MAX_RENAME_HISTORY,
                ..
            })
        ));
    }

    #[test]
    fn rename_chain_decoder_rejects_count_zero() {
        let body = vec![0u8]; // count = 0
        let err = decode_rename_chain("c:T:X", &body).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::EmptyRenameChain { .. })
        ));
    }

    #[test]
    fn rename_chain_decoder_rejects_count_over_cap() {
        let body = vec![(MAX_RENAME_HISTORY as u8) + 1];
        let err = decode_rename_chain("c:T:X", &body).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::RenameChainOverCap { .. })
        ));
    }

    // -----------------------------------------------------------------
    // Type-change history (card 4/5) — encoding tests
    // -----------------------------------------------------------------

    #[test]
    fn type_change_chain_roundtrip() {
        let mut entry = IdEntry::fresh(7, kind_byte::SCALAR_I64, 100);
        entry.type_change_history = vec![
            TypeChangeRecord {
                from_kind: kind_byte::SCALAR_F64,
                to_kind: kind_byte::SCALAR_STRING,
                wall_time_unix_ms: 200,
            },
            TypeChangeRecord {
                from_kind: kind_byte::SCALAR_I64,
                to_kind: kind_byte::SCALAR_F64,
                wall_time_unix_ms: 100,
            },
        ];
        entry.last_type_change_at_ms = Some(200);
        let bytes = encode_id_entry(&entry);
        let back = decode_id_entry("c:E:User.x", &bytes).unwrap();
        assert_eq!(back, entry);
    }

    /// A never-migrated field under v4 encodes byte-identical to a
    /// pre-v4 field — keeps the digest fast-path hot.
    #[test]
    fn never_migrated_field_under_v4_is_byte_equal_to_pre_v4() {
        let entry = IdEntry::fresh(42, kind_byte::SCALAR_I64, 99);
        let bytes_a = encode_id_entry(&entry);
        let mut other = entry.clone();
        other.type_change_history.clear();
        other.last_type_change_at_ms = None;
        let bytes_b = encode_id_entry(&other);
        assert_eq!(bytes_a, bytes_b);
    }

    #[test]
    fn type_change_chain_decoder_rejects_count_zero() {
        let body = vec![0u8];
        let err = decode_type_change_chain("c:E:User.x", &body).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::EmptyTypeChangeChain { .. })
        ));
    }

    #[test]
    fn type_change_chain_decoder_rejects_count_over_cap() {
        let body = vec![(MAX_TYPE_CHANGE_HISTORY as u8) + 1];
        let err = decode_type_change_chain("c:E:User.x", &body).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::TypeChangeChainOverCap { .. })
        ));
    }

    #[test]
    fn drop_field_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let base = schema_with(vec![(
            "User",
            vec![
                scalar("name", ScalarType::String),
                scalar("age", ScalarType::I64),
            ],
        )]);
        let _ = load_or_initialize(&storage, &base, false).unwrap();
        let smaller = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let err = load_or_initialize(&storage, &smaller, false).unwrap_err();
        let EngineError::Catalog(CatalogError::SchemaShrinkRequiresOptIn {
            dropped_fields, ..
        }) = err
        else {
            panic!("expected SchemaShrinkRequiresOptIn, got {err}");
        };
        assert_eq!(dropped_fields, vec!["User.age".to_string()]);
    }

    // -----------------------------------------------------------------
    // 9.5 Kind-change detection
    // -----------------------------------------------------------------

    #[test]
    fn field_kind_change_int_to_string_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let int_schema = schema_with(vec![("User", vec![scalar("age", ScalarType::I64)])]);
        let _ = load_or_initialize(&storage, &int_schema, false).unwrap();
        let str_schema = schema_with(vec![("User", vec![scalar("age", ScalarType::String)])]);
        let err = load_or_initialize(&storage, &str_schema, false).unwrap_err();
        let EngineError::Catalog(CatalogError::FieldKindChanged {
            qualified,
            was,
            now,
        }) = err
        else {
            panic!("expected FieldKindChanged, got {err}");
        };
        assert_eq!(qualified, "User.age");
        assert_eq!(was, "Scalar(I64)");
        assert_eq!(now, "Scalar(String)");
    }

    #[test]
    fn field_kind_change_scalar_to_relation_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let scalar_schema = schema_with(vec![
            ("User", vec![scalar("friend", ScalarType::I64)]),
            ("Other", vec![]),
        ]);
        let _ = load_or_initialize(&storage, &scalar_schema, false).unwrap();
        let rel_schema = schema_with(vec![
            ("User", vec![relation("friend", "Other", false)]),
            ("Other", vec![]),
        ]);
        let err = load_or_initialize(&storage, &rel_schema, false).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::FieldKindChanged { .. })
        ));
    }

    // -----------------------------------------------------------------
    // 9.6 Concurrency
    // -----------------------------------------------------------------

    #[test]
    fn concurrent_open_is_safe() {
        let dir = TempDir::new().unwrap();
        let storage = std::sync::Arc::new(open_lsm(&dir));
        let schema = std::sync::Arc::new(bench_like_schema());

        // Backfill once so both threads enter the load path.
        let _ = load_or_initialize(&storage, &schema, false).unwrap();

        // Two threads each add a DIFFERENT field. Their additive
        // deltas don't overlap on the new c:E:* rows, but both rewrite
        // c:D: and bump c:N:E, which forces write-set intersection and
        // triggers the internal retry path.
        let s1 = std::sync::Arc::clone(&storage);
        let s2 = std::sync::Arc::clone(&storage);
        let h1 = std::thread::spawn(move || {
            let extended = schema_with(vec![
                (
                    "User",
                    vec![
                        scalar("name", ScalarType::String),
                        scalar_indexed("birth_year", ScalarType::I64),
                        scalar("alpha", ScalarType::I64),
                        relation("ratings", "Rating", true),
                    ],
                ),
                (
                    "Movie",
                    vec![
                        scalar("title", ScalarType::String),
                        scalar("year", ScalarType::I64),
                        relation("ratings", "Rating", true),
                        relation("director", "Director", false),
                    ],
                ),
                ("Director", vec![scalar("name", ScalarType::String)]),
                (
                    "Rating",
                    vec![
                        scalar("stars", ScalarType::I64),
                        relation("user", "User", false),
                        relation("movie", "Movie", false),
                    ],
                ),
            ]);
            load_or_initialize(&s1, &extended, false)
        });
        let h2 = std::thread::spawn(move || {
            let extended = schema_with(vec![
                (
                    "User",
                    vec![
                        scalar("name", ScalarType::String),
                        scalar_indexed("birth_year", ScalarType::I64),
                        scalar("beta", ScalarType::I64),
                        relation("ratings", "Rating", true),
                    ],
                ),
                (
                    "Movie",
                    vec![
                        scalar("title", ScalarType::String),
                        scalar("year", ScalarType::I64),
                        relation("ratings", "Rating", true),
                        relation("director", "Director", false),
                    ],
                ),
                ("Director", vec![scalar("name", ScalarType::String)]),
                (
                    "Rating",
                    vec![
                        scalar("stars", ScalarType::I64),
                        relation("user", "User", false),
                        relation("movie", "Movie", false),
                    ],
                ),
            ]);
            load_or_initialize(&s2, &extended, false)
        });

        // One or both may succeed; the loser may exhaust retries or
        // succeed after retry. Either way, the final catalog must
        // have no duplicate IDs and counters must be self-consistent.
        let _ = (h1.join().unwrap(), h2.join().unwrap());

        // Reopen with the union schema and validate.
        let union = schema_with(vec![
            (
                "User",
                vec![
                    scalar("name", ScalarType::String),
                    scalar_indexed("birth_year", ScalarType::I64),
                    scalar("alpha", ScalarType::I64),
                    scalar("beta", ScalarType::I64),
                    relation("ratings", "Rating", true),
                ],
            ),
            (
                "Movie",
                vec![
                    scalar("title", ScalarType::String),
                    scalar("year", ScalarType::I64),
                    relation("ratings", "Rating", true),
                    relation("director", "Director", false),
                ],
            ),
            ("Director", vec![scalar("name", ScalarType::String)]),
            (
                "Rating",
                vec![
                    scalar("stars", ScalarType::I64),
                    relation("user", "User", false),
                    relation("movie", "Movie", false),
                ],
            ),
        ]);
        let cat = load_or_initialize(&storage, &union, false).unwrap();

        // No duplicate type / field / rel IDs.
        let type_ids: std::collections::HashSet<u64> = cat.type_ids.values().copied().collect();
        assert_eq!(type_ids.len(), cat.type_ids.len());
        let field_ids: std::collections::HashSet<u64> = cat.field_ids.values().copied().collect();
        assert_eq!(field_ids.len(), cat.field_ids.len());
        let rel_ids: std::collections::HashSet<u64> = cat.rel_ids.values().copied().collect();
        assert_eq!(rel_ids.len(), cat.rel_ids.len());
    }

    // -----------------------------------------------------------------
    // 9.7 Format / decoder safety
    // -----------------------------------------------------------------

    #[test]
    fn unknown_format_version_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![("X", vec![])]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();

        // Overwrite c:F: with a future version. We don't go through
        // backfill again — we open afresh.
        let mut txn = storage.begin_txn();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_format(),
                Bytes::copy_from_slice(&99u64.to_be_bytes()),
            )
            .unwrap();
        storage.commit(&mut txn).unwrap();

        let err = load_or_initialize(&storage, &schema, false).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::UnsupportedFormat { got: 99, .. })
        ));
    }

    // -----------------------------------------------------------------
    // 9.8 Digest fast-path (instrumented via a smoke test rather than
    //     an explicit counter — the fast path is taken iff reconcile
    //     would otherwise allocate; the absence of new entries proves
    //     no work happened)
    // -----------------------------------------------------------------

    #[test]
    fn reopen_unchanged_schema_does_not_change_catalog_state() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = bench_like_schema();
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let snap1 = storage.read_snapshot();
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let snap2 = storage.read_snapshot();
        // No additional commit happened on the no-op reopen.
        assert_eq!(snap1, snap2);
    }

    #[test]
    fn digest_mismatch_triggers_reconcile_and_self_corrects_digest() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![("X", vec![scalar("a", ScalarType::I64)])]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();

        // Corrupt the digest in place.
        let mut txn = storage.begin_txn();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_digest(),
                Bytes::copy_from_slice(&[0u8; 32]),
            )
            .unwrap();
        storage.commit(&mut txn).unwrap();

        // Reopen with the same schema — reconcile runs (digest
        // mismatched) but no drops or kind changes; it succeeds and
        // rewrites the digest to the correct value.
        let _ = load_or_initialize(&storage, &schema, false).unwrap();

        let snap = storage.read_snapshot();
        let stored = storage
            .get_at(snap, &KeyBuilder::catalog_digest())
            .unwrap()
            .unwrap();
        assert_eq!(stored.as_ref(), &compute_schema_digest(&schema)[..]);

        // And the next open after that takes the fast path.
        let snap_before = storage.read_snapshot();
        let _ = load_or_initialize(&storage, &schema, false).unwrap();
        let snap_after = storage.read_snapshot();
        assert_eq!(snap_before, snap_after);
    }

    // -----------------------------------------------------------------
    // 9.9 Crash safety / partial catalog recovery
    // -----------------------------------------------------------------

    #[test]
    fn partial_catalog_recovers_via_clear_and_rebackfill() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        // Inject a torn write: only c:F: present, no c:I:.
        let mut txn = storage.begin_txn();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_format(),
                encode_format_version(CATALOG_FORMAT_V1),
            )
            .unwrap();
        // Also write a stray catalog type row so the recovery has to
        // actually delete something.
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_type("Garbage"),
                encode_id_entry(&IdEntry::fresh(99, kind_byte::UNSET, 0)),
            )
            .unwrap();
        storage.commit(&mut txn).unwrap();

        let schema = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
        let cat = load_or_initialize(&storage, &schema, false).unwrap();
        assert!(cat.type_ids.contains_key("User"));
        assert!(!cat.type_ids.contains_key("Garbage"));
    }

    // -----------------------------------------------------------------
    // Adversary fixes — counter self-heal + duplicate ID detection
    // -----------------------------------------------------------------

    #[test]
    fn load_existing_self_heals_stale_counter() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![(
            "User",
            vec![
                scalar("name", ScalarType::String),
                scalar("age", ScalarType::I64),
            ],
        )]);
        let _ = load_or_initialize(&storage, &schema, false).unwrap();

        // Roll back c:N:E by hand — simulates a torn tail that
        // dropped the counter-bump record. Self-heal must clamp to
        // max(allocated)+1 on next open.
        let mut txn = storage.begin_txn();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_next_field(),
                encode_counter(0),
            )
            .unwrap();
        storage.commit(&mut txn).unwrap();

        let cat = load_or_initialize(&storage, &schema, false).unwrap();
        let max_field = *cat.field_ids.values().max().unwrap();
        assert!(
            cat.next_field > max_field,
            "next_field {} must exceed max {}",
            cat.next_field,
            max_field
        );
    }

    #[test]
    fn duplicate_type_id_detected_on_load() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        // Write a self-consistent catalog header but two type rows
        // sharing the same ID — only reachable via external tampering.
        let now = 0;
        let mut txn = storage.begin_txn();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_format(),
                encode_format_version(CATALOG_FORMAT_V1),
            )
            .unwrap();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_initialized(),
                encode_marker(now),
            )
            .unwrap();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_digest(),
                Bytes::copy_from_slice(&[0u8; 32]),
            )
            .unwrap();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_next_type(),
                encode_counter(5),
            )
            .unwrap();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_next_field(),
                encode_counter(1),
            )
            .unwrap();
        storage
            .put(&mut txn, &KeyBuilder::catalog_next_rel(), encode_counter(1))
            .unwrap();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_type("Alpha"),
                encode_id_entry(&IdEntry::backfilled(1, kind_byte::UNSET, now)),
            )
            .unwrap();
        storage
            .put(
                &mut txn,
                &KeyBuilder::catalog_type("Beta"),
                encode_id_entry(&IdEntry::backfilled(1, kind_byte::UNSET, now)),
            )
            .unwrap();
        storage.commit(&mut txn).unwrap();

        let schema = schema_with(vec![("Alpha", vec![]), ("Beta", vec![])]);
        let err = load_or_initialize(&storage, &schema, false).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::DuplicateId {
                kind: "type",
                id: 1,
                ..
            })
        ));
    }

    // -----------------------------------------------------------------
    // Identifier safety
    // -----------------------------------------------------------------

    #[test]
    fn reserved_byte_in_type_name_refused() {
        let dir = TempDir::new().unwrap();
        let storage = open_lsm(&dir);
        let schema = schema_with(vec![("Bad:Name", vec![])]);
        let err = load_or_initialize(&storage, &schema, false).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(CatalogError::ReservedByteInIdentifier { .. })
        ));
    }
}
