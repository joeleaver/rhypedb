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
//! - The tests are split by topic into the `*_tests` modules, with the shared
//!   schema and storage builders in `test_support`.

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

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod codec_tests;
#[cfg(test)]
mod plan_lookup_tests;
#[cfg(test)]
mod digest_tests;
#[cfg(test)]
mod backfill_tests;
#[cfg(test)]
mod shrink_tests;
#[cfg(test)]
mod rename_type_tests;
#[cfg(test)]
mod rename_field_tests;
#[cfg(test)]
mod rename_field_directive_tests;
#[cfg(test)]
mod type_change_tests;
#[cfg(test)]
mod open_tests;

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
