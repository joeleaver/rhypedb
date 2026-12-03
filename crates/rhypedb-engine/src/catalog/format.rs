//! On-disk format constants: catalog format versions, the value envelope's
//! record-format and value-kind bytes, the id-entry and migration-plan TLV tags
//! and their enum bytes, history caps, migration defaults and the [`kind_byte`]
//! discriminants.

/// Catalog format versions. v1 is the phase-1 layout (no tombstones). v2
/// is bumped the first time a tombstone is written. A v1 catalog with NO
/// tombstoned rows opens cleanly under a v2 binary and stays at v1; if
/// the operator runs a shrink with `allow_schema_shrink: true`, the
/// reconcile commit bumps `c:F:` to v2 in the same batch that writes the
/// first tombstone TLV. A v1 binary refuses to open a v2 catalog.
pub(super) const CATALOG_FORMAT_V1: u64 = 1;
pub(super) const CATALOG_FORMAT_V2: u64 = 2;
/// Bumped the first time a row is renamed. v1 catalogs that never
/// shrank stay at v1; v2 catalogs that never renamed stay at v2.
pub(super) const CATALOG_FORMAT_V3: u64 = 3;
/// Bumped the first time a field-type change is applied. Earlier-format
/// catalogs that never change a field type stay at their current version.
pub(super) const CATALOG_FORMAT_V4: u64 = 4;
/// Set by the first successful `rename_field` (card 3/5 phase 2). Pure
/// marker — `c:F:` only — so v4 readers refuse to open a v5 catalog (the
/// pre-rename binary cannot resolve `<old>` to a field that has been
/// renamed away).
pub(super) const CATALOG_FORMAT_V5: u64 = 5;
pub(super) const CATALOG_FORMAT_CURRENT: u64 = CATALOG_FORMAT_V5;

/// Per-row record format version. Future phases may bump for rows that
/// carry semantic-meaning TLVs phase 1 can't interpret.
pub(super) const RECORD_FORMAT_V1: u8 = 0x01;

// Value-kind discriminants (byte 1 of every catalog value).
pub(super) const KIND_ID_ENTRY: u8 = 0x01;
pub(super) const KIND_COUNTER: u8 = 0x02;
pub(super) const KIND_MARKER: u8 = 0x03;
/// Value kind for a shadow-field migration plan record (`c:P:<id>`,
/// card 1/5). Its own decoder; `decode_id_entry`/`decode_counter` reject
/// it via the WrongValueKind arm so a stray plan row can't be misread.
pub(super) const KIND_MIGRATION_PLAN: u8 = 0x04;
/// Value kind for a per-partition migration cursor (`c:S:<plan><idx>`,
/// card 3/5). A fixed-layout framed value (no TLV) — a torn write
/// decode-FAILS cleanly rather than silently misparsing the cursor.
pub(super) const KIND_PARTITION_CURSOR: u8 = 0x05;
/// Value kind for a quarantine sidecar record (`c:Q:<plan><object_id>`,
/// card 4/5) — a row whose converter failed under the Quarantine policy.
pub(super) const KIND_QUARANTINE: u8 = 0x06;

// TLV tags inside id-entry bodies (phase 1).
pub(super) const TLV_ID: u8 = 0x01;
pub(super) const TLV_ASSIGNED_AT: u8 = 0x02;
pub(super) const TLV_ASSIGNED_BY: u8 = 0x03;
pub(super) const TLV_KIND: u8 = 0x04;

// TLV tags inside id-entry bodies (phase 2 — tombstones).
pub(super) const TLV_STATUS:         u8 = 0x10;
pub(super) const TLV_RETIRED_AT_MS:  u8 = 0x11;
pub(super) const TLV_RETIRED_REASON: u8 = 0x13;
// 0x12 (`retired_at_version`), 0x14 (`retired_by_format`), 0x15
// (`retired_by_actor`), 0x16 (`retired_note`) are reserved for follow-on
// cards. The decoder treats every tag from 0x10-0x1F as a known range —
// if a tag we don't recognise appears here, it's preserved verbatim in
// `unknown_tlvs` and round-tripped on rewrite, so a future binary's row
// survives a phase-2 reopen-and-rewrite cycle byte-for-byte.

// `assigned_by` payload values.
pub(super) const ASSIGNED_BY_BACKFILL: u8 = 0;
pub(super) const ASSIGNED_BY_FRESH: u8 = 1;

// Tombstone status payload values for TLV_STATUS (0x10).
pub(super) const STATUS_LIVE:       u8 = 0x00;
pub(super) const STATUS_TOMBSTONED: u8 = 0x01;
// 0x02 reserved for future "RetiringInProgress"; the decoder refuses
// any other value rather than guess.

// Retirement reason payload values for TLV_RETIRED_REASON (0x13).
pub(super) const REASON_EXPLICIT_SHRINK:        u8 = 0x01;
pub(super) const REASON_CASCADE_PARENT_RETIRED: u8 = 0x02;
// 0x03 reserved for card 4/5 kind-change forced retirement.

// TLV tags inside id-entry bodies (phase 3 — renames).
//
// 0x20 carries a packed `previous_names` chain: u8 count followed by
// `count` RenameRecord structs (each: u16 from_len + utf8 + u16 to_len
// + utf8 + u64 BE timestamp). Most-recent first. Capped at
// MAX_RENAME_HISTORY entries.
// 0x21 mirrors the head-of-chain timestamp for cheap "last touched"
// reads (u64 BE unix millis).
// 0x22-0x2F reserved for follow-on cards (renamed_by_actor, the field-
// rename verb that lands once zone-map keys are field-id-keyed, etc.).
pub(super) const TLV_PREVIOUS_NAMES:      u8 = 0x20;
pub(super) const TLV_LAST_RENAMED_AT_MS:  u8 = 0x21;

// TLV tags inside id-entry bodies (phase 4 — field-type changes).
//
// 0x30 carries a packed `type_change_history` chain: u8 count followed
// by `count` TypeChangeRecord structs (each: u8 from_kind + u8 to_kind
// + u64 BE wall_time_unix_ms). Most-recent first. Capped at
// MAX_TYPE_CHANGE_HISTORY entries. Card 4/5 only writes this tag on
// scalar field rows; relation fields' kind byte is RELATION and never
// changes via this verb.
//
// 0x31 mirrors the head-of-chain timestamp for cheap "last touched"
// reads (u64 BE unix millis).
//
// 0x32-0x3F reserved for follow-on cards (resumable cursor, error
// policy, parallelism state, etc. — see the design synthesis).
pub(super) const TLV_TYPE_CHANGE_HISTORY: u8 = 0x30;
pub(super) const TLV_LAST_TYPE_CHANGE_AT_MS: u8 = 0x31;

/// Per-row cap on the type-change audit chain. Operators in practice
/// migrate a single field type once or twice across a database's
/// lifetime; 16 is generous and keeps the TLV body small.
pub(super) const MAX_TYPE_CHANGE_HISTORY: usize = 16;

/// Per-row cap on the rename audit chain. Operators in practice rename
/// a single type a handful of times across a database's lifetime; 32 is
/// generous and keeps each TLV body under ~3KB at maximum-length names.
pub(super) const MAX_RENAME_HISTORY: usize = 32;

// Bounded retry budget on WriteConflict during catalog commits.
// Concurrent opens fight over the digest write (always present in
// reconcile commits) and the catalog header writes (always present in
// backfill commits). 8 retries is far more than realistic contention.
pub(super) const COMMIT_RETRY_BUDGET: usize = 8;

// =====================================================================
// Shadow-field migration plan records (card 1/5)
//
// `c:P:<plan_id BE>` → [RECORD_FORMAT_V1][KIND_MIGRATION_PLAN]
//   [u16 BE body_len][TLV body]. One row per chunked field-type
// migration; survives restart to drive auto-resume. The TLV body is
// unknown-tag preserving (mirroring the id-entry codec) so cards 2/4 can
// add fields (double-write armed, error policy, quarantine cursor)
// without a record-format bump or a card-1 binary mangling the row.
// =====================================================================
pub(super) const TLV_MP_TYPE_NAME: u8 = 0x01;
pub(super) const TLV_MP_FIELD_NAME: u8 = 0x02;
pub(super) const TLV_MP_FIELD_ID: u8 = 0x03;
pub(super) const TLV_MP_SRC_KIND: u8 = 0x04;
pub(super) const TLV_MP_TARGET_KIND: u8 = 0x05;
pub(super) const TLV_MP_STATUS: u8 = 0x06;
pub(super) const TLV_MP_CURSOR: u8 = 0x07;
pub(super) const TLV_MP_CHUNK_SIZE: u8 = 0x08;
pub(super) const TLV_MP_CREATED_AT_MS: u8 = 0x09;
pub(super) const TLV_MP_CONVERTER_NAME: u8 = 0x0A;
pub(super) const TLV_MP_CONVERTER_VERSION: u8 = 0x0B;
pub(super) const TLV_MP_OBJECTS_CONVERTED: u8 = 0x0C;
// Card 2 (online migration) additions, in the 0x20-0x3F reserved range so a
// card-1 binary round-trips them verbatim and decodes their absence as the
// card-1 defaults (phase=Converting, cutover_cursor=0).
pub(super) const TLV_MP_PHASE: u8 = 0x20;
pub(super) const TLV_MP_CUTOVER_CURSOR: u8 = 0x21;
// Card 3 (parallel workers) — coordinated band split so card 4 doesn't collide:
//   0x22-0x23 = card 3 (parallel_degree, id_upper_bound)
//   0x24-0x2F = reserved for card 4 (error_policy, quarantine cursor)
// `parallel_degree` PRESENCE is the discriminator between a parallel (card-3)
// plan and a legacy single-cursor (card-1/2) plan — NOT a U==0 sentinel. A
// card-1/2 row has neither tag and decodes as `parallel_degree=None`,
// `id_upper_bound=0`. Unknown tags are preserved verbatim and round-tripped.
pub(super) const TLV_MP_PARALLEL_DEGREE: u8 = 0x22;
pub(super) const TLV_MP_ID_UPPER_BOUND: u8 = 0x23;
// Card 4 (ErrorPolicy + quarantine + dry-run) — 0x24-0x2F band. Absent on a
// card-1/2/3 row → decode as Stop / not-dry-run / 0 errors / default cap.
pub(super) const TLV_MP_ERROR_POLICY: u8 = 0x24;
pub(super) const TLV_MP_DRY_RUN: u8 = 0x25;
pub(super) const TLV_MP_ERROR_COUNT: u8 = 0x26;
pub(super) const TLV_MP_QUARANTINE_CAP: u8 = 0x27;

// MigrationStatus payload bytes for TLV_MP_STATUS. The decoder refuses
// any other value rather than guess.
pub(super) const MP_STATUS_PENDING: u8 = 0x00;
pub(super) const MP_STATUS_RUNNING: u8 = 0x01;
pub(super) const MP_STATUS_COMPLETED: u8 = 0x02;
pub(super) const MP_STATUS_CANCELLED: u8 = 0x03;
pub(super) const MP_STATUS_FAILED: u8 = 0x04;
pub(super) const MP_STATUS_AWAITING_CONVERTER: u8 = 0x05;
// Card 4: a dry-run finished — settled + terminal, but the catalog kind was NOT
// flipped (distinct from Completed so no reader mistakes a preflight for a real
// migration). Non-quiescing (the hook was never armed for a dry-run).
pub(super) const MP_STATUS_DRY_RUN_COMPLETED: u8 = 0x06;

// ErrorPolicy payload bytes for TLV_MP_ERROR_POLICY (card 4).
pub(super) const MP_ERROR_POLICY_STOP: u8 = 0x00;
pub(super) const MP_ERROR_POLICY_SKIP_AND_LOG: u8 = 0x01;
pub(super) const MP_ERROR_POLICY_QUARANTINE: u8 = 0x02;

// MigrationPhase payload bytes for TLV_MP_PHASE.
pub(super) const MP_PHASE_CONVERTING: u8 = 0x00;
pub(super) const MP_PHASE_CUTTING_OVER: u8 = 0x01;
// Card 5: a terminal cancel is rolling back (stripping `<field>__shadow`
// siblings). Durable so a crash mid-rollback resumes the strip, not the
// forward migration.
pub(super) const MP_PHASE_ROLLING_BACK: u8 = 0x02;

/// Default per-migration quarantine cap (card 4). Exceeding it auto-STOPS the
/// migration (parks `Failed`) — a tripwire against a runaway error field (e.g. a
/// forgotten NULL case) flooding `c:Q:`. Overridable per migration (0 → this).
pub(super) const DEFAULT_QUARANTINE_CAP: u64 = 100_000;

/// Default objects processed per chunk commit. Bounds each chunk's
/// `put_batch` + fsync while amortizing the per-chunk lock/scan overhead;
/// cancel latency is `<= chunk_size` rows. Overridable per migration.
pub(crate) const DEFAULT_MIGRATION_CHUNK_SIZE: u64 = 1024;

/// Upper clamp on a migration's parallel backfill degree (card 3/5). One worker
/// thread per partition; the object-id range `[1, id_upper_bound)` is split into
/// this many contiguous spans. Bounded so a hostile/garbage value can't spawn an
/// unreasonable thread count or overflow the `u8` partition index.
pub(crate) const MAX_PARALLEL_DEGREE: u8 = 64;

/// Discriminants stored in TLV 0x04 of every field/relation id-entry.
/// Catches scalar-type swaps (Int → String) and scalar↔relation flips
/// at open time instead of letting on-disk values be silently
/// reinterpreted under the new kind.
pub(super) mod kind_byte {
    pub const UNSET: u8 = 0x00;
    pub const SCALAR_STRING: u8 = 0x01;
    pub const SCALAR_U32: u8 = 0x02;
    pub const SCALAR_U64: u8 = 0x03;
    pub const SCALAR_I32: u8 = 0x04;
    pub const SCALAR_I64: u8 = 0x05;
    pub const SCALAR_F32: u8 = 0x06;
    pub const SCALAR_F64: u8 = 0x07;
    pub const SCALAR_BOOL: u8 = 0x08;
    pub const SCALAR_DATETIME: u8 = 0x09;
    pub const SCALAR_BYTES: u8 = 0x0A;
    pub const SCALAR_JSON: u8 = 0x0B;
    pub const VECTOR: u8 = 0x40;
    pub const RELATION: u8 = 0x80;
}
