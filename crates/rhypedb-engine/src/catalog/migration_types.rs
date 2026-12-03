//! The types a schema migration is described and reported with: rename and
//! field-type-change verbs, row converters, [`MigrationReport`],
//! [`MigrationStatus`], [`ErrorPolicy`], [`MigrationPhase`] and the durable
//! [`MigrationPlan`] record.

use crate::error::EngineResult;
use bytes::Bytes;

use super::*;

// =====================================================================
// RENAME — type rename verb (card 3/5)
//
// Scope: card 3/5 ships rename_type only. rename_field is deferred to
// a follow-on card that also addresses zone-map name-hash keying —
// renaming a field today would orphan the zone-map columns embedded
// in existing SSTs (which are hashed by field-name string), producing
// silent empty results from queries that should match. Type rename
// has no such problem: field names (and therefore zone-map keys, cover
// blob keys, and index hashes) stay unchanged.
// =====================================================================

/// One rename verb in a migration plan. Card 3/5 phase 1 shipped only
/// the `Type` variant (rename_field was deferred because SST v4 zone-map
/// columns were keyed by FNV(field_name) — a field rename would have
/// silently corrupted zone pruning). With SST v5 keying zone columns by
/// the stable catalog field_id, `Field` is now safe to land.
#[derive(Debug, Clone)]
pub(crate) enum RenameVerb {
    Type { old: String, new: String },
    Field {
        type_name: String,
        old: String,
        new: String,
    },
}

/// A field-type change verb. Card 4/5 phase 1 only supports plain
/// scalar fields (no `@indexed`, `@unique`, `@vectorize`, no relation
/// kinds). Each of those carries follow-on work the synthesis spelled
/// out in detail.
pub(crate) struct FieldTypeChangeVerb {
    pub type_name: String,
    pub field_name: String,
    pub target_kind: u8,
    /// User-supplied per-row converter. `Fn(object_id, old_value)`.
    pub converter: RowConverter,
}

/// Per-row value converter for a field-type change:
/// `Fn(object_id, old_value) -> new_value`.
pub(crate) type RowConverter =
    Box<dyn Fn(u64, &crate::object::Value) -> EngineResult<crate::object::Value> + Send + Sync>;

/// Shared, resumable converter held in the per-`Database` registry
/// (shadow-field card 1). `Arc` (not `Box`) so the same converter resolves
/// at create AND at resume after restart, and is carried across the
/// `_consuming` rebuild. Resolved by `(name, version)` pinned in the plan.
pub(crate) type RegisteredConverter = std::sync::Arc<
    dyn Fn(u64, &crate::object::Value) -> EngineResult<crate::object::Value> + Send + Sync,
>;

/// One entry in the report a successful migrate returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenamePair {
    pub from: String,
    pub to: String,
    pub id: u64,
}

#[derive(Debug, Clone, Default)]
pub struct MigrationReport {
    pub renamed_types: Vec<RenamePair>,
    pub renamed_fields: Vec<FieldRenamePair>,
    pub field_type_changes: Vec<FieldTypeChangePair>,
    pub catalog_format_before: u64,
    pub catalog_format_after: u64,
}

/// Lifecycle status of a chunked field-type migration plan (`c:P:<id>`).
///
/// While `quiesces()` is true the plan is unsettled: the card-2 double-write
/// hook stays armed (writes to the migrating field still need a shadow stamped,
/// or fail closed if the converter is unresolved). `is_terminal` means the
/// worker is not running and will not auto-resume on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigrationStatus {
    /// Committed; worker not yet started (or not yet observed). Hook armed.
    Pending,
    /// Worker is backfilling shadows (or cutting over). Hook armed.
    Running,
    /// All rows converted + cut over, catalog kind flipped, hook disarmed. Terminal.
    Completed,
    /// Operator-cancelled. Hook disarmed; field left partially
    /// converted (read-tolerant). Terminal.
    Cancelled,
    /// Worker hit an unrecoverable error. Hook stays armed (writes to the field
    /// keep failing closed) for inspection. Terminal (no auto-resume).
    Failed,
    /// Resume found the pinned converter missing or version-changed.
    /// Parked until re-registered or cancelled. Hook armed; resumable.
    AwaitingConverter,
    /// Card 4: a `dry_run` migration finished. Settled + terminal, but the
    /// catalog kind was NOT flipped and no `o:`/`c:Q:` writes happened — distinct
    /// from `Completed` so no reader mistakes a preflight for a real migration.
    /// Non-quiescing (the hook was never armed for a dry-run, so nothing to keep
    /// armed); the record is kept only for observability of the estimate.
    DryRunCompleted,
}

#[allow(dead_code)] // is_terminal wired into auto-resume (increment 4)
impl MigrationStatus {
    pub(super) fn to_byte(self) -> u8 {
        match self {
            MigrationStatus::Pending => MP_STATUS_PENDING,
            MigrationStatus::Running => MP_STATUS_RUNNING,
            MigrationStatus::Completed => MP_STATUS_COMPLETED,
            MigrationStatus::Cancelled => MP_STATUS_CANCELLED,
            MigrationStatus::Failed => MP_STATUS_FAILED,
            MigrationStatus::AwaitingConverter => MP_STATUS_AWAITING_CONVERTER,
            MigrationStatus::DryRunCompleted => MP_STATUS_DRY_RUN_COMPLETED,
        }
    }

    pub(super) fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            MP_STATUS_PENDING => MigrationStatus::Pending,
            MP_STATUS_RUNNING => MigrationStatus::Running,
            MP_STATUS_COMPLETED => MigrationStatus::Completed,
            MP_STATUS_CANCELLED => MigrationStatus::Cancelled,
            MP_STATUS_FAILED => MigrationStatus::Failed,
            MP_STATUS_AWAITING_CONVERTER => MigrationStatus::AwaitingConverter,
            MP_STATUS_DRY_RUN_COMPLETED => MigrationStatus::DryRunCompleted,
            _ => return None,
        })
    }

    /// Worker is not running and will not auto-resume on its own.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            MigrationStatus::Completed
                | MigrationStatus::Cancelled
                | MigrationStatus::Failed
                | MigrationStatus::DryRunCompleted
        )
    }

    /// True while the plan is unsettled — the double-write hook must stay armed.
    /// `Completed`/`Cancelled`/`DryRunCompleted` settle it; `Failed` stays
    /// unsettled so a half-converted field keeps failing writes closed before
    /// inspection. (Name kept for back-compat; card 2 replaced type-wide quiesce
    /// with the field-scoped double-write hook.)
    pub fn quiesces(self) -> bool {
        !matches!(
            self,
            MigrationStatus::Completed
                | MigrationStatus::Cancelled
                | MigrationStatus::DryRunCompleted
        )
    }

    /// Eligible for the worker to (re)drive: `Pending` or `Running`.
    pub fn is_drivable(self) -> bool {
        matches!(self, MigrationStatus::Pending | MigrationStatus::Running)
    }
}

/// Per-migration policy for per-row CONVERTER failures (card 4/5). Governs ONLY
/// `FieldTypeChangeConverterFailed`; a structural `MigrationRowUnexpectedKind`
/// (on-disk vs catalog kind disagreement) or `FieldTypeChangeConverterReturnedWrongKind`
/// (converter-contract violation) ALWAYS halts regardless of policy. Immutable
/// after create.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorPolicy {
    /// First converter failure halts all partitions; no cutover. (Default —
    /// matches card-1/2/3 single-commit semantics.)
    Stop,
    /// Converter failure is counted, the row is left unchanged, the migration
    /// continues. Cutover may proceed (errored rows stay source-shape).
    SkipAndLog,
    /// Converter failure is recorded to `c:Q:` (source preserved) and the
    /// migration continues. Cutover refuses until every quarantine row is
    /// resolved (retried) or cleared.
    Quarantine,
}

impl ErrorPolicy {
    pub(super) fn to_byte(self) -> u8 {
        match self {
            ErrorPolicy::Stop => MP_ERROR_POLICY_STOP,
            ErrorPolicy::SkipAndLog => MP_ERROR_POLICY_SKIP_AND_LOG,
            ErrorPolicy::Quarantine => MP_ERROR_POLICY_QUARANTINE,
        }
    }

    pub(super) fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            MP_ERROR_POLICY_STOP => ErrorPolicy::Stop,
            MP_ERROR_POLICY_SKIP_AND_LOG => ErrorPolicy::SkipAndLog,
            MP_ERROR_POLICY_QUARANTINE => ErrorPolicy::Quarantine,
            _ => return None,
        })
    }
}

/// A persisted chunked field-type migration (`c:P:<plan_id>`), the card-2
/// state machine's durable record. Survives restart; auto-resume rebuilds
/// the worker + the double-write hook from these rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MigrationPlan {
    pub plan_id: u64,
    pub type_name: String,
    pub field_name: String,
    /// Stable catalog field id, pinned at create so a concurrent rename
    /// can't misdirect the migration.
    pub field_id: u64,
    pub src_kind: u8,
    pub target_kind: u8,
    pub status: MigrationStatus,
    /// Highest `object_id` whose conversion is durably committed. Resume
    /// re-scans strictly after this id; `0` = not started. Because a torn
    /// chunk write can leave converted blobs with the cursor un-advanced,
    /// re-scan from here relies on per-row idempotency-on-target.
    pub cursor: u64,
    pub chunk_size: u64,
    pub created_at_ms: u64,
    /// Name the converter is resolved by from the per-`Database` registry
    /// at create AND resume. `version` is pinned so a same-name converter
    /// with changed semantics parks `AwaitingConverter` instead of running.
    pub converter_name: String,
    pub converter_version: u32,
    /// Observability only — completion is proven by a positive exhaustion
    /// scan, never by this counter (a torn re-scan can double-count).
    pub objects_converted: u64,
    /// Card 2: which phase of the online migration this plan is in.
    /// `Converting` = the worker is backfilling `<field>__shadow` siblings (or
    /// done backfilling, awaiting cutover). `CuttingOver` = the cutover pass is
    /// renaming `<field>__shadow` → `<field>` per object. A crash mid-cutover
    /// re-resumes the rename pass, NOT the converter (they are not
    /// interchangeable). Card-1 rows (no TLV) decode as `Converting`.
    pub phase: MigrationPhase,
    /// Card 2: highest `object_id` whose CUTOVER rename is durably committed —
    /// a cursor dedicated to the cutover pass, distinct from `cursor` (the
    /// conversion scan). `0` = cutover not started. Card-1 rows decode as `0`.
    pub cutover_cursor: u64,
    /// Card 3: number of parallel backfill partitions (`1..=64`). `Some(n)` marks
    /// a parallel plan whose Converting-phase cursors live in `c:S:<plan><idx>`
    /// keys (the legacy `cursor` field is unused, left 0). `None` = a legacy
    /// card-1/2 single-worker plan whose cursor is the `cursor` field. PINNED at
    /// create; resume recomputes identical partition boundaries from it, so the
    /// operator can't change it mid-migration.
    pub parallel_degree: Option<u8>,
    /// Card 3: exclusive upper bound on pre-existing object ids — the snapshot of
    /// `next_object_id` taken (under `migration_lock.write()`, after the hook is
    /// armed) at create. The backfill partitions cover `[1, id_upper_bound)`;
    /// objects created during the migration are born with the shadow via the
    /// double-write hook. Their ids are `>= id_upper_bound` (no worker touches
    /// them), except a `WriteTxn` create's, whose id may have been taken before
    /// the plan: a worker visiting such a row finds its shadow current and
    /// skips it.
    /// `0` on a legacy plan (no partitions).
    pub id_upper_bound: u64,
    /// Card 4: per-row converter-failure policy. PINNED at create (immutable —
    /// the SkipAndLog cutover-skip soundness depends on it). Card-1/2/3 rows
    /// decode as `Stop`.
    pub error_policy: ErrorPolicy,
    /// Card 4: a preflight that runs the converter over every row, counting
    /// `objects_converted`/`error_count`, but writes NOTHING to `o:`/`c:Q:` and
    /// never cuts over (no hook armed). Card-1/2/3 rows decode as `false`.
    pub dry_run: bool,
    /// Card 4: number of rows whose converter failed (summed from the durable
    /// per-partition `c:S:` `errors` at finalize — re-scan-proof like
    /// `objects_converted`, NOT a free-running counter). Observability + the
    /// cutover gate's coarse signal. Card-1/2/3 rows decode as `0`.
    pub error_count: u64,
    /// Card 4: cap on quarantined/errored rows; exceeding it parks the migration
    /// `Failed` (tripwire vs a runaway error field). `0` → `DEFAULT_QUARANTINE_CAP`.
    pub quarantine_cap: u64,
    /// Forward-compat: TLV tags this binary doesn't recognise, preserved
    /// verbatim so a card-2/4 row round-trips through a card-1 binary.
    pub unknown_tlvs: Vec<(u8, Bytes)>,
}

/// Phase of an online (card-2) chunked field-type migration. Persisted in the
/// `c:P:` plan record so a crash resumes the correct pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigrationPhase {
    /// Backfilling `<field>__shadow` siblings (or done, awaiting cutover).
    Converting,
    /// Renaming `<field>__shadow` → `<field>` per object (cutover in progress).
    CuttingOver,
    /// Card 5: a terminal cancel is in progress — stripping every
    /// `<field>__shadow` sibling back off the `o:` blobs (the source field is
    /// untouched, so the migration rolls back losslessly). The hook stays armed
    /// until the strip completes, then the plan settles `Cancelled`.
    RollingBack,
}

impl MigrationPhase {
    pub(super) fn to_byte(self) -> u8 {
        match self {
            MigrationPhase::Converting => MP_PHASE_CONVERTING,
            MigrationPhase::CuttingOver => MP_PHASE_CUTTING_OVER,
            MigrationPhase::RollingBack => MP_PHASE_ROLLING_BACK,
        }
    }
    pub(super) fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            MP_PHASE_CONVERTING => MigrationPhase::Converting,
            MP_PHASE_CUTTING_OVER => MigrationPhase::CuttingOver,
            MP_PHASE_ROLLING_BACK => MigrationPhase::RollingBack,
            _ => return None,
        })
    }
}

/// One field rename, included in the report. `type_name` is the (possibly
/// already-renamed) parent type the field hangs off of. `field_id` is the
/// stable catalog id, preserved by the rename.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldRenamePair {
    pub type_name: String,
    pub from: String,
    pub to: String,
    pub field_id: u64,
    /// PER-VERB count of object FieldMaps rewritten. In a multi-verb plan that
    /// chains renames of one type, the SAME physical object is counted once per
    /// verb that touches it — this is an operation count, not a distinct-object
    /// count (summing across a chain's pairs over-counts). Same for
    /// `covers_rewritten`.
    pub objects_rewritten: u64,
    /// Count of `r:*` reverse-edge cover blobs whose embedded source-side
    /// FieldMap was rewritten in the same atomic batch as the catalog row
    /// and object rewrites. Each rev_edge from an object of this type via a
    /// forward 1:1 or 1:N relation gets rewritten exactly once.
    pub covers_rewritten: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldTypeChangePair {
    pub type_name: String,
    pub field_name: String,
    pub from_kind: u8,
    pub to_kind: u8,
    pub field_id: u64,
    pub objects_converted: u64,
}
