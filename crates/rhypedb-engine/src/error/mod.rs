//! The engine's error types: [`EngineError`] here, [`CatalogError`] in
//! [`catalog`].

mod catalog;

pub use catalog::CatalogError;
use thiserror::Error;

pub type EngineResult<T> = Result<T, EngineError>;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("storage error: {0}")]
    Storage(#[from] rhypedb_storage::Error),

    #[error("schema error: {0}")]
    Schema(#[from] rhypedb_schema::SchemaError),

    #[error("catalog error: {0}")]
    Catalog(#[from] CatalogError),

    #[error("logical export/import error: {0}")]
    Logical(#[from] crate::logical::LogicalError),

    #[error(
        "logical export refused: a field-type migration is in flight ({migrating_fields} field(s)) — \
         stored values diverge from the declared schema mid-migration; retry once it completes"
    )]
    ExportWhileMigrating { migrating_fields: usize },

    #[error("type not found: {0}")]
    TypeNotFound(String),

    /// The embedding model for a `.similar` text query (or a `@vectorize`
    /// field's background embed) could not be loaded or used — e.g. the
    /// model is still downloading, the load previously failed and is in
    /// backoff, or this binary was built without the `fastembed` feature.
    /// Distinct from `TypeNotFound`/`FieldNotFound`: the field and model name
    /// are valid, the model itself is unavailable right now. See
    /// `Vectorizer::model_error`/`model_loaded` (surfaced under `vectorizer`
    /// on `GET /status`) for the background worker's view of the same state.
    #[error("embedding model unavailable: {0}")]
    ModelUnavailable(String),

    #[error("object not found: {type_name}:{object_id}")]
    ObjectNotFound { type_name: String, object_id: u64 },

    #[error(
        "object {type_name}:{object_id} already exists; an additive restore will not \
         overwrite it (import into a fresh database instead)"
    )]
    RestoreObjectExists { type_name: String, object_id: u64 },

    #[error("field not found: '{field}' on type '{type_name}'")]
    FieldNotFound { type_name: String, field: String },

    #[error("type mismatch for field '{field}': expected {expected}, got {got}")]
    TypeMismatch {
        field: String,
        expected: String,
        got: String,
    },

    #[error("unique constraint violated: {type_name}.{field} = {value}")]
    UniqueViolation {
        type_name: String,
        field: String,
        value: String,
    },

    #[error(
        "delete denied: {type_name}:{object_id} is referenced by {referencing_type}.{referencing_field}"
    )]
    DeleteDenied {
        type_name: String,
        object_id: u64,
        referencing_type: String,
        referencing_field: String,
    },

    #[error("write conflict")]
    WriteConflict,

    /// A create found an object already stored under the id it was given.
    /// Ids come from the database's counter, so this means a restore with
    /// caller-chosen ids took it between allocation and commit. Nothing of
    /// the write was applied.
    #[error("object {type_name}:{object_id} already exists; the create was not applied")]
    ObjectIdTaken { type_name: String, object_id: u64 },

    /// A guarded operation of a [`WriteTxn`](crate::database::WriteTxn) found
    /// its object missing, or its guard rejected the object. The whole
    /// transaction is aborted: nothing of it was applied. `op` is the
    /// operation's index, in the order the operations were added.
    #[error("transaction aborted: the guard of operation {op} rejected its object")]
    TransactionGuardRejected { op: usize },

    /// `.matches` named a field that has no `@fulltext` directive (or is not
    /// a String). Mirrors the `@vectorize` requirement on `.similar`.
    #[error(
        "full-text search requires a @fulltext field: '{type_name}.{field}' has no @fulltext          directive (add `@fulltext` to the schema, or use `.filter(.{field}.contains(...))` for          an unindexed substring match)"
    )]
    FulltextNotEnabled { type_name: String, field: String },

    /// The `.matches` query text is malformed or unusable on this field.
    #[error("invalid full-text query: {0}")]
    FulltextQuery(String),

    /// A prefix clause (`term*`) expands to more distinct indexed terms than
    /// the cap allows. Like the query governor's limits, this is a "the query
    /// is too expensive, narrow it" refusal, not a malformed query: the same
    /// prefix is fine over a smaller vocabulary. `term` is the posting key as
    /// written in the query, with its `*` (`"cam*"`).
    #[error("invalid full-text query: prefix term \"{term}\" matches more than {cap} indexed terms; use a longer prefix")]
    FulltextPrefixTooBroad { term: String, cap: usize },

    /// `.matches` on a field whose index is still being built (the directive
    /// was added to — or reconfigured on — a populated type; the background
    /// backfill has not finished). Carries progress for the caller.
    #[error(
        "full-text index for '{type_name}.{field}' is still building ({indexed} of {total} objects \
         indexed); retry shortly — progress is reported under `fulltext` on GET /status"
    )]
    FulltextIndexBuilding {
        type_name: String,
        field: String,
        indexed: u64,
        total: u64,
    },

    /// A search would examine more posting rows than the caller's budget
    /// allows (the query governor's examined-rows cap). Raised before any
    /// posting is decoded.
    #[error(
        "full-text search on '{type_name}.{field}' would examine more than {limit} posting rows; \
         use rarer terms, `+` required terms, or a narrower candidate set"
    )]
    FulltextScanBudgetExceeded {
        type_name: String,
        field: String,
        limit: u64,
    },

    /// A search's postings scan ran past the caller's wall-clock deadline.
    #[error("full-text search on '{type_name}.{field}' exceeded its time budget")]
    FulltextDeadlineExceeded { type_name: String, field: String },

    /// An ordered page was asked of an index the type does not declare
    /// (`Database::ordered_page`). Declare it with a type-level `@index(...)`,
    /// or sort with `Database::order_objects`.
    #[error("type '{type_name}' declares no {wanted} for this ordered read")]
    NoOrderedIndex { type_name: String, wanted: String },

    /// A page cursor that is not one this server issued, or that belongs to
    /// another ordering (type, field or direction). A client mistake.
    #[error("invalid page cursor: {0}")]
    InvalidPageCursor(String),

    /// `order_by` named a field with no total order (`Json`, a relation or a
    /// vector).
    #[error("cannot order by '{type_name}.{field}': only scalar fields other than Json have an order")]
    NotOrderable { type_name: String, field: String },

    /// The schema declares an ordered index over a field that an unsettled
    /// type-change migration is rewriting. The migration rewrites objects but
    /// not index entries, so the index would go stale. Open with the index
    /// left out until the migration settles, then add it.
    #[error(
        "'{qualified}' is in an @index but type-change migration {plan_id} on it has not settled; \
         add the index after the migration completes or is cancelled"
    )]
    OrderedIndexOverMigratingField { qualified: String, plan_id: u64 },

    /// An ordered index disagrees with the objects it indexes: on-disk
    /// corruption, or a bug.
    #[error("ordered index corrupt for '{type_name}': {detail}")]
    OrderedIndexCorrupt { type_name: String, detail: String },

    /// A posting row could not be decoded — on-disk corruption of the index.
    #[error("full-text index corrupt for '{type_name}.{field}': {detail}")]
    FulltextIndexCorrupt {
        type_name: String,
        field: String,
        detail: String,
    },

    /// The named type was retired (tombstoned) via a previous
    /// schema-shrink open. Its on-disk data is unreachable through
    /// every public API. The error carries enough metadata that the
    /// operator can confirm "yes, this is the one we dropped on date
    /// X" without consulting a separate audit log.
    #[error(
        "type {name:?} (id={id}) was retired at {retired_at_unix_ms} ms — its data is no longer accessible; update your schema or restore from a backup taken before retirement"
    )]
    TypeRetired {
        name: String,
        id: u64,
        retired_at_unix_ms: u64,
    },

    /// The named field on a still-live parent type was retired via a
    /// previous schema-shrink open. Reads against objects of the parent
    /// type still succeed but strip this field from the returned
    /// FieldMap; APIs that NAME the field error with this variant.
    #[error(
        "field {type_name:?}.{field:?} (id={field_id}) was retired at {retired_at_unix_ms} ms — reads via this name are no longer valid; the parent type's objects are still accessible but the field is stripped from results"
    )]
    FieldRetired {
        type_name: String,
        field: String,
        field_id: u64,
        retired_at_unix_ms: u64,
    },

    /// The named relation was retired. Traversal through it returns
    /// an empty edge set; APIs that NAME the relation (e.g. `link`,
    /// `unlink`) error with this variant.
    #[error(
        "relation {type_name:?}.{relation:?} (id={relation_id}) was retired at {retired_at_unix_ms} ms — traversal yields no edges; the parent type's objects are still accessible"
    )]
    RelationRetired {
        type_name: String,
        relation: String,
        relation_id: u64,
        retired_at_unix_ms: u64,
    },

    /// `link` / `unlink` named an `@inverse` relation field. An inverse field
    /// has no edges of its own: it is read through the reverse edges of the
    /// forward relation it names, so an edge written under it would be one no
    /// read returns. The relation is linked from the forward side instead.
    #[error(
        "{type_name}.{field} is the @inverse of {forward_type}.{forward_field}; link from the \
         other side: set {forward_field} on the {forward_type} object"
    )]
    InverseFieldNotLinkable {
        type_name: String,
        field: String,
        forward_type: String,
        forward_field: String,
    },

    /// A method was called on a `Database` handle that has been
    /// migrated away — one of the `_consuming` migrate variants
    /// returned a fresh `Arc<Database>` and marked this one as
    /// dead. The caller should be using the new handle. The error
    /// is a guardrail against stale-cache reads (the old schema /
    /// field_ids / indexed_fields are no longer valid for the
    /// underlying storage shape).
    #[error("database handle has been migrated away — switch to the Arc returned by the migrate verb")]
    DatabaseMigratedAway,

    /// `create_field_type_migration` was asked for a converter `(name,
    /// version)` that is not in this `Database`'s converter registry. Fail
    /// fast at create rather than persist a plan that can never run; the
    /// operator must `register_converter` first. (After a restart a plan
    /// whose converter is missing parks `AwaitingConverter` instead — at
    /// create time we have no plan to park.)
    #[error("no converter registered as ({name}, v{version}); call register_converter before creating the migration")]
    ConverterNotRegistered { name: String, version: u32 },

    /// `resume_field_type_migration` was given a plan id with no `c:P:`
    /// record.
    #[error("no migration plan with id {plan_id}")]
    MigrationPlanNotFound { plan_id: u64 },

    /// A write touched a field with an in-flight chunked migration (card 2)
    /// whose converter is not registered in this `Database` (e.g. a fresh open
    /// before `register_converter`). The write is rejected — FAIL CLOSED —
    /// rather than land a source-only value with no shadow, which cutover would
    /// later refuse. Register the converter to lift this; it is scoped to
    /// exactly the open-to-register window.
    #[error("field {type_name}.{field} is migrating under plan {plan_id} but its converter is not registered; register it before writing")]
    MigrationFieldConverterUnresolved {
        type_name: String,
        field: String,
        plan_id: u64,
    },

    /// On open, an in-flight migration plan was found but the schema passed
    /// to `open` still declares the field at its OLD (source) type. Driving
    /// the migration would flip the catalog to the target kind while this
    /// handle validates writes against the source kind — silent corruption.
    /// Reopen with the schema where the field has the TARGET type to let
    /// auto-resume finish the cutover.
    #[error(
        "migration plan {plan_id} is resuming a change to kind {expected} but the open schema still declares the field as kind {found}; reopen with the target schema"
    )]
    MigrationResumeSchemaMismatch {
        plan_id: u64,
        expected: &'static str,
        found: &'static str,
    },

    /// Cutover (card 2) found an object whose source field is still at the
    /// source kind but carries NO `<field>__shadow` sibling — the converter
    /// never reached it (a torn backfill, or a write that landed before the
    /// converter was registered). Cutover refuses to silently flip such a row;
    /// the plan is parked `Failed`. Re-run the migration (resume) to backfill
    /// the missing shadows, then cut over.
    #[error(
        "cutover of plan {plan_id} found object {object_id} with no shadow for the migrating field; re-run the migration to backfill it before cutover"
    )]
    MigrationCutoverShadowMissing { plan_id: u64, object_id: u64 },

    /// Cutover (card 2) found an object whose `<field>__shadow_cv` stamp does
    /// not match the plan's pinned converter version — the shadow was written
    /// by a stale converter. Cutover refuses (the plan is parked `Failed`);
    /// re-backfill with the pinned converter before cutting over.
    #[error(
        "cutover of plan {plan_id} found object {object_id} with a stale shadow (converter version {found_cv}, expected {want_cv}); re-backfill before cutover"
    )]
    MigrationCutoverShadowStale {
        plan_id: u64,
        object_id: u64,
        found_cv: u32,
        want_cv: u32,
    },

    /// A migration driver (async create, or an inline resume / auto-resume) is
    /// already driving this plan. Card 3: at most one driver per plan id — the
    /// registration gate (`migration_drivers`) refuses a second concurrent
    /// driver so two driver bodies can't fan out overlapping partition workers
    /// (WriteConflict storm) or both reach cutover (double generation bump).
    #[error("migration plan {plan_id} already has an active driver")]
    MigrationAlreadyRunning { plan_id: u64 },

    /// Card 4: cutover refused because the migration has unresolved per-row
    /// errors and its policy is not `SkipAndLog`. Under `Quarantine` the operator
    /// must `retry_quarantined` (re-run a fixed converter) or `clear_quarantine`
    /// (accept the rows stay source-shape) until none remain, then resume.
    #[error("cutover of plan {plan_id} refused: {error_count} unresolved error(s) under a non-skip policy; retry or clear the quarantine, then resume")]
    MigrationCutoverHasErrors { plan_id: u64, error_count: u64 },

    /// Card 4: the per-migration quarantine/error cap was exceeded — the
    /// migration auto-STOPPED (parked `Failed`, hook still armed). A runaway
    /// error field (e.g. a forgotten NULL case); fix the converter + resume, or
    /// triage the quarantine.
    #[error("migration plan {plan_id} exceeded its quarantine cap ({cap}); parked Failed")]
    MigrationQuarantineCapExceeded { plan_id: u64, cap: u64 },

    /// Card 5: cutover refused because the plan was cancelled (or is rolling
    /// back). A terminal cancel strips the partial `<field>__shadow` siblings and
    /// settles the plan `Cancelled` — there is nothing to promote.
    #[error("cutover of plan {plan_id} refused: it is cancelled or rolling back")]
    MigrationCancelledCannotCutover { plan_id: u64 },

    /// Card 5: cancel refused because the plan is already in its cutover pass —
    /// the point of no return. Some rows have had their source value promoted to
    /// the converted value (the original is gone), so a lossless rollback is
    /// impossible. Let the cutover finish.
    #[error("cancel of plan {plan_id} refused: cutover already in progress (point of no return)")]
    MigrationCannotCancelInCutover { plan_id: u64 },

    /// Card 5: cancel refused because the plan is already settled
    /// (`Completed` / `DryRunCompleted`). Nothing to cancel.
    #[error("cancel of plan {plan_id} refused: already settled (completed or a finished dry-run)")]
    MigrationCannotCancelSettled { plan_id: u64 },

    /// Hot schema-reload (`reload_handle`) refused because a double-write hook is
    /// still armed (a migration is mid-flight). The rebuilt handle does NOT carry
    /// `migrating_fields`, so reloading now would silently disarm the hook —
    /// source-only writes that cutover would later refuse / lose. Wait for the
    /// plan to settle, then reload.
    #[error("hot reload refused: {armed} migrating field hook(s) still armed; wait for the migration to settle")]
    ReloadBlockedByActiveMigration { armed: usize },
}
