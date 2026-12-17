//! HTTP status codes for engine and query errors.
//!
//! Every error is first sorted into an [`ErrorClass`] by who caused it and what
//! the caller can do about it; the class then picks the status. The sorting is
//! an exhaustive `match` over every variant, nested enums included, with no
//! wildcard arm: a new error variant does not compile until someone decides
//! its class. That matters to a managed deployment, which alarms on 5xx: a typo
//! in a query must never look like a server fault, and a real fault must never
//! hide among client errors.

use axum::http::StatusCode;
use rhypedb_engine::logical::LogicalError;
use rhypedb_engine::{CatalogError, EngineError};
use rhypedb_query::QueryError;
use rhypedb_schema::SchemaError;

use crate::exec::RunQueryError;

/// Who caused an error, and what the caller can do about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ErrorClass {
    /// The request is malformed or asks for something the schema does not
    /// allow. Fix the request.
    Invalid,
    /// The request names a type, field or relation that does not exist (or
    /// was retired). In a query that is a typo in the query text (`400`); on an
    /// admin route it names the resource the route acts on (`404`).
    UnknownName,
    /// An object or migration plan addressed by id does not exist.
    NotFound,
    /// A security rule denied the operation for the request's principal.
    Forbidden,
    /// The request is valid but the current state refuses it: a constraint, a
    /// concurrent write, or a migration in the wrong phase. Retry or resolve the
    /// state first.
    Conflict,
    /// The query is valid but too expensive: a governor limit or the full-text
    /// prefix-expansion cap. Narrow the query; retrying it as-is fails again.
    ResourceLimit,
    /// The server cannot serve this right now (a model still loading, an index
    /// still building, shutdown). Retry later.
    Unavailable,
    /// A fault on the server's side: storage, IO, corruption, or a bug.
    Internal,
}

impl ErrorClass {
    /// The status for this class on the open data plane (`POST /query`).
    pub(crate) fn query_status(self) -> StatusCode {
        self.status(StatusCode::BAD_REQUEST)
    }

    /// The status for this class on an admin route, where a name in the path,
    /// query string or body is the resource the route acts on.
    pub(crate) fn admin_status(self) -> StatusCode {
        self.status(StatusCode::NOT_FOUND)
    }

    fn status(self, unknown_name: StatusCode) -> StatusCode {
        match self {
            ErrorClass::Invalid => StatusCode::BAD_REQUEST,
            ErrorClass::UnknownName => unknown_name,
            ErrorClass::NotFound => StatusCode::NOT_FOUND,
            ErrorClass::Forbidden => StatusCode::FORBIDDEN,
            ErrorClass::Conflict => StatusCode::CONFLICT,
            // The governor's status: "fix the query, don't blindly retry".
            ErrorClass::ResourceLimit => StatusCode::BAD_REQUEST,
            ErrorClass::Unavailable => StatusCode::SERVICE_UNAVAILABLE,
            ErrorClass::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

/// The class of a failed `run_query`.
pub(crate) fn classify_run(e: &RunQueryError) -> ErrorClass {
    match e {
        RunQueryError::Query(q) => classify_query(q),
        RunQueryError::ShuttingDown => ErrorClass::Unavailable,
        RunQueryError::TaskFailed(_) => ErrorClass::Internal,
    }
}

pub(crate) fn classify_query(e: &QueryError) -> ErrorClass {
    match e {
        QueryError::Parse { .. }
        | QueryError::Type(_)
        | QueryError::UnknownFunction(_)
        | QueryError::InvalidArgument(_) => ErrorClass::Invalid,
        QueryError::Engine(e) => classify_engine(e),
        QueryError::ResourceLimitExceeded(_) => ErrorClass::ResourceLimit,
        QueryError::PermissionDenied(_) => ErrorClass::Forbidden,
        QueryError::Unavailable(_) => ErrorClass::Unavailable,
    }
}

pub(crate) fn classify_engine(e: &EngineError) -> ErrorClass {
    use EngineError as E;
    match e {
        E::Storage(e) => classify_storage(e),
        E::Schema(e) => classify_schema(e),
        E::Catalog(e) => classify_catalog(e),
        E::Logical(e) => classify_logical(e),

        E::TypeNotFound(_)
        | E::FieldNotFound { .. }
        | E::TypeRetired { .. }
        | E::FieldRetired { .. }
        | E::RelationRetired { .. } => ErrorClass::UnknownName,

        E::ObjectNotFound { .. } | E::MigrationPlanNotFound { .. } => ErrorClass::NotFound,

        E::TypeMismatch { .. }
        | E::FulltextNotEnabled { .. }
        | E::FulltextQuery(_)
        | E::InverseFieldNotLinkable { .. }
        | E::ConverterNotRegistered { .. }
        | E::MigrationResumeSchemaMismatch { .. }
        | E::MigrationFieldConverterUnresolved { .. }
        | E::NoOrderedIndex { .. }
        | E::InvalidPageCursor(_)
        | E::NotOrderable { .. } => ErrorClass::Invalid,

        E::FulltextPrefixTooBroad { .. }
        | E::FulltextScanBudgetExceeded { .. }
        | E::FulltextDeadlineExceeded { .. } => ErrorClass::ResourceLimit,

        E::UniqueViolation { .. }
        | E::DeleteDenied { .. }
        | E::WriteConflict
        | E::ObjectIdTaken { .. }
        | E::TransactionGuardRejected { .. }
        | E::RestoreObjectExists { .. }
        | E::ExportWhileMigrating { .. }
        | E::MigrationAlreadyRunning { .. }
        | E::MigrationCutoverShadowMissing { .. }
        | E::MigrationCutoverShadowStale { .. }
        | E::MigrationCutoverHasErrors { .. }
        | E::MigrationQuarantineCapExceeded { .. }
        | E::MigrationCancelledCannotCutover { .. }
        | E::MigrationCannotCancelInCutover { .. }
        | E::MigrationCannotCancelSettled { .. }
        | E::ReloadBlockedByActiveMigration { .. }
        | E::OrderedIndexOverMigratingField { .. } => ErrorClass::Conflict,

        E::ModelUnavailable(_) | E::FulltextIndexBuilding { .. } => ErrorClass::Unavailable,

        E::FulltextIndexCorrupt { .. }
        | E::OrderedIndexCorrupt { .. }
        | E::DatabaseMigratedAway => ErrorClass::Internal,
    }
}

fn classify_storage(e: &rhypedb_storage::Error) -> ErrorClass {
    use rhypedb_storage::Error as S;
    match e {
        S::WriteConflict => ErrorClass::Conflict,
        S::Io(_)
        | S::WalCorrupted(_)
        | S::UnsupportedWal(_)
        | S::SstCorrupted(_)
        // A raw storage miss reaching a caller is an engine bug: user-facing
        // misses are `ObjectNotFound` / `TypeNotFound`.
        | S::NotFound
        | S::TransactionAborted
        | S::DataDirLocked(_)
        | S::DataDirOwnershipLost(_) => ErrorClass::Internal,
    }
}

/// Schema errors reach a request from a schema the request supplied (a hot
/// reload), so every one of them is the request's to fix.
fn classify_schema(e: &SchemaError) -> ErrorClass {
    match e {
        SchemaError::UnknownType(_) => ErrorClass::UnknownName,
        SchemaError::Parse { .. }
        | SchemaError::DuplicateType(_)
        | SchemaError::DuplicateField { .. }
        | SchemaError::InvalidInverse(_)
        | SchemaError::InvalidOnDelete(_)
        | SchemaError::Validation(_) => ErrorClass::Invalid,
    }
}

/// A malformed value in a dump the request supplied.
fn classify_logical(e: &LogicalError) -> ErrorClass {
    match e {
        LogicalError::MalformedValue(_) => ErrorClass::Invalid,
    }
}

fn classify_catalog(e: &CatalogError) -> ErrorClass {
    use CatalogError as C;
    match e {
        // A request that names a source entry the catalog does not hold.
        C::RenameSourceNotFound { .. }
        | C::RenameSourceRetired { .. }
        | C::FieldTypeChangeSourceNotFound { .. }
        | C::FieldTypeChangeSourceRetired { .. } => ErrorClass::UnknownName,

        // A schema or migration request the catalog can never accept as written.
        C::SchemaShrinkRequiresOptIn { .. }
        | C::NameReuseOfRetiredEntry { .. }
        | C::RenameNoOp { .. }
        | C::RenameTypeWithFieldSamePlan { .. }
        | C::FieldTypeChangeNoOp { .. }
        | C::FieldTypeChangeUnrepresentableTarget { .. }
        | C::FieldTypeChangeDirectiveUnsupported { .. }
        | C::FieldTypeChangeNonScalar { .. }
        | C::FieldKindChanged { .. }
        | C::ReservedByteInIdentifier { .. }
        | C::ReservedDoubleUnderscoreInIdentifier { .. } => ErrorClass::Invalid,

        // A valid request refused by the current state: a name taken, a plan
        // in flight, a history cap reached, or stored data the converter
        // rejects. Resolve that state, then retry.
        C::MigrationFieldHasActivePlan { .. }
        | C::RenameTargetCollision { .. }
        | C::RenameTargetIsRetired { .. }
        | C::RenameHistoryCapExceeded { .. }
        | C::FieldTypeChangeHistoryCapExceeded { .. }
        | C::FieldTypeChangeConverterFailed { .. }
        | C::FieldTypeChangeConverterReturnedWrongKind { .. }
        | C::ConcurrentInit => ErrorClass::Conflict,

        // On-disk corruption, a binary/catalog mismatch, or an engine bug.
        C::UnsupportedFormat { .. }
        | C::UnsupportedRecordFormat { .. }
        | C::UnknownValueKind { .. }
        | C::WrongValueKind { .. }
        | C::Truncated { .. }
        | C::DuplicateTlv { .. }
        | C::MissingRequiredTlv { .. }
        | C::MissingRequiredKey { .. }
        | C::MalformedKey { .. }
        | C::PartialCatalog { .. }
        | C::TombstoneOnV1Catalog { .. }
        | C::UnknownTombstoneStatus { .. }
        | C::UnknownRetireReason { .. }
        | C::UnknownMigrationStatus { .. }
        | C::MalformedMigrationPlan { .. }
        | C::EmptyRenameChain { .. }
        | C::RenameChainOverCap { .. }
        | C::EmptyTypeChangeChain { .. }
        | C::TypeChangeChainOverCap { .. }
        // Stored data disagrees with the catalog.
        | C::MigrationRowUnexpectedKind { .. }
        | C::MigrationWorkerPanicked { .. }
        | C::MigrationPartitionGateInconsistent { .. }
        | C::MigrationListShorterThanApplied { .. }
        | C::MigrationNameMismatch { .. }
        | C::MigrationVerbFailed { .. }
        | C::CounterBelowAllocatedId { .. }
        | C::DuplicateId { .. }
        | C::CounterOverflow { .. } => ErrorClass::Internal,
    }
}
