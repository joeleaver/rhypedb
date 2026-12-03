//! The error → status table of `error_status`, one or more variants per class,
//! including the server faults no HTTP request can provoke on demand.

use rhypedb_engine::{CatalogError, EngineError};
use rhypedb_query::QueryError;

use super::*;
use crate::error_status::{classify_engine, classify_query, classify_run, ErrorClass};
use crate::exec::RunQueryError;

fn query_status(e: QueryError) -> StatusCode {
    classify_query(&e).query_status()
}

fn engine_query_status(e: EngineError) -> StatusCode {
    query_status(QueryError::Engine(e))
}

fn admin_status(e: EngineError) -> StatusCode {
    classify_engine(&e).admin_status()
}

#[test]
fn client_errors_are_400_on_query() {
    for e in [
        QueryError::Parse { pos: 3, message: "unexpected end".into() },
        QueryError::Type("expected u32".into()),
        QueryError::UnknownFunction("frobnicate".into()),
        QueryError::InvalidArgument("k must be positive".into()),
    ] {
        assert_eq!(query_status(e), StatusCode::BAD_REQUEST);
    }
    for e in [
        EngineError::TypeNotFound("Nope".into()),
        EngineError::FieldNotFound { type_name: "User".into(), field: "nope".into() },
        EngineError::FulltextQuery("prefix too short".into()),
        EngineError::FulltextNotEnabled { type_name: "User".into(), field: "name".into() },
        EngineError::TypeMismatch { field: "age".into(), expected: "u32".into(), got: "String".into() },
        EngineError::Schema(rhypedb_schema::SchemaError::Validation("bad".into())),
    ] {
        assert_eq!(engine_query_status(e), StatusCode::BAD_REQUEST);
    }
}

#[test]
fn resource_limits_have_the_governors_status() {
    assert_eq!(query_status(QueryError::ResourceLimitExceeded("rows".into())), StatusCode::BAD_REQUEST);
    for e in [
        EngineError::FulltextPrefixTooBroad { term: "c*".into(), cap: 64 },
        EngineError::FulltextScanBudgetExceeded { type_name: "Post".into(), field: "title".into(), limit: 10 },
        EngineError::FulltextDeadlineExceeded { type_name: "Post".into(), field: "title".into() },
    ] {
        assert_eq!(classify_engine(&e), ErrorClass::ResourceLimit, "{e}");
        assert_eq!(engine_query_status(e), StatusCode::BAD_REQUEST);
    }
}

#[test]
fn permission_denied_is_403_and_conflicts_are_409() {
    assert_eq!(query_status(QueryError::PermissionDenied("create User".into())), StatusCode::FORBIDDEN);
    for e in [
        EngineError::WriteConflict,
        EngineError::Storage(rhypedb_storage::Error::WriteConflict),
        EngineError::UniqueViolation { type_name: "A".into(), field: "e".into(), value: "x".into() },
        EngineError::TransactionGuardRejected { op: 0 },
        EngineError::MigrationCannotCancelSettled { plan_id: 1 },
    ] {
        assert_eq!(engine_query_status(e), StatusCode::CONFLICT);
    }
}

#[test]
fn missing_objects_are_404() {
    assert_eq!(
        engine_query_status(EngineError::ObjectNotFound { type_name: "User".into(), object_id: 9 }),
        StatusCode::NOT_FOUND
    );
    assert_eq!(admin_status(EngineError::MigrationPlanNotFound { plan_id: 9 }), StatusCode::NOT_FOUND);
}

/// An unknown name is a typo in a query (400) but the missing resource of an
/// admin route (404).
#[test]
fn an_unknown_name_is_400_in_a_query_and_404_on_admin() {
    assert_eq!(engine_query_status(EngineError::TypeNotFound("Nope".into())), StatusCode::BAD_REQUEST);
    assert_eq!(admin_status(EngineError::TypeNotFound("Nope".into())), StatusCode::NOT_FOUND);
    let missing_source = || {
        EngineError::Catalog(CatalogError::FieldTypeChangeSourceNotFound { qualified: "User.nope".into() })
    };
    assert_eq!(engine_query_status(missing_source()), StatusCode::BAD_REQUEST);
    assert_eq!(admin_status(missing_source()), StatusCode::NOT_FOUND);
}

#[test]
fn temporary_unavailability_is_503() {
    for e in [
        EngineError::ModelUnavailable("still downloading".into()),
        EngineError::FulltextIndexBuilding { type_name: "Post".into(), field: "title".into(), indexed: 1, total: 2 },
    ] {
        assert_eq!(engine_query_status(e), StatusCode::SERVICE_UNAVAILABLE);
    }
    // An index still building, under rules (its progress counts withheld).
    assert_eq!(query_status(QueryError::Unavailable("still building".into())), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(classify_run(&RunQueryError::ShuttingDown).query_status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[test]
fn server_faults_stay_500() {
    for e in [
        EngineError::Storage(rhypedb_storage::Error::Io(std::io::Error::other("disk"))),
        EngineError::Storage(rhypedb_storage::Error::SstCorrupted("bad block".into())),
        EngineError::FulltextIndexCorrupt { type_name: "Post".into(), field: "title".into(), detail: "x".into() },
        EngineError::DatabaseMigratedAway,
        EngineError::Catalog(CatalogError::Truncated { key_debug: "c:N:T".into(), len: 1, min: 9 }),
        EngineError::Catalog(CatalogError::MigrationRowUnexpectedKind {
            plan_id: 1,
            object_id: 2,
            got_kind: "bool",
            expected_kind: "u32",
        }),
    ] {
        assert_eq!(engine_query_status(e), StatusCode::INTERNAL_SERVER_ERROR);
    }
    assert_eq!(
        classify_run(&RunQueryError::TaskFailed("panicked".into())).query_status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
}
