//! Response and JSON rendering helpers: error mapping, summary/progress/event
//! JSON, and status/phase/policy string conversions.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value as JsonValue};

use rhypedb_engine::database::{
    MigrationEvent, MigrationProgress, MigrationSummary, QuarantineEntry,
};
use rhypedb_engine::{EngineError, ErrorPolicy, MigrationPhase, MigrationStatus};
use rhypedb_schema::{FieldType, ScalarType};

pub(super) fn err_response(e: EngineError) -> Response {
    let code = match &e {
        EngineError::MigrationPlanNotFound { .. } | EngineError::TypeNotFound(_) => {
            StatusCode::NOT_FOUND
        }
        EngineError::MigrationCancelledCannotCutover { .. }
        | EngineError::MigrationCannotCancelInCutover { .. }
        | EngineError::MigrationCannotCancelSettled { .. }
        | EngineError::MigrationAlreadyRunning { .. }
        | EngineError::ReloadBlockedByActiveMigration { .. }
        | EngineError::ExportWhileMigrating { .. }
        | EngineError::MigrationCutoverHasErrors { .. } => StatusCode::CONFLICT,
        EngineError::ConverterNotRegistered { .. }
        | EngineError::MigrationResumeSchemaMismatch { .. }
        | EngineError::MigrationFieldConverterUnresolved { .. } => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (code, Json(json!({ "error": e.to_string() }))).into_response()
}

pub(super) fn bad_request(msg: &str) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))).into_response()
}

pub(super) fn summary_json(s: &MigrationSummary) -> JsonValue {
    json!({
        "plan_id": s.plan_id,
        "type": s.type_name,
        "field": s.field_name,
        "status": status_str(s.status),
        "objects_converted": s.objects_converted,
        "chunk_size": s.chunk_size,
        "converter": s.converter_name,
        "converter_version": s.converter_version,
        "created_at_ms": s.created_at_ms,
        "error_count": s.error_count,
        "error_policy": policy_str(s.error_policy),
        "dry_run": s.dry_run,
    })
}

pub(super) fn progress_json(p: &MigrationProgress) -> JsonValue {
    let parts: Vec<JsonValue> = p
        .partitions
        .iter()
        .map(|pp| {
            json!({
                "idx": pp.idx,
                "lo": pp.lo,
                "hi": pp.hi,
                "cursor": pp.cursor,
                "objects_converted": pp.objects_converted,
                "errors": pp.errors,
                "done": pp.done,
            })
        })
        .collect();
    json!({
        "plan_id": p.plan_id,
        "type": p.type_name,
        "field": p.field_name,
        "status": status_str(p.status),
        "phase": phase_str(p.phase),
        "dry_run": p.dry_run,
        "parallel_degree": p.parallel_degree,
        "total_objects": p.total_objects,
        "objects_converted": p.objects_converted,
        "errors": p.errors,
        "created_at_ms": p.created_at_ms,
        "now_ms": p.now_ms,
        "objects_per_sec": p.objects_per_sec,
        "eta_unix_ms": p.eta_unix_ms,
        "partitions": parts,
    })
}

pub(super) fn quarantine_json(q: &QuarantineEntry) -> JsonValue {
    json!({
        "object_id": q.object_id,
        "error": q.error_msg,
        "errored_at_ms": q.errored_at_ms,
        "attempted_converter": q.attempted_converter_name,
    })
}

pub(super) fn event_name(ev: &MigrationEvent) -> &'static str {
    match ev {
        MigrationEvent::ChunkCompleted { .. } => "chunk_completed",
        MigrationEvent::PartitionDone { .. } => "partition_done",
        MigrationEvent::CutoverStarted { .. } => "cutover_started",
        MigrationEvent::CutoverDone { .. } => "cutover_done",
        MigrationEvent::RollbackStarted { .. } => "rollback_started",
        MigrationEvent::StatusChanged { .. } => "status_changed",
        MigrationEvent::Failed { .. } => "failed",
    }
}

pub(super) fn event_json(ev: &MigrationEvent) -> JsonValue {
    match ev {
        MigrationEvent::ChunkCompleted {
            plan_id,
            partition_idx,
            cursor,
            objects_converted,
        } => json!({
            "type": "chunk_completed", "plan_id": plan_id, "partition_idx": partition_idx,
            "cursor": cursor, "objects_converted": objects_converted,
        }),
        MigrationEvent::PartitionDone {
            plan_id,
            partition_idx,
        } => json!({ "type": "partition_done", "plan_id": plan_id, "partition_idx": partition_idx }),
        MigrationEvent::CutoverStarted { plan_id } => {
            json!({ "type": "cutover_started", "plan_id": plan_id })
        }
        MigrationEvent::CutoverDone { plan_id } => {
            json!({ "type": "cutover_done", "plan_id": plan_id })
        }
        MigrationEvent::RollbackStarted { plan_id } => {
            json!({ "type": "rollback_started", "plan_id": plan_id })
        }
        MigrationEvent::StatusChanged { plan_id, status } => {
            json!({ "type": "status_changed", "plan_id": plan_id, "status": status_str(*status) })
        }
        MigrationEvent::Failed { plan_id, message } => {
            json!({ "type": "failed", "plan_id": plan_id, "message": message })
        }
    }
}

fn status_str(s: MigrationStatus) -> &'static str {
    match s {
        MigrationStatus::Pending => "Pending",
        MigrationStatus::Running => "Running",
        MigrationStatus::Completed => "Completed",
        MigrationStatus::Cancelled => "Cancelled",
        MigrationStatus::Failed => "Failed",
        MigrationStatus::AwaitingConverter => "AwaitingConverter",
        MigrationStatus::DryRunCompleted => "DryRunCompleted",
    }
}

pub(super) fn str_to_status(s: &str) -> Option<MigrationStatus> {
    Some(match s.to_ascii_lowercase().as_str() {
        "pending" => MigrationStatus::Pending,
        "running" => MigrationStatus::Running,
        "completed" => MigrationStatus::Completed,
        "cancelled" | "canceled" => MigrationStatus::Cancelled,
        "failed" => MigrationStatus::Failed,
        "awaitingconverter" => MigrationStatus::AwaitingConverter,
        "dryruncompleted" | "dryrun" => MigrationStatus::DryRunCompleted,
        _ => return None,
    })
}

fn phase_str(p: MigrationPhase) -> &'static str {
    match p {
        MigrationPhase::Converting => "Converting",
        MigrationPhase::CuttingOver => "CuttingOver",
        MigrationPhase::RollingBack => "RollingBack",
    }
}

fn policy_str(p: ErrorPolicy) -> &'static str {
    match p {
        ErrorPolicy::Stop => "stop",
        ErrorPolicy::SkipAndLog => "skip",
        ErrorPolicy::Quarantine => "quarantine",
    }
}

pub(super) fn policy_from_str(s: &str) -> Option<ErrorPolicy> {
    Some(match s.to_ascii_lowercase().as_str() {
        "stop" => ErrorPolicy::Stop,
        "skip" | "skipandlog" => ErrorPolicy::SkipAndLog,
        "quarantine" => ErrorPolicy::Quarantine,
        _ => return None,
    })
}

/// Map an SDL scalar-type name to a `FieldType`. Migrations only ever target a
/// scalar kind, so relations/vectors are deliberately not accepted.
pub(super) fn field_type_from_str(name: &str) -> Option<FieldType> {
    let scalar = match name {
        "String" => ScalarType::String,
        "u32" => ScalarType::U32,
        "u64" => ScalarType::U64,
        "i32" => ScalarType::I32,
        "i64" => ScalarType::I64,
        "f32" => ScalarType::F32,
        "f64" => ScalarType::F64,
        "Bool" => ScalarType::Bool,
        "DateTime" => ScalarType::DateTime,
        "Bytes" => ScalarType::Bytes,
        "Json" => ScalarType::Json,
        _ => return None,
    };
    Some(FieldType::Scalar(scalar))
}
