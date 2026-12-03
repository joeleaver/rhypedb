//! `GET /schema`: a structured JSON introspection of the live schema.

use std::sync::Arc;

use axum::extract::State;
use axum::Json;
use rhypedb_schema::{
    DistanceMetric, FieldDef, FieldType, IndexDef, OnDeletePolicy, QuantizationType, ScalarType,
    Schema,
};

use crate::state::AppState;

/// `GET /schema` — a structured JSON introspection of the LIVE schema (types,
/// fields, directives) plus the canonical SDL. Open + read-only like `/status`:
/// the data plane (`/query`) is already open and you need the schema to use it,
/// and SDK-codegen consumers shouldn't need the operator admin token. Trivially
/// moved behind `admin_router` later if a deployment wants it gated.
pub(crate) async fn handle_schema(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(schema_introspection(state.db().schema()))
}

/// Build the codegen-friendly introspection payload: format-tagged, types sorted
/// by name (HashMap order is nondeterministic), fields in declaration order, plus
/// the canonical SDL (`emit_schema`) so a consumer can parse or round-trip it.
pub(crate) fn schema_introspection(schema: &Schema) -> serde_json::Value {
    let mut names: Vec<&String> = schema.types.keys().collect();
    names.sort();
    let types: Vec<serde_json::Value> = names
        .iter()
        .map(|name| {
            let td = &schema.types[*name];
            let fields: Vec<serde_json::Value> =
                td.fields.iter().map(field_introspection).collect();
            serde_json::json!({ "name": name, "fields": fields })
        })
        .collect();
    serde_json::json!({
        "format": "rhypedb-schema-introspection-v1",
        "types": types,
        "sdl": rhypedb_schema::emit_schema(schema),
    })
}

/// One field → its introspection object. `kind` discriminates the shape: a
/// `scalar` carries `scalar`/`unique`/`indexed` plus optional `fulltext`
/// (`{analyzer, positions}`); a `vector` carries `dimensions`
/// plus optional `vectorize`/`index`; a `relation` carries `target`/`many` plus
/// optional `onDelete`/`inverse`/`edgeFields`.
fn field_introspection(f: &FieldDef) -> serde_json::Value {
    let mut field = serde_json::json!({ "name": f.name });
    match &f.field_type {
        FieldType::Scalar(s) => {
            field["kind"] = "scalar".into();
            field["scalar"] = scalar_name(s).into();
            field["unique"] = f.is_unique().into();
            field["indexed"] = f.is_indexed().into();
            if let Some(ft) = f.fulltext() {
                field["fulltext"] =
                    serde_json::json!({ "analyzer": ft.analyzer, "positions": ft.positions });
            }
        }
        FieldType::Vector(v) => {
            field["kind"] = "vector".into();
            field["dimensions"] = v.dimensions.into();
            if let Some(vz) = f.vectorize() {
                field["vectorize"] =
                    serde_json::json!({ "source": vz.source_field, "model": vz.model });
            }
            if let Some(ix) = f.index() {
                field["index"] = index_introspection(ix);
            }
        }
        FieldType::Relation(rel) => {
            field["kind"] = "relation".into();
            field["target"] = rel.target_type.as_str().into();
            field["many"] = rel.is_many.into();
            if let Some(p) = f.on_delete() {
                field["onDelete"] = on_delete_name(p).into();
            }
            if let Some(inv) = f.inverse() {
                field["inverse"] =
                    serde_json::json!({ "type": inv.type_name, "field": inv.field_name });
            }
            if !rel.edge_fields.is_empty() {
                let efs: Vec<serde_json::Value> = rel
                    .edge_fields
                    .iter()
                    .map(|ef| {
                        serde_json::json!({ "name": ef.name, "scalar": scalar_name(&ef.scalar_type) })
                    })
                    .collect();
                field["edgeFields"] = efs.into();
            }
        }
    }
    field
}

fn index_introspection(ix: &IndexDef) -> serde_json::Value {
    // IndexType::Hnsw is the only variant today.
    let mut out = serde_json::json!({ "type": "hnsw" });
    if let Some(m) = &ix.metric {
        out["metric"] = metric_name(m).into();
    }
    if let Some(q) = &ix.quantization {
        out["quantization"] = quantization_name(q).into();
    }
    if let Some(m) = ix.m {
        out["m"] = m.into();
    }
    if let Some(ef) = ix.ef_construction {
        out["efConstruction"] = ef.into();
    }
    out
}

/// Canonical SDL spellings — mirror rhypedb-schema's emitter so the introspection
/// and the embedded SDL agree.
fn scalar_name(s: &ScalarType) -> &'static str {
    match s {
        ScalarType::String => "String",
        ScalarType::U32 => "u32",
        ScalarType::U64 => "u64",
        ScalarType::I32 => "i32",
        ScalarType::I64 => "i64",
        ScalarType::F32 => "f32",
        ScalarType::F64 => "f64",
        ScalarType::Bool => "Bool",
        ScalarType::DateTime => "DateTime",
        ScalarType::Bytes => "Bytes",
        ScalarType::Json => "Json",
    }
}

fn on_delete_name(p: &OnDeletePolicy) -> &'static str {
    match p {
        OnDeletePolicy::Remove => "remove",
        OnDeletePolicy::Cascade => "cascade",
        OnDeletePolicy::Deny => "deny",
    }
}

fn metric_name(m: &DistanceMetric) -> &'static str {
    match m {
        DistanceMetric::Cosine => "cosine",
        DistanceMetric::L2 => "l2",
        DistanceMetric::DotProduct => "dot_product",
    }
}

fn quantization_name(q: &QuantizationType) -> &'static str {
    match q {
        QuantizationType::TurboQuant2Bit => "turboquant_2bit",
        QuantizationType::TurboQuant3Bit => "turboquant_3bit",
        QuantizationType::TurboQuant4Bit => "turboquant_4bit",
        QuantizationType::None => "none",
    }
}
