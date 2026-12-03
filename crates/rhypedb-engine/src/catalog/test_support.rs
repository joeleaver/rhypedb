//! Schema and storage builders shared by the catalog tests.

use rhypedb_schema::{Directive, FieldDef, FieldType, RelationType, ScalarType, Schema, TypeDef};
use rhypedb_storage::lsm::{LsmConfig, LsmTree};
use std::collections::HashMap;
use tempfile::TempDir;

use super::*;

// -----------------------------------------------------------------
// Builders
// -----------------------------------------------------------------

pub(super) fn schema_with(types: Vec<(&str, Vec<FieldDef>)>) -> Schema {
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

pub(super) fn scalar(name: &str, st: ScalarType) -> FieldDef {
    FieldDef {
        name: name.into(),
        field_type: FieldType::Scalar(st),
        directives: vec![],
    }
}
pub(super) fn scalar_indexed(name: &str, st: ScalarType) -> FieldDef {
    FieldDef {
        name: name.into(),
        field_type: FieldType::Scalar(st),
        directives: vec![Directive::Indexed(Default::default())],
    }
}
pub(super) fn relation(name: &str, target: &str, is_many: bool) -> FieldDef {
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

pub(super) fn scalar_fulltext(name: &str, positions: bool) -> FieldDef {
    FieldDef {
        name: name.into(),
        field_type: FieldType::Scalar(ScalarType::String),
        directives: vec![Directive::Fulltext(rhypedb_schema::FulltextDef {
            analyzer: "simple".into(),
            positions,
        })],
    }
}

pub(super) fn scalar_unique(name: &str, st: ScalarType) -> FieldDef {
    FieldDef {
        name: name.into(),
        field_type: FieldType::Scalar(st),
        directives: vec![Directive::Unique],
    }
}

pub(super) fn vector_vectorize(name: &str, dimensions: u32, source: &str) -> FieldDef {
    FieldDef {
        name: name.into(),
        field_type: FieldType::Vector(rhypedb_schema::VectorType { dimensions }),
        directives: vec![Directive::Vectorize(rhypedb_schema::VectorizeDef {
            source_field: source.into(),
            model: "test-model".into(),
        })],
    }
}

pub(super) fn open_lsm(dir: &TempDir) -> std::sync::Arc<LsmTree> {
    let config = LsmConfig::new(dir.path());
    LsmTree::open(config).unwrap()
}

pub(super) fn sample_plan() -> MigrationPlan {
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

pub(super) fn bench_like_schema() -> Schema {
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
