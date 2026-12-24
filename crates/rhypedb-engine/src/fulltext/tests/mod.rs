//! Engine-level tests for the full-text inverted index: the write paths
//! keep the posting and document rows exactly in step with the objects, the
//! corpus stats follow every commit, and `Database::fulltext_search` ranks
//! over them. No server, no query language — those layers are tested where
//! they live.
//!
//! The shared fixtures live here; the tests are split by subject:
//! * [`writes`] — create / update / delete / restore keep the rows exact;
//! * [`build`] — the background backfill, generation bumps and drops;
//! * [`analyzers`] — `english` stemming and stop words, analyzer switches;
//! * [`queries`] — prefix terms, scan budgets, deadlines, visibility;
//! * [`layout`] — the compact key layout and the migration to it (GH #98);
//! * [`downgrade`] — a downgrade to an older release part-way through it.

mod analyzers;
mod build;
mod downgrade;
mod layout;
mod queries;
mod writes;

use std::collections::HashSet;

use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::{FulltextKeys, FulltextLayout, KeyBuilder};
use tempfile::TempDir;

use crate::database::Database;
use crate::error::EngineError;
use crate::fulltext::CorpusStats;
use crate::object::{FieldMap, Value};

const SCHEMA: &str = r#"
    type Owner {
        name: String
    }
    type Note {
        title: String @fulltext
        body: String @fulltext(positions: false)
        tag: String @unique
        n: i64
        owner: Owner @on_delete(cascade)
    }
"#;

const SCHEMA_WITHOUT_TITLE_INDEX: &str = r#"
    type Owner {
        name: String
    }
    type Note {
        title: String
        body: String @fulltext(positions: false)
        tag: String @unique
        n: i64
        owner: Owner @on_delete(cascade)
    }
"#;

const ENGLISH: &str = r#"
    type Owner { name: String }
    type Note {
        title: String @fulltext(analyzer: "english")
        body: String @fulltext(positions: false)
        tag: String @unique
        n: i64
        owner: Owner @on_delete(cascade)
    }
"#;

fn open(dir: &TempDir) -> std::sync::Arc<Database> {
    Database::open(parse_schema(SCHEMA).unwrap(), dir.path()).unwrap()
}

/// Open with the background builder DISABLED: markers are reconciled but no
/// backfill / sweep runs, so the pre-backfill state stays observable.
fn open_no_build(dir: &TempDir, sdl: &str) -> std::sync::Arc<Database> {
    Database::open_with_options(
        parse_schema(sdl).unwrap(),
        dir.path(),
        crate::database::OpenOptions {
            background_fulltext_build: false,
            background_cover_refresh: false,
            ..Default::default()
        },
    )
    .unwrap()
}

fn open_sdl(dir: &TempDir, sdl: &str) -> std::sync::Arc<Database> {
    Database::open(parse_schema(sdl).unwrap(), dir.path()).unwrap()
}

const BUILD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

fn state_of(db: &Database, field: &str) -> crate::fulltext::BuildState {
    db.fulltext_field("Note", field).unwrap().progress.state()
}

/// Every live full-text build marker: `(type_id, field_id) → marker`.
fn markers(db: &Database) -> Vec<((u64, u64), crate::fulltext::build::BuildMarker)> {
    let snap = db.storage().read_snapshot();
    db.storage()
        .scan_prefix_at(&snap, &KeyBuilder::catalog_fulltext_marker_prefix())
        .unwrap()
        .into_iter()
        .map(|(k, v)| {
            (
                KeyBuilder::catalog_fulltext_marker_ids(&k).unwrap(),
                crate::fulltext::build::BuildMarker::decode(&v).unwrap(),
            )
        })
        .collect()
}

/// Search results as `(id, score)` for equality across databases.
fn scored(db: &Database, field: &str, q: &str) -> Vec<(u64, f32)> {
    db.fulltext_search("Note", field, q, 100, None, None)
        .unwrap()
        .hits
        .into_iter()
        .map(|h| (h.object_id, h.score))
        .collect()
}

fn fields(pairs: &[(&str, Value)]) -> FieldMap {
    pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

fn s(v: &str) -> Value {
    Value::String(v.into())
}

fn note(db: &Database, title: &str, body: &str, tag: &str) -> u64 {
    db.create(
        "Note",
        fields(&[("title", s(title)), ("body", s(body)), ("tag", s(tag)), ("n", Value::I64(1))]),
    )
    .unwrap()
    .id
}

fn ids(db: &Database, field: &str, q: &str, k: usize) -> Vec<u64> {
    db.fulltext_search("Note", field, q, k, None, None)
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.object_id)
        .collect()
}

fn stats(db: &Database, field: &str) -> CorpusStats {
    db.fulltext_field("Note", field).unwrap().stats.snapshot()
}

/// Every live posting and document row of `Note.<field>`, in every key
/// layout and generation.
fn raw_rows(db: &Database, field: &str) -> (usize, usize) {
    let type_id = db.type_ids()["Note"];
    let field_id = db.field_ids()[&format!("Note.{field}")];
    let snap = db.storage().read_snapshot();
    let (mut postings, mut docs) = (0, 0);
    for layout in FulltextLayout::ALL {
        let [p, d] = layout.all_generations_prefixes(type_id, field_id);
        postings += db.storage().scan_prefix_at(&snap, &p).unwrap().len();
        docs += db.storage().scan_prefix_at(&snap, &d).unwrap().len();
    }
    (postings, docs)
}

/// Ground truth for backfill tests: the same rows written into a database
/// that had the directive from the start.
fn clean_build(sdl: &str, rows: &[(u64, Option<&str>, &str)]) -> (TempDir, std::sync::Arc<Database>) {
    let dir = TempDir::new().unwrap();
    let db = open_sdl(&dir, sdl);
    let batch: Vec<(u64, FieldMap)> = rows
        .iter()
        .map(|(id, title, tag)| {
            let mut f = fields(&[("body", s("b")), ("tag", s(tag)), ("n", Value::I64(1))]);
            if let Some(t) = title {
                f.insert("title".into(), s(t));
            }
            (*id, f)
        })
        .collect();
    db.restore_objects("Note", batch, true).unwrap();
    (dir, db)
}

fn sample_rows(n: u64) -> Vec<(u64, Option<String>, String)> {
    (1..=n)
        .map(|i| {
            let title = match i % 7 {
                0 => None, // not a document
                1 => Some(String::new()), // zero-length document
                k => Some(format!("invoice {} draft {} common w{}", i, k, i % 13)),
            };
            (i, title, format!("t{i}"))
        })
        .collect()
}
