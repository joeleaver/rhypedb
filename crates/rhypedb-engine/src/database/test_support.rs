//! Fixtures shared by several of the database test modules.

use rhypedb_schema::parser::parse_schema;

use super::*;

// A converter that widens I64 -> F64; anything else is a hard error
// (so a double-conversion or wrong-kind row surfaces, not silently
// coerces).
pub(super) fn widen_i64_to_f64(name: &str) -> impl Fn(u64, &Value) -> EngineResult<Value> {
    let q = name.to_string();
    move |oid, v| match v {
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        other => Err(EngineError::Catalog(
            crate::CatalogError::FieldTypeChangeConverterFailed {
                qualified: q.clone(),
                object_id: oid,
                reason: format!("expected I64, got {}", other.type_name()),
            },
        )),
    }
}

/// Register a `widen` converter that BLOCKS every call until `release()` is
/// invoked, signalling (once) on a channel when the FIRST worker reaches it.
/// This makes a pause/reopen test DETERMINISTIC instead of sleep-timed: the
/// test waits for the start signal (the backfill is provably mid-flight, with
/// NO chunk committed yet because the first row of the first chunk is
/// blocked), sets the control byte, then releases — so every worker stops
/// after exactly its first chunk, well before completion, on every host.
pub(super) fn register_gated_widen(
    db: &DatabaseCore,
) -> (std::sync::mpsc::Receiver<()>, impl Fn() + use<>) {
    use std::sync::{Arc, Condvar, Mutex};
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let tx = Mutex::new(Some(tx));
    let rel = Arc::clone(&release);
    db.register_converter("widen", 1, move |_oid, v| {
        if let Some(t) = tx.lock().unwrap().take() {
            let _ = t.send(());
        }
        let (m, cv) = &*rel;
        let mut g = m.lock().unwrap();
        while !*g {
            g = cv.wait(g).unwrap();
        }
        drop(g);
        match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        }
    });
    let rel2 = Arc::clone(&release);
    let release_fn = move || {
        let (m, cv) = &*rel2;
        *m.lock().unwrap() = true;
        cv.notify_all();
    };
    (rx, release_fn)
}

// -----------------------------------------------------------------
// Auto-resume on open (shadow-field card 1/5, increment 4)
// -----------------------------------------------------------------

// Persist a Running plan WITHOUT driving it — simulates a crash after
// create_migration_plan committed the plan but before the chunk loop
// finished. Returns the plan id.
pub(super) fn persist_running_plan(db: &DatabaseCore, type_name: &str, field: &str) -> u64 {
    use rhypedb_schema::{FieldType, ScalarType};
    let target = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    crate::catalog::create_migration_plan(
        &db.storage, &db.schema, type_name, field, target, "widen", 1, 4, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap()
    .plan_id
}

pub(super) fn test_schema() -> Schema {
    parse_schema(
        r#"
        type User {
            name: String
            email: String @unique
            age: u32
        }

        type Post {
            title: String
            body: String
            author: User @on_delete(cascade)
        }

        type Tag {
            name: String @unique
        }
        "#,
    )
    .unwrap()
}

// --- Shadow-field card 2d: live writes during migration (no quiesce) ---

pub(super) fn quiesce_cascade_db() -> (Arc<Database>, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
        }
        type Post {
            title: String
            author: User @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    (db, dir)
}

pub(super) fn named(name: &str) -> FieldMap {
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String(name.into()));
    f
}

/// Count the `i:` (secondary-index) entries currently visible in the LSM.
/// Walks the global field-index prefix; used to verify create/update/
/// delete maintain the index without leaking entries.
pub(super) fn count_index_entries(db: &DatabaseCore) -> usize {
    // Field-index prefix is just `i:` — works regardless of type/field.
    let snapshot = db.storage().read_snapshot();
    let entries = db.storage().scan_prefix_at(&snapshot, b"i:").unwrap();
    entries.len()
}

pub(super) fn covering_schema() -> Schema {
    // Bench-shape: Rating has two forward 1:1 relations (user, movie).
    // Inverse fields on User/Movie let `get_links_many` surface the
    // covering reverse-edge values directly so a test can inspect them.
    parse_schema(
        r#"
        type User {
            name: String
            ratings: [Rating] @inverse(Rating.user)
        }

        type Movie {
            title: String
            ratings: [Rating] @inverse(Rating.movie)
        }

        type Rating {
            stars: u32
            user: User
            movie: Movie
        }
        "#,
    )
    .unwrap()
}

/// Set up one User u, one Movie m, one Rating r linked to both.
/// Returns (db, user_id, movie_id, rating_id, tempdir).
pub(super) fn build_one_rating(schema: Schema) -> (Arc<Database>, u64, u64, u64, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();

    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Aliens".into()));
    let movie = db.create("Movie", mf).unwrap();

    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    let rating = db.create("Rating", rf).unwrap();

    // Link order matters: first link writes empty rev_edge cover,
    // second link writes the cover with the other-target's data.
    db.link("Rating", rating.id, "user", user.id, None).unwrap();
    db.link("Rating", rating.id, "movie", movie.id, None)
        .unwrap();

    (db, user.id, movie.id, rating.id, dir)
}
