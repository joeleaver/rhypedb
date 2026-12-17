//! Crash proof for W1: a committed `@vectorize` object always has a durable
//! record that it owes a vector.
//!
//! A [`Database`] with a vectorizer attached runs a write workload (creates,
//! a batch create, source rewrites, an update that leaves the source alone,
//! and a multi-object [`WriteTxn`](crate::database::WriteTxn) that creates,
//! rewrites and deletes)
//! with a storage WAL site armed to "kill the process" partway through one of
//! its commits. The data dir is torn down the way a SIGKILL leaves it, then
//! cold-reopened with a fresh database and vectorizer. Whatever prefix of the
//! workload survived, once the worker has drained the queue every surviving
//! object is `Indexed` with the vector of its CURRENT source text, and nothing
//! is left queued or `Pending`.
//!
//! Before the job was staged in the write's own transaction, a crash between
//! the object's commit and its separate enqueue commit left the object with
//! no vector and no `Pending` marker, which nothing recovered. The
//! after-the-workload case below is exactly that window: every write has
//! committed, and the worker never ran.

use std::path::Path;
use std::sync::Arc;

use rhypedb_embed::{EmbedResult, Embedder};
use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::crash_inject::{self, Caught, Mode, Site};
use rhypedb_storage::key::KeyBuilder;
use tempfile::TempDir;

use crate::database::{Database, OpenOptions};
use crate::object::{FieldMap, Value};
use crate::vectorizer::{deserialize_f32_vec, VectorState, Vectorizer};

const SDL: &str = r#"
type Note {
    n: i64
    body: String
    embedding: Vector<4> @vectorize(source: "body", model: "stub")
}
"#;

/// Commits the workload makes (one per write call or transaction).
const COMMITS: u64 = 10;

/// The stub embedder's vector for `text`: distinct per text, never zero.
fn vector_of(text: &str) -> Vec<f32> {
    let sum: u32 = text.bytes().map(u32::from).sum();
    vec![text.len() as f32 + 1.0, (sum % 97) as f32 + 1.0, 1.0, 0.5]
}

struct StubEmbedder;

impl Embedder for StubEmbedder {
    fn embed(&mut self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| vector_of(t)).collect())
    }
    fn dimensions(&self) -> usize {
        4
    }
    fn model_name(&self) -> &str {
        "stub"
    }
}

/// Open the database (no background workers: crash arming is thread-local)
/// and a vectorizer over it, attached. Opening the vectorizer runs its
/// rebuild and the open-time reconcile.
fn open(dir: &Path) -> (Arc<Database>, Arc<Vectorizer>) {
    let schema = parse_schema(SDL).unwrap();
    let db = Database::open_with_options(
        schema.clone(),
        dir,
        OpenOptions {
            background_fulltext_build: false,
            background_cover_refresh: false,
            ..Default::default()
        },
    )
    .unwrap();
    let vz = Arc::new(
        Vectorizer::new(
            Arc::clone(db.storage()),
            schema,
            db.type_ids().clone(),
            db.field_ids().clone(),
        )
        .unwrap(),
    );
    vz.set_embedder_loader(|_, _| Ok(Box::new(StubEmbedder) as Box<dyn Embedder>));
    db.attach_vectorizer(Arc::clone(&vz));
    (db, vz)
}

fn note(n: i64, body: Option<&str>) -> FieldMap {
    let mut f = FieldMap::new();
    f.insert("n".into(), Value::I64(n));
    if let Some(b) = body {
        f.insert("body".into(), Value::String(b.into()));
    }
    f
}

/// [`COMMITS`] commits: single writes, then one multi-object transaction. The
/// worker never runs.
fn workload(db: &Database) {
    let a = db.create("Note", note(1, Some("alpha"))).unwrap().id;
    let b = db.create("Note", note(2, Some("bravo"))).unwrap().id;
    db.create("Note", note(3, None)).unwrap(); // owes nothing
    let batch: Vec<u64> = db
        .create_batch(
            "Note",
            vec![note(4, Some("delta")), note(5, Some("echo")), note(6, Some("foxtrot"))],
        )
        .unwrap()
        .into_iter()
        .map(|o| o.id)
        .collect();
    db.update("Note", a, note(10, Some("alpha rewritten"))).unwrap();
    db.update("Note", b, note(20, None)).unwrap(); // source untouched
    db.update("Note", batch[1], note(50, Some("echo rewritten"))).unwrap();
    db.update("Note", batch[2], note(60, Some("foxtrot rewritten"))).unwrap();
    db.update("Note", a, note(11, Some("alpha twice"))).unwrap();

    // One transaction, one commit: a new object, a new object rewritten by a
    // later step, an existing object's rewrite, and an object created and
    // deleted (it owes nothing and must leave no trace).
    let mut tx = db.write_txn();
    tx.create("Note", note(7, Some("golf")));
    let h = tx.create("Note", note(8, Some("hotel")));
    tx.update("Note", h, note(80, Some("hotel rewritten")));
    tx.update("Note", batch[0], note(40, Some("delta rewritten")));
    let doomed = tx.create("Note", note(9, Some("doomed")));
    tx.delete("Note", doomed);
    tx.commit().unwrap();
}

/// SIGKILL-faithful teardown: forget un-flushed WAL bytes and drop both
/// handles. A killed process writes no HNSW snapshot, so delete the one the
/// vectorizer's drop wrote: the reopen must rebuild from the durable `v:` keys.
fn tear_down(dir: &Path, db: Arc<Database>, vz: Arc<Vectorizer>) {
    db.storage().discard_for_crash_recovery();
    drop(vz);
    drop(db);
    remove_hnsw_snapshots(dir);
}

fn remove_hnsw_snapshots(dir: &Path) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            remove_hnsw_snapshots(&path);
        } else if entry.file_name().to_string_lossy().starts_with("hnsw_") {
            std::fs::remove_file(path).unwrap();
        }
    }
}

/// Reopen, drain the queue, and check every surviving object's vector.
/// Returns how many objects survived.
fn assert_recovered(dir: &Path) -> usize {
    let (db, vz) = open(dir);
    let mut passes = 0;
    while vz.process_pending().unwrap() > 0 {
        passes += 1;
        assert!(passes <= COMMITS, "draining must converge");
    }
    assert_eq!(vz.status().unwrap().pending, 0, "nothing left queued");
    assert_eq!(vz.status().unwrap().awaiting_reopen, 0);

    let type_id = db.type_ids()["Note"];
    let field_id = db.field_ids()["Note.embedding"];
    let storage = db.storage();
    let snapshot = storage.read_snapshot();
    let mut survivors = 0;
    for id in 1..=16u64 {
        let state_key = KeyBuilder::vector_state(type_id, id, field_id);
        let vector_key = KeyBuilder::vector(type_id, id, field_id);
        let Ok(obj) = db.get("Note", id) else {
            // Never committed, or created and deleted in one transaction.
            assert_eq!(storage.get_at(&snapshot, &state_key).unwrap(), None, "object {id}");
            assert_eq!(storage.get_at(&snapshot, &vector_key).unwrap(), None, "object {id}");
            continue;
        };
        survivors += 1;
        match obj.fields.get("body") {
            Some(Value::String(body)) => {
                assert_eq!(
                    vz.get_state("Note", id, "embedding").unwrap(),
                    VectorState::Indexed,
                    "object {id} ({body:?}) must end Indexed",
                );
                let stored = storage
                    .get_at(&snapshot, &vector_key)
                    .unwrap()
                    .and_then(|v| deserialize_f32_vec(&v))
                    .unwrap_or_else(|| panic!("object {id} must have a durable vector"));
                assert_eq!(stored, vector_of(body), "object {id} has its current text's vector");
            }
            _ => {
                assert_eq!(storage.get_at(&snapshot, &state_key).unwrap(), None);
                assert_eq!(storage.get_at(&snapshot, &vector_key).unwrap(), None);
            }
        }
    }
    // The database keeps embedding new writes.
    let id = db.create("Note", note(99, Some("after recovery"))).unwrap().id;
    assert_eq!(vz.process_pending().unwrap(), 1);
    assert_eq!(vz.get_state("Note", id, "embedding").unwrap(), VectorState::Indexed);
    survivors
}

fn run_crash_case(site: Site, after_hits: u64) {
    let dir = TempDir::new().unwrap();
    {
        let (db, vz) = open(dir.path());
        let outcome = crash_inject::catch_crash(|| {
            crash_inject::arm(site, after_hits, Mode::Crash);
            workload(&db);
        });
        crash_inject::disarm();
        assert!(
            matches!(outcome, Caught::Crashed(s) if s == site),
            "{site:?} after {after_hits} must crash, got {outcome:?}"
        );
        tear_down(dir.path(), db, vz);
    }
    assert_recovered(dir.path());
}

/// Kill the process inside each of the workload's commits, at every WAL
/// step: before the batch reaches the OS, before it is fsynced, and after.
///
/// This and the test below are what prove the jobs are staged INSIDE each
/// commit, single writes and the multi-object `WriteTxn` alike: an enqueue
/// made after the commit passes the unit tests but not these.
#[test]
fn a_crash_in_any_write_commit_leaves_every_object_embeddable() {
    for site in [Site::WalAfterWriteBeforeFlush, Site::WalAfterFlushBeforeFsync, Site::WalAfterFsync] {
        for after_hits in 1..=COMMITS {
            run_crash_case(site, after_hits);
        }
    }
}

/// The W1 window itself: every write has committed, the process dies before
/// the embedding worker ran once.
#[test]
fn a_crash_after_the_writes_before_the_worker_loses_nothing() {
    let dir = TempDir::new().unwrap();
    {
        let (db, vz) = open(dir.path());
        workload(&db);
        tear_down(dir.path(), db, vz);
    }
    assert_eq!(assert_recovered(dir.path()), 8);
}
