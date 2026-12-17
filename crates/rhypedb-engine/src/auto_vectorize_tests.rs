//! Engine-level `@vectorize` enqueue (issue #64): every committed write that
//! sets a source field reaches the attached vectorizer, with no caller calling
//! `Vectorizer::enqueue` — the embedded-user path, with no server involved.

use std::sync::Arc;

use parking_lot::Mutex;
use rhypedb_embed::{EmbedResult, Embedder};
use rhypedb_schema::parser::parse_schema;

use crate::database::{Database, GuardView};
use crate::object::{FieldMap, Value};
use crate::vectorizer::{VectorState, Vectorizer};

pub(super) const SDL: &str = r#"
type Note {
    tag: String
    title: String
    body: String
    embedding: Vector<4> @vectorize(source: "body", model: "mock")
}
"#;

/// Records every text it embeds, so a test can tell WHICH text a job embedded.
struct RecordingEmbedder(Arc<Mutex<Vec<String>>>);

impl Embedder for RecordingEmbedder {
    fn embed(&mut self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        let mut seen = self.0.lock();
        Ok(texts
            .iter()
            .map(|t| {
                seen.push((*t).to_string());
                vec![t.len() as f32 + 1.0, 1.0, 0.0, 0.0]
            })
            .collect())
    }
    fn dimensions(&self) -> usize {
        4
    }
    fn model_name(&self) -> &str {
        "mock"
    }
}

pub(super) struct Fixture {
    _dir: tempfile::TempDir,
    pub(super) db: Arc<Database>,
    pub(super) vz: Arc<Vectorizer>,
    pub(super) embedded: Arc<Mutex<Vec<String>>>,
}

impl Fixture {
    /// A database with a vectorizer built over it; attached only if `attach`.
    pub(super) fn new(attach: bool) -> Self {
        Self::with_schema(SDL, attach)
    }

    /// [`Fixture::new`] over the schema `sdl`.
    pub(super) fn with_schema(sdl: &str, attach: bool) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(sdl).unwrap();
        let db = Database::open(schema.clone(), dir.path()).unwrap();
        let vz = Arc::new(
            Vectorizer::new(
                Arc::clone(db.storage()),
                schema,
                db.type_ids().clone(),
                db.field_ids().clone(),
            )
            .unwrap(),
        );
        let embedded = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&embedded);
        vz.set_embedder_loader(move |_, _| {
            Ok(Box::new(RecordingEmbedder(Arc::clone(&seen))) as Box<dyn Embedder>)
        });
        if attach {
            db.attach_vectorizer(Arc::clone(&vz));
        }
        Self { _dir: dir, db, vz, embedded }
    }

    /// A fresh vectorizer over the same storage, as the next process would
    /// open, built from `sdl`.
    pub(super) fn reopen_vectorizer(&self, sdl: &str) -> Vectorizer {
        Self::vectorizer_over(&self.db, sdl, &self.embedded)
    }

    fn vectorizer_over(db: &Database, sdl: &str, embedded: &Arc<Mutex<Vec<String>>>) -> Vectorizer {
        let vz = Vectorizer::new(
            Arc::clone(db.storage()),
            parse_schema(sdl).unwrap(),
            db.type_ids().clone(),
            db.field_ids().clone(),
        )
        .unwrap();
        let seen = Arc::clone(embedded);
        vz.set_embedder_loader(move |_, _| {
            Ok(Box::new(RecordingEmbedder(Arc::clone(&seen))) as Box<dyn Embedder>)
        });
        vz
    }

    pub(super) fn pending(&self) -> usize {
        self.vz.status().unwrap().pending
    }

    /// Run the embedding worker until the queue is empty; returns how many
    /// objects it indexed.
    pub(super) fn drain(&self) -> usize {
        let mut total = 0;
        loop {
            match self.vz.process_pending().unwrap() {
                0 => return total,
                n => total += n,
            }
        }
    }

    pub(super) fn state(&self, id: u64) -> VectorState {
        self.vz.get_state("Note", id, "embedding").unwrap()
    }

    /// Whether the object has a stored vector state at all (`get_state`
    /// reads a missing one as `Pending`).
    pub(super) fn has_state(&self, id: u64) -> bool {
        let key = rhypedb_storage::key::KeyBuilder::vector_state(
            self.db.type_ids()["Note"],
            id,
            self.db.field_ids()["Note.embedding"],
        );
        let storage = self.db.storage();
        storage.get_at(&storage.read_snapshot(), &key).unwrap().is_some()
    }

    pub(super) fn take_embedded(&self) -> Vec<String> {
        let mut v = std::mem::take(&mut *self.embedded.lock());
        v.sort();
        v
    }
}

pub(super) fn fields(pairs: &[(&str, &str)]) -> FieldMap {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), Value::String(v.to_string())))
        .collect()
}

#[test]
fn create_is_embedded_without_an_explicit_enqueue() {
    let f = Fixture::new(true);
    let id = f.db.create("Note", fields(&[("body", "hello")])).unwrap().id;
    assert_eq!(f.pending(), 1);
    assert_eq!(f.drain(), 1);
    assert_eq!(f.state(id), VectorState::Indexed);
    assert_eq!(f.take_embedded(), ["hello"]);
}

#[test]
fn create_batch_embeds_every_row_in_one_enqueue() {
    let f = Fixture::new(true);
    let rows = ["a", "bb", "ccc"]
        .iter()
        .map(|b| fields(&[("body", b)]))
        .collect();
    let ids: Vec<u64> = f
        .db
        .create_batch("Note", rows)
        .unwrap()
        .into_iter()
        .map(|o| o.id)
        .collect();
    assert_eq!(f.pending(), 3);
    assert_eq!(f.drain(), 3);
    for id in ids {
        assert_eq!(f.state(id), VectorState::Indexed);
    }
    assert_eq!(f.take_embedded(), ["a", "bb", "ccc"]);
}

#[test]
fn create_without_the_source_field_enqueues_nothing() {
    let f = Fixture::new(true);
    f.db.create("Note", fields(&[("title", "untitled")])).unwrap();
    assert_eq!(f.pending(), 0);
}

#[test]
fn update_naming_the_source_field_reembeds_the_new_text() {
    let f = Fixture::new(true);
    let id = f.db.create("Note", fields(&[("body", "old")])).unwrap().id;
    f.drain();
    f.take_embedded();

    f.db.update("Note", id, fields(&[("body", "new")])).unwrap();
    assert_eq!(f.pending(), 1);
    assert_eq!(f.state(id), VectorState::Pending);
    assert_eq!(f.drain(), 1);
    assert_eq!(f.state(id), VectorState::Indexed);
    assert_eq!(f.take_embedded(), ["new"]);
}

#[test]
fn update_not_naming_the_source_field_does_not_reembed() {
    let f = Fixture::new(true);
    let id = f.db.create("Note", fields(&[("body", "text")])).unwrap().id;
    f.drain();

    f.db.update("Note", id, fields(&[("title", "renamed")])).unwrap();
    assert_eq!(f.pending(), 0, "the vector depends only on the source text");
    assert_eq!(f.state(id), VectorState::Indexed);
}

#[test]
fn guarded_update_enqueues_only_when_it_applies() {
    let f = Fixture::new(true);
    let id = f.db.create("Note", fields(&[("body", "v1")])).unwrap().id;
    f.drain();
    f.take_embedded();

    let reject = |_: &GuardView<'_>| false;
    let out = f
        .db
        .update_if("Note", id, &fields(&[("body", "never")]), None, &reject)
        .unwrap();
    assert!(out.is_none());
    assert_eq!(f.pending(), 0, "a write the guard refused must not enqueue");

    let accept = |_: &GuardView<'_>| true;
    f.db.update_if("Note", id, &fields(&[("body", "v2")]), None, &accept)
        .unwrap()
        .unwrap();
    assert_eq!(f.pending(), 1);
    assert_eq!(f.drain(), 1);
    assert_eq!(f.take_embedded(), ["v2"]);
}

/// With no vectorizer attached a write queues nothing, but it still records
/// that its object owes a vector; the next vectorizer to open embeds it.
#[test]
fn a_write_with_no_vectorizer_attached_is_embedded_by_the_next_one() {
    let f = Fixture::new(false);
    let early = f.db.create("Note", fields(&[("body", "early")])).unwrap().id;
    assert_eq!(f.pending(), 0);
    assert!(f.db.attached_vectorizer().is_none());
    assert_eq!(f.state(early), VectorState::Pending, "owed, durably");
    assert_eq!(f.db.writes_awaiting_vectorizer(), 1);

    let next = f.reopen_vectorizer(SDL);
    assert_eq!(next.status().unwrap().pending, 1, "the open-time reconcile queued it");
    while next.process_pending().unwrap() > 0 {}
    assert_eq!(next.get_state("Note", early, "embedding").unwrap(), VectorState::Indexed);
}

/// Attaching a vectorizer enqueues the writes made while none was attached,
/// and only those: a write that owed nothing, or one a job already covers,
/// gets no second job.
#[test]
fn attaching_a_vectorizer_enqueues_the_writes_made_without_one() {
    let f = Fixture::new(false);
    let early = f.db.create("Note", fields(&[("body", "early")])).unwrap().id;
    let batch: Vec<u64> = f
        .db
        .create_batch(
            "Note",
            vec![fields(&[("body", "one")]), fields(&[("tag", "no body")])],
        )
        .unwrap()
        .into_iter()
        .map(|o| o.id)
        .collect();
    assert_eq!(f.db.writes_awaiting_vectorizer(), 2);

    f.db.attach_vectorizer(Arc::clone(&f.vz));
    assert_eq!(f.db.writes_awaiting_vectorizer(), 0);
    assert_eq!(f.pending(), 2, "one job per owed state");
    f.db.create("Note", fields(&[("body", "late")])).unwrap();
    assert_eq!(f.pending(), 3);
    assert_eq!(f.db.writes_awaiting_vectorizer(), 0, "only unattached writes count");

    // Attaching again finds nothing left to adopt.
    f.db.attach_vectorizer(Arc::clone(&f.vz));
    assert_eq!(f.pending(), 3);

    while f.vz.process_pending().unwrap() > 0 {}
    assert_eq!(f.state(early), VectorState::Indexed);
    assert_eq!(f.state(batch[0]), VectorState::Indexed);
    assert!(!f.has_state(batch[1]), "never owed, never marked");
    assert_eq!(f.pending(), 0);
}

/// A write that found no vectorizer, still uncommitted when one is attached:
/// the attach waits for it, so its sweep sees the state and enqueues it.
#[test]
fn attaching_waits_for_a_write_staged_without_a_vectorizer() {
    let f = Fixture::new(false);
    let row = fields(&[("body", "in flight")]);
    let mut txn = f.db.storage().begin_txn();
    let jobs = f.db.vectorize_jobs("Note", [(7, &row)]).unwrap();
    let staged = f.db.stage_vectorize(&mut txn, &jobs).unwrap();

    let (db, vz) = (Arc::clone(&f.db), Arc::clone(&f.vz));
    let attach = std::thread::spawn(move || db.attach_vectorizer(vz));
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(!attach.is_finished(), "attach waits for the staged write");

    f.db.storage().commit(&mut txn).unwrap();
    staged.committed();
    attach.join().unwrap();
    assert_eq!(f.pending(), 1, "the sweep saw the committed state");
    assert_eq!(f.db.writes_awaiting_vectorizer(), 0);
}

#[test]
#[should_panic(expected = "built over this database's storage")]
fn attaching_a_vectorizer_over_other_storage_panics() {
    let f = Fixture::new(false);
    let other = Fixture::new(false);
    f.db.attach_vectorizer(Arc::clone(&other.vz));
}

/// A schema reload that adds a `@vectorize` field takes effect for the next
/// write, even though the running vectorizer was built before it: the job is
/// staged from the handle's schema, the vectorizer defers it (counted), and a
/// vectorizer built from the new schema embeds it.
#[test]
fn a_reload_adding_a_vectorize_field_owes_its_writes_a_vector() {
    const WITH_SUMMARY: &str = r#"
type Note {
    tag: String
    title: String
    body: String
    embedding: Vector<4> @vectorize(source: "body", model: "mock")
    title_vec: Vector<4> @vectorize(source: "title", model: "mock")
}
"#;
    let f = Fixture::new(true);
    let reloaded = f.db.reload_handle(parse_schema(WITH_SUMMARY).unwrap()).unwrap();
    let id = reloaded
        .create("Note", fields(&[("title", "a title"), ("body", "a body")]))
        .unwrap()
        .id;
    assert_eq!(f.pending(), 2, "both fields' jobs were staged");
    f.drain();
    assert_eq!(f.state(id), VectorState::Indexed, "the field it knows is embedded");
    assert_eq!(f.vz.status().unwrap().awaiting_reopen, 1, "the one it does not is counted");

    let next = Fixture::vectorizer_over(&reloaded, WITH_SUMMARY, &f.embedded);
    while next.process_pending().unwrap() > 0 {}
    assert_eq!(next.get_state("Note", id, "title_vec").unwrap(), VectorState::Indexed);
    assert_eq!(next.status().unwrap().awaiting_reopen, 0);
}

#[test]
fn a_reloaded_handle_keeps_the_attachment() {
    let f = Fixture::new(true);
    let reloaded = f.db.reload_handle(parse_schema(SDL).unwrap()).unwrap();
    assert!(reloaded.attached_vectorizer().is_some());
    let id = reloaded.create("Note", fields(&[("body", "after reload")])).unwrap().id;
    assert_eq!(f.drain(), 1);
    assert_eq!(f.state(id), VectorState::Indexed);
}

#[path = "auto_vectorize_txn_tests.rs"]
mod txn;

/// Embedding a batch can take long and reads nothing: the snapshot the texts
/// were read at must be gone by then, or it would keep compaction from
/// collecting whatever is overwritten meanwhile.
#[test]
fn no_snapshot_is_held_while_a_batch_is_embedded() {
    struct HoldProbe(Arc<Database>, Arc<Mutex<Vec<(usize, u64)>>>);
    impl Embedder for HoldProbe {
        fn embed(&mut self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
            self.1.lock().push(self.0.storage().txn_manager().active_snapshot_stats());
            Ok(texts.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect())
        }
        fn dimensions(&self) -> usize {
            4
        }
        fn model_name(&self) -> &str {
            "mock"
        }
    }
    let f = Fixture::new(true);
    let held = Arc::new(Mutex::new(Vec::new()));
    let (db, seen) = (Arc::clone(&f.db), Arc::clone(&held));
    f.vz.set_embedder_loader(move |_, _| {
        Ok(Box::new(HoldProbe(Arc::clone(&db), Arc::clone(&seen))) as Box<dyn Embedder>)
    });
    let note = FieldMap::from([("body".to_string(), Value::String("text".into()))]);
    f.db.create("Note", note).unwrap();
    assert_eq!(f.drain(), 1);
    assert_eq!(*held.lock(), [(0, 0)]);
}
