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

const SDL: &str = r#"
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

struct Fixture {
    _dir: tempfile::TempDir,
    db: Arc<Database>,
    vz: Arc<Vectorizer>,
    embedded: Arc<Mutex<Vec<String>>>,
}

impl Fixture {
    /// A database with a vectorizer built over it; attached only if `attach`.
    fn new(attach: bool) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(SDL).unwrap();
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

    fn pending(&self) -> usize {
        self.vz.status().pending
    }

    /// Run the embedding worker until the queue is empty; returns how many
    /// objects it indexed.
    fn drain(&self) -> usize {
        let mut total = 0;
        loop {
            match self.vz.process_pending().unwrap() {
                0 => return total,
                n => total += n,
            }
        }
    }

    fn state(&self, id: u64) -> VectorState {
        self.vz.get_state("Note", id, "embedding").unwrap()
    }

    fn take_embedded(&self) -> Vec<String> {
        let mut v = std::mem::take(&mut *self.embedded.lock());
        v.sort();
        v
    }
}

fn fields(pairs: &[(&str, &str)]) -> FieldMap {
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

#[test]
fn nothing_is_enqueued_until_a_vectorizer_is_attached() {
    let f = Fixture::new(false);
    f.db.create("Note", fields(&[("body", "early")])).unwrap();
    assert_eq!(f.pending(), 0);
    assert!(f.db.attached_vectorizer().is_none());

    f.db.attach_vectorizer(Arc::clone(&f.vz));
    f.db.create("Note", fields(&[("body", "late")])).unwrap();
    assert_eq!(f.pending(), 1);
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
