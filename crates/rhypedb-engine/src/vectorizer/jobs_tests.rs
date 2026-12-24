//! A job settles only if no newer job was staged for its object since, and
//! a write never fails because the worker settled the object it writes.

use std::cell::Cell;

use parking_lot::Mutex;
use rhypedb_embed::EmbedResult;
use rhypedb_schema::parser::parse_schema;

use super::*;
use crate::database::Database;
use crate::object::FieldMap;

const SDL: &str = r#"
type Note {
    body: String
    embedding: Vector<4> @vectorize(source: "body", model: "mock")
}
"#;

/// The vector the recording embedder gives `text`.
fn vector_of(text: &str) -> Vec<f32> {
    vec![text.len() as f32 + 1.0, 1.0, 0.0, 0.0]
}

struct RecordingEmbedder(Arc<Mutex<Vec<String>>>);

impl Embedder for RecordingEmbedder {
    fn embed(&mut self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        let mut seen = self.0.lock();
        Ok(texts
            .iter()
            .map(|t| {
                seen.push((*t).to_string());
                vector_of(t)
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
    fn new() -> Self {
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
        db.attach_vectorizer(Arc::clone(&vz));
        Self { _dir: dir, db, vz, embedded }
    }

    fn create(&self, body: &str) -> u64 {
        let mut f = FieldMap::new();
        f.insert("body".into(), Value::String(body.into()));
        self.db.create("Note", f).unwrap().id
    }

    fn set_body(&self, id: u64, body: &str) {
        let mut f = FieldMap::new();
        f.insert("body".into(), Value::String(body.into()));
        self.db.update("Note", id, f).unwrap();
    }

    fn ids(&self) -> (u64, u64) {
        (self.db.type_ids()["Note"], self.db.field_ids()["Note.embedding"])
    }

    fn state_key(&self, id: u64) -> Bytes {
        let (type_id, field_id) = self.ids();
        KeyBuilder::vector_state(type_id, id, field_id)
    }

    fn raw_state(&self, id: u64) -> Option<Bytes> {
        let storage = self.db.storage();
        storage.get_at(&storage.read_snapshot(), &self.state_key(id)).unwrap()
    }

    fn stored_vector(&self, id: u64) -> Option<Vec<f32>> {
        let (type_id, field_id) = self.ids();
        let storage = self.db.storage();
        storage
            .get_at(&storage.read_snapshot(), &KeyBuilder::vector(type_id, id, field_id))
            .unwrap()
            .map(|v| deserialize_f32_vec(&v).unwrap())
    }

    fn drain(&self) {
        while self.vz.process_pending().unwrap() > 0 {}
    }

    fn job(&self, id: u64) -> VectorizeJob {
        VectorizeJob {
            type_name: "Note".into(),
            object_id: id,
            source_field: "body".into(),
            vector_field: "embedding".into(),
            model: "mock".into(),
        }
    }
}

#[test]
fn a_write_stages_its_job_with_a_stamped_pending_state() {
    let f = Fixture::new();
    let id = f.create("hello");
    let state = f.raw_state(id).expect("the write staged a Pending state");
    assert_eq!(VectorState::from(state[0]), VectorState::Pending);
    let claimed = f.vz.claim_batch().unwrap();
    assert_eq!(claimed.len(), 1);
    assert_eq!(state_stamp(&state), claimed[0].1, "stamped with its own job id");
}

/// A job claimed before its object's source was rewritten settles nothing:
/// the newer job's stamp supersedes it at the store, so whichever text the
/// older job read, only the newer job's result lands.
#[test]
fn a_job_claimed_before_a_rewrite_leaves_the_object_to_the_newer_job() {
    let f = Fixture::new();
    let id = f.create("old");
    let claimed = f.vz.claim_batch().unwrap();
    f.set_body(id, "new text");

    f.vz.process_batch(claimed).unwrap();
    assert_eq!(f.stored_vector(id), None, "the superseded job stored nothing");
    assert_eq!(f.vz.get_state("Note", id, "embedding").unwrap(), VectorState::Pending);

    f.drain();
    assert_eq!(f.stored_vector(id), Some(vector_of("new text")));
    assert_eq!(f.vz.get_state("Note", id, "embedding").unwrap(), VectorState::Indexed);
}

/// The source changes while the worker's settling transaction is open: its
/// commit conflicts with the write's `Pending`, and the retry finds the newer
/// stamp instead of overwriting it.
#[test]
fn a_write_landing_inside_the_settling_transaction_supersedes_it() {
    let f = Fixture::new();
    let id = f.create("old");
    let claimed = f.vz.claim_batch().unwrap();
    let job_id = claimed[0].1;
    let key = f.state_key(id);
    let storage = Arc::clone(f.db.storage());

    let raced = Cell::new(false);
    let settled = f
        .vz
        .settle_job(
            &key,
            Some(job_id),
            |txn| {
                if !raced.replace(true) {
                    // The write commits after this transaction's snapshot.
                    f.set_body(id, "new");
                }
                storage.put(txn, &key, state_value(VectorState::Indexed, job_id))
            },
            || panic!("a superseded job must not reach the index"),
        )
        .unwrap();
    assert!(!settled);
    let state = f.raw_state(id).unwrap();
    assert_eq!(VectorState::from(state[0]), VectorState::Pending);
    assert!(state_stamp(&state) > job_id);
}

/// Two jobs for one object settle out of order: the older one must not
/// overwrite the newer one's vector.
#[test]
fn an_older_job_never_overwrites_a_newer_result() {
    let f = Fixture::new();
    let id = f.create("first");
    f.set_body(id, "second");
    let claimed = f.vz.claim_batch().unwrap();
    let (older, newer) = (claimed[0].1, claimed[1].1);
    assert!(older < newer);

    let newer_vec = vector_of("second");
    assert!(f.vz.store_and_index("Note", id, "embedding", &newer_vec, Some(newer)).unwrap());
    let older_vec = vector_of("first");
    assert!(!f.vz.store_and_index("Note", id, "embedding", &older_vec, Some(older)).unwrap());
    assert_eq!(f.stored_vector(id), Some(newer_vec));
}

/// The write's own transaction never fails because the worker settled the
/// same object after the write's snapshot.
#[test]
fn a_write_never_conflicts_with_the_worker_settling_its_object() {
    let f = Fixture::new();
    let id = f.create("v1");
    let claimed = f.vz.claim_batch().unwrap();

    let storage = f.db.storage();
    let mut write = storage.begin_txn();
    let reservation = f
        .vz
        .stage_jobs(
            &mut write,
            &[StagedJob { type_id: f.ids().0, field_id: f.ids().1, job: f.job(id) }],
        )
        .unwrap();
    // The worker settles the old job after the write's snapshot.
    f.vz.process_batch(claimed).unwrap();
    assert_eq!(f.vz.get_state("Note", id, "embedding").unwrap(), VectorState::Indexed);

    storage.commit(&mut write).expect("the write must not conflict with the worker");
    drop(reservation);
    let state = f.raw_state(id).unwrap();
    assert_eq!(VectorState::from(state[0]), VectorState::Pending);
    f.drain();
    assert_eq!(f.vz.get_state("Note", id, "embedding").unwrap(), VectorState::Indexed);
}

/// A `Pending` state written with no vectorizer attached supersedes every
/// queued job for the object, so reconcile must give it a job of its own even
/// though one is queued.
#[test]
fn an_unassigned_pending_state_gets_its_own_job_at_open() {
    let f = Fixture::new();
    let id = f.create("text");
    let storage = Arc::clone(f.db.storage());
    let mut txn = storage.begin_txn();
    storage
        .put_unchecked(&mut txn, &f.state_key(id), state_value(VectorState::Pending, UNASSIGNED_JOB))
        .unwrap();
    storage.commit(&mut txn).unwrap();

    let schema = parse_schema(SDL).unwrap();
    let reopened = Vectorizer::new(
        Arc::clone(&storage),
        schema,
        f.db.type_ids().clone(),
        f.db.field_ids().clone(),
    )
    .unwrap();
    let seen = Arc::clone(&f.embedded);
    reopened.set_embedder_loader(move |_, _| {
        Ok(Box::new(RecordingEmbedder(Arc::clone(&seen))) as Box<dyn Embedder>)
    });
    assert_eq!(reopened.status().unwrap().pending, 2, "the queued job plus a new one");
    while reopened.process_pending().unwrap() > 0 {}
    assert_eq!(reopened.get_state("Note", id, "embedding").unwrap(), VectorState::Indexed);
    assert_eq!(f.stored_vector(id), Some(vector_of("text")));
}

/// A job this vectorizer's schema does not have is deferred, counted, and
/// left `Pending` for a vectorizer that has it.
#[test]
fn a_job_for_a_field_the_vectorizer_lacks_is_deferred_and_counted() {
    let f = Fixture::new();
    let id = f.create("text");
    let storage = Arc::clone(f.db.storage());
    let stale = Vectorizer::new(
        Arc::clone(&storage),
        parse_schema("type Note { body: String }").unwrap(),
        f.db.type_ids().clone(),
        HashMap::new(),
    )
    .unwrap();
    assert_eq!(stale.process_pending().unwrap(), 0);
    assert_eq!(stale.status().unwrap().awaiting_reopen, 1);
    assert_eq!(stale.status().unwrap().pending, 0, "taken off the queue");
    let state = f.raw_state(id).unwrap();
    assert_eq!(VectorState::from(state[0]), VectorState::Pending, "still owed");
    drop(stale);

    // A vectorizer that has the field recovers it at open.
    let schema = parse_schema(SDL).unwrap();
    let current = Vectorizer::new(
        Arc::clone(&storage),
        schema,
        f.db.type_ids().clone(),
        f.db.field_ids().clone(),
    )
    .unwrap();
    let seen = Arc::clone(&f.embedded);
    current.set_embedder_loader(move |_, _| {
        Ok(Box::new(RecordingEmbedder(Arc::clone(&seen))) as Box<dyn Embedder>)
    });
    while current.process_pending().unwrap() > 0 {}
    assert_eq!(current.get_state("Note", id, "embedding").unwrap(), VectorState::Indexed);
}
