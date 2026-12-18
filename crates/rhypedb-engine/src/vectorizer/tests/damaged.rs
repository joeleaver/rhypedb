//! Over a damaged file: no work is forgotten, and no search answers with less
//! than it should (issue #134).

use super::*;
use crate::test_support::damage_row;

const ROWS: u64 = 40;

fn is_damage<T>(result: EngineResult<T>) -> bool {
    matches!(result, Err(crate::EngineError::Storage(rhypedb_storage::Error::SstCorrupted(_))))
}

fn open(dir: &std::path::Path) -> EngineResult<Vectorizer> {
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir);
    let config = VectorizerConfig {
        cross_encoder: CrossEncoder::On { model: "mock".into() },
        ..VectorizerConfig::default()
    };
    let v = Vectorizer::with_config(storage, schema, type_ids, field_ids, config)?;
    inject_mocks(&v, vec![1.0, 0.0, 0.0, 0.0]);
    Ok(v)
}

/// Flush and close a store of [`ROWS`] objects, each with a queued job, all of
/// them embedded if `embed`.
fn closed_store(dir: &std::path::Path, embed: bool) {
    let v = open(dir).unwrap();
    for id in 1..=ROWS {
        store_object(&v.storage, 1, id, "some text");
        v.enqueue(VectorizeJob {
            type_name: "Doc".into(),
            object_id: id,
            source_field: "body".into(),
            vector_field: "embedding".into(),
            model: "mock".into(),
        })
        .unwrap();
    }
    if embed {
        while v.process_pending().unwrap() > 0 {}
    }
    v.storage.flush().unwrap();
}

fn pending_states(v: &Vectorizer) -> usize {
    let prefix = KeyBuilder::vector_state_type_prefix(1);
    let rows = v.storage.scan_prefix_at(&v.storage.read_snapshot(), &prefix).unwrap();
    rows.iter().filter(|(_, value)| VectorState::from(value[0]) == VectorState::Pending).count()
}

/// The worker reads "no such object" as a job with nothing to do, and clears
/// its state. An object it can't read is not that.
#[test]
fn the_worker_keeps_jobs_whose_text_it_cannot_read() {
    let dir = tempfile::tempdir().unwrap();
    closed_store(dir.path(), false);
    damage_row(dir.path(), &KeyBuilder::object(1, 20));
    let v = open(dir.path()).unwrap();
    assert!(is_damage(v.process_pending()));
    assert_eq!(pending_states(&v), ROWS as usize);
}

/// So does the sweep at open, for a state whose job is gone.
#[test]
fn recovery_keeps_states_whose_object_it_cannot_read() {
    let dir = tempfile::tempdir().unwrap();
    closed_store(dir.path(), false);
    {
        let (storage, ..) = vectorize_setup(dir.path());
        let queue = storage.scan_prefix_at(&storage.read_snapshot(), &KeyBuilder::queue_prefix()).unwrap();
        let mut txn = storage.begin_txn();
        for (key, _) in &queue {
            storage.delete(&mut txn, key).unwrap();
        }
        storage.commit(&mut txn).unwrap();
    }
    damage_row(dir.path(), &KeyBuilder::object(1, 20));
    assert!(is_damage(open(dir.path())));
    let (storage, ..) = vectorize_setup(dir.path());
    let states = storage
        .scan_prefix_at(&storage.read_snapshot(), &KeyBuilder::vector_state_type_prefix(1))
        .unwrap();
    assert_eq!(states.len(), ROWS as usize);
}

/// New job ids continue after the queue's highest, so a queue that can't be
/// read stops the open; and the count of jobs is not 0 when it can't be read.
#[test]
fn a_damaged_queue_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    closed_store(dir.path(), false);
    // A scanned key points into the file's mapping, which Windows won't let
    // `damage_row` overwrite: copy it out before closing.
    let job = {
        let (storage, ..) = vectorize_setup(dir.path());
        let queued = storage.scan_prefix_at(&storage.read_snapshot(), &KeyBuilder::queue_prefix()).unwrap();
        queued[20].0.to_vec()
    };
    damage_row(dir.path(), &job);
    assert!(is_damage(open(dir.path())));
}

/// Cross-encoder reranking reads each candidate's text.
#[test]
fn a_reranked_search_fails_if_a_text_is_damaged() {
    let dir = tempfile::tempdir().unwrap();
    closed_store(dir.path(), true);
    let search = |v: &Vectorizer| v.search_text("Doc", "embedding", "q", ROWS as usize, 64, false, None);
    let hits = search(&open(dir.path()).unwrap()).unwrap();
    // Away from the store's first and last blocks, which opening reads.
    let hit = hits.iter().find(|hit| (15..25).contains(&hit.object_id)).unwrap();
    damage_row(dir.path(), &KeyBuilder::object(1, hit.object_id));
    assert!(is_damage(search(&open(dir.path()).unwrap())));
}
