//! Issue #64: every committed write that sets a `@vectorize` source field is
//! embedded, whatever path wrote it. Before the engine enqueued on commit, the
//! server enqueued only for `QueryOutput::Single` results, so a
//! `create_batch` and a multi-object update (both `Objects`) were never
//! embedded, over TCP or HTTP. These drive a real server over a real socket
//! (and the HTTP handler), then run the embedding worker and check that each
//! written object was embedded from its current text.

use super::*;

use rhypedb_embed::{EmbedResult, Embedder};
use rhypedb_engine::vectorizer::VectorState;

const SDL: &str = r#"type Note {
  tag: String
  title: String
  body: String
  embedding: Vector<4> @vectorize(source: "body", model: "mock")
}
"#;

/// Records every text it embeds, so a test can tell which text a job embedded.
struct RecordingEmbedder(Arc<std::sync::Mutex<Vec<String>>>);

impl Embedder for RecordingEmbedder {
    fn embed(&mut self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        let mut seen = self.0.lock().unwrap();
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

struct Harness {
    state: Arc<AppState>,
    vz: Arc<Vectorizer>,
    embedded: Arc<std::sync::Mutex<Vec<String>>>,
}

impl Harness {
    fn new() -> Self {
        let state = build_state_for(SDL);
        let vz = Arc::clone(state.vectorizer.as_ref().unwrap());
        let embedded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = Arc::clone(&embedded);
        vz.set_embedder_loader(move |_, _| {
            Ok(Box::new(RecordingEmbedder(Arc::clone(&seen))) as Box<dyn Embedder>)
        });
        Self { state, vz, embedded }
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

    fn state_of(&self, id: u64) -> VectorState {
        self.vz.get_state("Note", id, "embedding").unwrap()
    }

    /// The texts embedded since the last call, sorted.
    fn take_embedded(&self) -> Vec<String> {
        let mut v = std::mem::take(&mut *self.embedded.lock().unwrap());
        v.sort();
        v
    }
}

fn ids(result: rhypedb_client::QueryResult) -> Vec<u64> {
    result.into_objects().into_iter().map(|o| o.id).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tcp_create_is_embedded() {
    let h = Harness::new();
    let (addr, accept_task) = start_server(Arc::clone(&h.state)).await;
    let client = AsyncClient::connect(addr).await.unwrap();

    let created = ids(client.query(r#"Note.create({ body: "hello" })"#).await.unwrap());
    assert_eq!(created.len(), 1);
    assert_eq!(h.drain(), 1);
    assert_eq!(h.state_of(created[0]), VectorState::Indexed);
    assert_eq!(h.take_embedded(), ["hello"]);

    accept_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tcp_create_batch_embeds_every_row() {
    let h = Harness::new();
    let (addr, accept_task) = start_server(Arc::clone(&h.state)).await;
    let client = AsyncClient::connect(addr).await.unwrap();

    let created = ids(
        client
            .query(r#"Note.create_batch([{ body: "a" }, { body: "bb" }, { body: "ccc" }])"#)
            .await
            .unwrap(),
    );
    assert_eq!(created.len(), 3);
    assert_eq!(h.drain(), 3);
    for id in created {
        assert_eq!(h.state_of(id), VectorState::Indexed);
    }
    assert_eq!(h.take_embedded(), ["a", "bb", "ccc"]);

    accept_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tcp_multi_object_update_reembeds_only_the_rows_whose_source_changed() {
    let h = Harness::new();
    let (addr, accept_task) = start_server(Arc::clone(&h.state)).await;
    let client = AsyncClient::connect(addr).await.unwrap();

    let xs = ids(
        client
            .query(r#"Note.create_batch([{ tag: "x", body: "x1" }, { tag: "x", body: "x2" }])"#)
            .await
            .unwrap(),
    );
    let y = ids(client.query(r#"Note.create({ tag: "y", body: "y1" })"#).await.unwrap())[0];
    h.drain();
    h.take_embedded();

    let updated = ids(
        client
            .query(r#"Note.filter(.tag == "x").update({ body: "rewritten" })"#)
            .await
            .unwrap(),
    );
    assert_eq!(updated.len(), 2);
    for &id in &xs {
        assert_eq!(h.state_of(id), VectorState::Pending, "note {id} awaits re-embedding");
    }
    assert_eq!(h.state_of(y), VectorState::Indexed, "the unmatched note is untouched");
    assert_eq!(h.drain(), 2);
    for &id in &xs {
        assert_eq!(h.state_of(id), VectorState::Indexed);
    }
    assert_eq!(h.take_embedded(), ["rewritten", "rewritten"]);

    // An update that leaves the source field alone does not re-embed.
    client
        .query(r#"Note.filter(.tag == "x").update({ title: "t" })"#)
        .await
        .unwrap();
    assert_eq!(h.vz.status().pending, 0);

    accept_task.abort();
}

#[tokio::test]
async fn http_create_batch_is_embedded() {
    let h = Harness::new();
    let (status, Json(resp)) = handle_query(
        State(Arc::clone(&h.state)),
        axum::http::HeaderMap::new(),
        Json(QueryRequest {
            query: r#"Note.create_batch([{ body: "one" }, { body: "two" }])"#.into(),
            origin: None,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{:?}", resp.error);
    let created: Vec<u64> = resp.objects.unwrap().iter().map(|o| o.id).collect();
    assert_eq!(created.len(), 2);
    assert_eq!(h.drain(), 2);
    for id in created {
        assert_eq!(h.state_of(id), VectorState::Indexed);
    }
    assert_eq!(h.take_embedded(), ["one", "two"]);
}

#[tokio::test]
async fn http_single_create_is_enqueued_exactly_once() {
    // The server used to enqueue here itself; now only the engine does.
    let h = Harness::new();
    let (status, Json(resp)) = handle_query(
        State(Arc::clone(&h.state)),
        axum::http::HeaderMap::new(),
        Json(QueryRequest { query: r#"Note.create({ body: "solo" })"#.into(), origin: None }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{:?}", resp.error);
    assert_eq!(h.vz.status().pending, 1);
    assert_eq!(h.drain(), 1);
    assert_eq!(h.take_embedded(), ["solo"]);
}
