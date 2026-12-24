//! Unit tests of the vectorizer, split by area.

use super::*;
use rhypedb_embed::{EmbedResult, RerankResult};
use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::lsm::LsmConfig;

fn test_setup(dir: &std::path::Path) -> (Arc<LsmTree>, Schema, HashMap<String, u64>, HashMap<String, u64>) {
    let schema = parse_schema(
        r#"
        type Post {
            title: String
            body: String
            embedding: Vector<384> @vectorize(source: "body", model: "all-MiniLM-L6-v2")
        }
        "#,
    )
    .unwrap();

    let config = LsmConfig::new(dir);
    let storage = LsmTree::open(config).unwrap();

    let mut type_ids = HashMap::new();
    type_ids.insert("Post".into(), 1u64);

    let mut field_ids = HashMap::new();
    field_ids.insert("Post.title".into(), 1u64);
    field_ids.insert("Post.body".into(), 2u64);
    field_ids.insert("Post.embedding".into(), 3u64);

    (storage, schema, type_ids, field_ids)
}

fn store_object(storage: &LsmTree, type_id: u64, object_id: u64, body: &str) {
    let mut fields = crate::object::FieldMap::new();
    fields.insert("body".into(), Value::String(body.into()));
    let serialized = crate::object::serialize_fields(&fields);
    let key = KeyBuilder::object(type_id, object_id);
    let mut txn = storage.begin_txn();
    storage.put(&mut txn, &key, serialized).unwrap();
    storage.commit(&mut txn).unwrap();
}

fn rerank_setup(
    dir: &std::path::Path,
) -> (Arc<LsmTree>, Schema, HashMap<String, u64>, HashMap<String, u64>) {
    let schema = parse_schema(
        r#"
        type Doc {
            embedding: Vector<16>
        }
        "#,
    )
    .unwrap();
    let storage = LsmTree::open(LsmConfig::new(dir)).unwrap();
    let mut type_ids = HashMap::new();
    type_ids.insert("Doc".into(), 1u64);
    let mut field_ids = HashMap::new();
    field_ids.insert("Doc.embedding".into(), 1u64);
    (storage, schema, type_ids, field_ids)
}

/// Deterministic, tie-free 16-d vectors so the test is reproducible.
fn synth_vec(seed: f32) -> Vec<f32> {
    (0..16).map(|j| (seed * 0.7 + j as f32 * 1.3).sin()).collect()
}

// --- Filtered text search through the cross-encoder (mock models) ---
//
// A mock embedder + reranker drive `search_text`'s cross-encoder path
// deterministically WITHOUT loading any ONNX model, by injecting into the
// (test-visible) `embedders` / `reranker` fields.

struct MockEmbedder {
    vec: Vec<f32>,
}
impl Embedder for MockEmbedder {
    fn embed(&mut self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|_| self.vec.clone()).collect())
    }
    fn dimensions(&self) -> usize {
        self.vec.len()
    }
    fn model_name(&self) -> &str {
        "mock"
    }
}

/// Ranks documents in the order received (index 0 best) — so the result
/// order is the candidate (exact-distance) order, deterministic + model-free.
struct MockReranker;
impl Reranker for MockReranker {
    fn rerank(
        &mut self,
        _query: &str,
        documents: &[&str],
        top_k: usize,
    ) -> EmbedResult<Vec<RerankResult>> {
        let n = documents.len().min(top_k);
        Ok((0..n)
            .map(|i| RerankResult {
                index: i,
                score: (documents.len() - i) as f32,
            })
            .collect())
    }
}

fn vectorize_setup(
    dir: &std::path::Path,
) -> (Arc<LsmTree>, Schema, HashMap<String, u64>, HashMap<String, u64>) {
    let schema = parse_schema(
        r#"
        type Doc {
            body: String
            embedding: Vector<4> @vectorize(source: "body", model: "mock")
        }
        "#,
    )
    .unwrap();
    let storage = LsmTree::open(LsmConfig::new(dir)).unwrap();
    let mut type_ids = HashMap::new();
    type_ids.insert("Doc".into(), 1u64);
    let mut field_ids = HashMap::new();
    field_ids.insert("Doc.body".into(), 1u64);
    field_ids.insert("Doc.embedding".into(), 2u64);
    (storage, schema, type_ids, field_ids)
}

fn inject_mocks(v: &Vectorizer, query: Vec<f32>) {
    v.embedders
        .lock()
        .insert("mock".into(), Box::new(MockEmbedder { vec: query }));
    *v.reranker.lock() = Some(Box::new(MockReranker));
}

mod queue;
mod byo;
mod rerank;
mod index;
mod worker;
mod damaged;
