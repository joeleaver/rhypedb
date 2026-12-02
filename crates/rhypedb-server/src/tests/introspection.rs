//! `GET /schema` introspection.

use super::*;

#[test]
fn schema_introspection_covers_scalar_relation_vector() {
    let schema = parse_schema(
        r#"
            type User {
                name: String @unique
                age: i64 @indexed
                posts: [Post] @inverse(Post.author) @on_delete(remove)
                favorites: [Post] {
                    rating: f32,
                    added_at: DateTime
                } @on_delete(cascade)
                embedding: Vector<384> @vectorize(source: "name", model: "all-MiniLM-L6-v2") @index(hnsw, metric: cosine, quantization: turboquant_3bit, m: 16, ef_construction: 200)
            }
            type Post {
                title: String @indexed @fulltext(positions: false)
                author: User @on_delete(deny)
            }
            "#,
    )
    .unwrap();

    let v = schema_introspection(&schema);
    assert_eq!(v["format"], "rhypedb-schema-introspection-v1");
    // Types sorted by name: Post before User.
    let types = v["types"].as_array().unwrap();
    assert_eq!(types[0]["name"], "Post");
    assert_eq!(types[1]["name"], "User");

    let field = |ty: &str, name: &str| -> serde_json::Value {
        types
            .iter()
            .find(|t| t["name"] == ty)
            .unwrap()["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == name)
            .unwrap()
            .clone()
    };

    let name = field("User", "name");
    assert_eq!(name["kind"], "scalar");
    assert_eq!(name["scalar"], "String");
    assert_eq!(name["unique"], true);
    assert_eq!(name["indexed"], false);

    let age = field("User", "age");
    assert_eq!(age["scalar"], "i64");
    assert_eq!(age["indexed"], true);
    assert!(age.get("fulltext").is_none(), "no @fulltext → key absent");

    let title = field("Post", "title");
    assert_eq!(title["indexed"], true);
    assert_eq!(title["fulltext"]["analyzer"], "simple");
    assert_eq!(title["fulltext"]["positions"], false);

    let posts = field("User", "posts");
    assert_eq!(posts["kind"], "relation");
    assert_eq!(posts["target"], "Post");
    assert_eq!(posts["many"], true);
    assert_eq!(posts["onDelete"], "remove");
    assert_eq!(posts["inverse"]["type"], "Post");
    assert_eq!(posts["inverse"]["field"], "author");

    let favorites = field("User", "favorites");
    assert_eq!(favorites["onDelete"], "cascade");
    let efs = favorites["edgeFields"].as_array().unwrap();
    assert!(efs.iter().any(|e| e["name"] == "rating" && e["scalar"] == "f32"));
    assert!(efs.iter().any(|e| e["name"] == "added_at" && e["scalar"] == "DateTime"));

    let emb = field("User", "embedding");
    assert_eq!(emb["kind"], "vector");
    assert_eq!(emb["dimensions"], 384);
    assert_eq!(emb["vectorize"]["source"], "name");
    assert_eq!(emb["vectorize"]["model"], "all-MiniLM-L6-v2");
    assert_eq!(emb["index"]["type"], "hnsw");
    assert_eq!(emb["index"]["metric"], "cosine");
    assert_eq!(emb["index"]["quantization"], "turboquant_3bit");
    assert_eq!(emb["index"]["m"], 16);
    assert_eq!(emb["index"]["efConstruction"], 200);

    // The canonical SDL is embedded and reparsable.
    assert!(v["sdl"].as_str().unwrap().contains("type User"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn schema_endpoint_serves_introspection() {
    let state = test_state();
    let app = Router::new()
        .route("/schema", get(handle_schema))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let text = tokio::task::spawn_blocking(move || {
        ureq::get(&format!("http://{addr}/schema"))
            .call()
            .unwrap()
            .body_mut()
            .read_to_string()
            .unwrap()
    })
    .await
    .unwrap();
    let body: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(body["format"], "rhypedb-schema-introspection-v1");
    assert!(body["types"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["name"] == "User"));
    assert!(body["sdl"].as_str().unwrap().contains("type User"));
}
