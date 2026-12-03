use super::*;

#[test]
fn parse_simple_type() {
    let schema = parse_schema(
        r#"
        type User {
            name: String
            age: u32
            active: Bool
        }
        "#,
    )
    .unwrap();

    let user = schema.get_type("User").unwrap();
    assert_eq!(user.fields.len(), 3);
    assert_eq!(user.fields[0].name, "name");
    assert_eq!(
        user.fields[0].field_type,
        FieldType::Scalar(ScalarType::String)
    );
    assert_eq!(user.fields[1].field_type, FieldType::Scalar(ScalarType::U32));
    assert_eq!(
        user.fields[2].field_type,
        FieldType::Scalar(ScalarType::Bool)
    );
}

#[test]
fn parse_relationships() {
    let schema = parse_schema(
        r#"
        type User {
            name: String
            best_friend: User
            posts: [Post]
        }

        type Post {
            title: String
            author: User
        }
        "#,
    )
    .unwrap();

    let user = schema.get_type("User").unwrap();

    // Singular relationship.
    let best_friend = user.get_field("best_friend").unwrap();
    match &best_friend.field_type {
        FieldType::Relation(rel) => {
            assert_eq!(rel.target_type, "User");
            assert!(!rel.is_many);
        }
        _ => panic!("expected relation"),
    }

    // To-many relationship.
    let posts = user.get_field("posts").unwrap();
    match &posts.field_type {
        FieldType::Relation(rel) => {
            assert_eq!(rel.target_type, "Post");
            assert!(rel.is_many);
        }
        _ => panic!("expected relation"),
    }
}

#[test]
fn parse_vector_type() {
    let schema = parse_schema(
        r#"
        type Doc {
            embedding: Vector<1536>
        }
        "#,
    )
    .unwrap();

    let doc = schema.get_type("Doc").unwrap();
    let emb = doc.get_field("embedding").unwrap();
    assert_eq!(
        emb.field_type,
        FieldType::Vector(VectorType { dimensions: 1536 })
    );
}

#[test]
fn parse_directives() {
    let schema = parse_schema(
        r#"
        type User {
            email: String @unique
            posts: [Post] @on_delete(cascade) @inverse(Post.author)
        }

        type Post {
            author: User @on_delete(deny)
        }
        "#,
    )
    .unwrap();

    let user = schema.get_type("User").unwrap();

    assert!(user.get_field("email").unwrap().is_unique());

    let posts = user.get_field("posts").unwrap();
    assert_eq!(
        posts.on_delete(),
        Some(&OnDeletePolicy::Cascade)
    );
    let inv = posts.inverse().unwrap();
    assert_eq!(inv.type_name, "Post");
    assert_eq!(inv.field_name, "author");

    let post = schema.get_type("Post").unwrap();
    assert_eq!(
        post.get_field("author").unwrap().on_delete(),
        Some(&OnDeletePolicy::Deny)
    );
}

#[test]
fn parse_edge_fields() {
    let schema = parse_schema(
        r#"
        type User {
            favorite_movies: [Movie] {
                rating: f32,
                added_at: DateTime
            } @on_delete(remove)
        }

        type Movie {
            title: String
        }
        "#,
    )
    .unwrap();

    let user = schema.get_type("User").unwrap();
    let fav = user.get_field("favorite_movies").unwrap();

    match &fav.field_type {
        FieldType::Relation(rel) => {
            assert_eq!(rel.edge_fields.len(), 2);
            assert_eq!(rel.edge_fields[0].name, "rating");
            assert_eq!(rel.edge_fields[0].scalar_type, ScalarType::F32);
            assert_eq!(rel.edge_fields[1].name, "added_at");
            assert_eq!(rel.edge_fields[1].scalar_type, ScalarType::DateTime);
        }
        _ => panic!("expected relation"),
    }
}

#[test]
fn parse_index_directive() {
    let schema = parse_schema(
        r#"
        type Product {
            embedding: Vector<768> @index(hnsw, metric: cosine, quantization: turboquant_3bit, m: 16, ef_construction: 200)
        }
        "#,
    )
    .unwrap();

    let product = schema.get_type("Product").unwrap();
    let emb = product.get_field("embedding").unwrap();
    let idx = emb.directives.iter().find_map(|d| match d {
        Directive::Index(i) => Some(i),
        _ => None,
    });
    let idx = idx.unwrap();
    assert_eq!(idx.index_type, IndexType::Hnsw);
    assert_eq!(idx.metric, Some(DistanceMetric::Cosine));
    assert_eq!(idx.quantization, Some(QuantizationType::TurboQuant3Bit));
    assert_eq!(idx.m, Some(16));
    assert_eq!(idx.ef_construction, Some(200));
}

#[test]
fn index_on_non_vector_field_rejected() {
    let r = parse_schema(
        r#"type T { title: String @index(hnsw, quantization: turboquant_2bit) }"#,
    );
    assert!(r.is_err(), "@index on a String field must be rejected");
}

#[test]
fn index_quantization_none_rejected() {
    let r = parse_schema(r#"type T { e: Vector<8> @index(hnsw, quantization: none) }"#);
    assert!(r.is_err(), "quantization: none is unsupported for HNSW");
}

#[test]
fn index_zero_m_or_ef_construction_rejected() {
    assert!(parse_schema(r#"type T { e: Vector<8> @index(hnsw, m: 0) }"#).is_err());
    assert!(parse_schema(r#"type T { e: Vector<8> @index(hnsw, ef_construction: 0) }"#).is_err());
}

#[test]
fn index_valid_config_accepted() {
    assert!(parse_schema(
        r#"type T { e: Vector<8> @index(hnsw, metric: l2, quantization: turboquant_2bit, m: 8, ef_construction: 64) }"#
    )
    .is_ok());
    // A bare Vector field (no @index) is still valid — it defaults.
    assert!(parse_schema(r#"type T { e: Vector<8> }"#).is_ok());
}

#[test]
fn parse_indexed_directive() {
    let schema = parse_schema(
        r#"
        type Movie {
            title: String
            year: u32 @indexed
        }
        "#,
    )
    .unwrap();

    let movie = schema.get_type("Movie").unwrap();
    let year = movie.get_field("year").unwrap();
    assert!(year.is_indexed());

    let title = movie.get_field("title").unwrap();
    assert!(!title.is_indexed());
}

#[test]
fn accept_indexed_on_scalar_fields() {
    // Every scalar type has a sort-preserving encoder, so @indexed
    // accepts string, bool, float, bytes, and integer columns alike.
    let schema = parse_schema(
        r#"
        type Movie {
            title: String @indexed
            released: Bool @indexed
            rating: f32 @indexed
            year: u32 @indexed
            cover: Bytes @indexed
        }
        "#,
    )
    .unwrap();
    let movie = schema.types.get("Movie").unwrap();
    for f in &movie.fields {
        assert!(f.is_indexed(), "{} should carry @indexed", f.name);
    }
}

#[test]
fn reject_indexed_on_json_but_allow_datetime() {
    // Json has no total order, so @indexed builds no ordered index — reject
    // up front. @unique (exact-match) is still fine.
    let err = parse_schema("type Event { f: Json @indexed }").unwrap_err();
    assert!(
        format!("{err}").contains("@indexed is not supported")
            && format!("{err}").contains("Json"),
        "expected an @indexed rejection for Json, got: {err}"
    );
    parse_schema("type Event { f: Json @unique }").unwrap();

    // DateTime IS ordered-indexable (shares the I64 encoding) — @indexed,
    // @unique, and both together all parse.
    parse_schema("type Event { f: DateTime @indexed }").unwrap();
    parse_schema("type Event { f: DateTime @unique }").unwrap();
    parse_schema("type Event { f: DateTime @indexed @unique }").unwrap();
}

#[test]
fn reject_indexed_on_relation_field() {
    // Only scalar fields can be indexed — a relation has no value to
    // encode into the index key.
    let result = parse_schema(
        r#"
        type Movie { title: String }
        type Rating {
            stars: u32
            movie: Movie @indexed
        }
        "#,
    );
    assert!(matches!(result, Err(SchemaError::Validation(_))));
}

#[test]
fn parse_comments() {
    let schema = parse_schema(
        r#"
        // This is a comment
        type User {
            // Name of the user
            name: String
            age: u32  // inline comment
        }
        "#,
    )
    .unwrap();

    let user = schema.get_type("User").unwrap();
    assert_eq!(user.fields.len(), 2);
}

#[test]
fn reject_field_with_double_underscore_prefix() {
    // The `__` substring is reserved for engine-internal cover-blob
    // and shadow-field keys; user fields collide silently otherwise.
    let result = parse_schema(
        r#"
        type User {
            __cover_3: String
        }
        "#,
    );
    let err = result.expect_err("must reject");
    match err {
        SchemaError::Validation(msg) => {
            assert!(msg.contains("`__`"), "msg: {msg}");
            assert!(msg.contains("__cover_3"), "msg: {msg}");
        }
        other => panic!("expected Validation, got {other:?}"),
    }
}

#[test]
fn reject_field_with_double_underscore_mid_name() {
    // The collision vector is the SUFFIX patterns (`<field>__cover`,
    // etc.), so even mid-name `__` must be rejected. Regression for
    // the `bar__cover` clobbers `bar`-relation cover hazard surfaced
    // by adversarial review of PR #6.
    let result = parse_schema(
        r#"
        type User {
            bar__cover: String
        }
        "#,
    );
    let err = result.expect_err("must reject");
    match err {
        SchemaError::Validation(msg) => {
            assert!(msg.contains("`__`"), "msg: {msg}");
            assert!(msg.contains("bar__cover"), "msg: {msg}");
        }
        other => panic!("expected Validation, got {other:?}"),
    }
}

#[test]
fn reject_field_with_double_underscore_suffix() {
    let result = parse_schema(
        r#"
        type User {
            name__: String
        }
        "#,
    );
    assert!(matches!(result, Err(SchemaError::Validation(_))));
}

#[test]
fn reject_duplicate_type() {
    let result = parse_schema(
        r#"
        type User { name: String }
        type User { email: String }
        "#,
    );
    assert!(matches!(result, Err(SchemaError::DuplicateType(_))));
}

#[test]
fn reject_unknown_relationship_target() {
    let result = parse_schema(
        r#"
        type User {
            posts: [NonExistent]
        }
        "#,
    );
    assert!(matches!(result, Err(SchemaError::UnknownType(_))));
}

#[test]
fn reject_invalid_inverse() {
    let result = parse_schema(
        r#"
        type User {
            posts: [Post] @inverse(Post.nonexistent)
        }
        type Post {
            author: User
        }
        "#,
    );
    assert!(matches!(result, Err(SchemaError::InvalidInverse(_))));
}

#[test]
fn full_schema_example() {
    let schema = parse_schema(
        r#"
        type User {
            name: String
            email: String @unique
            reputation: u32
            friends: [User] @on_delete(remove)
            posts: [Post] @inverse(Post.author) @on_delete(remove)
            embedding: Vector<1536>
        }

        type Post {
            title: String
            body: String
            author: User @on_delete(cascade)
            tags: [Tag] @on_delete(remove)
            embedding: Vector<1536>
        }

        type Tag {
            name: String @unique
        }
        "#,
    )
    .unwrap();

    assert_eq!(schema.types.len(), 3);
    assert!(schema.get_type("User").is_some());
    assert!(schema.get_type("Post").is_some());
    assert!(schema.get_type("Tag").is_some());

    let user = schema.get_type("User").unwrap();
    assert_eq!(user.scalar_fields().count(), 3); // name, email, reputation
    assert_eq!(user.relationship_fields().count(), 2); // friends, posts
    assert_eq!(user.vector_fields().count(), 1); // embedding
}

#[test]
fn parse_vectorize_directive() {
    let schema = parse_schema(
        r#"
        type Post {
            body: String
            embedding: Vector<384> @vectorize(source: "body", model: "all-MiniLM-L6-v2")
        }
        "#,
    )
    .unwrap();

    let post = schema.get_type("Post").unwrap();
    let emb = post.get_field("embedding").unwrap();
    let vec_def = emb.vectorize().unwrap();
    assert_eq!(vec_def.source_field, "body");
    assert_eq!(vec_def.model, "all-MiniLM-L6-v2");
}

#[test]
fn vectorize_with_index() {
    let schema = parse_schema(
        r#"
        type Post {
            body: String
            embedding: Vector<384> @vectorize(source: "body", model: "all-MiniLM-L6-v2") @index(hnsw, metric: cosine, quantization: turboquant_3bit)
        }
        "#,
    )
    .unwrap();

    let post = schema.get_type("Post").unwrap();
    let emb = post.get_field("embedding").unwrap();
    assert!(emb.vectorize().is_some());
    let idx = emb.directives.iter().find_map(|d| match d {
        Directive::Index(i) => Some(i),
        _ => None,
    });
    assert!(idx.is_some());
}

#[test]
fn reject_vectorize_on_non_vector_field() {
    let result = parse_schema(
        r#"
        type Post {
            body: String @vectorize(source: "body", model: "test")
        }
        "#,
    );
    assert!(matches!(result, Err(SchemaError::Validation(_))));
}

#[test]
fn reject_vectorize_missing_source() {
    let result = parse_schema(
        r#"
        type Post {
            embedding: Vector<384> @vectorize(source: "nonexistent", model: "test")
        }
        "#,
    );
    assert!(matches!(result, Err(SchemaError::Validation(_))));
}

#[test]
fn parse_fulltext_directive_defaults_and_explicit() {
    let schema = parse_schema(
        r#"
        type Post {
            title: String @fulltext
            body: String @fulltext(analyzer: "simple", positions: false)
            slug: String @unique @fulltext(positions: true)
        }
        "#,
    )
    .unwrap();
    let post = schema.get_type("Post").unwrap();

    let title = post.get_field("title").unwrap().fulltext().unwrap();
    assert_eq!(title, &FulltextDef::default());
    assert_eq!(title.analyzer, "simple");
    assert!(title.positions);

    let body = post.get_field("body").unwrap().fulltext().unwrap();
    assert_eq!(body.analyzer, "simple");
    assert!(!body.positions);

    // Stacks with other directives; a partial parameter list keeps the
    // other defaults.
    let slug = post.get_field("slug").unwrap();
    assert!(slug.is_unique());
    assert_eq!(slug.fulltext().unwrap(), &FulltextDef::default());

    // A field without the directive reports none.
    assert!(post.get_field("title").unwrap().vectorize().is_none());
}

#[test]
fn fulltext_bare_and_explicit_defaults_compare_equal() {
    let bare = parse_schema(r#"type P { t: String @fulltext }"#).unwrap();
    let explicit =
        parse_schema(r#"type P { t: String @fulltext(analyzer: "simple", positions: true) }"#)
            .unwrap();
    assert_eq!(bare, explicit);
}

#[test]
fn reject_fulltext_on_non_string_field() {
    for sdl in [
        r#"type P { n: i64 @fulltext }"#,
        r#"type P { b: Bytes @fulltext }"#,
        r#"type P { j: Json @fulltext }"#,
        r#"type P { v: Vector<4> @fulltext }"#,
        r#"type P { r: P @fulltext }"#,
        r#"type P { r: [P] @fulltext }"#,
    ] {
        let err = parse_schema(sdl).unwrap_err();
        match err {
            SchemaError::Validation(msg) => {
                assert!(msg.contains("@fulltext"), "{sdl}: {msg}");
                assert!(msg.contains("requires a String field"), "{sdl}: {msg}");
            }
            other => panic!("{sdl}: expected Validation error, got {other:?}"),
        }
    }
}

#[test]
fn reject_fulltext_bad_parameters() {
    // Unknown analyzer names the known set.
    let err = parse_schema(r#"type P { t: String @fulltext(analyzer: "klingon") }"#)
        .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("unknown @fulltext analyzer"), "{msg}");
    assert!(msg.contains("simple"), "{msg}");

    // Unknown parameter.
    let err = parse_schema(r#"type P { t: String @fulltext(stemming: true) }"#).unwrap_err();
    assert!(err.to_string().contains("unknown @fulltext parameter: stemming"));

    // positions must be a bool literal.
    let err = parse_schema(r#"type P { t: String @fulltext(positions: "yes") }"#).unwrap_err();
    assert!(err.to_string().contains("expected `true` or `false`"), "{err}");
    let err = parse_schema(r#"type P { t: String @fulltext(positions: yes) }"#).unwrap_err();
    assert!(err.to_string().contains("expected `true` or `false`"), "{err}");

    // Duplicates.
    let err = parse_schema(
        r#"type P { t: String @fulltext(positions: true, positions: false) }"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("duplicate @fulltext parameter: positions"));
    let err = parse_schema(
        r#"type P { t: String @fulltext(analyzer: "simple", analyzer: "simple") }"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("duplicate @fulltext parameter: analyzer"));

    // An unterminated parameter list is a syntax error; empty parens are
    // just the defaults.
    assert!(parse_schema(r#"type P { t: String @fulltext( }"#).is_err());
    assert_eq!(
        parse_schema(r#"type P { t: String @fulltext() }"#).unwrap(),
        parse_schema(r#"type P { t: String @fulltext }"#).unwrap()
    );
    // A second @fulltext on one field (conflicting config) is rejected.
    let err = parse_schema(r#"type P { t: String @fulltext(positions: false) @fulltext }"#)
        .unwrap_err();
    assert!(err.to_string().contains("duplicate @fulltext directive"), "{err}");
    // Missing comma between parameters.
    assert!(
        parse_schema(r#"type P { t: String @fulltext(analyzer: "simple" positions: true) }"#)
            .is_err()
    );
}

#[test]
fn reject_vectorize_non_string_source() {
    let result = parse_schema(
        r#"
        type Post {
            count: u32
            embedding: Vector<384> @vectorize(source: "count", model: "test")
        }
        "#,
    );
    assert!(matches!(result, Err(SchemaError::Validation(_))));
}

#[test]
fn parse_type_level_ordered_indexes() {
    let schema = parse_schema(
        r#"
        type Message @index(place, created desc) @index(created) {
            place: String
            created: DateTime
        }
        "#,
    )
    .unwrap();
    let t = &schema.types["Message"];
    assert_eq!(
        t.indexes,
        vec![
            OrderedIndexDef {
                eq_fields: vec!["place".into()],
                order_field: "created".into(),
                descending: true,
            },
            OrderedIndexDef {
                eq_fields: vec![],
                order_field: "created".into(),
                descending: false,
            },
        ]
    );
    let plain = parse_schema("type T { a: u32 }").unwrap();
    assert!(plain.types["T"].indexes.is_empty());
}

#[test]
fn ordered_index_explicit_asc_equals_default() {
    let a = parse_schema("type T @index(a, b asc) { a: u32 b: u32 }").unwrap();
    let b = parse_schema("type T @index(a, b) { a: u32 b: u32 }").unwrap();
    assert_eq!(a, b);
}

#[test]
fn reject_bad_ordered_indexes() {
    let cases = [
        ("type T @index(a desc, b) { a: u32 b: u32 }", "only the last field"),
        ("type T @index(a, nope) { a: u32 }", "unknown field 'nope'"),
        ("type T @index(a, a) { a: u32 }", "twice"),
        ("type T @index(j) { j: Json }", "Json"),
        ("type T @index(v) { v: Vector<3> }", "scalar"),
        ("type T @index(o) { o: T }", "scalar"),
        ("type T @index(a) @index(a asc) { a: u32 }", "declared twice"),
        ("type T @index(a sideways) { a: u32 }", "expected asc, desc"),
        ("type T @index() { a: u32 }", "expected identifier"),
        ("type T @index(a { a: u32 }", "expected ',' or ')'"),
        ("type T @unique { a: u32 }", "unknown type directive"),
    ];
    for (sdl, needle) in cases {
        let err = parse_schema(sdl).expect_err(sdl).to_string();
        assert!(err.contains(needle), "{sdl}: {err}");
    }
}
