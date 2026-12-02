use super::*;

#[test]
fn parse_get() {
    let q = parse_query("User.get(42)").unwrap();
    assert_eq!(
        q.source,
        Source::Get {
            type_name: "User".into(),
            id: 42
        }
    );
    assert!(q.steps.is_empty());
}

#[test]
fn parse_filter() {
    let q = parse_query("User.filter(.age > 18)").unwrap();
    match &q.source {
        Source::Filter { type_name, predicate } => {
            assert_eq!(type_name, "User");
            match predicate {
                Predicate::Compare { field_path, op, value } => {
                    assert_eq!(field_path, "age");
                    assert_eq!(*op, CompareOp::Gt);
                    assert_eq!(*value, Literal::Int(18));
                }
                _ => panic!("expected Compare"),
            }
        }
        _ => panic!("expected Filter source"),
    }
}

#[test]
fn parse_scientific_notation_floats() {
    fn cmp_value(sdl: &str) -> Literal {
        match parse_query(sdl).unwrap().source {
            Source::Filter { predicate, .. } => match predicate {
                Predicate::Compare { value, .. } => value,
                other => panic!("expected Compare, got {other:?}"),
            },
            other => panic!("expected Filter source, got {other:?}"),
        }
    }
    assert_eq!(cmp_value("T.filter(.x > 1e5)"), Literal::Float(1e5));
    assert_eq!(cmp_value("T.filter(.x > 1.2e-3)"), Literal::Float(1.2e-3));
    assert_eq!(cmp_value("T.filter(.x > -3E+2)"), Literal::Float(-3E+2));
    assert_eq!(cmp_value("T.filter(.x > 2.5)"), Literal::Float(2.5));
    // No exponent → still an integer literal.
    assert_eq!(cmp_value("T.filter(.x > 42)"), Literal::Int(42));
}

#[test]
fn parse_string_escapes() {
    fn str_value(sdl: &str) -> String {
        match parse_query(sdl).unwrap().source {
            Source::Create { fields, .. } => match fields.get("s") {
                Some(Literal::String(s)) => s.clone(),
                other => panic!("expected String, got {other:?}"),
            },
            other => panic!("expected Create, got {other:?}"),
        }
    }
    // Escaped quote and backslash now unescape correctly.
    assert_eq!(str_value(r#"T.create({ s: "say \"hi\"" })"#), r#"say "hi""#);
    assert_eq!(str_value(r#"T.create({ s: "a\\b" })"#), r"a\b");
    // Newline / tab.
    assert_eq!(str_value(r#"T.create({ s: "a\nb\tc" })"#), "a\nb\tc");
    // Unknown escape is preserved verbatim (e.g. a Windows path).
    assert_eq!(str_value(r#"T.create({ s: "C:\foo" })"#), r"C:\foo");
    // Plain strings are unchanged.
    assert_eq!(str_value(r#"T.create({ s: "plain" })"#), "plain");
}

#[test]
fn parse_create() {
    let q = parse_query(r#"User.create({ name: "Alice", age: 30 })"#).unwrap();
    match &q.source {
        Source::Create { type_name, fields } => {
            assert_eq!(type_name, "User");
            assert_eq!(fields.get("name"), Some(&Literal::String("Alice".into())));
            assert_eq!(fields.get("age"), Some(&Literal::Int(30)));
        }
        _ => panic!("expected Create source"),
    }
}

#[test]
fn parse_raw_json_literal() {
    // A `{ … }` / `[ … ]` in value position parses as a raw JSON literal,
    // even with nested containers and braces/brackets inside strings.
    let q = parse_query(
        r#"Doc.create({ meta: { "k": 1, "s": "a}b]c", "arr": [1, {"x": true}] }, tags: ["a", "b"] })"#,
    )
    .unwrap();
    match &q.source {
        Source::Create { fields, .. } => {
            assert_eq!(
                fields.get("meta"),
                Some(&Literal::Json(
                    serde_json::json!({"k": 1, "s": "a}b]c", "arr": [1, {"x": true}]})
                ))
            );
            assert_eq!(
                fields.get("tags"),
                Some(&Literal::Json(serde_json::json!(["a", "b"])))
            );
        }
        _ => panic!("expected Create source"),
    }
    // A malformed JSON literal is a clean parse error, not a panic.
    assert!(parse_query(r#"Doc.create({ meta: { "k": } })"#).is_err());
    assert!(parse_query(r#"Doc.create({ meta: { "k": 1 )"#).is_err());
}

#[test]
fn parse_traverse() {
    let q = parse_query("User.get(1).friends").unwrap();
    assert_eq!(q.steps.len(), 1);
    assert_eq!(
        q.steps[0],
        Step::Traverse {
            field_name: "friends".into()
        }
    );
}

#[test]
fn parse_chained_traverse_and_filter() {
    let q = parse_query(r#"User.get(1).friends.posts.filter(.title == "hello")"#).unwrap();
    assert_eq!(q.steps.len(), 3);
    assert_eq!(
        q.steps[0],
        Step::Traverse {
            field_name: "friends".into()
        }
    );
    assert_eq!(
        q.steps[1],
        Step::Traverse {
            field_name: "posts".into()
        }
    );
    match &q.steps[2] {
        Step::Filter { predicate } => match predicate {
            Predicate::Compare { field_path, op, value } => {
                assert_eq!(field_path, "title");
                assert_eq!(*op, CompareOp::Eq);
                assert_eq!(*value, Literal::String("hello".into()));
            }
            _ => panic!("expected Compare"),
        },
        _ => panic!("expected Filter step"),
    }
}

#[test]
fn parse_similar_with_vector() {
    let q = parse_query("Post.similar(.embedding, [1.0, 2.0, 3.0], k: 10)").unwrap();
    assert_eq!(q.steps.len(), 1);
    match &q.steps[0] {
        Step::Similar {
            field_name,
            query,
            k,
            ef,
            rerank,
        } => {
            assert_eq!(field_name, "embedding");
            assert_eq!(*query, SimilarQuery::Vector(vec![1.0, 2.0, 3.0]));
            assert_eq!(*k, 10);
            assert_eq!(*ef, None);
            assert_eq!(*rerank, None);
        }
        _ => panic!("expected Similar step"),
    }
}

#[test]
fn parse_similar_with_text() {
    let q = parse_query(r#"Post.similar(.embedding, "distributed systems", k: 5)"#).unwrap();
    assert_eq!(q.steps.len(), 1);
    match &q.steps[0] {
        Step::Similar {
            field_name,
            query,
            k,
            ef,
            rerank,
        } => {
            assert_eq!(field_name, "embedding");
            assert_eq!(
                *query,
                SimilarQuery::Text("distributed systems".into())
            );
            assert_eq!(*k, 5);
            assert_eq!(*ef, None);
            assert_eq!(*rerank, None);
        }
        _ => panic!("expected Similar step"),
    }
}

#[test]
fn parse_similar_with_ef_and_rerank() {
    // Both params, vector query.
    let q = parse_query("Post.similar(.embedding, [1.0, 0.0], k: 10, ef: 200, rerank: 50)")
        .unwrap();
    match &q.steps[0] {
        Step::Similar { k, ef, rerank, .. } => {
            assert_eq!(*k, 10);
            assert_eq!(*ef, Some(200));
            assert_eq!(*rerank, Some(50));
        }
        _ => panic!("expected Similar step"),
    }

    // Reversed order, text query, rerank then ef.
    let q = parse_query(r#"Post.similar(.embedding, "hello", k: 3, rerank: 40, ef: 128)"#)
        .unwrap();
    match &q.steps[0] {
        Step::Similar { ef, rerank, .. } => {
            assert_eq!(*ef, Some(128));
            assert_eq!(*rerank, Some(40));
        }
        _ => panic!("expected Similar step"),
    }

    // Only ef.
    let q = parse_query("Post.similar(.embedding, [1.0, 0.0], k: 10, ef: 75)").unwrap();
    match &q.steps[0] {
        Step::Similar { ef, rerank, .. } => {
            assert_eq!(*ef, Some(75));
            assert_eq!(*rerank, None);
        }
        _ => panic!("expected Similar step"),
    }

    // Trailing comma is tolerated.
    let q = parse_query("Post.similar(.embedding, [1.0, 0.0], k: 10, ef: 75,)").unwrap();
    assert!(matches!(&q.steps[0], Step::Similar { ef: Some(75), .. }));
}

#[test]
fn parse_similar_rejects_bad_params() {
    // Unknown parameter name.
    assert!(parse_query("Post.similar(.embedding, [1.0, 0.0], k: 10, foo: 5)").is_err());
    // ef must be >= 1.
    assert!(parse_query("Post.similar(.embedding, [1.0, 0.0], k: 10, ef: 0)").is_err());
    // Negative count is rejected by parse_count.
    assert!(parse_query("Post.similar(.embedding, [1.0, 0.0], k: 10, rerank: -1)").is_err());
}

#[test]
fn parse_matches_step() {
    let q = parse_query(r#"Post.matches(.body, "invoice 4471", k: 20)"#).unwrap();
    assert_eq!(q.source, Source::All { type_name: "Post".into() });
    assert_eq!(
        q.steps,
        vec![Step::Matches {
            field_name: "body".into(),
            query: "invoice 4471".into(),
            k: 20,
        }]
    );
    // After a filter, with escapes and whitespace; a trailing comma is tolerated.
    let q = parse_query(
        r#"Post.filter(.published == true).matches( .body , "+\"a b\" c\n" , k: 3 , )"#,
    )
    .unwrap();
    // `Post.filter(..)` is the SOURCE; `.matches` is the only step.
    assert!(matches!(q.source, Source::Filter { .. }));
    assert_eq!(q.steps.len(), 1);
    assert_eq!(
        q.steps[0],
        Step::Matches {
            field_name: "body".into(),
            query: "+\"a b\" c\n".into(),
            k: 3,
        }
    );
    // Resets the limit/offset ordering rule like `.similar`.
    assert!(parse_query(r#"Post.limit(5).matches(.body, "x", k: 2).offset(1)"#).is_ok());
}

#[test]
fn parse_matches_rejects_bad_shapes() {
    for q in [
        r#"Post.matches(.body, invoice, k: 20)"#,
        r#"Post.matches(.body, ["a"], k: 20)"#,
        r#"Post.matches(.body, "x")"#,
        r#"Post.matches(.body, "x", 20)"#,
        r#"Post.matches(.body, "x", k: -1)"#,
        r#"Post.matches(.body, "x", k: 2, ef: 5)"#,
        r#"Post.matches(body, "x", k: 2)"#,
        r#"Post.matches("x", k: 2)"#,
    ] {
        assert!(parse_query(q).is_err(), "{q}");
    }
}

#[test]
fn parse_update() {
    let q = parse_query(r#"User.get(1).update({ name: "Bob" })"#).unwrap();
    assert_eq!(q.steps.len(), 1);
    match &q.steps[0] {
        Step::Update { fields } => {
            assert_eq!(fields.get("name"), Some(&Literal::String("Bob".into())));
        }
        _ => panic!("expected Update step"),
    }
}

#[test]
fn parse_delete() {
    let q = parse_query("Movie.get(42).delete()").unwrap();
    assert_eq!(q.steps.len(), 1);
    assert_eq!(q.steps[0], Step::Delete);
}

#[test]
fn parse_link_with_edge_props() {
    let q = parse_query(
        r#"User.get(1).favorite_movies.link(Movie.get(42), { rating: 4.5 })"#,
    )
    .unwrap();
    assert_eq!(q.steps.len(), 2);
    assert_eq!(
        q.steps[0],
        Step::Traverse {
            field_name: "favorite_movies".into()
        }
    );
    match &q.steps[1] {
        Step::Link {
            field_name: None,
            target_type,
            target_id,
            edge_fields,
        } => {
            assert_eq!(target_type, "Movie");
            assert_eq!(*target_id, 42);
            assert_eq!(edge_fields.get("rating"), Some(&Literal::Float(4.5)));
        }
        _ => panic!("expected Link step"),
    }
}

#[test]
fn parse_unlink() {
    let q = parse_query("User.get(1).friends.unlink(User.get(5))").unwrap();
    assert_eq!(q.steps.len(), 2);
    match &q.steps[1] {
        Step::Unlink {
            field_name: None,
            target_type,
            target_id,
        } => {
            assert_eq!(target_type, "User");
            assert_eq!(*target_id, 5);
        }
        _ => panic!("expected Unlink step"),
    }
}

#[test]
fn parse_limit_offset() {
    // Pagination idiom: offset before limit ("skip 20, take 10").
    let q = parse_query("User.filter(.age > 18).offset(20).limit(10)").unwrap();
    assert_eq!(q.steps.len(), 2);
    assert_eq!(q.steps[0], Step::Offset { count: 20 });
    assert_eq!(q.steps[1], Step::Limit { count: 10 });
}

#[test]
fn limit_before_offset_is_rejected() {
    // `.limit(N).offset(M)` is the pagination footgun under sequential
    // pipeline semantics (take N then skip M = N-M rows); the parser
    // rejects it and points at the `.offset(M).limit(N)` idiom.
    let err = parse_query("User.filter(.age > 18).limit(10).offset(20)").unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("offset") && msg.contains("limit"),
        "expected an offset/limit ordering error, got: {msg}"
    );
}

#[test]
fn limit_then_traverse_then_offset_is_allowed() {
    // A traverse between limit and offset changes which collection they act
    // on ("take 10 users, go to friends, skip 5 friends"), so it is NOT the
    // pagination footgun and must parse.
    let q = parse_query("User.filter(.age > 18).limit(10).friends.offset(5)").unwrap();
    assert_eq!(q.steps.len(), 3);
    assert_eq!(q.steps[0], Step::Limit { count: 10 });
    assert!(matches!(q.steps[1], Step::Traverse { .. }));
    assert_eq!(q.steps[2], Step::Offset { count: 5 });
}

/// Every place a query names an object id, with `{}` for the id.
const ID_POSITIONS: [&str; 6] = [
    "User.get({})",
    "User.get_many([{}])",
    "User.get(1).link(Page.get({}))",
    "User.get(1).link(.parent, Page.get({}), {w: 1})",
    "User.get(1).unlink(Page.get({}))",
    "User.get(1).unlink(.parent, Page.get({}))",
];

/// The id the query at one of `ID_POSITIONS` names.
fn id_at(q: &str) -> u64 {
    let q = parse_query(q).unwrap();
    match (&q.source, q.steps.last()) {
        (_, Some(Step::Link { target_id, .. } | Step::Unlink { target_id, .. })) => *target_id,
        (Source::Get { id, .. }, None) => *id,
        (Source::GetMany { ids, .. }, None) => {
            assert_eq!(ids.len(), 1);
            ids[0]
        }
        other => panic!("unexpected parse {other:?}"),
    }
}

#[test]
fn ids_cover_the_full_u64_range_at_every_position() {
    for id in [0, 7, i64::MAX as u64, i64::MAX as u64 + 1, u64::MAX] {
        for pos in ID_POSITIONS {
            let q = pos.replace("{}", &format!(" {id} "));
            assert_eq!(id_at(&q), id, "{q}");
        }
    }
}

#[test]
fn negative_ids_are_rejected_at_every_position() {
    for bad in ["-1", "-0", "-9223372036854775808", "-18446744073709551615"] {
        for pos in ID_POSITIONS {
            let q = pos.replace("{}", bad);
            match parse_query(&q) {
                Err(QueryError::Parse { message, .. }) => {
                    assert_eq!(message, "an object id cannot be negative", "{q}")
                }
                other => panic!("{q} must be a parse error, got {other:?}"),
            }
        }
    }
}

#[test]
fn malformed_or_overflowing_ids_are_rejected_at_every_position() {
    for bad in [
        "18446744073709551616",
        "99999999999999999999999999",
        "+1",
        "1.5",
        "1e3",
        "\"1\"",
        "",
    ] {
        for pos in ID_POSITIONS {
            // `get_many([])` is a valid empty list, not a missing id.
            if bad.is_empty() && pos.contains("get_many") {
                continue;
            }
            let q = pos.replace("{}", bad);
            assert!(
                matches!(parse_query(&q), Err(QueryError::Parse { .. })),
                "{q} must be a parse error"
            );
        }
    }
}

#[test]
fn negative_count_is_rejected() {
    // limit/offset/k wrap to a huge usize if parsed as a raw cast; reject.
    assert!(parse_query("User.limit(-1)").is_err());
    assert!(parse_query("User.offset(-5)").is_err());
    assert!(parse_query("User.limit(-0)").is_err());
    assert!(parse_query("User.limit(1.5)").is_err());
    let too_big = format!("User.limit({}0)", usize::MAX);
    assert!(matches!(parse_query(&too_big), Err(QueryError::Parse { .. })));
    let q = parse_query(&format!("User.limit({})", usize::MAX)).unwrap();
    assert_eq!(q.steps, vec![Step::Limit { count: usize::MAX }]);
}

#[test]
fn predicate_and_binds_tighter_than_or() {
    // `a && b || c` parses as `Or(And(a, b), c)` (standard precedence).
    let q = parse_query("User.filter(.a > 1 && .b > 2 || .c > 3)").unwrap();
    let pred = match &q.source {
        Source::Filter { predicate, .. } => predicate,
        _ => panic!("expected filter source"),
    };
    match pred {
        Predicate::Or(left, right) => {
            assert!(matches!(**left, Predicate::And(_, _)), "left of Or should be And(a,b), got {left:?}");
            assert!(matches!(**right, Predicate::Compare { .. }), "right of Or should be c, got {right:?}");
        }
        other => panic!("expected Or at top, got {other:?}"),
    }
}

#[test]
fn predicate_or_then_and_groups_correctly() {
    // `a || b && c` parses as `Or(a, And(b, c))`.
    let q = parse_query("User.filter(.a > 1 || .b > 2 && .c > 3)").unwrap();
    let pred = match &q.source {
        Source::Filter { predicate, .. } => predicate,
        _ => panic!("expected filter source"),
    };
    match pred {
        Predicate::Or(left, right) => {
            assert!(matches!(**left, Predicate::Compare { .. }), "left of Or should be a, got {left:?}");
            assert!(matches!(**right, Predicate::And(_, _)), "right of Or should be And(b,c), got {right:?}");
        }
        other => panic!("expected Or at top, got {other:?}"),
    }
}

#[test]
fn predicate_parentheses_override_precedence() {
    // `(a || b) && c` parses as `And(Or(a, b), c)`.
    let q = parse_query("User.filter((.a > 1 || .b > 2) && .c > 3)").unwrap();
    let pred = match &q.source {
        Source::Filter { predicate, .. } => predicate,
        _ => panic!("expected filter source"),
    };
    match pred {
        Predicate::And(left, right) => {
            assert!(matches!(**left, Predicate::Or(_, _)), "left of And should be Or(a,b), got {left:?}");
            assert!(matches!(**right, Predicate::Compare { .. }), "right of And should be c, got {right:?}");
        }
        other => panic!("expected And at top, got {other:?}"),
    }
}

#[test]
fn parse_contains_predicate() {
    let q = parse_query(r#"Post.filter(.title.contains("invoice"))"#).unwrap();
    assert_eq!(
        q.source,
        Source::Filter {
            type_name: "Post".into(),
            predicate: Predicate::Contains {
                field_path: "title".into(),
                needle: "invoice".into(),
            },
        }
    );

    // Composes with comparisons and boolean operators, in a step too.
    let q = parse_query(
        r#"User.get(1).posts.filter(.published == true && (.body.contains("a b") || .title.contains("x")))"#,
    )
    .unwrap();
    match &q.steps[1] {
        Step::Filter { predicate } => match predicate {
            Predicate::And(l, r) => {
                assert!(matches!(**l, Predicate::Compare { .. }));
                match &**r {
                    Predicate::Or(a, b) => {
                        assert_eq!(
                            **a,
                            Predicate::Contains {
                                field_path: "body".into(),
                                needle: "a b".into()
                            }
                        );
                        assert_eq!(
                            **b,
                            Predicate::Contains {
                                field_path: "title".into(),
                                needle: "x".into()
                            }
                        );
                    }
                    other => panic!("expected Or, got {other:?}"),
                }
            }
            other => panic!("expected And, got {other:?}"),
        },
        other => panic!("expected Filter step, got {other:?}"),
    }

    // Escapes inside the needle go through the normal string literal
    // parser; whitespace around the argument is tolerated.
    let q = parse_query(r#"Post.filter(.title.contains( "a\"q\"" ))"#).unwrap();
    assert!(matches!(
        q.source,
        Source::Filter { predicate: Predicate::Contains { ref needle, .. }, .. } if needle == "a\"q\""
    ));

    // A dotted path keeps its head as the path and `contains` as the method.
    let q = parse_query(r#"Post.filter(.meta.k.contains("x"))"#).unwrap();
    assert!(matches!(
        q.source,
        Source::Filter { predicate: Predicate::Contains { ref field_path, .. }, .. } if field_path == "meta.k"
    ));
}

#[test]
fn parse_contains_rejects_non_string_argument() {
    assert!(parse_query(r#"Post.filter(.title.contains(1))"#).is_err());
    assert!(parse_query(r#"Post.filter(.title.contains())"#).is_err());
    assert!(parse_query(r#"Post.filter(.title.contains("a", "b"))"#).is_err());
    assert!(parse_query(r#"Post.filter(.title.contains "a")"#).is_err());
    // A field literally named `contains` still works as a comparison.
    let q = parse_query(r#"Post.filter(.contains == "x")"#).unwrap();
    assert!(matches!(
        q.source,
        Source::Filter { predicate: Predicate::Compare { ref field_path, .. }, .. } if field_path == "contains"
    ));
}

#[test]
fn parse_boolean_literal() {
    let q = parse_query("User.filter(.active == true)").unwrap();
    match &q.source {
        Source::Filter { predicate, .. } => match predicate {
            Predicate::Compare { value, .. } => {
                assert_eq!(*value, Literal::Bool(true));
            }
            _ => panic!("expected Compare"),
        },
        _ => panic!("expected Filter"),
    }
}

#[test]
fn parse_nested_field_path() {
    let q = parse_query(r#"User.get(1).friends.posts.filter(.tags.name == "rust")"#).unwrap();
    match &q.steps[2] {
        Step::Filter { predicate } => match predicate {
            Predicate::Compare { field_path, .. } => {
                assert_eq!(field_path, "tags.name");
            }
            _ => panic!("expected Compare"),
        },
        _ => panic!("expected Filter"),
    }
}

#[test]
fn parse_and_predicate() {
    let q = parse_query("User.filter(.age > 18 && .age < 65)").unwrap();
    match &q.source {
        Source::Filter { predicate, .. } => {
            assert!(matches!(predicate, Predicate::And(_, _)));
        }
        _ => panic!("expected Filter"),
    }
}

#[test]
fn parse_negative_number() {
    let q = parse_query("User.filter(.score > -10)").unwrap();
    match &q.source {
        Source::Filter { predicate, .. } => match predicate {
            Predicate::Compare { value, .. } => {
                assert_eq!(*value, Literal::Int(-10));
            }
            _ => panic!("expected Compare"),
        },
        _ => panic!("expected Filter"),
    }
}

#[test]
fn parse_float_literal() {
    let q = parse_query("User.filter(.score > 2.5)").unwrap();
    match &q.source {
        Source::Filter { predicate, .. } => match predicate {
            Predicate::Compare { value, .. } => {
                assert_eq!(*value, Literal::Float(2.5));
            }
            _ => panic!("expected Compare"),
        },
        _ => panic!("expected Filter"),
    }
}

#[test]
fn parse_complex_query() {
    let q = parse_query(
        r#"User.get(1).friends.favorite_movies.filter(.genre == "sci-fi").similar(.embedding, [0.1, 0.2], k: 5).limit(10)"#,
    )
    .unwrap();

    assert_eq!(
        q.source,
        Source::Get {
            type_name: "User".into(),
            id: 1
        }
    );
    assert_eq!(q.steps.len(), 5);
    assert!(matches!(&q.steps[0], Step::Traverse { field_name } if field_name == "friends"));
    assert!(matches!(&q.steps[1], Step::Traverse { field_name } if field_name == "favorite_movies"));
    assert!(matches!(&q.steps[2], Step::Filter { .. }));
    assert!(matches!(&q.steps[3], Step::Similar { k: 5, .. }));
    assert_eq!(q.steps[4], Step::Limit { count: 10 });
}
