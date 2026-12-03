//! Parsing `.order_by` / `.after` and the placement rules.

use super::parse_query;
use crate::ast::{CompareOp, Literal, Predicate, Source, Step};

fn steps(q: &str) -> Vec<Step> {
    parse_query(q).unwrap().steps
}

fn refused(q: &str) -> String {
    parse_query(q).unwrap_err().to_string()
}

#[test]
fn parses_order_by_with_and_without_a_direction() {
    let order = |field: &str, descending| Step::OrderBy { field_name: field.into(), descending };
    assert_eq!(steps("Msg.order_by(.at)"), vec![order("at", false)]);
    assert_eq!(steps("Msg.order_by( .at , asc )"), vec![order("at", false)]);
    assert_eq!(steps("Msg.order_by(.at, desc)"), vec![order("at", true)]);
}

#[test]
fn parses_a_feed_page_query() {
    let q = parse_query(
        r#"Msg.filter(.place == "p").order_by(.created, desc).after("AQID").offset(2).limit(50)"#,
    )
    .unwrap();
    assert_eq!(
        q.source,
        Source::Filter {
            type_name: "Msg".into(),
            predicate: Predicate::Compare {
                field_path: "place".into(),
                op: CompareOp::Eq,
                value: Literal::String("p".into()),
            },
        }
    );
    assert_eq!(
        q.steps,
        vec![
            Step::OrderBy { field_name: "created".into(), descending: true },
            Step::After { cursor: "AQID".into() },
            Step::Offset { count: 2 },
            Step::Limit { count: 50 },
        ]
    );
}

#[test]
fn rejects_a_bad_direction() {
    assert!(refused("Msg.order_by(.at, down)").contains("`asc` or `desc`"));
    assert!(refused("Msg.order_by(at)").contains("expected '.'"));
}

#[test]
fn rejects_misplaced_ordering_steps() {
    for (q, says) in [
        (r#"Msg.after("x")"#, "directly follow"),
        (r#"Msg.order_by(.at).limit(2).after("x")"#, "directly follow"),
        (r#"Msg.after("x").order_by(.at)"#, "directly follow"),
        (r#"Msg.order_by(.at).after("x").after("y")"#, "directly follow"),
        ("Msg.order_by(.at).order_by(.n)", "one `.order_by"),
        ("Msg.order_by(.at).filter(.n == 1)", "may follow"),
        ("Msg.order_by(.at).delete()", "may follow"),
        ("Msg.order_by(.at).author", "may follow"),
        ("Msg.order_by(.at).limit(2).offset(1)", "must come before"),
        (r#"Msg.matches(.body, "x", k: 5).order_by(.at)"#, "ordered by score"),
        ("Msg.similar(.v, [1.0], k: 5).order_by(.at)", "ordered by score"),
        ("Msg.create({n: 1}).order_by(.at)", "create returns one object"),
    ] {
        let err = refused(q);
        assert!(err.contains(says), "{q}: {err}");
    }
}

#[test]
fn ordering_may_follow_filters_and_traversals() {
    // `Msg.filter(...)` is the source; the steps are the two hops, order_by, limit.
    assert_eq!(steps("Msg.filter(.n > 1).author.posts.order_by(.at).limit(3)").len(), 4);
    assert_eq!(steps("Msg.get_many([1, 2]).order_by(.at, desc)").len(), 1);
}
