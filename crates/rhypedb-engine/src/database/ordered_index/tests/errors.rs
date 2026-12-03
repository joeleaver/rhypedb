//! Requests the page API refuses.

use super::support::{FEED, msg, open};
use crate::database::{OrderedPageRequest, PageCursor};
use crate::error::EngineError;
use crate::object::Value;

fn request<'a>(
    eq: &'a [(&'a str, Value)],
    order_field: &'a str,
    descending: bool,
    after: Option<&'a PageCursor>,
) -> OrderedPageRequest<'a> {
    OrderedPageRequest { eq, order_field, descending, after, limit: 10 }
}

#[test]
fn an_ordering_no_index_serves_is_refused() {
    let db = open(FEED);
    let eq = [("place", Value::String("a".into()))];
    // `@index(place, score)` is not declared; neither is `n`-equality.
    for (eq, order, desc) in [
        (&eq[..], "score", false),
        (&[("n", Value::U32(1))][..], "at", true),
        (&[][..], "at", true),
    ] {
        let err = db.ordered_page("Msg", &request(eq, order, desc, None)).unwrap_err();
        assert!(matches!(err, EngineError::NoOrderedIndex { .. }), "{err}");
    }
    assert!(db.has_ordered_index("Msg", &["place"], "at", true));
    assert!(!db.has_ordered_index("Msg", &["place"], "score", true));
}

#[test]
fn a_cursor_of_another_ordering_is_refused() {
    let db = open(FEED);
    for n in 0..5 {
        msg(&db, Some("a"), Some(n), n as u32);
    }
    let eq = [("place", Value::String("a".into()))];
    let mut first = request(&eq, "at", true, None);
    first.limit = 2;
    let cursor = db.ordered_page("Msg", &first).unwrap().next_cursor.unwrap();
    // The same field the other way, and another field.
    for (order, desc) in [("at", false), ("place", false)] {
        let eq_for: &[(&str, Value)] = if order == "place" { &[] } else { &eq };
        let err = db.ordered_page("Msg", &request(eq_for, order, desc, Some(&cursor))).unwrap_err();
        assert!(matches!(err, EngineError::InvalidPageCursor(_)), "{err}");
    }
    let err = db.order_objects("Msg", Vec::new(), "score", true, Some(&cursor), None).unwrap_err();
    assert!(matches!(err, EngineError::InvalidPageCursor(_)), "{err}");
}

#[test]
fn malformed_cursors_are_refused() {
    for text in ["", "!!!", "AAAA", "AQ", &"A".repeat(40)] {
        let err = PageCursor::decode(text).unwrap_err();
        assert!(matches!(err, EngineError::InvalidPageCursor(_)), "{text:?}: {err}");
    }
}

#[test]
fn an_equality_value_of_the_wrong_kind_is_refused() {
    let db = open(FEED);
    let eq = [("place", Value::I64(3))];
    let err = db.ordered_page("Msg", &request(&eq, "at", true, None)).unwrap_err();
    assert!(matches!(err, EngineError::TypeMismatch { .. }), "{err}");
}

#[test]
fn order_objects_refuses_fields_without_an_order() {
    let db = open(FEED);
    let err = db.order_objects("Msg", Vec::new(), "body", false, None, None).unwrap_err();
    assert!(matches!(err, EngineError::NotOrderable { .. }), "{err}");
    let err = db.order_objects("Msg", Vec::new(), "nope", false, None, None).unwrap_err();
    assert!(matches!(err, EngineError::FieldNotFound { .. }), "{err}");
}
