//! Every object id and count position parses an unsigned integer of the
//! full target range and refuses a sign, a fraction, an exponent or overflow
//! (GH #67).

use super::*;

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
    for bad in ["k: 1e3", "k: +1", "k: 10, ef: +1", "k: 10, ef: 1.5", "k: 10, rerank: -0"] {
        let q = format!("Post.similar(.embedding, [1.0, 0.0], {bad})");
        assert!(
            matches!(parse_query(&q), Err(QueryError::Parse { .. })),
            "{q} must be a parse error"
        );
    }
    let q = parse_query(&format!("User.limit({})", usize::MAX)).unwrap();
    assert_eq!(q.steps, vec![Step::Limit { count: usize::MAX }]);
}
