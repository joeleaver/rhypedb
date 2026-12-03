//! The typed query builder ([`Query`]) and result row ([`Row`]).
//!
//! These are schema-agnostic, so they live in the client (not in generated
//! code). The codegen emits thin per-type seed constructors (`User::all()`,
//! `User::get(id)`, …) that return a `Query<User>`; `User` only needs to
//! `derive(Deserialize)` for [`Row::from_object`] to materialize it.

use std::marker::PhantomData;

use rhypedb_wire::object::{value_to_query_json, Object};
use serde::de::DeserializeOwned;

use crate::Error;

/// A typed query string targeting one object type `T`.
///
/// Build it from a seed constructor ([`Query::all`] / [`Query::get`] /
/// [`Query::filter_on`]) or [`Query::raw`], optionally chain [`filter`](Self::filter)
/// / [`limit`](Self::limit), then hand it to a [`Client`](crate::Client) method
/// (`fetch`, `fetch_one`, `create`, `execute`). This is a thin string builder;
/// the server validates query composition.
#[derive(Debug, Clone)]
pub struct Query<T> {
    text: String,
    _row: PhantomData<fn() -> T>,
}

impl<T> Query<T> {
    /// Wrap a raw query string. Escape hatch + the primitive the generated
    /// seed constructors build on.
    pub fn raw(text: impl Into<String>) -> Self {
        Query {
            text: text.into(),
            _row: PhantomData,
        }
    }

    /// `Type` — all objects of the type (a bare type name is "all" in the QL).
    pub fn all(type_name: &str) -> Self {
        Query::raw(type_name.to_string())
    }

    /// `Type.get(id)` — a single object by id.
    pub fn get(type_name: &str, id: u64) -> Self {
        Query::raw(format!("{type_name}.get({id})"))
    }

    /// `Type.get_many([id, ...])` — the existing objects among `ids`, in
    /// ascending id order with duplicates removed; missing ids are skipped.
    /// Chains like any set source (`.filter`, `.similar`, `.update`, …).
    pub fn get_many(type_name: &str, ids: &[u64]) -> Self {
        let list = ids.iter().map(u64::to_string).collect::<Vec<_>>().join(", ");
        Query::raw(format!("{type_name}.get_many([{list}])"))
    }

    /// `Type.filter(<predicate>)` — objects matching a predicate.
    pub fn filter_on(type_name: &str, predicate: &str) -> Self {
        Query::raw(format!("{type_name}.filter({predicate})"))
    }

    /// Append `.filter(<predicate>)`, e.g. `.filter(".age > 18")`.
    #[must_use]
    pub fn filter(mut self, predicate: &str) -> Self {
        self.text.push_str(".filter(");
        self.text.push_str(predicate);
        self.text.push(')');
        self
    }

    /// Append `.limit(<n>)`.
    #[must_use]
    pub fn limit(mut self, n: u64) -> Self {
        self.text.push_str(&format!(".limit({n})"));
        self
    }

    /// Append `.offset(<n>)`: skip `n` rows.
    #[must_use]
    pub fn offset(mut self, n: u64) -> Self {
        self.text.push_str(&format!(".offset({n})"));
        self
    }

    /// Append `.order_by(.<field>, asc|desc)`: order the rows by one scalar
    /// field. Only [`after`](Self::after), [`offset`](Self::offset) and
    /// [`limit`](Self::limit) may follow. Fetch the result with
    /// `fetch_page` to get the next page's cursor.
    #[must_use]
    pub fn order_by(mut self, field: &str, direction: Direction) -> Self {
        let dir = match direction {
            Direction::Asc => "asc",
            Direction::Desc => "desc",
        };
        self.text.push_str(&format!(".order_by(.{field}, {dir})"));
        self
    }

    /// Append `.after("<cursor>")`: start right after the last row of the
    /// page whose [`Page::next_cursor`] this is. Goes directly after
    /// [`order_by`](Self::order_by), with the same ordering.
    #[must_use]
    pub fn after(mut self, cursor: &str) -> Self {
        self.text.push_str(&format!(".after({})", ql_string_literal(cursor)));
        self
    }

    /// Append `.matches(.<field>, "<text>", k: <k>)` — ranked full-text search
    /// over a `@fulltext` field. `text` is escaped as a query-language string
    /// literal; the rows come back with [`Row::score`] set (BM25).
    #[must_use]
    pub fn matches(mut self, field: &str, text: &str, k: u64) -> Self {
        self.text.push_str(&format!(
            ".matches(.{field}, {}, k: {k})",
            ql_string_literal(text)
        ));
        self
    }

    /// Borrow the query string (what the client sends).
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Consume the builder, returning the query string.
    pub fn build(self) -> String {
        self.text
    }
}

/// Escape `s` as a query-language string literal (the two escapes the
/// server's parser understands: `\"` and `\\`).
fn ql_string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

impl<T> std::fmt::Display for Query<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

/// The direction of [`Query::order_by`]. Nulls sort first ascending and last
/// descending; ties break by id in the same direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Asc,
    Desc,
}

/// One page of an ordered query (`.order_by(...)`).
#[derive(Debug, Clone)]
pub struct Page<T> {
    /// The page's rows, in order.
    pub rows: Vec<Row<T>>,
    /// Pass to [`Query::after`] to read the next page; `None` when no row
    /// follows this page.
    pub next_cursor: Option<String>,
}

/// The score(s) of one row of a ranked result (`.matches` / `.similar`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Score {
    /// `.matches` → the BM25 score (higher is better); `.similar` → the
    /// index distance under the field's metric (lower is closer) — always
    /// the distance, even when the server reranked the row.
    pub score: f32,
    /// The server's cross-encoder relevance (higher is better). `Some` only
    /// on a `.similar` row the cross-encoder actually scored
    /// (`[vectorizer] cross_encoder` on); such rows are ordered by it.
    pub rerank_score: Option<f32>,
}

/// A query-result row: the object `id` plus its typed scalar fields, and —
/// for a ranked result — its score(s).
#[derive(Debug, Clone)]
pub struct Row<T> {
    pub id: u64,
    pub data: T,
    /// `Some` only for rows of a ranked result, which arrive in rank order:
    /// `.matches` → the BM25 score (higher is better); `.similar` → the
    /// index distance under the field's metric (lower is closer), always —
    /// see [`Row::rerank_score`] for the cross-encoder's score. `None` for
    /// every other query shape.
    pub score: Option<f32>,
    /// The server's cross-encoder relevance (higher is better); `Some` only
    /// on a `.similar` row it actually scored. See [`Score::rerank_score`].
    pub rerank_score: Option<f32>,
}

impl<T: DeserializeOwned> Row<T> {
    /// Materialize a typed row from a decoded wire [`Object`].
    ///
    /// Fields are rendered through the canonical [`value_to_query_json`] (Bytes
    /// → base64, DateTime → RFC 3339, Json inline) — identical to the `/query`
    /// JSON form — then deserialized into `T`, so a struct generated for the
    /// HTTP path deserializes unchanged here.
    pub fn from_object(obj: &Object) -> Result<Self, Error> {
        let mut map = serde_json::Map::with_capacity(obj.fields.len());
        for (name, value) in &obj.fields {
            map.insert(name.clone(), value_to_query_json(value));
        }
        let data = serde_json::from_value(serde_json::Value::Object(map))
            .map_err(|e| Error::Deserialize(e.to_string()))?;
        Ok(Row {
            id: obj.id,
            data,
            score: None,
            rerank_score: None,
        })
    }

    /// Materialize a typed row of a ranked result (see [`Row::score`]).
    pub fn from_scored(obj: &Object, score: Score) -> Result<Self, Error> {
        let mut row = Self::from_object(obj)?;
        row.score = Some(score.score);
        row.rerank_score = score.rerank_score;
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rhypedb_wire::object::{FieldMap, Value};

    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct User {
        name: Option<String>,
        age: Option<u32>,
    }

    #[test]
    fn query_builder_composes_expected_strings() {
        assert_eq!(Query::<User>::all("User").as_str(), "User");
        assert_eq!(Query::<User>::get("User", 7).as_str(), "User.get(7)");
        assert_eq!(
            Query::<User>::filter_on("User", ".team == 3")
                .order_by("age", Direction::Desc)
                .after("a\"b")
                .offset(1)
                .limit(20)
                .as_str(),
            r#"User.filter(.team == 3).order_by(.age, desc).after("a\"b").offset(1).limit(20)"#
        );
        assert_eq!(
            Query::<User>::all("User").order_by("age", Direction::Asc).as_str(),
            "User.order_by(.age, asc)"
        );
        assert_eq!(
            Query::<User>::get_many("User", &[3, 1, u64::MAX]).as_str(),
            "User.get_many([3, 1, 18446744073709551615])"
        );
        assert_eq!(Query::<User>::get_many("User", &[]).as_str(), "User.get_many([])");
        assert_eq!(
            Query::<User>::filter_on("User", ".age > 18").as_str(),
            "User.filter(.age > 18)"
        );
        assert_eq!(
            Query::<User>::all("User")
                .filter(".age > 18")
                .limit(5)
                .build(),
            "User.filter(.age > 18).limit(5)"
        );
        assert_eq!(Query::<User>::raw("anything").as_str(), "anything");
        assert_eq!(
            Query::<User>::all("Post")
                .filter(".published == true")
                .matches("body", "invoice \"4471\" a\\b", 20)
                .build(),
            r#"Post.filter(.published == true).matches(.body, "invoice \"4471\" a\\b", k: 20)"#
        );
    }

    #[test]
    fn row_from_scored_carries_the_score() {
        let obj = Object {
            type_name: "User".into(),
            id: 9,
            fields: FieldMap::new(),
            raw_fields: None,
        };
        let row = Row::<User>::from_scored(&obj, Score { score: 2.5, rerank_score: None }).unwrap();
        assert_eq!(row.score, Some(2.5));
        assert_eq!(row.rerank_score, None);
        let reranked =
            Row::<User>::from_scored(&obj, Score { score: 0.1, rerank_score: Some(7.25) }).unwrap();
        assert_eq!((reranked.score, reranked.rerank_score), (Some(0.1), Some(7.25)));
        assert_eq!(Row::<User>::from_object(&obj).unwrap().score, None);
    }

    #[test]
    fn row_from_object_materializes_typed_fields() {
        let mut fields = FieldMap::new();
        fields.insert("name".into(), Value::String("Ada".into()));
        fields.insert("age".into(), Value::U32(36));
        let obj = Object {
            type_name: "User".into(),
            id: 42,
            fields,
            raw_fields: None,
        };
        let row = Row::<User>::from_object(&obj).unwrap();
        assert_eq!(row.id, 42);
        assert_eq!(
            row.data,
            User {
                name: Some("Ada".into()),
                age: Some(36),
            }
        );
    }

    #[test]
    fn row_from_object_tolerates_missing_fields() {
        // Column-projected results omit fields; Option<T> fields stay None.
        let obj = Object {
            type_name: "User".into(),
            id: 1,
            fields: FieldMap::new(),
            raw_fields: None,
        };
        let row = Row::<User>::from_object(&obj).unwrap();
        assert_eq!(row.data, User { name: None, age: None });
    }
}
