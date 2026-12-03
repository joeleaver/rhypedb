use std::collections::HashMap;

mod txn;
pub use txn::{IdRef, MAX_TXN_OPS, Statement, Transaction, TxnOp, TxnValue};

/// A complete query — a chain of operations starting from a type source.
#[derive(Debug, Clone, PartialEq)]
pub struct Query {
    pub source: Source,
    pub steps: Vec<Step>,
}

/// The starting point of a query — always a type name.
#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    /// `Type.get(id)` — fetch a single object by ID.
    Get { type_name: String, id: u64 },

    /// `Type.get_many([id, ...])` — the objects of `Type` with these ids.
    /// Missing ids are skipped; the result is in ascending id order with
    /// duplicates removed (the engine's `Database::get_many` semantics). A
    /// set source: it chains, filters, ranks and writes like `Type.filter(..)`.
    GetMany { type_name: String, ids: Vec<u64> },

    /// `Type.filter(...)` — scan a type with a predicate.
    Filter {
        type_name: String,
        predicate: Predicate,
    },

    /// `Type.create({...})` — create an object.
    Create {
        type_name: String,
        fields: HashMap<String, Literal>,
    },

    /// `Type.create_batch([{...}, {...}, ...])` — create N objects in one
    /// transaction (single WAL append + commit). The COPY-shaped path for
    /// bulk inserts.
    CreateBatch {
        type_name: String,
        rows: Vec<HashMap<String, Literal>>,
    },

    /// `Type` — reference to all objects of a type (for chaining).
    All { type_name: String },
}

/// A step in the query chain after the source.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// `.field_name` — traverse a relationship.
    Traverse {
        field_name: String,
    },

    /// `.filter(.field op value)` — filter results.
    Filter {
        predicate: Predicate,
    },

    /// `.similar(.field, query, k: N [, ef: M] [, rerank: P])` — vector
    /// similarity search. Query can be a text string (encoded by the
    /// vectorizer) or a raw vector.
    ///
    /// `ef` overrides the HNSW search width (recall/latency knob; `None` =
    /// engine default). `rerank` is the full-precision rerank pool size:
    /// `Some(P)` retrieves the top-P ANN candidates and re-scores them against
    /// the exact f32 vectors before returning the top-k (`None`/`Some(0)` =
    /// off).
    Similar {
        field_name: String,
        query: SimilarQuery,
        k: usize,
        ef: Option<usize>,
        rerank: Option<usize>,
    },

    /// `.matches(.field, "query text", k: N)` — ranked full-text search over
    /// a `@fulltext` String field. Sits where `.similar` sits: bare on a type
    /// (global search) or after a filter/traversal (restricted to the
    /// pipeline's ids). Produces a scored result.
    Matches {
        field_name: String,
        query: String,
        k: usize,
    },

    /// `.update({...})` — update matched objects.
    Update {
        fields: HashMap<String, Literal>,
    },

    /// `.delete()` — delete matched objects.
    Delete,

    /// `.link([.field,] Target.get(id) [, {edge_props}])` — create a relationship.
    Link {
        /// The source's relation field, when named (`.link(.parent, ...)`);
        /// `None` = the one relation field from the source type to
        /// `target_type` (an error when there are several).
        field_name: Option<String>,
        target_type: String,
        target_id: u64,
        edge_fields: HashMap<String, Literal>,
    },

    /// `.unlink([.field,] Target.get(id))` — remove a relationship.
    Unlink {
        /// The source's relation field, when named; see [`Step::Link`].
        field_name: Option<String>,
        target_type: String,
        target_id: u64,
    },

    /// `.order_by(.field[, asc|desc])` — order the rows by one scalar field
    /// (nulls first ascending, last descending; ties by id in the same
    /// direction). Only `.after`, `.offset` and `.limit` may follow it, and
    /// the result is a page ([`QueryOutput::Page`](crate::executor::QueryOutput::Page))
    /// carrying the cursor of its last row when more rows follow.
    ///
    /// A filter of `==` comparisons that a type-level `@index(...)` covers,
    /// with that index's order field and direction, is read through the
    /// index: only the page's rows are fetched. Any other ordering sorts the
    /// matching rows in memory.
    OrderBy {
        field_name: String,
        descending: bool,
    },

    /// `.after("cursor")` — start right after the row an earlier page's
    /// `next_cursor` names. Must directly follow `.order_by(...)`, with the
    /// same ordering the cursor came from.
    After {
        cursor: String,
    },

    /// `.limit(n)` — limit result count.
    Limit {
        count: usize,
    },

    /// `.offset(n)` — skip results.
    Offset {
        count: usize,
    },
}

impl Step {
    /// A mutation step (update / delete / link / unlink), gated by the write rules.
    pub fn is_write(&self) -> bool {
        matches!(
            self,
            Step::Update { .. } | Step::Delete | Step::Link { .. } | Step::Unlink { .. }
        )
    }
}

/// A filter predicate.
#[derive(Debug, Clone, PartialEq)]
pub enum Predicate {
    /// `.field op value`
    Compare {
        field_path: String,
        op: CompareOp,
        value: Literal,
    },

    /// `.field.contains("needle")` — case-sensitive substring match on a
    /// `String` field. Never index-eligible; evaluated in memory.
    Contains { field_path: String, needle: String },

    /// `pred AND pred`
    And(Box<Predicate>, Box<Predicate>),

    /// `pred OR pred`
    Or(Box<Predicate>, Box<Predicate>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CompareOp {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }
}

/// Query input for vector similarity search.
#[derive(Debug, Clone, PartialEq)]
pub enum SimilarQuery {
    /// A text string to be encoded by the vectorizer.
    Text(String),
    /// A raw vector of floats.
    Vector(Vec<f32>),
}

/// A literal value in a query.
#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    String(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    /// A raw JSON value literal (`{ … }` / `[ … ]`) for a `Json` field. Scalar
    /// JSON values reuse `String`/`Int`/`Float`/`Bool`; this carries containers.
    Json(serde_json::Value),
    Null,
}
