use std::collections::HashMap;

use base64::{engine::general_purpose::STANDARD as B64, Engine};
use bytes::Bytes;
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

pub use self::decode::{deserialize_fields, try_deserialize_fields};
pub use self::encode::{serialize_fields, serialize_fields_into};
pub use self::scan::{
    deserialize_fields_projected, extract_field, extract_fields_into, find_bytes_field_in_raw,
    find_u64_field_in_raw, for_each_raw_field, raw_u64,
};

/// A dynamically-typed value for object fields.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    String(String),
    U32(u32),
    U64(u64),
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Bytes(Bytes),
    /// A timestamp, stored as epoch milliseconds (UTC). Written/read at the
    /// query boundary as an RFC 3339 string (or an integer epoch-millis literal).
    DateTime(i64),
    /// Arbitrary JSON. Written as a raw JSON literal (or coerced scalar) and
    /// read back inline; stored as compact JSON text.
    Json(serde_json::Value),
    Null,
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::String(_) => "String",
            Value::U32(_) => "u32",
            Value::U64(_) => "u64",
            Value::I32(_) => "i32",
            Value::I64(_) => "i64",
            Value::F32(_) => "f32",
            Value::F64(_) => "f64",
            Value::Bool(_) => "Bool",
            Value::Bytes(_) => "Bytes",
            Value::DateTime(_) => "DateTime",
            Value::Json(_) => "Json",
            Value::Null => "Null",
        }
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::String(s) => write!(f, "{s}"),
            Value::U32(v) => write!(f, "{v}"),
            Value::U64(v) => write!(f, "{v}"),
            Value::I32(v) => write!(f, "{v}"),
            Value::I64(v) => write!(f, "{v}"),
            Value::F32(v) => write!(f, "{v}"),
            Value::F64(v) => write!(f, "{v}"),
            Value::Bool(v) => write!(f, "{v}"),
            Value::Bytes(b) => write!(f, "<{} bytes>", b.len()),
            Value::DateTime(ms) => write!(f, "{}", rfc3339_from_millis(*ms)),
            Value::Json(v) => write!(f, "{v}"),
            Value::Null => write!(f, "null"),
        }
    }
}

/// Decode an RFC 3339 timestamp string to epoch milliseconds (UTC). Sub-millis
/// precision is truncated. Returns a human-readable error on a malformed string.
pub fn datetime_millis_from_rfc3339(s: &str) -> Result<i64, String> {
    let odt = OffsetDateTime::parse(s, &Rfc3339)
        .map_err(|e| format!("invalid RFC 3339 datetime {s:?}: {e}"))?;
    Ok((odt.unix_timestamp_nanos() / 1_000_000) as i64)
}

/// Format epoch milliseconds (UTC) back to an RFC 3339 string. Falls back to the
/// raw integer rendering if the value is outside the representable range.
pub fn rfc3339_from_millis(millis: i64) -> String {
    match OffsetDateTime::from_unix_timestamp_nanos((millis as i128) * 1_000_000) {
        Ok(odt) => odt.format(&Rfc3339).unwrap_or_else(|_| millis.to_string()),
        Err(_) => millis.to_string(),
    }
}

/// Decode a base64 (standard alphabet) string into bytes.
pub fn bytes_from_base64(s: &str) -> Result<Bytes, String> {
    B64.decode(s)
        .map(Bytes::from)
        .map_err(|e| format!("invalid base64 bytes: {e}"))
}

/// Render a `Value` as the faithful, round-trippable JSON used by the `/query`
/// response and the change-event feed: `DateTime` → RFC 3339 string,
/// `Bytes` → base64 string, `Json` → the value inline, everything else natural.
/// (The lossless on-disk/export form lives in `logical::value_to_json`.)
pub fn value_to_query_json(v: &Value) -> serde_json::Value {
    match v {
        Value::String(s) => serde_json::Value::String(s.clone()),
        Value::U32(n) => serde_json::json!(n),
        Value::U64(n) => serde_json::json!(n),
        Value::I32(n) => serde_json::json!(n),
        Value::I64(n) => serde_json::json!(n),
        Value::F32(n) => serde_json::json!(n),
        Value::F64(n) => serde_json::json!(n),
        Value::Bool(b) => serde_json::Value::Bool(*b),
        Value::Bytes(b) => serde_json::Value::String(B64.encode(b)),
        Value::DateTime(ms) => serde_json::Value::String(rfc3339_from_millis(*ms)),
        Value::Json(j) => j.clone(),
        Value::Null => serde_json::Value::Null,
    }
}

/// A set of field values for an object. Used for create/update operations
/// and for query results.
pub type FieldMap = HashMap<String, Value>;

/// A stored object with its identity.
///
/// `raw_fields` is an optional shortcut populated when the object came
/// straight from an LSM read (`Database::get_many`) — the bytes are the
/// already-serialized FieldMap and can be shipped to the TCP wire encoder
/// directly without a deserialize-then-reserialize round trip. When set,
/// `fields` is empty until a consumer calls `ensure_fields_deserialized`.
/// Hot path on terminal materialize: 50+ object encodes per query save the
/// `deserialize_fields` + `HashMap` construction + drop chain.
#[derive(Debug, Clone)]
pub struct Object {
    pub type_name: String,
    pub id: u64,
    pub fields: FieldMap,
    pub raw_fields: Option<Bytes>,
}

impl Object {
    /// Construct a "lazy" Object whose serialized FieldMap is held in
    /// `raw_fields`. `fields` stays empty until something asks for it.
    pub fn from_raw(type_name: String, id: u64, raw_fields: Bytes) -> Self {
        Self {
            type_name,
            id,
            fields: FieldMap::new(),
            raw_fields: Some(raw_fields),
        }
    }

    /// Populate `fields` from `raw_fields` if not already populated.
    /// Idempotent. Keeps `raw_fields` set so a subsequent wire encode still
    /// gets the fast-path (emit raw bytes directly, skip re-serialize) —
    /// the small memory cost of holding both is worth it for code paths
    /// that need both (Filter predicate then wire-emit, HTTP JSON path).
    pub fn ensure_fields_deserialized(&mut self) {
        if !self.fields.is_empty() {
            return;
        }
        if let Some(raw) = &self.raw_fields {
            self.fields = deserialize_fields(raw);
        }
    }
}

/// Serialization tags for the binary field encoding.
#[repr(u8)]
enum ValueTag {
    Null = 0,
    String = 1,
    U32 = 2,
    U64 = 3,
    I32 = 4,
    I64 = 5,
    F32 = 6,
    F64 = 7,
    Bool = 8,
    Bytes = 9,
    DateTime = 10,
    Json = 11,
}

mod decode;
mod encode;
mod scan;

#[cfg(test)]
mod tests;
