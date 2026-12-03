use std::collections::HashMap;

/// A complete schema — all types and their relationships.
#[derive(Debug, Clone, PartialEq)]
pub struct Schema {
    pub types: HashMap<String, TypeDef>,
}

impl Schema {
    pub fn get_type(&self, name: &str) -> Option<&TypeDef> {
        self.types.get(name)
    }

    pub fn type_names(&self) -> impl Iterator<Item = &str> {
        self.types.keys().map(|s| s.as_str())
    }

    /// Return a clone of this schema with `type_name.field_name`'s scalar/field
    /// type replaced by `field_type`, leaving every directive
    /// (`@indexed`/`@unique`/...) intact. Returns `None` if the type or field
    /// does not exist. Used by the server to build the post-cutover target
    /// schema for an in-place hot-reload after a `change_field_type` migration —
    /// the one field's kind is flipped, everything else carries verbatim.
    pub fn with_field_type(&self, type_name: &str, field_name: &str, field_type: FieldType) -> Option<Schema> {
        let mut next = self.clone();
        let td = next.types.get_mut(type_name)?;
        let fd = td.fields.iter_mut().find(|f| f.name == field_name)?;
        fd.field_type = field_type;
        Some(next)
    }
}

/// Definition of a single object type.
#[derive(Debug, Clone, PartialEq)]
pub struct TypeDef {
    pub name: String,
    pub fields: Vec<FieldDef>,
    /// Ordered indexes declared on the type with `@index(...)` before its
    /// `{`, in declaration order. See [`OrderedIndexDef`].
    pub indexes: Vec<OrderedIndexDef>,
}

/// A type-level ordered (composite) index: `@index(place, created desc)`.
///
/// The index keys every object of the type by the values of `eq_fields`
/// (in order), then by `order_field`, then by object id. A query that pins
/// every `eq_fields` value with `==` and orders by `order_field` in the
/// declared direction reads its rows straight off the index, page by page,
/// without touching the other matches. `eq_fields` may be empty: the index
/// then orders the whole type.
///
/// Only the order field carries a direction: the equality fields are pinned
/// to one value each, so their order inside the key never shows. Ties on the
/// order field are broken by object id in the same direction.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OrderedIndexDef {
    /// Fields an index lookup pins with equality, outermost first.
    pub eq_fields: Vec<String>,
    /// The field the index orders by within one set of equality values.
    pub order_field: String,
    /// `true` for `desc`: largest value (and, on ties, largest id) first.
    pub descending: bool,
}

impl OrderedIndexDef {
    /// Every field the index keys on: the equality fields, then the order
    /// field.
    pub fn fields(&self) -> impl Iterator<Item = &str> {
        self.eq_fields
            .iter()
            .map(String::as_str)
            .chain(std::iter::once(self.order_field.as_str()))
    }
}

impl TypeDef {
    pub fn get_field(&self, name: &str) -> Option<&FieldDef> {
        self.fields.iter().find(|f| f.name == name)
    }

    pub fn scalar_fields(&self) -> impl Iterator<Item = &FieldDef> {
        self.fields.iter().filter(|f| matches!(f.field_type, FieldType::Scalar(_)))
    }

    pub fn relationship_fields(&self) -> impl Iterator<Item = &FieldDef> {
        self.fields.iter().filter(|f| matches!(f.field_type, FieldType::Relation(_)))
    }

    pub fn vector_fields(&self) -> impl Iterator<Item = &FieldDef> {
        self.fields.iter().filter(|f| matches!(f.field_type, FieldType::Vector(_)))
    }
}

/// Definition of a single field within a type.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldDef {
    pub name: String,
    pub field_type: FieldType,
    pub directives: Vec<Directive>,
}

impl FieldDef {
    pub fn is_unique(&self) -> bool {
        self.directives.iter().any(|d| matches!(d, Directive::Unique))
    }

    pub fn is_indexed(&self) -> bool {
        self.indexed().is_some()
    }

    /// The field's `@indexed` configuration, if it carries the directive.
    pub fn indexed(&self) -> Option<&IndexedDef> {
        self.directives.iter().find_map(|d| match d {
            Directive::Indexed(def) => Some(def),
            _ => None,
        })
    }

    pub fn on_delete(&self) -> Option<&OnDeletePolicy> {
        self.directives.iter().find_map(|d| match d {
            Directive::OnDelete(policy) => Some(policy),
            _ => None,
        })
    }

    pub fn inverse(&self) -> Option<&InverseDef> {
        self.directives.iter().find_map(|d| match d {
            Directive::Inverse(inv) => Some(inv),
            _ => None,
        })
    }

    pub fn vectorize(&self) -> Option<&VectorizeDef> {
        self.directives.iter().find_map(|d| match d {
            Directive::Vectorize(v) => Some(v),
            _ => None,
        })
    }

    /// The `@fulltext(...)` directive declaring a full-text inverted index on
    /// this field (analyzer + whether term positions are stored), if present.
    /// Only meaningful on `String` fields; `validate_schema` rejects it
    /// elsewhere.
    pub fn fulltext(&self) -> Option<&FulltextDef> {
        self.directives.iter().find_map(|d| match d {
            Directive::Fulltext(f) => Some(f),
            _ => None,
        })
    }

    /// The `@index(hnsw, ...)` directive configuring this field's vector index
    /// (metric / quantization bit-width / m / ef_construction), if present.
    /// Only meaningful on `Vector` fields; `validate_schema` rejects it
    /// elsewhere.
    pub fn index(&self) -> Option<&IndexDef> {
        self.directives.iter().find_map(|d| match d {
            Directive::Index(i) => Some(i),
            _ => None,
        })
    }
}

/// The type of a field — scalar, relationship, or vector.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldType {
    Scalar(ScalarType),
    Relation(RelationType),
    Vector(VectorType),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScalarType {
    String,
    U32,
    U64,
    I32,
    I64,
    F32,
    F64,
    Bool,
    DateTime,
    Bytes,
    Json,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RelationType {
    pub target_type: String,
    pub is_many: bool,
    pub edge_fields: Vec<EdgeFieldDef>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EdgeFieldDef {
    pub name: String,
    pub scalar_type: ScalarType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorType {
    pub dimensions: u32,
}

/// Schema directives (annotations on fields).
#[derive(Debug, Clone, PartialEq)]
pub enum Directive {
    Unique,
    /// Non-unique secondary index on a scalar field: `@indexed` /
    /// `@indexed(cover: false)`. Enables `Type.filter(.field op N)` to skip
    /// the full type scan in favor of an `i:` prefix scan that returns the
    /// matching objects directly.
    Indexed(IndexedDef),
    OnDelete(OnDeletePolicy),
    Inverse(InverseDef),
    Index(IndexDef),
    Vectorize(VectorizeDef),
    /// Full-text inverted index on a `String` field: `@fulltext` /
    /// `@fulltext(analyzer: "simple", positions: false)`. Maintained
    /// synchronously in the object's transaction; queried via
    /// `Type.matches(.field, "terms", k: N)`.
    Fulltext(FulltextDef),
}

/// Configuration carried by `@indexed`. The parameter is optional in the SDL
/// and resolves to its default at parse time (`@indexed` ==
/// `@indexed(cover: true)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexedDef {
    /// Store a copy of the object in each index entry (when the object is
    /// no larger than the database's `cover_max_bytes`), so a filter on the
    /// field builds its rows straight from the index. Default `true`.
    /// `cover: false` stores bare entries and fetches each matching object
    /// from its own row instead: smaller on disk, at the cost of one lookup
    /// per hit. Worth it for a field whose index is large and rarely read
    /// whole, such as a `Bool` flag that half the rows share.
    pub cover: bool,
}

impl Default for IndexedDef {
    fn default() -> Self {
        Self { cover: true }
    }
}

/// Configuration carried by `@fulltext`. Both parameters are optional in the
/// SDL and resolve to their defaults at parse time, so two spellings of the
/// same configuration compare equal (`@fulltext` == `@fulltext(analyzer:
/// "simple", positions: true)`).
#[derive(Debug, Clone, PartialEq)]
pub struct FulltextDef {
    /// Analyzer name. `simple` (the default): Unicode word segmentation,
    /// lowercase, ASCII folding of diacritics, no stemming. `english`:
    /// `simple` followed by the Snowball English stemmer, so inflections of a
    /// word share one term. The name is part of the index identity — changing
    /// it rebuilds the field's index.
    pub analyzer: String,
    /// Store term positions (needed for phrase queries `"a b"`). Default
    /// `true`; `positions: false` roughly halves the index but makes phrase
    /// queries on the field an error.
    pub positions: bool,
}

impl FulltextDef {
    /// The default analyzer name.
    pub const DEFAULT_ANALYZER: &'static str = "simple";

    /// Every analyzer name the parser accepts. The engine's
    /// `fulltext::Analyzer::from_name` must resolve each of them.
    pub const KNOWN_ANALYZERS: &'static [&'static str] = &["simple", "english"];
}

impl Default for FulltextDef {
    fn default() -> Self {
        Self {
            analyzer: Self::DEFAULT_ANALYZER.to_string(),
            positions: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorizeDef {
    pub source_field: String,
    pub model: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum OnDeletePolicy {
    Remove,
    Cascade,
    Deny,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InverseDef {
    pub type_name: String,
    pub field_name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IndexDef {
    pub index_type: IndexType,
    pub metric: Option<DistanceMetric>,
    pub quantization: Option<QuantizationType>,
    pub m: Option<u32>,
    pub ef_construction: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum IndexType {
    Hnsw,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DistanceMetric {
    Cosine,
    L2,
    DotProduct,
}

#[derive(Debug, Clone, PartialEq)]
pub enum QuantizationType {
    TurboQuant2Bit,
    TurboQuant3Bit,
    TurboQuant4Bit,
    None,
}

#[cfg(test)]
mod with_field_type_tests {
    use crate::parser::parse_schema;
    use crate::types::{FieldType, ScalarType};

    #[test]
    fn flips_one_field_kind_preserving_directives_and_other_fields() {
        let s = parse_schema(r#"type User { id: i64 @unique  score: i64 @indexed  name: String }"#)
            .unwrap();
        let out = s
            .with_field_type("User", "score", FieldType::Scalar(ScalarType::F64))
            .expect("type+field exist");
        let user = out.get_type("User").unwrap();
        // The migrated field flipped to F64 but kept its @indexed directive.
        let score = user.get_field("score").unwrap();
        assert_eq!(score.field_type, FieldType::Scalar(ScalarType::F64));
        assert!(score.is_indexed(), "directives are preserved across the flip");
        // Sibling fields are untouched.
        assert_eq!(
            user.get_field("id").unwrap().field_type,
            FieldType::Scalar(ScalarType::I64)
        );
        assert!(user.get_field("id").unwrap().is_unique());
        assert_eq!(
            user.get_field("name").unwrap().field_type,
            FieldType::Scalar(ScalarType::String)
        );
    }

    #[test]
    fn returns_none_for_unknown_type_or_field() {
        let s = parse_schema(r#"type User { score: i64 }"#).unwrap();
        assert!(s
            .with_field_type("Nope", "score", FieldType::Scalar(ScalarType::F64))
            .is_none());
        assert!(s
            .with_field_type("User", "nope", FieldType::Scalar(ScalarType::F64))
            .is_none());
    }
}
