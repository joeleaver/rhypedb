use bytes::{BufMut, Bytes, BytesMut};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum KeyPrefix {
    Object = b'o',
    Edge = b'e',
    ReverseEdge = b'r',
    Vector = b'v',
    Unique = b'u',
    Queue = b'q',
    VectorState = b's',
    /// Non-unique scalar secondary index: `i:<type_id>:<field_id>:<encoded_value>:<object_id>`.
    /// Empty value payload — the data is the key itself. Encoded value uses
    /// the same byte-order-preserving rules as zone maps so a prefix scan
    /// returns ids in ascending field-value order.
    FieldIndex = b'i',
    /// Per-object monotonic version counter: `g:<type_id>:<object_id>` →
    /// 8-byte big-endian u64. Bumped on every successful `Database::update`.
    /// The cover writer stamps each `<name>__cover` entry with the target's
    /// generation-at-write-time; the reader (executor fusion) compares
    /// against the current generation to detect stale covers and fall
    /// through to a fresh LSM probe for those targets.
    Generation = b'g',
    /// Persisted schema catalog: `c:<subtype>:<…>`. The catalog stores the
    /// mapping from schema name to stable numeric ID for every type, field,
    /// and relation in the schema. IDs are assigned exactly once (at first
    /// open) and persisted so that schema edits (adding a type, renaming a
    /// field) never silently renumber existing storage keys.
    /// See `rhypedb-engine/src/catalog.rs` for the subtype tag table
    /// (`F` format, `I` initialized, `M` metadata, `D` digest, `T` type,
    /// `E` field, `R` relation, `N` counter) and value-encoding format.
    Catalog = b'c',
    /// Full-text posting: `f:<type_id>:<field_id>:<generation u32>:<encoded_term><object_id>`.
    /// `encoded_term` is the engine's escape-encoded term bytes carrying its
    /// own `\x00\x00` terminator (same convention as the var-length
    /// `FieldIndex` layout), so a term-prefix scan never bleeds into a longer
    /// term. Value = the engine's posting payload (doc length, term
    /// frequency, positions). The generation namespaces one build of the
    /// index: an analyzer change bumps it so writers and the background
    /// rebuild never share keys with the previous build.
    Fulltext = b'f',
    /// Full-text per-document row: `l:<type_id>:<field_id>:<generation u32>:<object_id>`
    /// → the document's token count. One row per indexed (object, field);
    /// drives the in-memory BM25 corpus stats rebuild at open and the
    /// backfill's "already indexed" skip.
    FulltextDoc = b'l',
    /// To-one peer-change guard: `p:<type_id>:<object_id>`. Never holds a
    /// value — a transaction that changes one of an object's to-one links
    /// TOMBSTONES it, purely so two such transactions on the same object have
    /// intersecting write sets and the MVCC write-write check orders them.
    /// (Each rebuilds the object's other reverse-edge covers from a snapshot
    /// that can't see the other's change; without the conflict, both could
    /// commit and leave covers listing a stale peer.)
    PeerGuard = b'p',
    /// Per-type generation epoch: `t:<type_id>` → u64 BE. An object's
    /// generation is its type's epoch plus its own count (`g:`, or 1 when
    /// never updated), so one put retires every copy of every object of a
    /// type — a field rename or type change, which alters every object at
    /// once.
    TypeEpoch = b't',
    /// Ordered (composite) index entry, declared with a type-level
    /// `@index(...)`: `x:<type_id>:<index_id>:<components><object_id>`.
    /// The engine encodes the components (one per indexed field, each
    /// self-delimiting and order-preserving, the order field inverted for a
    /// `desc` index) and the trailing object id (inverted likewise), so a
    /// forward scan walks one equality group in the index's order. Empty
    /// value: the page is fetched from `o:` by id.
    OrderedIndex = b'x',
    /// Ordered-index build state: `y:<type_id>:<index_id>` → the index's
    /// definition and whether its backfill finished. Read at every open to
    /// build missing indexes and sweep undeclared ones.
    OrderedIndexState = b'y',
}

pub const SEPARATOR: u8 = b':';

/// Byte length of `<prefix>:<type_id>:<field_id>:<generation>:` — the common
/// head of every full-text key.
const FULLTEXT_PREFIX_LEN: usize = 1 + 1 + 8 + 1 + 8 + 1 + 4 + 1;

fn put_fulltext_prefix(
    buf: &mut BytesMut,
    prefix: KeyPrefix,
    type_id: u64,
    field_id: u64,
    generation: u32,
) {
    buf.put_u8(prefix as u8);
    buf.put_u8(SEPARATOR);
    buf.put_u64(type_id);
    buf.put_u8(SEPARATOR);
    buf.put_u64(field_id);
    buf.put_u8(SEPARATOR);
    buf.put_u32(generation);
    buf.put_u8(SEPARATOR);
}

fn push_fulltext_prefix(
    buf: &mut Vec<u8>,
    prefix: KeyPrefix,
    type_id: u64,
    field_id: u64,
    generation: u32,
) {
    buf.push(prefix as u8);
    buf.push(SEPARATOR);
    buf.extend_from_slice(&type_id.to_be_bytes());
    buf.push(SEPARATOR);
    buf.extend_from_slice(&field_id.to_be_bytes());
    buf.push(SEPARATOR);
    buf.extend_from_slice(&generation.to_be_bytes());
    buf.push(SEPARATOR);
}

/// Debug guard for the BOUNDED scans (`scan_from_max` / `scan_prefix_max` on
/// memtables and SSTs, and `LsmTree::scan_chunk_raw` built on them).
///
/// Internal keys are `user_key ‖ !version` compared as raw bytes, so a user
/// key that is a strict prefix of another sorts AFTER its extensions (`a10`,
/// `a1`, `a` — the reverse of user order). A bounded scan takes the first N
/// keys in internal order, so over a keyspace where one key prefixes another
/// it could return a later user key and skip an earlier one, and a resumed
/// chunked walk would then never visit the skipped key. Every keyspace those
/// scans run over today is prefix-free — fixed-length ids (`o:`, `e:`, `r:`,
/// `g:`) or escaped-and-terminated values (`i:`, `f:`) — so this cannot
/// happen; the guard makes a future caller that breaks the rule fail loudly in
/// tests instead of silently skipping rows. (Unbounded scans merge into a map
/// keyed by user key and are correct for any keyspace.)
///
/// In internal order a prefix arrives right after one of its extensions, so
/// comparing with the previously emitted key detects it. Callers apply it only
/// when a real bound is set (`usize::MAX` = unbounded, which is always safe).
#[inline]
pub(crate) fn debug_assert_prefix_free(prev: Option<&[u8]>, next: &[u8]) {
    debug_assert!(
        !prev.is_some_and(|p| p.len() > next.len() && p.starts_with(next)),
        "bounded scan over a keyspace that is not prefix-free: {:?} is a prefix of the \
         previously emitted {:?}; bounded scans require fixed-length or terminated keys",
        next,
        prev.unwrap_or_default()
    );
}

/// Encodes an internal key with a version suffix for MVCC.
///
/// Format: `<user_key><version_u64_be>`
///
/// The version is stored as big-endian u64 with bits inverted so that
/// higher versions sort first within the same user key. This lets a
/// forward prefix scan hit the newest version first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InternalKey {
    data: Bytes,
}

impl InternalKey {
    pub fn new(user_key: &[u8], version: u64) -> Self {
        let mut buf = BytesMut::with_capacity(user_key.len() + 8);
        buf.put_slice(user_key);
        buf.put_u64(!version);
        Self { data: buf.freeze() }
    }

    pub fn user_key(&self) -> &[u8] {
        &self.data[..self.data.len() - 8]
    }

    pub fn version(&self) -> u64 {
        let ver_bytes: [u8; 8] = self.data[self.data.len() - 8..].try_into().unwrap();
        !u64::from_be_bytes(ver_bytes)
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Consume the wrapper and return the inner `Bytes` — lets callers
    /// hand off the owned allocation (e.g. memtable insert) without a
    /// `Bytes::copy_from_slice` second allocation.
    pub fn into_bytes(self) -> Bytes {
        self.data
    }
}

impl Ord for InternalKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.data.cmp(&other.data)
    }
}

impl PartialOrd for InternalKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Builds user-visible keys for the different stores.
pub struct KeyBuilder;

mod catalog;
mod data;
mod index;

pub use index::ORDERED_INDEX_PREFIX_LEN;

#[cfg(test)]
mod tests;
