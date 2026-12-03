//! Keys of the full-text inverted index, in both on-disk layouts.
//!
//! Every `@fulltext` field's index is two key families: one posting row per
//! (term, document) and one per-document row (the document's token count).
//! A field's build marker records which [`FulltextLayout`] its current
//! generation uses, and [`FulltextKeys`] builds and parses that generation's
//! keys, so the engine never spells a layout out itself.
//!
//! ## Layouts
//!
//! * [`FulltextLayout::Fixed`] (layout 1, the original):
//!   `f:<type u64>:<field u64>:<gen u32>:<term>\0\0<object u64>` and
//!   `l:<type u64>:<field u64>:<gen u32>:<object u64>`. A 25-byte head and an
//!   8-byte object id are repeated in every posting.
//! * [`FulltextLayout::Compact`] (layout 2, GH #98):
//!   `w:<type><field><gen><term>\0\0<object>` and
//!   `d:<type><field><gen><object>`, each integer in the order-preserving
//!   [`put_ord_u64`] encoding (one byte below 248, else a length byte plus
//!   the significant big-endian bytes). With catalog ids and generations
//!   below 248 the head is 5 bytes, and an object id below 2^24 takes 4.
//!
//! The term is the engine's escaped encoding with its own `\0\0` terminator
//! (a `\0` in the term is written `\0\x01`), so in both layouts a term prefix
//! is an exact range and no key is a prefix of another (bounded scans need
//! that, see `debug_assert_prefix_free`). The compact integer encoding is
//! self-delimiting and order-preserving, so a generation's postings still
//! sort by term, then object id, exactly as in the fixed layout.
//!
//! The two layouts live under different family bytes, so a scan of one can
//! never return the other's rows.

use bytes::{BufMut, Bytes, BytesMut};

use super::{KeyPrefix, SEPARATOR};

/// On-disk layout of one full-text index generation's keys. Recorded in the
/// field's build marker; a marker without one is [`Self::Fixed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FulltextLayout {
    /// `f:` / `l:` keys with fixed-width big-endian ids (layout 1).
    Fixed = 1,
    /// `w:` / `d:` keys with order-preserving compact ids (layout 2).
    Compact = 2,
}

impl FulltextLayout {
    /// The layout every new index generation is built in.
    pub const CURRENT: Self = Self::Compact;

    /// Every layout this build can read, oldest first. Sweeps of stale
    /// generations walk all of them.
    pub const ALL: [Self; 2] = [Self::Fixed, Self::Compact];

    pub fn from_byte(b: u8) -> Option<Self> {
        match b {
            1 => Some(Self::Fixed),
            2 => Some(Self::Compact),
            _ => None,
        }
    }

    pub fn as_byte(self) -> u8 {
        self as u8
    }

    fn families(self) -> (KeyPrefix, KeyPrefix) {
        match self {
            Self::Fixed => (KeyPrefix::Fulltext, KeyPrefix::FulltextDoc),
            Self::Compact => (KeyPrefix::FulltextPosting, KeyPrefix::FulltextDocument),
        }
    }

    /// The prefixes holding every posting row and every document row of
    /// `(type_id, field_id)` in this layout, across all generations.
    pub fn all_generations_prefixes(self, type_id: u64, field_id: u64) -> [Bytes; 2] {
        let (posting, doc) = self.families();
        [
            field_head(self, posting, type_id, field_id, None),
            field_head(self, doc, type_id, field_id, None),
        ]
    }

    /// The prefixes of generation `generation`'s posting rows and document
    /// rows of `(type_id, field_id)`. Each is also usable as a scan START
    /// within [`Self::all_generations_prefixes`]: generations are
    /// big-endian (fixed) or order-preserving (compact), so it sorts after
    /// every row of every lower generation.
    pub fn generation_prefixes(self, type_id: u64, field_id: u64, generation: u32) -> [Bytes; 2] {
        let (posting, doc) = self.families();
        [
            field_head(self, posting, type_id, field_id, Some(generation)),
            field_head(self, doc, type_id, field_id, Some(generation)),
        ]
    }

    /// The generation carried by a posting or document key of this layout,
    /// `None` if the key is not one.
    pub fn generation(self, key: &[u8]) -> Option<u32> {
        let (posting, doc) = self.families();
        if key.len() < 2 || (key[0] != posting as u8 && key[0] != doc as u8) || key[1] != SEPARATOR {
            return None;
        }
        match self {
            Self::Fixed => {
                if key.len() < FIXED_HEAD_LEN {
                    return None;
                }
                Some(u32::from_be_bytes(key[20..24].try_into().ok()?))
            }
            Self::Compact => {
                let mut pos = 2;
                for _ in 0..2 {
                    pos += get_ord_u64(&key[pos..])?.1;
                }
                let (generation, _) = get_ord_u64(&key[pos..])?;
                u32::try_from(generation).ok()
            }
        }
    }
}

/// Byte length of the fixed layout's `<prefix>:<type_id>:<field_id>:<generation>:`.
const FIXED_HEAD_LEN: usize = 1 + 1 + 8 + 1 + 8 + 1 + 4 + 1;

/// `<family>:<type><field>[<generation>]` in `layout`'s encoding (the fixed
/// layout keeps its `:` separators, including the one after the generation).
fn field_head(
    layout: FulltextLayout,
    family: KeyPrefix,
    type_id: u64,
    field_id: u64,
    generation: Option<u32>,
) -> Bytes {
    let mut buf = BytesMut::with_capacity(FIXED_HEAD_LEN);
    buf.put_u8(family as u8);
    buf.put_u8(SEPARATOR);
    match layout {
        FulltextLayout::Fixed => {
            buf.put_u64(type_id);
            buf.put_u8(SEPARATOR);
            buf.put_u64(field_id);
            buf.put_u8(SEPARATOR);
            if let Some(g) = generation {
                buf.put_u32(g);
                buf.put_u8(SEPARATOR);
            }
        }
        FulltextLayout::Compact => {
            let mut v = Vec::with_capacity(27);
            put_ord_u64(&mut v, type_id);
            put_ord_u64(&mut v, field_id);
            if let Some(g) = generation {
                put_ord_u64(&mut v, u64::from(g));
            }
            buf.put_slice(&v);
        }
    }
    buf.freeze()
}

/// Smallest value that needs a length byte in [`put_ord_u64`].
const ORD_INLINE_LIMIT: u64 = 0xF8;

/// Append `v` in an order-preserving, self-delimiting encoding: values below
/// 248 are one byte; larger ones are `0xF7 + n` followed by their `n`
/// significant big-endian bytes (n = 1..=8). Comparing two encodings as bytes
/// compares the values, and no encoding is a prefix of another.
pub fn put_ord_u64(buf: &mut Vec<u8>, v: u64) {
    if v < ORD_INLINE_LIMIT {
        buf.push(v as u8);
        return;
    }
    let n = 8 - (v.leading_zeros() / 8) as usize;
    buf.push(0xF7 + n as u8);
    buf.extend_from_slice(&v.to_be_bytes()[8 - n..]);
}

/// Decode one [`put_ord_u64`] value from the start of `bytes`: the value and
/// the bytes it took. `None` if truncated or not the canonical (shortest)
/// encoding, so every value has exactly one key.
pub fn get_ord_u64(bytes: &[u8]) -> Option<(u64, usize)> {
    let tag = *bytes.first()?;
    if u64::from(tag) < ORD_INLINE_LIMIT {
        return Some((u64::from(tag), 1));
    }
    let n = (tag - 0xF7) as usize;
    let body = bytes.get(1..1 + n)?;
    let mut be = [0u8; 8];
    be[8 - n..].copy_from_slice(body);
    let v = u64::from_be_bytes(be);
    let canonical = if n == 1 { v >= ORD_INLINE_LIMIT } else { body[0] != 0 };
    canonical.then_some((v, 1 + n))
}

/// Offset just past the `\0\0` terminator of the escaped term starting at
/// `bytes[0]`, or `None` if it is not terminated. A `\0` inside a term is
/// always followed by `\x01`, so the first `\0` followed by `\0` ends it.
fn term_end(bytes: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == 0 {
            if bytes[i + 1] == 0 {
                return Some(i + 2);
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    None
}

/// Builds and parses the keys of ONE generation of one field's index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FulltextKeys {
    layout: FulltextLayout,
    /// Head of every posting key of the generation (its scan prefix).
    posting_head: Bytes,
    /// Head of every document key of the generation (its scan prefix).
    doc_head: Bytes,
}

impl FulltextKeys {
    pub fn new(layout: FulltextLayout, type_id: u64, field_id: u64, generation: u32) -> Self {
        let (posting, doc) = layout.families();
        Self {
            layout,
            posting_head: field_head(layout, posting, type_id, field_id, Some(generation)),
            doc_head: field_head(layout, doc, type_id, field_id, Some(generation)),
        }
    }

    pub fn layout(&self) -> FulltextLayout {
        self.layout
    }

    fn put_object_id(&self, buf: &mut Vec<u8>, object_id: u64) {
        match self.layout {
            FulltextLayout::Fixed => buf.extend_from_slice(&object_id.to_be_bytes()),
            FulltextLayout::Compact => put_ord_u64(buf, object_id),
        }
    }

    /// The object id encoded at the start of `bytes`, which must be all of it.
    fn object_id_tail(&self, bytes: &[u8]) -> Option<u64> {
        match self.layout {
            FulltextLayout::Fixed => Some(u64::from_be_bytes(bytes.try_into().ok()?)),
            FulltextLayout::Compact => match get_ord_u64(bytes)? {
                (id, used) if used == bytes.len() => Some(id),
                _ => None,
            },
        }
    }

    /// Posting key of `object_id` under `encoded_term`, which MUST carry its
    /// own `\0\0` terminator (the engine's escaped term encoding).
    pub fn posting(&self, encoded_term: &[u8], object_id: u64) -> Bytes {
        let mut buf = Vec::with_capacity(self.posting_head.len() + encoded_term.len() + 9);
        self.posting_into(&mut buf, encoded_term, object_id);
        Bytes::from(buf)
    }

    /// Arena form of [`Self::posting`]: appends the key, returns its range.
    pub fn posting_into(&self, buf: &mut Vec<u8>, encoded_term: &[u8], object_id: u64) -> (u32, u32) {
        let start = buf.len() as u32;
        buf.extend_from_slice(&self.posting_head);
        buf.extend_from_slice(encoded_term);
        self.put_object_id(buf, object_id);
        (start, buf.len() as u32)
    }

    /// Scan prefix of every posting whose escaped term starts with
    /// `encoded`: an exact term when `encoded` carries the terminator, a
    /// term-prefix range when it does not.
    pub fn term_prefix(&self, encoded: &[u8]) -> Bytes {
        let mut buf = BytesMut::with_capacity(self.posting_head.len() + encoded.len());
        buf.put_slice(&self.posting_head);
        buf.put_slice(encoded);
        buf.freeze()
    }

    /// Scan prefix of every posting of this generation.
    pub fn postings_prefix(&self) -> &Bytes {
        &self.posting_head
    }

    /// Document key of `object_id`.
    pub fn doc(&self, object_id: u64) -> Bytes {
        let mut buf = Vec::with_capacity(self.doc_head.len() + 9);
        self.doc_into(&mut buf, object_id);
        Bytes::from(buf)
    }

    /// Arena form of [`Self::doc`]: appends the key, returns its range.
    pub fn doc_into(&self, buf: &mut Vec<u8>, object_id: u64) -> (u32, u32) {
        let start = buf.len() as u32;
        buf.extend_from_slice(&self.doc_head);
        self.put_object_id(buf, object_id);
        (start, buf.len() as u32)
    }

    /// Scan prefix of every document row of this generation (sorted by
    /// object id).
    pub fn docs_prefix(&self) -> &Bytes {
        &self.doc_head
    }

    /// The escaped term of a posting key of this generation, INCLUDING its
    /// `\0\0` terminator, as a slice into the key. Two postings belong to the
    /// same term iff these slices are equal, so a prefix expansion can group
    /// a range scan without decoding. `None` if `key` is not a well-formed
    /// posting of this generation.
    pub fn posting_term<'k>(&self, key: &'k [u8]) -> Option<&'k [u8]> {
        let rest = key.strip_prefix(&self.posting_head[..])?;
        let end = term_end(rest)?;
        self.object_id_tail(&rest[end..])?;
        Some(&rest[..end])
    }

    /// The object id of a posting key of this generation; `None` if `key` is
    /// not a well-formed one.
    pub fn posting_object_id(&self, key: &[u8]) -> Option<u64> {
        let rest = key.strip_prefix(&self.posting_head[..])?;
        let end = term_end(rest)?;
        self.object_id_tail(&rest[end..])
    }

    /// The object id of a document key of this generation; `None` if `key`
    /// is not one.
    pub fn doc_object_id(&self, key: &[u8]) -> Option<u64> {
        self.object_id_tail(key.strip_prefix(&self.doc_head[..])?)
    }
}

#[cfg(test)]
#[path = "fulltext_tests.rs"]
mod tests;
