/// Magic bytes at the start of every SST file.
pub(super) const SST_MAGIC: &[u8; 4] = b"RSST";

/// SST file format version.
/// - v1: data + sparse index + footer.
/// - v2: + bloom filter block (FNV-1a, fixed format).
/// - v3: + algorithm byte at the start of the bloom block (so xxh3 and
///   future hash variants can be selected per file).
/// - v4: + zone map block before the bloom block, footer extended with
///   `[zonemap_offset: u64][zonemap_size: u32]`. Per-block min/max for
///   opted-in integer fields enables `scan_prefix_filtered` to skip whole
///   blocks before any entry decode. Zone columns keyed by FNV-1a of
///   field name — vulnerable to `rename_field`.
/// - v5: zone map keyed by stable catalog `field_id` instead of FNV(name).
///   Wire format identical to v4 (still `u32` per column key); only the
///   *meaning* of the bits changes, so the version bump is the safety
///   marker. v4 files keep opening for read but their zone map is
///   discarded (block pruning falls back to full scan) — natural
///   compaction rewrites them as v5.
/// - v6: per-block LZ4 compression of the data region. Each 16-entry
///   sparse-index block is written as a self-describing frame
///   (`[flag u8][uncomp_len u32][payload_len u32][payload]`); the sparse
///   index `offset` now addresses the frame start. Everything after the
///   data region (index/zone/bloom/footer) is byte-for-byte identical to
///   v5, so reads dispatch on the version only when decoding a data block.
///   v1-v5 stay zero-copy; v6 reads decompress one block at a time into a
///   transient owned buffer. The compression algorithm/granularity is a
///   write-time choice ([`SstCompression`]); a tree may hold a mix of
///   v5 and v6 files and natural compaction migrates them.
/// - v7 / v8: v5 / v6 respectively, plus a META block (`SstFileMeta`:
///   min/max version, entry count) between the bloom block and the footer,
///   located by a `[meta_offset u64][meta_size u32]` pointer stored just
///   BEFORE the unchanged v4 footer. Lets `LsmTree::open` recover each file's
///   max version from the footer instead of walking (and, for v6,
///   decompressing) every block of every SST.
/// - v9 / v10: v7 / v8 respectively, plus a REQUIRED meta section with the
///   file's range tombstones ([`super::ranges`]). A version of its own, not
///   just a section, because readers skip sections they don't know: a release
///   that ignored range tombstones would bring deleted rows back. Written only
///   in a store that uses range deletes, which makes earlier releases refuse
///   it (see [`crate::range_delete`]).
#[cfg_attr(not(test), allow(dead_code))] // named for the format history + tests
pub(super) const SST_VERSION_V5: u32 = 5;
pub(super) const SST_VERSION_V6_LZ4: u32 = 6;

/// Written for `SstCompression::None`: v5 data layout + meta block.
pub(super) const SST_VERSION_UNCOMPRESSED: u32 = 7;

/// Written for `SstCompression::Lz4`: v6 (LZ4) data layout + meta block. See
/// the [`SST_VERSION_V5`] doc comment for the format history.
pub(super) const SST_VERSION_COMPRESSED: u32 = 8;

/// [`SST_VERSION_UNCOMPRESSED`] with a range-tombstone section.
pub(super) const SST_VERSION_RANGES_UNCOMPRESSED: u32 = 9;

/// [`SST_VERSION_COMPRESSED`] with a range-tombstone section.
pub(super) const SST_VERSION_RANGES_COMPRESSED: u32 = 10;

/// Highest SST version this build can read.
pub(super) const SST_VERSION_MAX: u32 = 10;

/// Whether a file of `version` stores its data region as LZ4 frames.
pub(super) fn version_is_compressed(version: u32) -> bool {
    matches!(
        version,
        SST_VERSION_V6_LZ4 | SST_VERSION_COMPRESSED | SST_VERSION_RANGES_COMPRESSED
    )
}

/// Whether a file of `version` must carry a range-tombstone section.
pub(super) fn version_has_ranges(version: u32) -> bool {
    version >= SST_VERSION_RANGES_UNCOMPRESSED
}

/// Whether a file of `version` carries a meta block.
pub(super) fn version_has_meta(version: u32) -> bool {
    version >= SST_VERSION_UNCOMPRESSED
}

/// v7/v8 meta pointer, stored immediately before the v4 footer.
pub(super) const META_PTR_SIZE: usize = 8 + 4;

/// Meta block payload: `[min_version u64][max_version u64][entry_count u64]`,
/// then zero or more tagged sections `[tag u8][len u32][payload]`:
/// [`META_TAG_OBJECT_IDS`] (the file's object-id summary, see
/// [`crate::idsum`]) and, in v9/v10, [`META_TAG_RANGES`] (see
/// [`super::ranges`]). Readers take the fields they know and skip unknown tags,
/// so later versions can append sections; a file without a section is read as
/// "not recorded", never as "empty".
pub(super) const META_BLOCK_MIN_SIZE: usize = 8 + 8 + 8;

/// Tag of the range-tombstone section (tag 1 is the object-id summary's).
pub(super) const META_TAG_RANGES: u8 = 2;

/// v6 per-block frame header: `[flag u8][uncomp_len u32 BE][payload_len u32 BE]`.
/// Fixed width whether the block is stored raw or LZ4 — keeps the writer offset
/// math and the reader decode branch-free.
pub(super) const BLOCK_FRAME_HEADER: usize = 1 + 4 + 4;

/// Frame flag: the payload is the raw (uncompressed) entry bytes. Used when LZ4
/// would expand an incompressible block, so a frame is never larger than
/// `BLOCK_FRAME_HEADER + block_bytes`.
pub(super) const BLOCK_FLAG_RAW: u8 = 0;
/// Frame flag: the payload is an LZ4 block, decompressing to `uncomp_len` bytes.
pub(super) const BLOCK_FLAG_LZ4: u8 = 1;

/// Upper bound on a single decompressed block, enforced on read so a corrupt
/// `uncomp_len` can't trigger an unbounded allocation. A 16-entry block of
/// sane rows is far below this; the cap only fires on corruption.
pub(super) const MAX_BLOCK_UNCOMP_LEN: usize = 64 * 1024 * 1024;

/// Per-block SST compression algorithm, chosen at write time and recorded in
/// the file version. Readers detect it from the version, so this only affects
/// the writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SstCompression {
    /// No compression — v5 layout, fully zero-copy reads.
    #[default]
    None,
    /// Per-16-entry-block LZ4 — v6 layout. ~3-4x smaller files; reads
    /// decompress one block at a time.
    Lz4,
}

/// v1 footer: [index_offset: 8][index_count: 4][magic: 4]
pub(super) const FOOTER_V1_SIZE: usize = 8 + 4 + 4;

/// v2/v3 footer: [bloom_offset: 8][bloom_size: 4][index_offset: 8][index_count: 4][magic: 4].
/// The layout is identical between v2 and v3; only the bloom block's internal
/// format changes (v3 prepends a 1-byte hash-algorithm tag).
pub(super) const FOOTER_V2_SIZE: usize = 8 + 4 + 8 + 4 + 4;

/// v4/v5 footer: [zonemap_offset: 8][zonemap_size: 4] + v2/v3 footer.
pub(super) const FOOTER_V4_SIZE: usize = 8 + 4 + FOOTER_V2_SIZE;

/// A single entry in the SST data block.
///
/// ```text
/// [key_len:   4 bytes]
/// [value_len: 4 bytes]  (u32::MAX = tombstone)
/// [key:       key_len bytes]
/// [value:     value_len bytes]
/// ```
pub(super) const TOMBSTONE_MARKER: u32 = u32::MAX;

/// Length of the version that ends every internal key, so the shortest a stored
/// key can be.
pub(super) const INTERNAL_KEY_SUFFIX: usize = 8;

/// Sparse-index block size (entries per block). Used both to decide when to
/// emit a sparse-index entry and to compute the block_idx for zone maps.
pub(super) const ENTRIES_PER_BLOCK: usize = 16;

/// Per-file facts recorded by the writer in the meta block (v7 and later).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SstFileMeta {
    /// Lowest version among the file's entries; 0 in a file without entries.
    pub min_version: u64,
    /// The highest version the file accounts for: of its entries, and in v9/v10
    /// of its range tombstones and of the files it was merged from.
    pub max_version: u64,
    pub entry_count: u64,
}
