use std::fs::File;
use std::path::{Path, PathBuf};

use bytes::Bytes;

use crate::bloom::{BloomFilter, HashAlgo};
use crate::idsum::{META_TAG_OBJECT_IDS, ObjectIdSummary, object_key_ids};
use crate::zone::ZoneMap;
use crate::{Error, Result};

use super::format::{
    BLOCK_FLAG_LZ4, BLOCK_FLAG_RAW, BLOCK_FRAME_HEADER, ENTRIES_PER_BLOCK, FOOTER_V1_SIZE,
    FOOTER_V2_SIZE, FOOTER_V4_SIZE, MAX_BLOCK_UNCOMP_LEN, META_BLOCK_MIN_SIZE, META_PTR_SIZE,
    SST_MAGIC, SST_VERSION_MAX, SstFileMeta, TOMBSTONE_MARKER, version_has_meta,
    version_is_compressed,
};

mod lookup;
mod range;
mod scan;
mod walk;

pub(crate) use range::SstRangeCursor;
pub use walk::{SstEntryCursor, SstIterator};

/// A reader's sparse index, read in place from the mapped file. Entry `i` is
/// `[key_len u32][key][block_offset u64]` at `data[pos[i]..]`; only those
/// positions live in memory (8 bytes per block, against ~40 for an owned
/// entry per block plus its slice handle), and the keys and offsets are read
/// from the file pages as lookups touch them.
struct SparseIndex {
    data: Bytes,
    pos: Vec<u64>,
}

impl SparseIndex {
    fn len(&self) -> usize {
        self.pos.len()
    }

    fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    fn key_range(&self, i: usize) -> std::ops::Range<usize> {
        let p = self.pos[i] as usize;
        let len = u32::from_be_bytes(self.data[p..p + 4].try_into().unwrap()) as usize;
        p + 4..p + 4 + len
    }

    /// Internal key of block `i`'s first entry.
    fn key(&self, i: usize) -> &[u8] {
        &self.data[self.key_range(i)]
    }

    /// [`key`](Self::key) as a zero-copy `Bytes`.
    fn key_bytes(&self, i: usize) -> Bytes {
        self.data.slice(self.key_range(i))
    }

    /// File offset of block `i`.
    fn offset(&self, i: usize) -> u64 {
        let end = self.key_range(i).end;
        u64::from_be_bytes(self.data[end..end + 8].try_into().unwrap())
    }

    /// `binary_search_by` over entries `from..` comparing their keys with
    /// `target`; the result is relative to `from`, like searching the slice.
    fn binary_search_from(&self, from: usize, target: &[u8]) -> std::result::Result<usize, usize> {
        let (mut lo, mut hi) = (from, self.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.key(mid).cmp(target) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Ok(mid - from),
            }
        }
        Err(lo - from)
    }
}

/// Reader for querying SST files.
pub struct SstReader {
    /// File contents, held as a `Bytes` so the hot-path key/value slices we
    /// return to callers can be zero-copy ref-counted views (`data.slice(..)`)
    /// instead of allocating + memcpy via `Bytes::copy_from_slice`.
    data: Bytes,
    index: SparseIndex,
    /// Bloom filter for user keys. v1 files don't have one — `None` means
    /// "no filter, assume might contain anything".
    bloom: Option<BloomFilter>,
    /// End of the data block (where the sparse index begins).
    pub(super) data_end: usize,
    /// First user key in the file (no version suffix). `None` for empty SST.
    /// Used to skip the whole SST in a batched lookup when every needle is
    /// below this — avoids ~700 bloom calls per query that would all reject.
    pub(super) first_user_key: Option<Bytes>,
    /// Last user key in the file (no version suffix). `None` for empty SST.
    /// Computed by walking the final data block at `open()` so it's exact —
    /// the sparse index only records each block's *first* key, not its last.
    pub(super) last_user_key: Option<Bytes>,
    /// Per-block min/max bounds for opted-in integer fields. Empty for v1-v3
    /// files. v4 files always carry one (possibly with `num_fields=0` if no
    /// extractor was configured at write time).
    zone_map: Option<ZoneMap>,
    /// On-disk format version. v1-v5 store the data region uncompressed (block
    /// reads are zero-copy mmap slices); v6 stores each block as an LZ4 frame
    /// (block reads decompress into a transient owned buffer). All the read
    /// paths funnel through [`SstReader::block`], which branches on this.
    pub(super) version: u32,
    /// From the v7/v8 meta block; `None` for older files.
    file_meta: Option<SstFileMeta>,
    /// `(address, length)` of the read-only file mapping behind `data`, the
    /// only memory [`SstReader::release_pages`] may advise on.
    #[cfg_attr(not(unix), allow(dead_code))]
    mapping: (usize, usize),
    /// Byte range of the meta block's object-id summary, when the writer
    /// recorded one. Decoded on demand ([`SstReader::object_id_summary`]) so
    /// an open file holds no decoded copy.
    object_ids_range: Option<std::ops::Range<usize>>,
    path: PathBuf,
}

impl SstReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        // mmap the file contents instead of read-to-end. The kernel page cache
        // owns the actual memory; cold pages can be evicted under pressure.
        // Wrapping in `Bytes::from_owner` lets the hot-path `data.slice(..)`
        // calls keep returning zero-copy refcounted views — when the last
        // `Bytes` ref drops, the `Mmap` (and its mapping) is released.
        //
        // SAFETY: SST files are written-once via `SstWriter::finish()` to a
        // fresh path before the SstReader opens them; no path ever has both
        // an active writer and reader, and we never truncate / modify a file
        // that's been opened for reading. Mapping a written-once file is the
        // canonical safe use of `Mmap::map`.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        // Hint random access — bloom-then-seek scans don't benefit from the
        // kernel's read-ahead heuristic, and on big SSTs the read-ahead can
        // waste page cache and disk bandwidth. `madvise` is a Unix call and
        // memmap2 only defines `Advice` there; Windows gets no hint.
        #[cfg(unix)]
        let _ = mmap.advise(memmap2::Advice::Random);
        let mapping = (mmap.as_ptr() as usize, mmap.len());
        let data: Bytes = Bytes::from_owner(mmap);
        Self::from_data(path, data, mapping)
    }

    /// A reader over SST bytes already in memory (what
    /// [`SstWriter::finish_in_memory`] produces). `path` names the table only;
    /// it is never opened. Page release is a no-op: there is no file mapping.
    pub fn from_bytes(path: impl Into<PathBuf>, data: Bytes) -> Result<Self> {
        Self::from_data(path.into(), data, (0, 0))
    }

    fn from_data(path: PathBuf, data: Bytes, mapping: (usize, usize)) -> Result<Self> {
        if data.len() < SST_MAGIC.len() + 4 + FOOTER_V1_SIZE {
            return Err(Error::SstCorrupted("file too small".into()));
        }

        // Validate header.
        if &data[..4] != SST_MAGIC {
            return Err(Error::SstCorrupted("bad magic".into()));
        }
        let version = u32::from_be_bytes(data[4..8].try_into().unwrap());
        if !(1..=SST_VERSION_MAX).contains(&version) {
            return Err(Error::SstCorrupted(format!(
                "unsupported version: {version}"
            )));
        }

        // v4/v5/v6 share an identical footer + index + zone + bloom layout. Only
        // the data region differs (v6 is per-block LZ4-framed), which the reader
        // handles in `block()`, so the footer parsing below is version-agnostic
        // across 4/5/6.
        let (index_offset, index_count, bloom, zone_map) = if version >= 4 {
            if data.len() < SST_MAGIC.len() + 4 + FOOTER_V4_SIZE {
                return Err(Error::SstCorrupted("v4/v5/v6 footer truncated".into()));
            }
            let footer_start = data.len() - FOOTER_V4_SIZE;
            // Magic check: footer_start + 36 (zonemap u64+u32 + bloom u64+u32 + index u64+u32 = 36).
            if &data[footer_start + 36..] != SST_MAGIC {
                return Err(Error::SstCorrupted("bad v4/v5 footer magic".into()));
            }
            let zonemap_offset =
                u64::from_be_bytes(data[footer_start..footer_start + 8].try_into().unwrap())
                    as usize;
            let zonemap_size = u32::from_be_bytes(
                data[footer_start + 8..footer_start + 12]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let bloom_offset = u64::from_be_bytes(
                data[footer_start + 12..footer_start + 20]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let bloom_size = u32::from_be_bytes(
                data[footer_start + 20..footer_start + 24]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let index_offset = u64::from_be_bytes(
                data[footer_start + 24..footer_start + 32]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let index_count = u32::from_be_bytes(
                data[footer_start + 32..footer_start + 36]
                    .try_into()
                    .unwrap(),
            ) as usize;

            if zonemap_offset + zonemap_size > footer_start {
                return Err(Error::SstCorrupted("zonemap extends past footer".into()));
            }
            // v5/v6 columns are keyed by stable field_id; v4 columns are keyed
            // by FNV-1a(field_name) and would be miskeyed under the new
            // convention (zero pruning hits, or worse, false matches if a
            // hash happens to collide with a field_id). The zone map block
            // is still parsed/skipped over for layout consistency, but only
            // wired into the reader for v5/v6. v4 SSTs serve correct results
            // without block pruning until natural compaction rewrites them.
            let zone_map = if version >= 5 {
                Some(ZoneMap::from_bytes(
                    data.slice(zonemap_offset..zonemap_offset + zonemap_size),
                )?)
            } else {
                None
            };

            if bloom_offset + bloom_size > footer_start {
                return Err(Error::SstCorrupted(
                    "bloom block extends past footer".into(),
                ));
            }
            let bloom_slice = &data[bloom_offset..bloom_offset + bloom_size];
            if bloom_slice.is_empty() {
                return Err(Error::SstCorrupted("v4/v5 bloom missing algo byte".into()));
            }
            let algo = HashAlgo::from_byte(bloom_slice[0]).ok_or_else(|| {
                Error::SstCorrupted(format!("unknown bloom algo byte: {}", bloom_slice[0]))
            })?;
            let bloom = BloomFilter::from_bytes(
                &data.slice(bloom_offset + 1..bloom_offset + bloom_size),
                algo,
            )
            .map_err(|e| Error::SstCorrupted(format!("bloom: {e}")))?;

            (index_offset, index_count, Some(bloom), zone_map)
        } else if version == 2 || version == 3 {
            if data.len() < SST_MAGIC.len() + 4 + FOOTER_V2_SIZE {
                return Err(Error::SstCorrupted("v2/v3 footer truncated".into()));
            }
            let footer_start = data.len() - FOOTER_V2_SIZE;
            if &data[footer_start + 24..] != SST_MAGIC {
                return Err(Error::SstCorrupted("bad footer magic".into()));
            }
            let bloom_offset =
                u64::from_be_bytes(data[footer_start..footer_start + 8].try_into().unwrap())
                    as usize;
            let bloom_size = u32::from_be_bytes(
                data[footer_start + 8..footer_start + 12]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let index_offset = u64::from_be_bytes(
                data[footer_start + 12..footer_start + 20]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let index_count = u32::from_be_bytes(
                data[footer_start + 20..footer_start + 24]
                    .try_into()
                    .unwrap(),
            ) as usize;

            // Parse bloom filter. v2: no algo byte, assume FNV-1a. v3: read
            // the leading algo byte, then parse the bloom payload.
            if bloom_offset + bloom_size > footer_start {
                return Err(Error::SstCorrupted(
                    "bloom block extends past footer".into(),
                ));
            }
            let bloom_slice = &data[bloom_offset..bloom_offset + bloom_size];
            let bloom = if version == 3 {
                if bloom_slice.is_empty() {
                    return Err(Error::SstCorrupted("v3 bloom missing algo byte".into()));
                }
                let algo = HashAlgo::from_byte(bloom_slice[0]).ok_or_else(|| {
                    Error::SstCorrupted(format!("unknown bloom algo byte: {}", bloom_slice[0]))
                })?;
                BloomFilter::read_from(&mut &bloom_slice[1..], algo)
                    .map_err(|e| Error::SstCorrupted(format!("bloom: {e}")))?
            } else {
                BloomFilter::read_from(&mut &bloom_slice[..], HashAlgo::Fnv1a)
                    .map_err(|e| Error::SstCorrupted(format!("bloom: {e}")))?
            };

            (index_offset, index_count, Some(bloom), None)
        } else {
            // version == 1
            let footer_start = data.len() - FOOTER_V1_SIZE;
            if &data[footer_start + 12..] != SST_MAGIC {
                return Err(Error::SstCorrupted("bad footer magic".into()));
            }
            let index_offset =
                u64::from_be_bytes(data[footer_start..footer_start + 8].try_into().unwrap())
                    as usize;
            let index_count = u32::from_be_bytes(
                data[footer_start + 8..footer_start + 12]
                    .try_into()
                    .unwrap(),
            ) as usize;
            (index_offset, index_count, None, None)
        };

        // v7/v8 meta block, via the pointer stored just before the v4 footer.
        let mut object_ids_range = None;
        let file_meta = if version_has_meta(version) {
            let footer_start = data.len() - FOOTER_V4_SIZE;
            if footer_start < SST_MAGIC.len() + 4 + META_PTR_SIZE {
                return Err(Error::SstCorrupted("v7/v8 meta pointer truncated".into()));
            }
            let ptr = footer_start - META_PTR_SIZE;
            let meta_offset = u64::from_be_bytes(data[ptr..ptr + 8].try_into().unwrap()) as usize;
            let meta_size =
                u32::from_be_bytes(data[ptr + 8..ptr + 12].try_into().unwrap()) as usize;
            if meta_size < META_BLOCK_MIN_SIZE
                || meta_offset
                    .checked_add(meta_size)
                    .is_none_or(|end| end > ptr)
            {
                return Err(Error::SstCorrupted("v7/v8 meta block out of range".into()));
            }
            let m = &data[meta_offset..meta_offset + meta_size];
            // Tagged sections after the fixed fields.
            let mut pos = META_BLOCK_MIN_SIZE;
            while pos + 5 <= m.len() {
                let tag = m[pos];
                let len = u32::from_be_bytes(m[pos + 1..pos + 5].try_into().unwrap()) as usize;
                let start = pos + 5;
                let Some(end) = start.checked_add(len).filter(|&e| e <= m.len()) else {
                    return Err(Error::SstCorrupted("meta section out of range".into()));
                };
                if tag == META_TAG_OBJECT_IDS {
                    object_ids_range = Some(meta_offset + start..meta_offset + end);
                }
                pos = end;
            }
            Some(SstFileMeta {
                min_version: u64::from_be_bytes(m[0..8].try_into().unwrap()),
                max_version: u64::from_be_bytes(m[8..16].try_into().unwrap()),
                entry_count: u64::from_be_bytes(m[16..24].try_into().unwrap()),
            })
        } else {
            None
        };

        // Locate the index entries (validated once here; read in place later).
        let mut positions = Vec::with_capacity(index_count);
        let mut pos = index_offset;
        for _ in 0..index_count {
            if pos + 4 > data.len() {
                return Err(Error::SstCorrupted("index truncated".into()));
            }
            let key_len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            if pos + 4 + key_len + 8 > data.len() {
                return Err(Error::SstCorrupted("index truncated".into()));
            }
            positions.push(pos as u64);
            pos += 4 + key_len + 8;
        }
        let index = SparseIndex {
            data: data.clone(),
            pos: positions,
        };

        let data_end = index_offset;

        // First user key: strip the 8-byte version suffix off the first
        // sparse-index entry (which is the first entry's full internal key).
        let first_user_key = (!index.is_empty())
            .then(|| index.key_bytes(0))
            .and_then(|k| {
                if k.len() >= 8 {
                    Some(k.slice(..k.len() - 8))
                } else {
                    None
                }
            });

        // Last user key is computed after construction (it walks the final
        // data block, which for v6 must go through `block()` to decompress).
        let mut reader = Self {
            data,
            index,
            bloom,
            data_end,
            first_user_key,
            last_user_key: None,
            zone_map,
            version,
            file_meta,
            mapping,
            object_ids_range,
            path,
        };
        reader.last_user_key = reader.compute_last_user_key()?;
        Ok(reader)
    }

    /// The object ids this file holds, by the kind of their newest entry:
    /// decoded from the meta block when the writer recorded them, otherwise
    /// (files written before the summary existed) collected by walking just
    /// this file's object keyspace — the cost every open used to pay for every
    /// file.
    pub fn object_id_summary(&self) -> Result<ObjectIdSummary> {
        if let Some(r) = &self.object_ids_range {
            return ObjectIdSummary::decode(&self.data[r.clone()]);
        }
        let prefix = [crate::key::KeyPrefix::Object as u8, crate::key::SEPARATOR];
        let mut summary = ObjectIdSummary::default();
        let mut start = prefix.to_vec();
        loop {
            let rows = self.scan_from_max(&prefix, &start, u64::MAX, 4096);
            let more = rows.len() == 4096;
            for (key, value) in &rows {
                if let Some((type_id, object_id)) = object_key_ids(key) {
                    summary.record(type_id, object_id, value.is_some());
                }
            }
            match rows.last() {
                Some((last, _)) if more => {
                    // Smallest key after `last`.
                    start = last.to_vec();
                    start.push(0);
                }
                _ => break,
            }
        }
        // The walk touched the pages around every object key (about half of a
        // text-heavy file). It runs once, at open; hand them back rather than
        // keep them mapped until something else happens to read them.
        self.release_pages(0, self.data_end);
        Ok(summary)
    }

    /// Whether the writer recorded an object-id summary in this file.
    pub fn has_object_id_summary(&self) -> bool {
        self.object_ids_range.is_some()
    }

    /// Walk the FINAL data block (the sparse index only records each block's
    /// first key, not its last) to find the largest user key. One-time cost at
    /// `open()`; gives an exact upper bound for the per-batch range-pruning
    /// check. Goes through `block()` so it decompresses for v6.
    fn compute_last_user_key(&self) -> Result<Option<Bytes>> {
        if self.index.is_empty() {
            return Ok(None);
        }
        let blk = self.block(self.index.len() - 1)?;
        let mut pos = 0usize;
        let mut last_uk: Option<Bytes> = None;
        while pos + 8 <= blk.len() {
            let key_len = u32::from_be_bytes(blk[pos..pos + 4].try_into().unwrap()) as usize;
            let value_len_raw = u32::from_be_bytes(blk[pos + 4..pos + 8].try_into().unwrap());
            let key_start = pos + 8;
            let key_end = key_start + key_len;
            if key_end > blk.len() {
                break;
            }
            if key_len >= 8 {
                last_uk = Some(blk.slice(key_start..key_end - 8));
            }
            let val_len = if value_len_raw == TOMBSTONE_MARKER {
                0
            } else {
                value_len_raw as usize
            };
            pos = key_end + val_len;
        }
        Ok(last_uk)
    }

    /// Decompressed bytes for sparse-index block `block_idx`. For v1-v5 this is
    /// a zero-copy mmap slice; for v6 it decompresses the block's LZ4 frame into
    /// an owned buffer (or returns a zero-copy slice for a raw-stored frame).
    ///
    /// There is intentionally NO shared decompressed-block cache: `SstReader` is
    /// read concurrently under `Arc<RwLock<Vec<SstReader>>>` and must stay
    /// `Sync`, which interior mutability would break. Multi-block read paths walk
    /// monotonically and hold the current block in a local, so each block is
    /// decompressed at most once per call regardless.
    fn block(&self, block_idx: usize) -> Result<Bytes> {
        let start = self.index.offset(block_idx) as usize;
        let end = self.block_end_offset(block_idx);
        if start > end || end > self.data_end {
            return Err(Error::SstCorrupted("block bounds out of range".into()));
        }
        if !self.compressed() {
            // v1-v5, v7: the data region is the raw entry stream; a block is a
            // contiguous zero-copy slice.
            return Ok(self.data.slice(start..end));
        }
        self.decompress_frame(start, end)
    }

    /// Decode one v6 block frame `[flag][uncomp_len][payload_len][payload]` in
    /// `self.data[start..end]`. Fully bounds-checked: corruption returns
    /// `SstCorrupted` rather than panicking or allocating unboundedly.
    fn decompress_frame(&self, start: usize, end: usize) -> Result<Bytes> {
        if start + BLOCK_FRAME_HEADER > end {
            return Err(Error::SstCorrupted(
                "v6 block frame header truncated".into(),
            ));
        }
        let flag = self.data[start];
        let uncomp_len =
            u32::from_be_bytes(self.data[start + 1..start + 5].try_into().unwrap()) as usize;
        let payload_len =
            u32::from_be_bytes(self.data[start + 5..start + 9].try_into().unwrap()) as usize;
        let payload_start = start + BLOCK_FRAME_HEADER;
        if payload_start + payload_len > end {
            return Err(Error::SstCorrupted(
                "v6 block payload past frame end".into(),
            ));
        }
        if uncomp_len > MAX_BLOCK_UNCOMP_LEN {
            return Err(Error::SstCorrupted(format!(
                "v6 block uncompressed length {uncomp_len} exceeds cap"
            )));
        }
        let payload = &self.data[payload_start..payload_start + payload_len];
        match flag {
            BLOCK_FLAG_RAW => {
                if payload_len != uncomp_len {
                    return Err(Error::SstCorrupted("v6 raw block length mismatch".into()));
                }
                // A raw-stored frame stays zero-copy even in v6.
                Ok(self.data.slice(payload_start..payload_start + payload_len))
            }
            BLOCK_FLAG_LZ4 => {
                let out = lz4_flex::decompress(payload, uncomp_len)
                    .map_err(|e| Error::SstCorrupted(format!("v6 block lz4 decode: {e}")))?;
                if out.len() != uncomp_len {
                    return Err(Error::SstCorrupted(
                        "v6 block decompressed length mismatch".into(),
                    ));
                }
                Ok(Bytes::from(out))
            }
            other => Err(Error::SstCorrupted(format!(
                "v6 block unknown flag {other}"
            ))),
        }
    }

    /// Block index containing `offset`. Linear in the worst case but cheap —
    /// only called when seeding a filtered scan (typically once per call).
    fn block_idx_for_offset(&self, offset: usize) -> usize {
        // First block starting after `offset`, minus one (offsets ascend).
        let (mut lo, mut hi) = (0, self.index.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.index.offset(mid) as usize > offset {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        if lo == self.index.len() {
            return self.index.len().saturating_sub(1);
        }
        lo.saturating_sub(1)
    }

    /// First-byte offset of the block AFTER `block_idx` (or `data_end` if
    /// `block_idx` is the last block). Used to jump past zone-excluded blocks.
    fn block_end_offset(&self, block_idx: usize) -> usize {
        if block_idx + 1 < self.index.len() {
            self.index.offset(block_idx + 1) as usize
        } else {
            self.data_end
        }
    }

    /// Borrow the optional zone map (v4 SSTs only).
    pub fn zone_map(&self) -> Option<&ZoneMap> {
        self.zone_map.as_ref()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// [`release_pages`](Self::release_pages) over the whole file.
    pub(crate) fn release_all_pages(&self) {
        self.release_pages(0, self.mapping.1);
    }

    /// Drop this process's mapping of the whole pages inside file range
    /// `[from, to)` (no-op off unix, or for a range with no whole page). Only
    /// ever applied inside the read-only file mapping recorded at `open` —
    /// `MADV_DONTNEED` on anonymous memory would zero it, on a read-only file
    /// mapping it only unmaps pages that re-fault from the file.
    fn release_pages(&self, from: usize, to: usize) {
        #[cfg(unix)]
        {
            let (map_start, map_len) = self.mapping;
            if map_len == 0 || to <= from || to > map_len {
                return;
            }
            // SAFETY: `sysconf` has no preconditions.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let page = if page > 0 { page as usize } else { 4096 };
            let start = (map_start + from).next_multiple_of(page);
            let end = (map_start + to) / page * page;
            if end > start {
                // SAFETY: `[start, end)` lies inside the live read-only shared
                // file mapping owned by `self.data` (checked against
                // `self.mapping` above); DONTNEED on it only drops this
                // process's page-table entries — later accesses re-fault the
                // unchanged file contents. No memory is freed or invalidated.
                unsafe {
                    libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_DONTNEED);
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (from, to);
    }

    /// Whether the data region is LZ4-framed (v6 / v8).
    fn compressed(&self) -> bool {
        version_is_compressed(self.version)
    }

    /// The v7/v8 meta block, or `None` for a file written before it existed.
    pub fn file_meta(&self) -> Option<SstFileMeta> {
        self.file_meta
    }

    /// An upper bound on the number of entries (hence distinct user keys) in
    /// this file: every sparse-index block holds at most `ENTRIES_PER_BLOCK`.
    /// Known without reading any data; sizes a merge output's bloom filter.
    pub fn max_entry_count(&self) -> usize {
        match self.file_meta {
            Some(m) => m.entry_count as usize,
            None => self.index.len() * ENTRIES_PER_BLOCK,
        }
    }

    /// Size of the file's mapped bytes — the compaction policy's measure of
    /// how much data an SST holds.
    pub fn file_size(&self) -> u64 {
        self.data.len() as u64
    }
}
