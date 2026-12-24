use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use bytes::{BufMut, Bytes, BytesMut};

use crate::bloom::BloomFilter;
use crate::crash_inject::{self, Site};
use crate::idsum::{META_TAG_OBJECT_IDS, ObjectIdSummary, object_key_ids};
use crate::memtable::MemValue;
use crate::zone::{ZoneBuilder, ZoneFieldExtractor};
use crate::{Error, Result};

use super::format::{
    BLOCK_FLAG_LZ4, BLOCK_FLAG_RAW, BLOCK_FRAME_HEADER, ENTRIES_PER_BLOCK, FOOTER_V4_SIZE,
    META_BLOCK_MIN_SIZE, META_PTR_SIZE, META_TAG_RANGES, SST_MAGIC, SST_VERSION_COMPRESSED,
    SST_VERSION_RANGES_COMPRESSED, SST_VERSION_RANGES_UNCOMPRESSED, SST_VERSION_UNCOMPRESSED,
    SstCompression, TOMBSTONE_MARKER,
};
use super::ranges::{self, SstRanges};
use super::reader::SstReader;

/// Forwards writes, counting the bytes (to size a block written in place).
struct CountingWriter<'a, W: Write> {
    inner: &'a mut W,
    written: u64,
}

impl<W: Write> Write for CountingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Where an SST's bytes go while it is written: a buffered temp file for an
/// on-disk tree, or a growing buffer for an in-memory one
/// ([`SstWriter::new_in_memory`]). One enum, not a trait object, so the file
/// path keeps its static dispatch.
enum Sink {
    File(BufWriter<File>),
    Memory(Vec<u8>),
}

impl Write for Sink {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Sink::File(w) => w.write(buf),
            Sink::Memory(v) => v.write(buf),
        }
    }

    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        match self {
            Sink::File(w) => w.write_all(buf),
            Sink::Memory(v) => v.write_all(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Sink::File(w) => w.flush(),
            Sink::Memory(_) => Ok(()),
        }
    }
}

/// A writer's sparse index while the data region is still being written.
/// Entries are serialized exactly as they will appear in the file
/// (`[key_len u32][key][block_offset u64]`) into an anonymous temp file next to
/// the SST, and copied in after the data region at `finish`. Holding them in
/// memory instead cost a copied key plus a 40-byte entry per 16-entry block —
/// ~84 MB while compacting a 13M-entry file. The temp file is unlinked from
/// the start (`tempfile::tempfile_in`), so a crash can't leave it behind.
struct IndexSpill {
    out: Sink,
    count: usize,
    first_key: Option<Bytes>,
    last_key: Vec<u8>,
}

impl IndexSpill {
    fn new(dir: &Path) -> Result<Self> {
        Ok(Self::with_sink(Sink::File(BufWriter::new(tempfile::tempfile_in(dir)?))))
    }

    /// An in-memory writer's index: the entries wait in a buffer (there is no
    /// file to spill to, and an in-memory tree is small by construction).
    fn in_memory() -> Self {
        Self::with_sink(Sink::Memory(Vec::new()))
    }

    fn with_sink(out: Sink) -> Self {
        Self { out, count: 0, first_key: None, last_key: Vec::new() }
    }

    fn push(&mut self, key: &[u8], offset: u64) -> Result<()> {
        self.out.write_all(&(key.len() as u32).to_be_bytes())?;
        self.out.write_all(key)?;
        self.out.write_all(&offset.to_be_bytes())?;
        if self.count == 0 {
            self.first_key = Some(Bytes::copy_from_slice(key));
        }
        self.last_key.clear();
        self.last_key.extend_from_slice(key);
        self.count += 1;
        Ok(())
    }

    /// Append the spilled entries to `dst`; returns the bytes copied.
    fn copy_into(self, dst: &mut impl Write) -> Result<u64> {
        use std::io::Seek;
        match self.out {
            Sink::File(out) => {
                let mut file = out.into_inner().map_err(|e| e.into_error())?;
                file.rewind()?;
                Ok(std::io::copy(&mut file, dst)?)
            }
            Sink::Memory(buf) => {
                dst.write_all(&buf)?;
                Ok(buf.len() as u64)
            }
        }
    }
}

/// Best-effort fsync of a file's parent directory, so a rename into it is
/// durable across power loss. Failures are ignored: not all platforms/filesystems
/// permit opening a directory for fsync, and the renamed data is independently
/// recoverable (WAL records for a flush, un-deleted inputs for a compaction).
fn sync_parent_dir(path: &Path) {
    if let Some(dir) = path.parent()
        && let Ok(f) = File::open(dir)
    {
        let _ = f.sync_all();
    }
}

/// The `<path>.tmp` sibling an [`SstWriter`] streams into before `finish`
/// renames it to `path`. Exposed so a caller whose write FAILED (e.g. ENOSPC)
/// can unlink the partial temp immediately rather than leaving it to eat disk
/// until the next `LsmTree::open` sweep.
pub(crate) fn tmp_path_for(path: &Path) -> PathBuf {
    let mut s = path.to_path_buf().into_os_string();
    s.push(".tmp");
    PathBuf::from(s)
}

/// Writer for creating SST files from sorted key-value pairs.
pub struct SstWriter {
    writer: Sink,
    index: IndexSpill,
    current_offset: u64,
    entry_count: usize,
    /// Final published path (`NNNNNNNN.sst`). The file is written to `tmp_path`
    /// and atomically renamed here by [`SstWriter::finish`].
    path: PathBuf,
    /// Where bytes are actually written until `finish` (`<path>.tmp`). A crash
    /// before `finish` leaves only this temp file — which the `.sst`-only
    /// recovery scan ignores and `LsmTree::open` cleans up — so a partial SST
    /// never blocks reopen.
    tmp_path: PathBuf,
    /// Bloom filter input, gathered without holding any user key. See
    /// [`BloomKeys`].
    bloom_keys: BloomKeys,
    /// Distinct user keys added so far (sizes / folds the bloom in `finish`).
    distinct_keys: usize,
    /// Smallest / largest MVCC version among added entries (for the v7/v8
    /// meta block). `u64::MAX` / 0 while empty.
    min_version: u64,
    max_version: u64,
    /// The previous entry's user key, to count each key once across its
    /// versions. One reused buffer — not a copy per key.
    last_user_key: Vec<u8>,
    /// Object ids this file holds, by the kind of their newest entry —
    /// written into the meta block so `open` can rebuild the live-object set
    /// without reading object data (see [`crate::idsum`]).
    object_ids: ObjectIdSummary,
    /// Optional callback that pulls zone-mapped (field-hash, encoded-bytes)
    /// pairs out of each entry's value bytes. `None` disables the zone-map
    /// block — useful for SSTs that carry only edges or other non-object
    /// data. The engine sets this at `LsmTree` construction.
    zone_extractor: Option<ZoneFieldExtractor>,
    /// Accumulator for per-block min/max bounds. Mirrors the sparse-index
    /// block layout: a new block starts every 16 entries.
    zone_builder: ZoneBuilder,
    /// Compression applied to each data block (v6) — or `None` for the v5
    /// layout.
    compression: SstCompression,
    /// Buffered entry bytes for the block currently being filled. Flushed
    /// (raw or LZ4-framed) to `writer` at each 16-entry boundary and in
    /// `finish()`. Even the uncompressed path buffers here so both formats
    /// share one code path; for `None` the buffer is written verbatim, which
    /// is byte-identical to the old streaming writer.
    block_buf: BytesMut,
    /// The file's range tombstones, which make it a v9/v10 file; `None` writes
    /// v7/v8.
    ranges: Option<SstRanges>,
    /// Whether the header, which names the version, is written yet.
    header_written: bool,
}

/// How an [`SstWriter`] gathers its bloom filter without keeping user keys.
enum BloomKeys {
    /// The caller gave an upper bound on distinct keys up front (flush knows
    /// the memtable's entry count; compaction the inputs' entry counts): keys
    /// go straight into a filter sized for the bound, folded down to the
    /// actual count in `finish` ([`BloomFilter::fold_to_fit`]). Holds only the
    /// filter itself.
    Streaming(BloomFilter),
    /// No bound known: keep each distinct key's 16-byte hash pair (instead of
    /// a copy of the key) and build the right-sized filter in `finish`.
    Hashes(Vec<(u64, u64)>),
}

impl SstWriter {
    pub fn new(path: impl AsRef<Path>) -> Result<Self> {
        Self::new_with_options(path, None, SstCompression::None)
    }

    pub fn new_with_zone_extractor(
        path: impl AsRef<Path>,
        zone_extractor: Option<ZoneFieldExtractor>,
    ) -> Result<Self> {
        Self::new_with_options(path, zone_extractor, SstCompression::None)
    }

    /// Like [`new_with_options`](Self::new_with_options), for a caller that
    /// knows an upper bound on the number of DISTINCT user keys it will add
    /// (any count of entries is an upper bound). The bloom filter is then
    /// built as keys arrive and right-sized in `finish`, so the writer holds
    /// no per-key state at all. A bound that is too LOW only raises the false
    /// positive rate; it never causes a false negative.
    pub fn new_with_key_bound(
        path: impl AsRef<Path>,
        zone_extractor: Option<ZoneFieldExtractor>,
        compression: SstCompression,
        max_distinct_keys: usize,
    ) -> Result<Self> {
        let mut w = Self::new_with_options(path, zone_extractor, compression)?;
        w.bloom_keys = BloomKeys::Streaming(BloomFilter::new(max_distinct_keys));
        Ok(w)
    }

    /// Full constructor: a zone extractor (or `None`) and a compression choice.
    /// `SstCompression::None` writes the v5 layout (byte-identical to the legacy
    /// writer); `Lz4` writes the v6 per-block-compressed layout.
    pub fn new_with_options(
        path: impl AsRef<Path>,
        zone_extractor: Option<ZoneFieldExtractor>,
        compression: SstCompression,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        // Write to a temp sibling and atomically rename on `finish` — so a crash
        // mid-write leaves a `.sst.tmp` (ignored by the recovery scan), never a
        // headerless/footerless `.sst` that would fail `SstReader::open` and
        // block reopen.
        let tmp_path = tmp_path_for(&path);
        let file = File::create(&tmp_path)?;
        let index = IndexSpill::new(path.parent().unwrap_or(Path::new(".")))?;
        let sink = Sink::File(BufWriter::new(file));
        Ok(Self::with_sink(sink, index, path, tmp_path, zone_extractor, compression))
    }

    /// A writer whose SST is built in memory and touches no file: finish it
    /// with [`finish_in_memory`](Self::finish_in_memory), which hands back a
    /// reader over the bytes. `name` only identifies the table (an in-memory
    /// tree tells its tables apart by it); nothing is created there. The same
    /// format as a file, byte for byte, so every read path is shared.
    pub fn new_in_memory(
        name: impl AsRef<Path>,
        zone_extractor: Option<ZoneFieldExtractor>,
        compression: SstCompression,
        max_distinct_keys: usize,
    ) -> Result<Self> {
        let path = name.as_ref().to_path_buf();
        let mut w = Self::with_sink(
            Sink::Memory(Vec::new()),
            IndexSpill::in_memory(),
            path.clone(),
            path,
            zone_extractor,
            compression,
        );
        w.bloom_keys = BloomKeys::Streaming(BloomFilter::new(max_distinct_keys));
        Ok(w)
    }

    /// Write a v9/v10 file carrying `ranges`. Call it before adding any entry.
    pub(crate) fn with_ranges(mut self, ranges: Option<SstRanges>) -> Self {
        debug_assert!(!self.header_written && self.entry_count == 0);
        self.ranges = ranges;
        self
    }

    /// Write the file header, once. The version records the data-region format,
    /// so the reader knows whether to decompress, and whether the file carries
    /// range tombstones.
    fn ensure_header(&mut self) -> Result<()> {
        if self.header_written {
            return Ok(());
        }
        let version = match (self.compression, self.ranges.is_some()) {
            (SstCompression::None, false) => SST_VERSION_UNCOMPRESSED,
            (SstCompression::Lz4, false) => SST_VERSION_COMPRESSED,
            (SstCompression::None, true) => SST_VERSION_RANGES_UNCOMPRESSED,
            (SstCompression::Lz4, true) => SST_VERSION_RANGES_COMPRESSED,
        };
        self.writer.write_all(SST_MAGIC)?;
        self.writer.write_all(&version.to_be_bytes())?;
        self.header_written = true;
        Ok(())
    }

    fn with_sink(
        writer: Sink,
        index: IndexSpill,
        path: PathBuf,
        tmp_path: PathBuf,
        zone_extractor: Option<ZoneFieldExtractor>,
        compression: SstCompression,
    ) -> Self {
        Self {
            writer,
            index,
            current_offset: (SST_MAGIC.len() + 4) as u64, // past header
            entry_count: 0,
            path,
            tmp_path,
            bloom_keys: BloomKeys::Hashes(Vec::new()),
            distinct_keys: 0,
            last_user_key: Vec::new(),
            object_ids: ObjectIdSummary::default(),
            min_version: u64::MAX,
            max_version: 0,
            zone_extractor,
            zone_builder: ZoneBuilder::new(),
            compression,
            block_buf: BytesMut::new(),
            ranges: None,
            header_written: false,
        }
    }

    /// Add a sorted entry. Keys MUST be added in ascending order.
    pub fn add(&mut self, internal_key: &[u8], value: &MemValue) -> Result<()> {
        // CRASH BOUNDARY: partway through an SST write (flush or compaction). A
        // crash here leaves a partial `*.sst.tmp`, never a corrupt `.sst`.
        crash_inject::hit(Site::SstMidWrite);
        let key_len = internal_key.len() as u32;
        let (value_len, value_bytes): (u32, &[u8]) = match value {
            Some(v) => (v.len() as u32, v.as_ref()),
            None => (TOMBSTONE_MARKER, &[]),
        };

        // At every 16-entry block boundary, flush the block we just filled —
        // which advances `current_offset` to the next frame start — and record a
        // sparse-index entry pointing at that frame start. (At entry 0 the
        // buffer is empty, so the flush is a no-op and the offset is the
        // post-header position, matching the legacy writer.)
        if self.entry_count.is_multiple_of(ENTRIES_PER_BLOCK) {
            self.flush_block()?;
            self.index.push(internal_key, self.current_offset)?;
        }

        // Update zone bounds for opted-in integer fields. Skipped for tombstones
        // (no value to extract from) and when no extractor is configured.
        if let (Some(extractor), Some(_)) = (&self.zone_extractor, value) {
            let zone_fields = extractor(internal_key, value_bytes);
            if !zone_fields.is_empty() {
                let block_idx = self.entry_count / ENTRIES_PER_BLOCK;
                self.zone_builder.record(block_idx, &zone_fields);
            }
        }

        // Feed the bloom filter once per user key: a key's versions are
        // adjacent (newest first), so de-dup against the previous entry's key.
        // (A key extended by 0xFF bytes can sort between two versions of a
        // shorter key and split them; that key is then added twice, which a
        // bloom filter absorbs — it only nudges the size estimate up.)
        if internal_key.len() >= 8 {
            let version = !u64::from_be_bytes(
                internal_key[internal_key.len() - 8..].try_into().unwrap(),
            );
            self.min_version = self.min_version.min(version);
            self.max_version = self.max_version.max(version);
            let user_key = &internal_key[..internal_key.len() - 8];
            let is_new = self.distinct_keys == 0 || self.last_user_key != user_key;
            if is_new {
                self.distinct_keys += 1;
                self.last_user_key.clear();
                self.last_user_key.extend_from_slice(user_key);
                // First (newest) entry of this key in the file.
                if let Some((type_id, object_id)) = object_key_ids(user_key) {
                    self.object_ids.record(type_id, object_id, value.is_some());
                }
                match &mut self.bloom_keys {
                    BloomKeys::Streaming(bloom) => bloom.add(user_key),
                    BloomKeys::Hashes(hashes) => hashes.push(BloomFilter::xxh3_hashes(user_key)),
                }
            }
        }

        // Buffer the entry into the current block. The block is written to the
        // file (raw for `None`, LZ4-framed for v6) at the next 16-entry boundary
        // or in `finish()`. `current_offset` is advanced by `flush_block`, not
        // here, so the sparse-index offsets track on-disk (compressed) positions.
        self.block_buf.put_u32(key_len);
        self.block_buf.put_u32(value_len);
        self.block_buf.put_slice(internal_key);
        self.block_buf.put_slice(value_bytes);
        self.entry_count += 1;

        Ok(())
    }

    /// Write the buffered block to the file and advance `current_offset`.
    /// No-op when the buffer is empty. For `SstCompression::None` the bytes are
    /// written verbatim (byte-identical to the legacy streaming writer); for
    /// `Lz4` they are wrapped in a v6 frame, falling back to a raw frame when
    /// LZ4 would expand an incompressible block.
    fn flush_block(&mut self) -> Result<()> {
        if self.block_buf.is_empty() {
            return Ok(());
        }
        self.ensure_header()?;
        match self.compression {
            SstCompression::None => {
                self.writer.write_all(&self.block_buf)?;
                self.current_offset += self.block_buf.len() as u64;
            }
            SstCompression::Lz4 => {
                let uncomp_len = self.block_buf.len();
                let compressed = lz4_flex::compress(&self.block_buf);
                let mut hdr = [0u8; BLOCK_FRAME_HEADER];
                hdr[1..5].copy_from_slice(&(uncomp_len as u32).to_be_bytes());
                let payload_len = if compressed.len() < uncomp_len {
                    hdr[0] = BLOCK_FLAG_LZ4;
                    hdr[5..9].copy_from_slice(&(compressed.len() as u32).to_be_bytes());
                    self.writer.write_all(&hdr)?;
                    self.writer.write_all(&compressed)?;
                    compressed.len()
                } else {
                    // Incompressible block — store raw so the frame can never be
                    // larger than the header + the block bytes.
                    hdr[0] = BLOCK_FLAG_RAW;
                    hdr[5..9].copy_from_slice(&(uncomp_len as u32).to_be_bytes());
                    self.writer.write_all(&hdr)?;
                    // `self.writer` and `self.block_buf` are disjoint fields.
                    self.writer.write_all(&self.block_buf)?;
                    uncomp_len
                };
                self.current_offset += (BLOCK_FRAME_HEADER + payload_len) as u64;
            }
        }
        self.block_buf.clear();
        Ok(())
    }

    /// Finalize the SST file by writing the index, zone map, bloom filter, and footer.
    pub fn finish(mut self) -> Result<SstMeta> {
        let (entry_count, first_key, last_key) = self.write_tail()?;
        let Sink::File(writer) = &self.writer else {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "an in-memory SST is finished with finish_in_memory",
            )));
        };
        writer.get_ref().sync_all()?;

        // Atomically publish the fully-written, fsync'd file, then fsync the
        // directory so the rename itself is durable. Before this point only the
        // `.tmp` exists; after it the final `.sst` exists in full. There is no
        // window where a partial `.sst` is visible to recovery.
        std::fs::rename(&self.tmp_path, &self.path)?;
        sync_parent_dir(&self.path);

        Ok(SstMeta {
            path: self.path,
            entry_count,
            first_key,
            last_key,
        })
    }

    /// Finalize an SST begun with [`new_in_memory`](Self::new_in_memory) and
    /// open it for reads.
    pub fn finish_in_memory(mut self) -> Result<(SstMeta, SstReader)> {
        let (entry_count, first_key, last_key) = self.write_tail()?;
        let Sink::Memory(buf) = std::mem::replace(&mut self.writer, Sink::Memory(Vec::new())) else {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "an SST file is finished with finish",
            )));
        };
        let reader = SstReader::from_bytes(self.path.clone(), Bytes::from(buf))?;
        Ok((
            SstMeta {
                path: self.path,
                entry_count,
                first_key,
                last_key,
            },
            reader,
        ))
    }

    /// Everything after the data region: index, zone map, bloom, meta block
    /// and footer, flushed to the sink. Returns `(entry_count, first_key,
    /// last_key)`.
    fn write_tail(&mut self) -> Result<(usize, Option<Bytes>, Option<Bytes>)> {
        // Flush the final (partial) block so the data region is complete before
        // the index region begins.
        self.flush_block()?;
        self.ensure_header()?; // A file without entries has written nothing yet.
        let index_offset = self.current_offset;

        // Write index entries (spilled while the data region was written).
        let index_count = self.index.count;
        let first_key = self.index.first_key.clone();
        let last_key = (index_count > 0).then(|| Bytes::copy_from_slice(&self.index.last_key));
        let index = std::mem::replace(&mut self.index, IndexSpill::in_memory());
        let bytes_written = index.copy_into(&mut self.writer)?;

        // Zone map block (v4): per-block min/max for opted-in fields. When
        // no extractor is configured, this writes just the empty header
        // (num_blocks=0, num_fields=0) — still a valid zero-overhead v4 file.
        // Streamed straight into the file (counting its size) — the dense form
        // can be tens of MB, so it is never assembled in memory.
        let zonemap_offset = index_offset + bytes_written;
        let mut counted = CountingWriter { inner: &mut self.writer, written: 0 };
        self.zone_builder.write_to(&mut counted)?;
        let zonemap_size = counted.written as u32;

        // Finalize the bloom filter at the size `BloomFilter::new` picks for
        // the distinct-key count (identical bits either way).
        let bloom = match std::mem::replace(&mut self.bloom_keys, BloomKeys::Hashes(Vec::new())) {
            BloomKeys::Streaming(mut bloom) => {
                bloom.fold_to_fit(self.distinct_keys, crate::bloom::DEFAULT_BITS_PER_ENTRY);
                bloom
            }
            BloomKeys::Hashes(hashes) => {
                let mut bloom = BloomFilter::new(self.distinct_keys);
                for (h1, h2) in hashes {
                    bloom.add_hashed(h1, h2);
                }
                bloom
            }
        };

        // Bloom block (v3 layout: [algo_byte][bloom.write_to payload]).
        let bloom_offset = zonemap_offset + zonemap_size as u64;
        // Written directly (not via a second, full-size copy of the bits).
        let mut counted = CountingWriter { inner: &mut self.writer, written: 0 };
        counted.write_all(&[bloom.algo().to_byte()])?;
        bloom.write_to(&mut counted)?;
        let bloom_size = counted.written as u32;

        // Meta block, then its pointer, then the unchanged v4 footer.
        let meta_offset = bloom_offset + bloom_size as u64;
        // Fixed fields, then tagged sections `[tag u8][len u32][payload]`.
        let mut sections = vec![(META_TAG_OBJECT_IDS, self.object_ids.encode())];
        let mut max_version = self.max_version;
        if let Some(r) = &self.ranges {
            let newest = r.tombstones.iter().map(|t| t.version).max().unwrap_or(0);
            max_version = max_version.max(newest).max(r.version_floor);
            sections.push((META_TAG_RANGES, ranges::encode(&r.tombstones, self.max_version)?));
        }
        let meta_size =
            META_BLOCK_MIN_SIZE + sections.iter().map(|(_, s)| 1 + 4 + s.len()).sum::<usize>();
        let mut meta = BytesMut::with_capacity(meta_size + META_PTR_SIZE);
        meta.put_u64(if self.entry_count == 0 { 0 } else { self.min_version });
        meta.put_u64(max_version);
        meta.put_u64(self.entry_count as u64);
        for (tag, section) in &sections {
            meta.put_u8(*tag);
            meta.put_u32(section.len() as u32);
            meta.put_slice(section);
        }
        meta.put_u64(meta_offset);
        meta.put_u32(meta_size as u32);
        self.writer.write_all(&meta)?;

        // v4 footer.
        let mut footer = BytesMut::with_capacity(FOOTER_V4_SIZE);
        footer.put_u64(zonemap_offset);
        footer.put_u32(zonemap_size);
        footer.put_u64(bloom_offset);
        footer.put_u32(bloom_size);
        footer.put_u64(index_offset);
        footer.put_u32(index_count as u32);
        footer.put_slice(SST_MAGIC);
        self.writer.write_all(&footer)?;
        self.writer.flush()?;
        Ok((self.entry_count, first_key, last_key))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Metadata about a completed SST file.
#[derive(Debug, Clone)]
pub struct SstMeta {
    pub path: PathBuf,
    pub entry_count: usize,
    pub first_key: Option<Bytes>,
    pub last_key: Option<Bytes>,
}
