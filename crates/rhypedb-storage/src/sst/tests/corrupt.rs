//! A damaged file is an error from `open` or from each read that needs the
//! damaged part, never a result with rows missing.
//!
//! The files are damaged in memory and read with `SstReader::from_bytes`, which
//! is all `open` does after mapping the file.

use std::collections::HashSet;
use std::ops::{Bound, Range};
use std::sync::Arc;

use super::*;
use crate::range::{InternalCursor, ScanDirection};
use crate::sst::SstRangeCursor;
use crate::sst::format::{
    BLOCK_FRAME_HEADER, ENTRIES_PER_BLOCK, FOOTER_V1_SIZE, FOOTER_V2_SIZE, FOOTER_V4_SIZE, META_PTR_SIZE,
    TOMBSTONE_MARKER, version_has_meta, version_is_compressed,
};
use crate::sst::legacy::rewrite_uncompressed_as;
use crate::zone::{CompareOp, FieldPredicate};

const VERSIONS: [u32; 7] = [1, 3, 4, SST_VERSION_V5, SST_VERSION_V6_LZ4, SST_VERSION_UNCOMPRESSED, SST_VERSION_COMPRESSED];
const BLOCKS: usize = 5;
const YEAR: u32 = 1;
/// A second zone field, the year's century, so that a zone map whose field
/// count is damaged reads some of its field ids as bounds.
const CENTURY: u32 = 2;

/// The entries of the test file: 48 objects of type 1 and 16 of type 2, each
/// with a year. Every eighth object has an older version too, and every ninth
/// is deleted.
fn entries() -> Vec<(InternalKey, MemValue)> {
    let mut entries = Vec::new();
    for n in 0..64u64 {
        let key = if n < 48 { KeyBuilder::object(1, n) } else { KeyBuilder::object(2, n) };
        let year = Some(Bytes::copy_from_slice(&(1900 + n as u32).to_be_bytes()));
        entries.push((InternalKey::new(&key, 9), if n % 9 == 4 { None } else { year.clone() }));
        if n % 8 == 3 {
            entries.push((InternalKey::new(&key, 2), year));
        }
    }
    assert_eq!(entries.len().div_ceil(ENTRIES_PER_BLOCK), BLOCKS);
    entries
}

/// The test file, as a writer of `version` left it.
fn file(version: u32) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.sst");
    let compression = if version_is_compressed(version) { SstCompression::Lz4 } else { SstCompression::None };
    let years: crate::zone::ZoneFieldExtractor = Arc::new(|_key: &[u8], value: &[u8]| {
        let year = u32::from_be_bytes(value.try_into().unwrap()) as u64;
        vec![(YEAR, year.to_be_bytes()), (CENTURY, (year / 100).to_be_bytes())]
    });
    let mut writer = SstWriter::new_with_options(&path, Some(years), compression).unwrap();
    for (key, value) in entries() {
        writer.add(key.as_bytes(), &value).unwrap();
    }
    writer.finish().unwrap();
    match version {
        SST_VERSION_UNCOMPRESSED | SST_VERSION_COMPRESSED => {}
        SST_VERSION_V6_LZ4 => strip_meta_to_legacy(&path),
        _ => rewrite_uncompressed_as(&path, version),
    }
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(u32_at(&bytes, 4), version);
    bytes
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], at: usize) -> usize {
    u64::from_be_bytes(bytes[at..at + 8].try_into().unwrap()) as usize
}

/// Where the parts of a healthy file lie.
struct Layout {
    footer: usize,
    /// Start of the footer's `[index_offset u64][index_count u32][magic]`.
    index_ref: usize,
    index: Range<usize>,
    /// Each block: its start, and the start of its index entry.
    blocks: Vec<(Range<usize>, usize)>,
}

impl Layout {
    fn of(bytes: &[u8]) -> Self {
        let layout = Self::of_any(bytes);
        assert_eq!(layout.blocks.len(), BLOCKS);
        layout
    }

    /// [`of`](Self::of), for a file of any number of blocks.
    fn of_any(bytes: &[u8]) -> Self {
        let footer = bytes.len()
            - match u32_at(bytes, 4) {
                1 => FOOTER_V1_SIZE,
                2 | 3 => FOOTER_V2_SIZE,
                _ => FOOTER_V4_SIZE,
            };
        let index_ref = bytes.len() - FOOTER_V1_SIZE;
        let start = u64_at(bytes, index_ref);
        let mut at = start;
        let mut starts = Vec::new();
        for _ in 0..u32_at(bytes, index_ref + 8) {
            let entry = at;
            at += 4 + u32_at(bytes, at) as usize;
            starts.push((u64_at(bytes, at), entry));
            at += 8;
        }
        let ends = starts.iter().skip(1).map(|s| s.0).chain([start]);
        let blocks = starts.iter().zip(ends).map(|(&(from, entry), to)| (from..to, entry)).collect();
        Self { footer, index_ref, index: start..at, blocks }
    }
}

/// The entries of an uncompressed block: where each begins and its key's range.
fn entries_in(bytes: &[u8], block: &Range<usize>) -> Vec<(usize, Range<usize>)> {
    let mut found = Vec::new();
    let mut at = block.start;
    while at < block.end {
        let key = at + 8..at + 8 + u32_at(bytes, at) as usize;
        let value_len = match u32_at(bytes, at + 4) {
            TOMBSTONE_MARKER => 0,
            len => len as usize,
        };
        found.push((at, key.clone()));
        at = key.end + value_len;
    }
    found
}

/// Every read there is, over all of the file and over parts of it, with what it
/// returned. Those named `all:` read every block to its end.
fn reads(reader: SstReader) -> Vec<(String, crate::Result<String>)> {
    let mut out: Vec<(String, crate::Result<String>)> = Vec::new();
    fn show<T: std::fmt::Debug>(result: crate::Result<T>) -> crate::Result<String> {
        result.map(|value| format!("{value:?}"))
    }
    let objects: Vec<Bytes> = (0..50)
        .map(|n| KeyBuilder::object(1, n))
        .chain((47..66).map(|n| KeyBuilder::object(2, n)))
        .collect();
    let needles: Vec<&[u8]> = objects.iter().map(|k| k.as_ref()).collect();
    let (one, two) = (KeyBuilder::object_prefix(1), KeyBuilder::object_prefix(2));
    let all_objects = &one[..1];

    out.push(("all: entry_cursor".into(), show(reader.entry_cursor().collect::<crate::Result<Vec<_>>>())));
    let mut seen = Vec::new();
    let walked = reader.try_for_each_entry(|key, value| seen.push((key, value)));
    out.push(("all: try_for_each_entry".into(), show(walked.map(|()| seen))));
    out.push(("all: scan_prefix".into(), show(reader.scan_prefix(all_objects, 9))));
    out.push(("multi_get_versioned".into(), show(reader.multi_get_versioned(&needles, 9))));
    out.push(("all: multi_scan one prefix".into(), show(reader.multi_scan_prefix_versioned(&[all_objects], 9))));
    out.push(("multi_scan objects".into(), show(reader.multi_scan_prefix_versioned(&needles, 9))));
    out.push(("multi_scan types".into(), show(reader.multi_scan_prefix_versioned(&[&one, &two], 3))));
    out.push(("object_id_summary".into(), show(reader.object_id_summary())));
    out.push(("overlaps".into(), {
        // `false` rules the whole file out, so only a wrong `false` loses rows.
        let hits = needles.iter().filter(|k| reader.get_versioned(k, 9).is_ok_and(|v| v.is_some()));
        let wrong = hits
            .filter(|k| !reader.range_overlaps_sorted(&[k]) || !reader.prefix_range_overlaps_sorted(&[k]))
            .count();
        Ok(format!("{wrong} wrong"))
    }));
    for (name, prefix) in [("1", &one), ("2", &two)] {
        out.push((format!("scan_prefix {name}"), show(reader.scan_prefix(prefix, 9))));
        for max in [1, 20] {
            out.push((format!("scan_prefix_max {name} {max}"), show(reader.scan_prefix_max(prefix, 9, max))));
        }
    }
    for (op, target) in [(CompareOp::Eq, 1940), (CompareOp::Ge, 1930), (CompareOp::Lt, 1920)] {
        let predicate = FieldPredicate { field_id: YEAR, op, target };
        // Which rows besides the matches come back depends on the blocks read.
        let matches = reader.scan_prefix_filtered(all_objects, 9, &predicate).map(|scan| {
            scan.rows.into_iter()
                .filter(|(_, v)| {
                    v.as_ref().is_some_and(|v| {
                        let year = u32_at(v, 0) as u64;
                        match op {
                            CompareOp::Eq => year == target,
                            CompareOp::Ge => year >= target,
                            _ => year < target,
                        }
                    })
                })
                .collect::<Vec<_>>()
        });
        out.push((format!("scan_prefix_filtered {op:?} {target}"), show(matches)));
    }
    for (key, n) in objects.iter().zip(0..) {
        // Both ends, the middle, and around the block boundaries.
        if n % 3 != 0 {
            continue;
        }
        for version in [9, 2] {
            out.push((format!("get_versioned {n}@{version}"), show(reader.get_versioned(key, version))));
            let internal = InternalKey::new(key, version);
            out.push((format!("get {n}@{version}"), show(reader.get(internal.as_bytes()))));
        }
        for max in [1, usize::MAX] {
            out.push((format!("scan_from_max {n} {max}"), show(reader.scan_from_max(&key[..10], key, 9, max))));
        }
    }
    let reader = Arc::new(reader);
    for direction in [ScanDirection::Forward, ScanDirection::Reverse] {
        for from in [None, Some(0), Some(15), Some(30), Some(31), Some(60)] {
            let key = from.map(|n| InternalKey::new(&objects[n], 9).into_bytes());
            let mut cursor = SstRangeCursor::new(Arc::clone(&reader));
            let mut walk = || -> crate::Result<Vec<_>> {
                let mut seen = Vec::new();
                let bound = key.as_ref().map_or(Bound::Unbounded, |k| Bound::Included(k.as_ref()));
                let mut entry = cursor.seek(bound, direction)?;
                while let Some(e) = entry {
                    seen.push(e);
                    entry = cursor.step()?;
                }
                Ok(seen)
            };
            let name = if from.is_none() { "all: range" } else { "range" };
            out.push((format!("{name} {direction:?} {from:?}"), show(walk())));
        }
    }
    out
}

fn healthy(bytes: &[u8]) -> Vec<(String, String)> {
    let reader = SstReader::from_bytes("healthy", Bytes::copy_from_slice(bytes)).unwrap();
    reads(reader).into_iter().map(|(name, result)| (name, result.unwrap())).collect()
}

/// Read a damaged file every way there is. Each read must give what it gives
/// for the healthy file, or say that the file is damaged. Returns the reads
/// that said so, or `None` if the file did not open.
fn check(bytes: Vec<u8>, healthy: &[(String, String)], what: &str) -> Option<HashSet<String>> {
    let reader = match SstReader::from_bytes("damaged", Bytes::from(bytes)) {
        Ok(reader) => reader,
        Err(e) => {
            assert!(matches!(e, Error::SstCorrupted(_)), "{what}: {e}");
            return None;
        }
    };
    let mut failed = HashSet::new();
    for ((name, result), (_, want)) in reads(reader).into_iter().zip(healthy) {
        match result {
            Ok(got) => assert!(got == *want, "{what}: {name} returned\n{got}\ninstead of\n{want}"),
            Err(Error::SstCorrupted(_)) => {
                failed.insert(name);
            }
            Err(e) => panic!("{what}: {name}: {e}"),
        }
    }
    Some(failed)
}

/// `check`, for damage that a read of the whole file can't miss.
fn check_found(bytes: Vec<u8>, healthy: &[(String, String)], what: &str) {
    if let Some(failed) = check(bytes, healthy, what) {
        for (name, _) in healthy.iter().filter(|(name, _)| name.starts_with("all:")) {
            assert!(failed.contains(name), "{what}: {name} did not notice");
        }
    }
}

/// Change every byte that says where something is or how long it is, and every
/// block's first key, which the index repeats.
#[test]
fn every_damaged_length_offset_and_count_is_noticed() {
    for version in VERSIONS {
        let bytes = file(version);
        let healthy = healthy(&bytes);
        let layout = Layout::of(&bytes);
        let mut places: Vec<usize> = layout.index.clone().collect();
        for (block, _) in &layout.blocks {
            if version_is_compressed(version) {
                places.extend(block.start..block.start + BLOCK_FRAME_HEADER);
            } else {
                let entries = entries_in(&bytes, block);
                places.extend(entries.iter().flat_map(|(at, _)| *at..at + 8));
                places.extend(entries[0].1.clone());
            }
        }
        for place in places {
            for mask in [0x01, 0x10, 0x80, 0xFF] {
                let mut damaged = bytes.clone();
                damaged[place] ^= mask;
                check_found(damaged, &healthy, &format!("v{version}: byte {place} ^ {mask:#x}"));
            }
        }
    }
}

/// The footer, the header and the meta block's place. Some of it is not used
/// (the zone map of a v4 file), so it need not be noticed, only do no harm.
#[test]
fn a_damaged_header_or_footer_never_loses_rows() {
    for version in VERSIONS {
        let bytes = file(version);
        let healthy = healthy(&bytes);
        let layout = Layout::of(&bytes);
        let footer_from = layout.footer - if version_has_meta(version) { META_PTR_SIZE } else { 0 };
        for place in (0..4).chain(footer_from..bytes.len()) {
            for bit in 0..8 {
                let mut damaged = bytes.clone();
                damaged[place] ^= 1 << bit;
                check(damaged, &healthy, &format!("v{version}: byte {place}, bit {bit}"));
            }
        }
    }
}

/// Values, keys in the middle of a block, compressed bytes, filter bits, zone
/// bounds: without checksums these can't always be told from healthy ones, but
/// no read may panic, or fail in another way.
#[test]
fn no_damage_panics() {
    for version in VERSIONS {
        let bytes = file(version);
        for place in 0..bytes.len() {
            for mask in [0x01, 0x80, 0xFF] {
                let mut damaged = bytes.clone();
                damaged[place] ^= mask;
                let Ok(reader) = SstReader::from_bytes("damaged", Bytes::from(damaged)) else { continue };
                for (name, result) in reads_parts(reader) {
                    if let Err(e) = result {
                        assert!(matches!(e, Error::SstCorrupted(_)), "v{version}, byte {place}: {name}: {e}");
                    }
                }
            }
        }
    }
}

/// [`reads`], without the filtered scans' check of the years: a damaged value
/// may have none.
fn reads_parts(reader: SstReader) -> Vec<(String, crate::Result<()>)> {
    let keys: Vec<Bytes> = (0..48).map(|n| KeyBuilder::object(1, n)).collect();
    let needles: Vec<&[u8]> = keys.iter().map(|k| k.as_ref()).collect();
    let prefix = KeyBuilder::object_prefix(1);
    let predicate = FieldPredicate { field_id: YEAR, op: CompareOp::Ge, target: 1930 };
    let mut out = vec![
        ("entry_cursor".into(), reader.entry_cursor().try_for_each(|e| e.map(drop))),
        ("max_version".into(), reader.max_version().map(drop)),
        ("object_id_summary".into(), reader.object_id_summary().map(drop)),
        ("scan_prefix".into(), reader.scan_prefix(&prefix, 9).map(drop)),
        ("scan_prefix_max".into(), reader.scan_prefix_max(&prefix, 9, 20).map(drop)),
        ("scan_from_max".into(), reader.scan_from_max(&prefix, &keys[20], 9, 20).map(drop)),
        ("filtered".into(), reader.scan_prefix_filtered(&prefix, 9, &predicate).map(drop)),
        ("multi_get".into(), reader.multi_get_versioned(&needles, 9).map(drop)),
        ("multi_scan".into(), reader.multi_scan_prefix_versioned(&needles, 9).map(drop)),
        ("get_versioned".into(), needles.iter().try_for_each(|k| reader.get_versioned(k, 9).map(drop))),
    ];
    let reader = Arc::new(reader);
    for direction in [ScanDirection::Forward, ScanDirection::Reverse] {
        let mut cursor = SstRangeCursor::new(Arc::clone(&reader));
        let mut walk = || {
            let mut entry = cursor.seek(Bound::Unbounded, direction)?;
            while entry.is_some() {
                entry = cursor.step()?;
            }
            Ok(())
        };
        out.push((format!("range {direction:?}"), walk()));
    }
    out
}

/// One damaged block in the middle: a read that needs it fails, and one that
/// doesn't still works.
#[test]
fn a_damaged_block_fails_only_the_reads_that_need_it() {
    for version in VERSIONS {
        let mut bytes = file(version);
        let healthy = healthy(&bytes);
        let layout = Layout::of(&bytes);
        let (block, _) = &layout.blocks[2];
        // The top byte of a length.
        bytes[block.start + if version_is_compressed(version) { 5 } else { 0 }] = 0x7F;
        let failed = check(bytes, &healthy, "block 2").expect("opens: only block 2 is damaged");

        // Blocks 0 and 1 hold objects 0..=27 (four of them twice), block 2 goes
        // on to 42.
        for name in [
            "all: entry_cursor",
            "all: scan_prefix",
            "multi_get_versioned",
            "multi_scan objects",
            "all: range Forward None",
            "all: range Reverse None",
            "scan_prefix 1",
            "multi_scan types",
            "get_versioned 33@9",
            "get 33@9",
            "scan_from_max 33 1",
        ] {
            assert!(failed.contains(name), "v{version}: {name}");
        }
        for name in [
            "scan_prefix 2",
            "scan_prefix_max 1 1",
            "scan_prefix_max 1 20",
            "get_versioned 0@9",
            "get_versioned 24@2",
            "get 24@9",
            "get_versioned 45@9",
            "scan_from_max 3 1",
            "range Forward Some(60)",
            "range Reverse Some(15)",
        ] {
            assert!(!failed.contains(name), "v{version}: {name}");
        }
    }
}

/// Damage that leaves the block's lengths adding up.
#[test]
fn keys_out_of_place_are_noticed() {
    for version in [1, 4, SST_VERSION_UNCOMPRESSED] {
        let bytes = file(version);
        let healthy = healthy(&bytes);
        let layout = Layout::of(&bytes);
        for (block, _) in &layout.blocks {
            let entries = entries_in(&bytes, block);
            for (i, (at, key)) in entries.iter().enumerate().skip(1) {
                // Before every other key, and (but for the last) after them.
                let masks: &[u8] = if i + 1 == entries.len() { &[0x40] } else { &[0x40, 0x80] };
                for mask in masks {
                    let mut damaged = bytes.clone();
                    damaged[key.start] ^= mask;
                    check_found(damaged, &healthy, &format!("v{version}: key at {at} ^ {mask:#x}"));
                }
            }
        }
    }
}

/// A value that is longer by exactly the entry behind it: the block still reads
/// well, one row short.
#[test]
fn an_entry_taken_in_by_the_value_before_it_is_noticed() {
    for version in [1, 4, SST_VERSION_V5, SST_VERSION_UNCOMPRESSED] {
        let bytes = file(version);
        let layout = Layout::of(&bytes);
        // How many entries the last block has, only a meta block says.
        let checked = BLOCKS - usize::from(!version_has_meta(version));
        for (block, _) in &layout.blocks[..checked] {
            for pair in entries_in(&bytes, block).windows(2) {
                let (at, next) = (pair[0].0, pair[1].0);
                let len = match u32_at(&bytes, at + 4) {
                    TOMBSTONE_MARKER => continue,
                    len => len as usize,
                };
                let next_len = match u32_at(&bytes, next + 4) {
                    TOMBSTONE_MARKER => 0,
                    len => len as usize,
                };
                let longer = len + 8 + pair[1].1.len() + next_len;
                let mut damaged = bytes.clone();
                damaged[at + 4..at + 8].copy_from_slice(&(longer as u32).to_be_bytes());
                let reader = SstReader::from_bytes("damaged", Bytes::from(damaged));
                let Ok(reader) = reader else { continue };
                // (A read of the one entry can't tell: that needs a checksum.)
                for (name, result) in reads(reader).into_iter().filter(|(name, _)| name.starts_with("all:")) {
                    assert!(matches!(result, Err(Error::SstCorrupted(_))), "v{version}, entry at {at}: {name}");
                }
            }
        }
    }
}

/// An index that lost an entry, or that has two swapped.
#[test]
fn a_rearranged_index_is_noticed() {
    for version in VERSIONS {
        let bytes = file(version);
        let healthy = healthy(&bytes);
        let layout = Layout::of(&bytes);
        let entry_len = layout.index.len() / BLOCKS;
        for (a, b) in [(0, 1), (1, 2), (2, 4), (3, 4)] {
            let (a, b) = (layout.blocks[a].1, layout.blocks[b].1);
            let mut damaged = bytes.clone();
            damaged[a..a + entry_len].copy_from_slice(&bytes[b..b + entry_len]);
            check_found(damaged.clone(), &healthy, &format!("v{version}: {b} copied over {a}"));
            damaged[b..b + entry_len].copy_from_slice(&bytes[a..a + entry_len]);
            check_found(damaged, &healthy, &format!("v{version}: {a} and {b} swapped"));
        }
        for count in [0, BLOCKS as u32 - 1, BLOCKS as u32 + 1, u32::MAX] {
            let mut damaged = bytes.clone();
            damaged[layout.index_ref + 8..layout.index_ref + 12].copy_from_slice(&count.to_be_bytes());
            check(damaged, &healthy, &format!("v{version}: {count} index entries"));
        }
    }
}

/// A file cut off anywhere does not open.
#[test]
fn a_truncated_file_does_not_open() {
    for version in VERSIONS {
        let bytes = file(version);
        for len in 0..bytes.len() {
            let result = SstReader::from_bytes("cut", Bytes::copy_from_slice(&bytes[..len]));
            assert!(matches!(result, Err(Error::SstCorrupted(_))), "v{version}: {len} bytes");
        }
    }
}

/// The filter's size and kind. (Bits of the filter itself need a checksum.)
#[test]
fn a_damaged_filter_header_never_hides_a_key() {
    for version in VERSIONS.into_iter().filter(|v| *v != 1) {
        let bytes = file(version);
        let healthy = healthy(&bytes);
        let layout = Layout::of(&bytes);
        let filter = u64_at(&bytes, layout.index_ref - 12);
        // [algorithm u8][num_bits u32][k u8][bits]
        for place in filter..filter + 5 {
            for bit in 0..8 {
                let mut damaged = bytes.clone();
                damaged[place] ^= 1 << bit;
                check(damaged, &healthy, &format!("v{version}: filter byte {place}, bit {bit}"));
            }
        }
        // All of its bits cleared: it would deny every key.
        let mut damaged = bytes.clone();
        let bits = u32_at(&bytes, filter + 1) as usize / 8;
        damaged[filter + 6..filter + 6 + bits].fill(0);
        assert!(check(damaged, &healthy, "cleared filter").is_none());
    }
}

/// The zone map's counts and field ids, whose damage would take one bound for
/// another.
#[test]
fn a_damaged_zone_map_header_never_hides_a_row() {
    for version in VERSIONS.into_iter().filter(|v| *v >= SST_VERSION_V5) {
        let bytes = file(version);
        let healthy = healthy(&bytes);
        let zones = Layout::of(&bytes).index.end;
        // [num_blocks u32][num_fields u32][field id u32; 2]
        for place in zones..zones + 16 {
            for bit in 0..8 {
                let mut damaged = bytes.clone();
                damaged[place] ^= 1 << bit;
                check(damaged, &healthy, &format!("v{version}: zone map byte {place}, bit {bit}"));
            }
        }
        // One field fewer: the second field's id would be read as the first
        // bound, and every bound after it shifted by four bytes.
        let mut damaged = bytes.clone();
        damaged[zones + 7] = 1;
        assert!(check(damaged, &healthy, &format!("v{version}: one zone field")).is_none());
    }
}

/// A filter whose size says it is smaller than it is would read bits from the
/// wrong places, and deny keys it holds. Open looks up the file's first and
/// last keys, but some smaller sizes still admit both: those must be refused
/// for the bytes left over.
#[test]
fn a_filter_size_that_does_not_match_its_bits_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.sst");
    let keys: Vec<Bytes> = (0..20_000).map(|n| KeyBuilder::object(1, n)).collect();
    let mut writer = SstWriter::new_with_options(&path, None, SstCompression::None).unwrap();
    for key in &keys {
        writer.add(InternalKey::new(key, 9).as_bytes(), &Some(Bytes::from_static(b"v"))).unwrap();
    }
    writer.finish().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    // [algorithm u8][num_bits u32][k u8][bits]
    let filter = u64_at(&bytes, Layout::of_any(&bytes).index_ref - 12);
    let algo = crate::bloom::HashAlgo::from_byte(bytes[filter]).unwrap();
    let num_bits = u32_at(&bytes, filter + 1);
    let (first, last) = (&keys[0], &keys[keys.len() - 1]);

    // The sizes a filter of exactly that many bits would pass open with, yet
    // deny a key of the file.
    let mut header = bytes[filter + 1..filter + 6].to_vec();
    let harmful: Vec<u32> = (1..num_bits)
        .filter(|&smaller| {
            header[..4].copy_from_slice(&smaller.to_be_bytes());
            let bits = &bytes[filter + 6..filter + 6 + (smaller as usize).div_ceil(8)];
            let view = Bytes::from([&header[..], bits].concat());
            let bloom = crate::bloom::BloomFilter::from_bytes(&view, algo).unwrap();
            bloom.contains(first) && bloom.contains(last) && keys.iter().any(|key| !bloom.contains(key))
        })
        .collect();
    assert!(!harmful.is_empty(), "the file shows nothing");

    for smaller in harmful {
        let mut damaged = bytes.clone();
        damaged[filter + 1..filter + 5].copy_from_slice(&smaller.to_be_bytes());
        let opened = SstReader::from_bytes("damaged", Bytes::from(damaged));
        assert!(matches!(opened, Err(Error::SstCorrupted(_))), "{smaller} bits: opened");
    }
}
