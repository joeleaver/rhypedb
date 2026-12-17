//! Unit tests for the SST writer and reader, by topic. Fixtures shared by
//! more than one topic live here.

use std::path::Path;

use bytes::Bytes;

use crate::Error;
use crate::key::{InternalKey, KeyBuilder};
use crate::memtable::MemValue;

use super::format::{
    SST_MAGIC, SST_VERSION_COMPRESSED, SST_VERSION_UNCOMPRESSED, SST_VERSION_V5,
    SST_VERSION_V6_LZ4,
};
use super::legacy::strip_meta_to_legacy;
use super::{SstCompression, SstFileMeta, SstReader, SstWriter};

mod compression;
mod corrupt;
mod multi;
mod pruning;
mod ranges;
mod round_trip;
mod scan;
mod zone;

/// Build an SST where each type_id (1..type_count) has `per_type` objects.
/// Returns the path. Keys are written in sorted order.
fn build_multi_type_sst(
    path: &Path,
    type_count: u64,
    per_type: u64,
) -> usize {
    let mut writer = SstWriter::new(path).unwrap();
    for type_id in 1..=type_count {
        for obj_id in 0..per_type {
            let key = InternalKey::new(&KeyBuilder::object(type_id, obj_id), 1);
            writer
                .add(
                    key.as_bytes(),
                    &Some(Bytes::from(format!("t{type_id}-o{obj_id}"))),
                )
                .unwrap();
        }
    }
    let meta = writer.finish().unwrap();
    meta.entry_count
}

/// Build an SST with `count` objects of type 1, ids 0..count, version 1.
/// Value is `b"v-{id}"`. Returns the path.
fn build_dense_object_sst(path: &Path, count: u64) -> SstReader {
    let mut writer = SstWriter::new(path).unwrap();
    for id in 0..count {
        let user = KeyBuilder::object(1, id);
        let key = InternalKey::new(&user, 1);
        writer
            .add(key.as_bytes(), &Some(Bytes::from(format!("v-{id}"))))
            .unwrap();
    }
    writer.finish().unwrap();
    SstReader::open(path).unwrap()
}
