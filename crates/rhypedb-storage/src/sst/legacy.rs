use std::path::Path;

use super::format::{
    FOOTER_V4_SIZE, META_BLOCK_MIN_SIZE, META_PTR_SIZE, SST_VERSION_COMPRESSED,
    SST_VERSION_UNCOMPRESSED, SST_VERSION_V5, SST_VERSION_V6_LZ4,
};

/// Rewrite a v7/v8 file in place as the v5/v6 file an older writer would
/// have produced: drop the meta block and its pointer (they sit between
/// the bloom block and the v4 footer, so no other offset moves) and patch
/// the header version.
pub(crate) fn strip_meta_to_legacy(path: &Path) {
    let mut bytes = std::fs::read(path).unwrap();
    let version = u32::from_be_bytes(bytes[4..8].try_into().unwrap());
    let legacy = match version {
        SST_VERSION_UNCOMPRESSED => SST_VERSION_V5,
        SST_VERSION_COMPRESSED => SST_VERSION_V6_LZ4,
        v => panic!("not a v7/v8 file: {v}"),
    };
    let footer_start = bytes.len() - FOOTER_V4_SIZE;
    let ptr = footer_start - META_PTR_SIZE;
    let meta_offset = u64::from_be_bytes(bytes[ptr..ptr + 8].try_into().unwrap()) as usize;
    let footer = bytes[footer_start..].to_vec();
    bytes.truncate(meta_offset);
    bytes.extend_from_slice(&footer);
    bytes[4..8].copy_from_slice(&legacy.to_be_bytes());
    std::fs::write(path, bytes).unwrap();
}

/// Rewrite a v7/v8 file in place as one written before object-id summaries:
/// shrink the meta block to its fixed fields, which is all an older writer
/// emitted (the section's bytes stay in the file, unreferenced).
pub(crate) fn drop_object_id_section(path: &Path) {
    let mut bytes = std::fs::read(path).unwrap();
    let ptr = bytes.len() - FOOTER_V4_SIZE - META_PTR_SIZE;
    bytes[ptr + 8..ptr + 12].copy_from_slice(&(META_BLOCK_MIN_SIZE as u32).to_be_bytes());
    std::fs::write(path, bytes).unwrap();
}
