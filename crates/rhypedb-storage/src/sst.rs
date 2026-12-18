//! Sorted string tables: the immutable, sorted files an LSM flush or
//! compaction writes, and the reader every lookup and scan goes through.
//!
//! - `format`: the on-disk layout: versions, frame and footer sizes.
//! - `ranges`: the section holding a file's range tombstones.
//! - `writer`: [`SstWriter`], streaming sorted entries into a file.
//! - `reader`: [`SstReader`], opening a file and answering point lookups,
//!   prefix scans and whole-file walks.

mod format;
mod ranges;
mod reader;
mod writer;

/// Test helpers that rewrite files into older formats.
#[cfg(test)]
pub(crate) mod legacy;
#[cfg(test)]
mod tests;

pub use format::{SstCompression, SstFileMeta};
pub(crate) use reader::SstRangeCursor;
pub(crate) use ranges::SstRanges;
pub use reader::{FilteredScan, SstEntryCursor, SstReader};
pub(crate) use writer::tmp_path_for;
pub use writer::{SstMeta, SstWriter};
