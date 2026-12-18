//! The range-tombstone section of a v9/v10 SST's meta block:
//!
//! ```text
//! [crc32 u32]              over the rest
//! [max_entry_version u64]  highest version among the file's ENTRIES
//! [count u32]
//! count × [version u64][from_len u32][to_len u32][from][to]
//! ```
//!
//! The highest entry version is kept apart from the file's highest version,
//! which counts the tombstones, so that reads can skip a file whose rows are all
//! older than the delete that hides them.

use std::sync::Arc;

use bytes::{Buf, BufMut, Bytes};

use crate::range_delete::{RangeTombstone, TombstoneSet};
use crate::{Error, Result};

/// What makes an SST a v9/v10 file, given to its writer before any entry.
#[derive(Debug, Default)]
pub(crate) struct SstRanges {
    /// The file's range tombstones. May be empty: the file then only marks the
    /// store as one that uses range deletes.
    pub(crate) tombstones: Vec<RangeTombstone>,
    /// A version the file's recorded highest version must not be below (what a
    /// merge's inputs held, whatever the merge dropped).
    pub(crate) version_floor: u64,
}

/// A v9/v10 file's section, decoded when the file is opened.
pub(super) struct DecodedRanges {
    pub(super) max_entry_version: u64,
    /// `None` when the file holds no range tombstone.
    pub(super) tombstones: Option<Arc<TombstoneSet>>,
}

pub(super) fn encode(tombstones: &[RangeTombstone], max_entry_version: u64) -> Result<Vec<u8>> {
    let size = |n: usize| {
        u32::try_from(n).map_err(|_| {
            let e = "range tombstones too large for one SST";
            Error::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, e))
        })
    };
    let mut out = vec![0; 4];
    out.put_u64(max_entry_version);
    out.put_u32(size(tombstones.len())?);
    for t in tombstones {
        out.put_u64(t.version);
        out.put_u32(size(t.from.len())?);
        out.put_u32(size(t.to.len())?);
        out.put_slice(&t.from);
        out.put_slice(&t.to);
    }
    size(out.len())?;
    let crc = crc32fast::hash(&out[4..]);
    out[..4].copy_from_slice(&crc.to_be_bytes());
    Ok(out)
}

pub(super) fn decode(section: &[u8]) -> Result<DecodedRanges> {
    let corrupt = |what: &str| Error::SstCorrupted(format!("range tombstones: {what}"));
    if section.len() < 4 + 8 + 4 {
        return Err(corrupt("truncated"));
    }
    if crc32fast::hash(&section[4..]).to_be_bytes() != section[..4] {
        return Err(corrupt("CRC mismatch"));
    }
    // One copy on the heap that every bound is a slice of, so using a
    // tombstone never depends on the file's mapping.
    let mut b = Bytes::copy_from_slice(&section[4..]);
    let max_entry_version = b.get_u64();
    let count = b.get_u32();
    let mut tombstones = Vec::new();
    for _ in 0..count {
        if b.len() < 8 + 4 + 4 {
            return Err(corrupt("truncated"));
        }
        let version = b.get_u64();
        let (from_len, to_len) = (b.get_u32() as usize, b.get_u32() as usize);
        if from_len.checked_add(to_len).is_none_or(|n| n > b.len()) {
            return Err(corrupt("truncated"));
        }
        let (from, to) = (b.split_to(from_len), b.split_to(to_len));
        if from >= to {
            return Err(corrupt("empty range"));
        }
        tombstones.push(RangeTombstone { from, to, version });
    }
    if !b.is_empty() {
        return Err(corrupt("trailing bytes"));
    }
    Ok(DecodedRanges {
        max_entry_version,
        tombstones: (!tombstones.is_empty()).then(|| Arc::new(TombstoneSet::new(tombstones))),
    })
}
