//! Keeping the object-id high-water through compaction.
//!
//! The engine seeds its object-id counter at open from the highest object id
//! the store holds an entry for, put or tombstone (see
//! [`LsmCore::object_id_census`](crate::lsm::LsmCore::object_id_census)), so
//! that an id is never handed out twice, even after its object was deleted
//! and the store reopened. A tombstone is what remembers a deleted id, and a
//! bottommost merge is the one place that throws tombstones away: one that
//! shadows nothing any reader can see is dropped, and with it the key leaves
//! the store. If that key was the highest object id, the next open would
//! seed the counter below it and reuse the id.
//!
//! So the merge keeps, per object type, the tombstone of the highest object
//! id it would erase, unless the output already holds an entry for a higher
//! id of that type (which then carries the high-water itself). That is at most
//! one extra tombstone per type in the store, it needs no new key or file
//! format (the SST's object-id summary records it as a dead id, as it does any
//! tombstone), and it costs the write path nothing.

use crate::Result;
use crate::idsum::object_key_ids;
use crate::memtable::MemValue;

use super::{KWayMerge, Verdict, VersionGc};
use bytes::Bytes;

/// Merge every entry of `merge` through `gc`, writing what survives to `add`
/// in key order, with each type's highest erased object tombstone kept (see
/// the module docs).
pub(in crate::lsm) fn write_merged(
    merge: &mut KWayMerge,
    gc: &mut VersionGc,
    mut add: impl FnMut(&[u8], &MemValue) -> Result<()>,
) -> Result<()> {
    let mut keeper = HighWaterKeeper::default();
    while let Some((key, value)) = merge.next_entry()? {
        let verdict = gc.verdict(&key, value.is_none());
        keeper.admit(key, &value, verdict, &mut add)?;
    }
    keeper.finish(&mut add)
}

/// An erased object tombstone held back until the merge shows whether it is
/// its type's highest object id in the output.
struct Pending {
    type_id: u64,
    object_id: u64,
    internal_key: Bytes,
}

/// Decides which erased object tombstones a merge keeps. Entries arrive in
/// internal-key order, and object keys (`o:<type_id>:<object_id>`, fixed
/// length, big-endian) sort by type, then id, so the last object entry of a
/// type is its highest id.
#[derive(Default)]
pub(in crate::lsm) struct HighWaterKeeper {
    pending: Option<Pending>,
}

impl HighWaterKeeper {
    /// Take the next merged entry with `gc`'s verdict, writing to `add`
    /// whatever is now settled, in key order.
    pub(in crate::lsm) fn admit(
        &mut self,
        internal_key: Bytes,
        value: &MemValue,
        verdict: Verdict,
        add: &mut impl FnMut(&[u8], &MemValue) -> Result<()>,
    ) -> Result<()> {
        let ids = internal_key
            .len()
            .checked_sub(8)
            .and_then(|n| object_key_ids(&internal_key[..n]));
        match verdict {
            Verdict::Drop => Ok(()),
            Verdict::DropErased => {
                let Some((type_id, object_id)) = ids else {
                    return Ok(());
                };
                // A held tombstone of another (lower) type is that type's
                // highest: nothing of it can follow. One of the same type is
                // superseded by this higher id.
                if self.pending.as_ref().is_some_and(|p| p.type_id != type_id) {
                    self.release(add)?;
                }
                self.pending = Some(Pending {
                    type_id,
                    object_id,
                    internal_key,
                });
                Ok(())
            }
            Verdict::Keep => {
                if let Some(p) = &self.pending {
                    match ids {
                        // A higher id of the same type stays: it carries the
                        // high-water, and the held tombstone can go.
                        Some((t, id)) if t == p.type_id && id > p.object_id => self.pending = None,
                        // Anything else sorts after the held tombstone, which
                        // must be written first to keep the output in order.
                        _ => self.release(add)?,
                    }
                }
                add(&internal_key, value)
            }
        }
    }

    /// Write the tombstone still held, at the end of the merge.
    pub(in crate::lsm) fn finish(&mut self, add: &mut impl FnMut(&[u8], &MemValue) -> Result<()>) -> Result<()> {
        self.release(add)
    }

    fn release(&mut self, add: &mut impl FnMut(&[u8], &MemValue) -> Result<()>) -> Result<()> {
        match self.pending.take() {
            Some(p) => add(&p.internal_key, &None),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::{InternalKey, KeyBuilder};

    fn ik(user_key: &[u8], version: u64) -> Bytes {
        Bytes::copy_from_slice(InternalKey::new(user_key, version).as_bytes())
    }

    /// Run `entries` (in merge order) through a bottommost GC with no active
    /// reader and the keeper; returns the user keys written and whether each
    /// is a tombstone.
    fn run(entries: &[(Bytes, MemValue)]) -> Vec<(Vec<u8>, bool)> {
        let mut gc = VersionGc::new(u64::MAX, true);
        let mut keeper = HighWaterKeeper::default();
        let mut out = Vec::new();
        let mut add = |k: &[u8], v: &MemValue| -> Result<()> {
            out.push((k[..k.len() - 8].to_vec(), v.is_none()));
            Ok(())
        };
        for (key, value) in entries {
            let verdict = gc.verdict(key, value.is_none());
            keeper.admit(key.clone(), value, verdict, &mut add).unwrap();
        }
        keeper.finish(&mut add).unwrap();
        out
    }

    fn put(user_key: &[u8], version: u64) -> (Bytes, MemValue) {
        (ik(user_key, version), Some(Bytes::from_static(b"v")))
    }

    fn del(user_key: &[u8], version: u64) -> (Bytes, MemValue) {
        (ik(user_key, version), None)
    }

    #[test]
    fn keeps_only_each_types_highest_erased_object_tombstone() {
        let out = run(&[
            del(&KeyBuilder::object(1, 4), 9),
            put(&KeyBuilder::object(1, 4), 2),
            put(&KeyBuilder::object(1, 5), 3),
            del(&KeyBuilder::object(1, 6), 7),
            del(&KeyBuilder::object(1, 8), 8),
            put(&KeyBuilder::object(1, 8), 1),
            del(&KeyBuilder::object(2, 3), 5),
            put(&KeyBuilder::object(3, 1), 6),
            del(&KeyBuilder::reverse_edge(1, 2, 3), 4),
        ]);
        assert_eq!(
            out,
            vec![
                // 1:4 and 1:6 go (1:5 and 1:8 sit above them); 1:8 is type 1's
                // highest, so its tombstone stays, without the older put.
                (KeyBuilder::object(1, 5).to_vec(), false),
                (KeyBuilder::object(1, 8).to_vec(), true),
                // Type 2's only id is deleted: kept.
                (KeyBuilder::object(2, 3).to_vec(), true),
                (KeyBuilder::object(3, 1).to_vec(), false),
                // A non-object tombstone is erased as before.
            ]
        );
    }

    #[test]
    fn a_live_higher_id_releases_the_held_tombstone() {
        let out = run(&[del(&KeyBuilder::object(1, 2), 3), put(&KeyBuilder::object(1, 9), 1)]);
        assert_eq!(out, vec![(KeyBuilder::object(1, 9).to_vec(), false)]);
    }

    #[test]
    fn a_held_tombstone_is_written_before_later_keys() {
        let out = run(&[
            del(&KeyBuilder::object(1, 2), 3),
            put(&KeyBuilder::reverse_edge(1, 2, 3), 1),
        ]);
        assert_eq!(
            out,
            vec![
                (KeyBuilder::object(1, 2).to_vec(), true),
                (KeyBuilder::reverse_edge(1, 2, 3).to_vec(), false),
            ]
        );
    }

    #[test]
    fn non_bottommost_merges_are_unchanged() {
        // Not bottommost: every floor tombstone is kept by the GC itself.
        let mut gc = VersionGc::new(u64::MAX, false);
        let entry = del(&KeyBuilder::object(1, 2), 3);
        assert_eq!(gc.verdict(&entry.0, true), Verdict::Keep);
    }
}
