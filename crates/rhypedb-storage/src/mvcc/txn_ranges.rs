//! A transaction's range deletes: how they combine with its own writes and
//! with what its finished statements see.

use std::collections::BTreeSet;
use std::ops::Bound;
use std::sync::Arc;

use bytes::Bytes;

use super::Transaction;
use crate::idsum::object_key_ids;
use crate::range_delete::RangeUnion;

/// Exists from a transaction's first range delete.
#[derive(Default)]
pub(super) struct TxnRanges {
    /// Every range deleted: what the commit applies and checks.
    all: RangeUnion,
    /// The ones since the last `end_statement`, which its reads don't see yet.
    unfinished: RangeUnion,
    /// The ones its reads see. Shared with the range scans that started while
    /// it was so.
    finished: Arc<RangeUnion>,
    /// The keys of the buffered writes, in order, to find those in a range.
    keys: BTreeSet<Bytes>,
}

impl TxnRanges {
    pub(super) fn note_key(&mut self, key: &Bytes) {
        self.keys.insert(key.clone());
    }

    /// Finish the current statement's ranges and return them.
    pub(super) fn finish_statement(&mut self) -> RangeUnion {
        let ranges = std::mem::take(&mut self.unfinished);
        if !ranges.is_empty() {
            let finished = Arc::make_mut(&mut self.finished);
            for (from, to) in ranges.iter() {
                finished.insert(from.clone(), to.clone());
            }
        }
        ranges
    }
}

impl Transaction {
    /// Buffer the deletion of every key in `[from, to)`, including keys this
    /// transaction has written so far; a later write in the range survives. An
    /// empty or inverted range does nothing.
    ///
    /// Of the object keys it takes back, the one with the highest id stays, as
    /// a deletion: the transaction may have given that id out, and the store
    /// must remember it to never use it again (see
    /// [`LsmCore::object_id_census`](crate::lsm::LsmCore::object_id_census)).
    ///
    /// Use [`LsmCore::delete_range`](crate::lsm::LsmCore::delete_range), which
    /// also starts the conflict tracking range deletes need. Recorded here
    /// directly, the first one in a process fails its commit with
    /// `WriteConflict` if anything was committed after its snapshot.
    pub fn record_delete_range(&mut self, from: Bytes, to: Bytes) {
        if from >= to {
            return;
        }
        let writes = &self.writes;
        let ranges = self.ranges.get_or_insert_with(|| {
            let keys = writes.iter().map(|(k, _)| k.clone()).collect();
            Box::new(TxnRanges { keys, ..TxnRanges::default() })
        });
        ranges.all.insert(from.clone(), to.clone());
        ranges.unfinished.insert(from.clone(), to.clone());

        let within = (Bound::Included(from.as_ref()), Bound::Excluded(to.as_ref()));
        let removed: Vec<Bytes> = ranges.keys.range::<[u8], _>(within).cloned().collect();
        let highest_object = removed
            .iter()
            .filter_map(|key| object_key_ids(key).map(|(_, id)| (id, key)))
            .max()
            .map(|(_, key)| key);
        for key in &removed {
            self.unchecked.remove(key);
            if Some(key) == highest_object {
                self.writes[self.index[key]].1 = None;
                continue;
            }
            ranges.keys.remove(key);
            let i = self.index.remove(key).expect("a buffered key is indexed");
            self.writes.swap_remove(i);
            if let Some((moved, _)) = self.writes.get(i) {
                *self.index.get_mut(moved).expect("a buffered key is indexed") = i;
            }
        }
    }

    /// Every range this transaction deletes; `None` when there is none.
    pub(crate) fn ranges(&self) -> Option<&RangeUnion> {
        self.ranges.as_ref().map(|r| &r.all)
    }

    /// The ranges its finished statements deleted, which its own reads must hide
    /// in the snapshot (see [`end_statement`](Self::end_statement)).
    pub(crate) fn finished_ranges(&self) -> Option<&Arc<RangeUnion>> {
        self.ranges.as_ref().map(|r| &r.finished).filter(|f| !f.is_empty())
    }
}
