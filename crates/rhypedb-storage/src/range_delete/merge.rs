//! [`MergedRanges`]: what a compaction does with its inputs' range tombstones.

use std::sync::Arc;

use super::{CoverCursor, RangeTombstone, ReadCover, TombstoneSet};

/// The plan for one merge, made before it reads an entry (an SST's version and
/// tombstones are fixed when its writer is created).
pub(crate) struct MergedRanges {
    /// The tombstones every reader, now and later, sees.
    settled: Option<ReadCover>,
    /// The tombstones the output must carry.
    pub(crate) kept: Vec<RangeTombstone>,
}

impl MergedRanges {
    /// `horizon`: no read, now or later, is at an older version. `drop_through`: a
    /// tombstone at or below this version (and the horizon) hides nothing
    /// outside the merge; 0 when the run has older sources.
    pub(crate) fn plan(
        inputs: Vec<Arc<TombstoneSet>>,
        horizon: u64,
        drop_through: u64,
    ) -> Self {
        // Those a reader may still be too old for stay as they are. (One can be
        // in two inputs: a merge whose inputs survived it.)
        let mut kept: Vec<RangeTombstone> = inputs
            .iter()
            .flat_map(|s| s.tombstones())
            .filter(|t| t.version > horizon)
            .cloned()
            .collect();
        kept.sort_by(|a, b| (a.version, &a.from, &a.to).cmp(&(b.version, &b.from, &b.to)));
        kept.dedup();

        // Of the rest only the newest at each key matters: one piece per run of
        // neighbouring intervals with the same newest version.
        let settled = ReadCover::new(horizon, inputs);
        if let Some(cover) = &settled {
            let mut cursor = cover.cursor();
            let mut piece: Option<RangeTombstone> = None;
            for pair in cover.bounds().windows(2) {
                let (from, to) = (pair[0], pair[1]);
                let version = cursor
                    .newest(from)
                    .map(|t| t.version)
                    .filter(|&v| v > drop_through);
                match (&mut piece, version) {
                    (Some(p), Some(v)) if p.version == v && p.to == *from => p.to = to.clone(),
                    (_, v) => {
                        let next = v.map(|version| RangeTombstone {
                            from: from.clone(),
                            to: to.clone(),
                            version,
                        });
                        kept.extend(std::mem::replace(&mut piece, next));
                    }
                }
            }
            kept.extend(piece);
        }
        Self { settled, kept }
    }

    /// Finds the entries to drop: those a settled tombstone hides.
    pub(crate) fn dropped(&self) -> Option<CoverCursor<'_>> {
        self.settled.as_ref().map(ReadCover::cursor)
    }
}
