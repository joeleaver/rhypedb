//! The read paths: point lookups, prefix scans and counts, each over one
//! consistent view of the tree's sources (see [`super::levels`]).

use bytes::Bytes;

use crate::Result;
use crate::mvcc::Transaction;
use crate::range_delete::ReadAt;
use crate::snapshot::ReadSnapshot;
use crate::sst::{FilteredScan, SstReader};

use super::LsmCore;
use super::merge::{Run, merge_layers_newest_wins};

impl LsmCore {
    /// Begin a new transaction.
    pub fn begin_txn(&self) -> Transaction {
        self.txn_manager.begin()
    }

    /// Hand this process's mapping of every SST's pages back to the kernel
    /// (`MADV_DONTNEED` on the read-only file mappings; a no-op off unix).
    /// Nothing is lost: the files are unchanged and later reads fault the
    /// pages back in — from the page cache, usually, so it costs little. Use
    /// after a large one-off read (an import, a maintenance pass, an
    /// application's startup loads) so the pages it touched stop counting
    /// toward the process's resident set, which is what system monitors show.
    /// Steady-state reads re-establish only what they keep using.
    pub fn release_file_pages(&self) {
        for sst in self.levels().ssts.iter() {
            sst.release_all_pages();
        }
    }

    /// Every live object id per type id, as of the current snapshot, built
    /// from each source's object-id summary (memtables, then SSTs newest
    /// first) without reading object values. Equivalent to scanning the whole
    /// object keyspace and keeping the live keys: per id the newest source
    /// mentioning it decides, the same precedence the read path's merge
    /// applies across sources. SSTs written before summaries existed are
    /// walked (their object keyspace only), as a full scan would have, and so
    /// are SSTs holding object keys that a range delete may have hidden.
    ///
    /// Meant for open, before concurrent writers start. Every source is read
    /// from one consistent view, so a concurrent flush or compaction cannot
    /// make it miss an entry; writes committed after it starts may or may not
    /// be reflected.
    pub fn live_object_ids(
        &self,
    ) -> Result<std::collections::BTreeMap<u64, roaring::RoaringTreemap>> {
        Ok(self.object_id_census()?.live)
    }

    /// [`live_object_ids`](Self::live_object_ids), plus the object-id
    /// high-water: the highest object id any source mentions, put or
    /// tombstone, of any type, hidden by a range delete or not, read from
    /// the same view in the same pass.
    ///
    /// A deleted object's id stays in the high-water while its tombstone is
    /// stored, and a range-deleted one's while its rows are. WAL replay
    /// restores a memtable's entries, and compaction, the only path that drops
    /// any, keeps a tombstone of each type's highest object id (see
    /// `compaction::high_water`). A range delete that takes its own
    /// transaction's writes back leaves a tombstone of the highest id. So the
    /// high-water is never below any object id this store committed, and an
    /// id allocator seeded past it never hands out an id used before, even
    /// one whose object was deleted.
    pub fn object_id_census(&self) -> Result<crate::idsum::ObjectIdCensus> {
        let snapshot = self.read_snapshot();
        let version = snapshot.version();
        let mut merge = crate::idsum::LiveIdMerge::default();
        let view = self.read_view();
        let cover = view.read_cover(version);
        let at = ReadAt::new(version, cover.as_ref());
        merge.apply(&view.active.object_id_summary(at));
        for mt in view.immutables.iter().rev() {
            merge.apply(&mt.object_id_summary(at));
        }
        for sst in view.ssts.iter().rev() {
            let (summary, highest) = sst.object_id_summary_under(version, cover.as_ref())?;
            merge.apply(&summary);
            merge.count_id(highest);
        }
        Ok(merge.finish_census())
    }

    /// Take a snapshot of the latest committed state for a read-only
    /// operation, to pass to [`get_at`](Self::get_at),
    /// [`scan_prefix_at`](Self::scan_prefix_at) and the other `*_at` reads.
    /// Reads at one snapshot agree with each other.
    ///
    /// The snapshot is registered while it exists, so compaction keeps every
    /// version it can see, however long the reads take. Drop it once they are
    /// done (see [`ReadSnapshot`]). Cheap: it takes no lock, and never makes a
    /// writer wait or conflict.
    ///
    /// Use this for reads only. A write that depends on what it read needs a
    /// transaction, whose commit detects conflicting writes.
    #[inline]
    pub fn read_snapshot(&self) -> ReadSnapshot {
        self.txn_manager.read_snapshot()
    }

    /// Read a user key at the transaction's snapshot version, through the
    /// writes of the transaction's finished statements (see
    /// [`Transaction::end_statement`]).
    ///
    /// Search order: the transaction's finished statements → active memtable →
    /// immutable memtables → SST files (newest first).
    pub fn get(&self, txn: &Transaction, user_key: &[u8]) -> Result<Option<Bytes>> {
        if let Some(own) = txn.statement_write(user_key) {
            return Ok(own.cloned());
        }
        self.get_at(txn.snapshot(), user_key)
    }

    /// Read a user key at `snapshot`, without requiring a `Transaction`.
    pub fn get_at(&self, snapshot: &ReadSnapshot, user_key: &[u8]) -> Result<Option<Bytes>> {
        let version = snapshot.version();
        // The first source holding the key decides; a tombstone (`None`)
        // decides too, as an absent key. A source whose entry a range delete
        // hides holds nothing, and what older sources hold is hidden with it.
        let view = self.read_view();
        let cover = view.read_cover(version);
        let mut cover = ReadAt::new(version, cover.as_ref()).cursor();

        // 1. Active memtable.
        if let Some(val) = view.active.get_under(user_key, version, &mut cover) {
            return Ok(val);
        }

        // 2. Immutable memtables (newest first).
        for mt in view.immutables.iter().rev() {
            if let Some(val) = mt.get_under(user_key, version, &mut cover) {
                return Ok(val);
            }
        }

        // 3. SST files (newest first).
        for sst in view.ssts.iter().rev() {
            if let Some(val) = sst.get_under(user_key, version, &mut cover)? {
                return Ok(val);
            }
        }

        Ok(None)
    }

    /// Batch point lookup at `snapshot`.
    ///
    /// Sorts the input keys once, then walks each layer (active memtable →
    /// immutables newest-first → SSTs newest-first) with its batched primitive:
    /// `MemTable::multi_get` / `SstReader::multi_get_versioned`. The SST path
    /// is the meaningful win — sorted-batch + threshold-gallop turns N
    /// independent sparse-index seeks into ~one block-read per ~6 dense
    /// lookups. After each layer, needles that resolved (hit OR tombstone) are
    /// pruned so older layers don't redo their work.
    ///
    /// Returns a `Vec<Option<Bytes>>` in the same order as `user_keys`. `None`
    /// entries are misses (or tombstones — same observable result to callers).
    pub fn multi_get_at(&self, snapshot: &ReadSnapshot, user_keys: &[&[u8]]) -> Result<Vec<Option<Bytes>>> {
        let version = snapshot.version();
        let n = user_keys.len();
        let mut out: Vec<Option<Bytes>> = vec![None; n];
        if n == 0 {
            return Ok(out);
        }

        // Sort by user-key bytes, remembering original index for reordering.
        let mut remaining: Vec<(usize, &[u8])> = user_keys.iter().copied().enumerate().collect();
        remaining.sort_unstable_by(|a, b| a.1.cmp(b.1));

        // One consistent view of every source, taken once.
        let view = self.read_view();
        let cover = view.read_cover(version);
        let at = ReadAt::new(version, cover.as_ref());

        // Layer probe helper: takes a per-key lookup closure that returns
        // `Option<MemValue>` (None=miss, Some(_) = hit-or-tombstone). Records
        // hits/tombstones in `out` and prunes them from `remaining`.
        macro_rules! probe_layer {
            ($lookup:expr) => {{
                let lookup = $lookup;
                let keys: Vec<&[u8]> = remaining.iter().map(|(_, k)| *k).collect();
                let vals: Vec<Option<crate::memtable::MemValue>> = lookup(&keys)?;
                let mut next = Vec::with_capacity(remaining.len());
                for ((orig_idx, key), val) in remaining.into_iter().zip(vals.into_iter()) {
                    match val {
                        // Hit (put) or tombstone: stop looking; tombstones
                        // surface as `None` in the final output, matching the
                        // single-key `get_at` semantics.
                        Some(memval) => out[orig_idx] = memval,
                        None => next.push((orig_idx, key)),
                    }
                }
                remaining = next;
            }};
        }

        probe_layer!(|keys: &[&[u8]]| -> Result<_> { Ok(view.active.multi_get(keys, at)) });

        for mt in view.immutables.iter().rev() {
            if remaining.is_empty() {
                break;
            }
            probe_layer!(|keys: &[&[u8]]| -> Result<_> { Ok(mt.multi_get(keys, at)) });
        }

        for sst in view.ssts.iter().rev() {
            if remaining.is_empty() {
                break;
            }
            // Range prune: skip SSTs whose span of internal keys can't hold
            // an entry of any needle. For 20 SSTs created by sequential
            // memtable flushes, most have non-overlapping ranges — pruning
            // cuts ~90% of per-needle bloom calls on a typical traversal.
            let keys: Vec<&[u8]> = remaining.iter().map(|(_, k)| *k).collect();
            if !sst.range_overlaps_sorted(&keys) {
                continue;
            }
            let vals = sst.multi_get_versioned(&keys, at)?;
            let mut next = Vec::with_capacity(remaining.len());
            for ((orig_idx, key), val) in remaining.into_iter().zip(vals) {
                match val {
                    Some(memval) => out[orig_idx] = memval,
                    None => next.push((orig_idx, key)),
                }
            }
            remaining = next;
        }

        Ok(out)
    }

    /// Scan for all keys with the given prefix, visible at the transaction's
    /// snapshot, with the writes of its finished statements layered on top
    /// (see [`Transaction::end_statement`]). Returns `(user_key, value)` pairs
    /// in key order. Tombstones are excluded from results.
    pub fn scan_prefix(&self, txn: &Transaction, prefix: &[u8]) -> Result<Vec<(Bytes, Bytes)>> {
        let own = txn.statement_writes_with_prefix(prefix);
        let deleted = txn.finished_ranges();
        if own.is_empty() && deleted.is_none() {
            return self.scan_prefix_at(txn.snapshot(), prefix);
        }
        // Its range deletes hide what the snapshot holds, never its own writes:
        // those still buffered came later.
        let mut layers = match deleted {
            Some(deleted) if deleted.contains_prefix(prefix) => Vec::new(),
            _ => self.scan_prefix_layers(txn.snapshot().version(), prefix)?,
        };
        if let Some(deleted) = deleted {
            for run in &mut layers {
                run.retain(|(key, _)| !deleted.contains(key));
            }
        }
        layers.push(own);
        Ok(merge_layers_newest_wins(layers))
    }

    /// Batched prefix scan: sorts the input prefixes once, then walks each
    /// layer with its batched primitive (`MemTable::multi_scan_prefix` /
    /// `SstReader::multi_scan_prefix_versioned`). The SST primitive is the
    /// payoff — one cursor sweep with threshold gallop turns N independent
    /// sparse-index seeks per SST into ~one block-read per ~6 dense prefixes,
    /// the same shape that landed for point lookups.
    ///
    /// Layer-merge: SSTs oldest-first → immutable memtables oldest-first →
    /// active memtable last. Per-prefix accumulator keeps the newest entry
    /// per user_key; tombstones surface as `None` in the accumulator and
    /// drop in the final filter. Input order restored at the end.
    ///
    /// Replaces the prior v1 implementation that only amortized RwLock
    /// acquisitions across the batch.
    pub fn multi_scan_prefix_at(
        &self,
        snapshot: &ReadSnapshot,
        prefixes: &[&[u8]],
    ) -> Result<Vec<Vec<(Bytes, Bytes)>>> {
        let version = snapshot.version();
        let n = prefixes.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        // Sort prefixes by bytes, remember original index for output reordering.
        let mut indexed: Vec<(usize, &[u8])> = prefixes.iter().copied().enumerate().collect();
        indexed.sort_unstable_by(|a, b| a.1.cmp(b.1));
        let sorted_prefixes: Vec<&[u8]> = indexed.iter().map(|(_, p)| *p).collect();

        // Per-sorted-prefix sorted runs, one per source, oldest first; merged
        // newest-wins at the end (output in user-key order, matching
        // `scan_prefix_at`).
        let mut layers: Vec<Vec<Run>> = (0..n).map(|_| Vec::new()).collect();

        let view = self.read_view();
        let cover = view.read_cover(version);
        let at = ReadAt::new(version, cover.as_ref());

        // SSTs (oldest first). Newer entries overwrite older ones in the
        // per-prefix accumulator. Range-prune SSTs that can't possibly match
        // any prefix in the batch — same insight as `multi_get_at`, but the
        // overlap predicate has to account for prefix-of-first-key cases.
        for sst in view.ssts.iter() {
            if !sst.prefix_range_overlaps_sorted(&sorted_prefixes) {
                continue;
            }
            let layer = sst.multi_scan_prefix_versioned(&sorted_prefixes, at)?;
            for (sp_idx, entries) in layer.into_iter().enumerate() {
                if !entries.is_empty() {
                    layers[sp_idx].push(entries);
                }
            }
        }

        // Immutable memtables (oldest first).
        for mt in view.immutables.iter() {
            let layer = mt.multi_scan_prefix(&sorted_prefixes, at);
            for (sp_idx, entries) in layer.into_iter().enumerate() {
                if !entries.is_empty() {
                    layers[sp_idx].push(entries);
                }
            }
        }

        // Active memtable (newest).
        let layer = view.active.multi_scan_prefix(&sorted_prefixes, at);
        for (sp_idx, entries) in layer.into_iter().enumerate() {
            if !entries.is_empty() {
                layers[sp_idx].push(entries);
            }
        }

        // Merge, drop tombstones and restore input order.
        let mut out: Vec<Vec<(Bytes, Bytes)>> = (0..n).map(|_| Vec::new()).collect();
        for (sp_idx, (orig_idx, _)) in indexed.iter().enumerate() {
            out[*orig_idx] = merge_layers_newest_wins(std::mem::take(&mut layers[sp_idx]));
        }
        Ok(out)
    }

    /// Filtered prefix scan: walks the same prefix as `scan_prefix_at` but
    /// passes a `FieldPredicate` to each SST so blocks whose zone bounds
    /// rule out a match can be skipped wholesale (no entry decode).
    ///
    /// **Caller still re-evaluates the predicate** on the returned entries —
    /// zone maps are a coarse-grained pre-filter, not an exact one. For the
    /// 100 K filter-scan bench, the typical pattern is "this block's max year
    /// is 1985, predicate wants year > 2010 — skip 16 entries with one compare."
    /// Every row returned is its key's newest visible version, so that
    /// re-check decides on current data.
    ///
    /// Memtables don't have zone maps, so the active + immutable layers fall
    /// back to the full `scan_prefix` path. The win comes entirely from the
    /// SST layer where most data lives at scale.
    pub fn scan_prefix_filtered_at(
        &self,
        snapshot: &ReadSnapshot,
        prefix: &[u8],
        predicate: &crate::zone::FieldPredicate,
    ) -> Result<Vec<(Bytes, Bytes)>> {
        let version = snapshot.version();
        let view = self.read_view();
        let cover = view.read_cover(version);
        let at = ReadAt::new(version, cover.as_ref());
        let mut layers: Vec<Run> = Vec::with_capacity(view.ssts.len() + view.immutables.len() + 1);

        // SSTs first (oldest), each settled against the keys the older ones
        // leave live before it joins them. Those keys are only needed up to
        // the newest file that skipped a block.
        let mut scans = Vec::with_capacity(view.ssts.len());
        for sst in view.ssts.iter() {
            scans.push(sst.scan_prefix_filtered(prefix, at, predicate)?);
        }
        let settle_until = scans.iter().rposition(|scan| !scan.skipped.is_empty()).unwrap_or(0);
        let mut live: Vec<Bytes> = Vec::new();
        for (i, (sst, FilteredScan { rows, skipped })) in view.ssts.iter().zip(scans).enumerate() {
            let rows = settle_skipped_blocks(sst, rows, &skipped, &live, at)?;
            if i < settle_until {
                live = overlay_live(live, &rows);
            }
            layers.push(rows);
        }

        // Immutable memtables (oldest first). No zone map — full scan_prefix.
        for mt in view.immutables.iter() {
            layers.push(mt.scan_prefix(prefix, at));
        }

        // Active memtable (newest).
        layers.push(view.active.scan_prefix(prefix, at));

        Ok(merge_layers_newest_wins(layers))
    }

    /// Scan for all keys with the given prefix, visible at `snapshot`,
    /// without requiring a `Transaction`.
    pub fn scan_prefix_at(&self, snapshot: &ReadSnapshot, prefix: &[u8]) -> Result<Vec<(Bytes, Bytes)>> {
        Ok(merge_layers_newest_wins(self.scan_prefix_layers(snapshot.version(), prefix)?))
    }

    /// The runs a prefix scan at `version` merges: one sorted run per source,
    /// oldest first (SSTs, then immutable memtables, then the active
    /// memtable), tombstones still in, rows a range delete hides left out.
    fn scan_prefix_layers(&self, version: u64, prefix: &[u8]) -> Result<Vec<Run>> {
        let view = self.read_view();
        let cover = view.read_cover(version);
        let at = ReadAt::new(version, cover.as_ref());
        let mut layers: Vec<Run> = Vec::new();
        for sst in view.ssts.iter() {
            layers.push(sst.scan_prefix(prefix, at)?);
        }
        for mt in view.immutables.iter() {
            layers.push(mt.scan_prefix(prefix, at));
        }
        layers.push(view.active.scan_prefix(prefix, at));
        Ok(layers)
    }

    /// Count live user keys under `prefix` at `snapshot` — tombstone-correct across
    /// SSTs + memtables, WITHOUT retaining value payloads: each source's values
    /// are reduced to a liveness marker as soon as that source is read, so an
    /// LZ4 SST's decompressed blocks are released before the next source (the
    /// query governor counts a type this way precisely to avoid materializing
    /// it). O(n) in the keys under the prefix; intended for the
    /// infrequently-polled metering counters, not a hot path.
    pub fn count_prefix_at(&self, snapshot: &ReadSnapshot, prefix: &[u8]) -> Result<u64> {
        let version = snapshot.version();
        let live = Bytes::new();
        let marker = |run: Run| -> Run {
            run.into_iter()
                .map(|(k, v)| (k, v.map(|_| live.clone())))
                .collect()
        };
        let view = self.read_view();
        let cover = view.read_cover(version);
        let at = ReadAt::new(version, cover.as_ref());
        let mut layers: Vec<Run> = Vec::new();
        for sst in view.ssts.iter() {
            layers.push(marker(sst.scan_prefix(prefix, at)?));
        }
        for mt in view.immutables.iter() {
            layers.push(marker(mt.scan_prefix(prefix, at)));
        }
        layers.push(marker(view.active.scan_prefix(prefix, at)));
        Ok(merge_layers_newest_wins(layers).len() as u64)
    }
}

/// Complete a filtered scan's run for one SST: add a tombstone for each key an
/// older source would supply but one of its `skipped` blocks decides.
///
/// A skipped block holds no row that matches the predicate, yet it may hold a
/// key's newest version: an update that no longer matches, or a tombstone. The
/// key is then this file's to decide, as no match, and the merge must not
/// fall through to an older source's version (GH #144). Only keys the older
/// runs leave live, in skipped blocks, are looked up, in one batch, so a
/// skipped block that no older row overlaps is never read.
///
/// `older_live` are the keys the older SSTs' runs leave live, sorted (see
/// [`overlay_live`]). The result is sorted by user key and still holds at
/// most one entry per key.
fn settle_skipped_blocks(
    sst: &SstReader,
    mut rows: Run,
    skipped: &[usize],
    older_live: &[Bytes],
    at: ReadAt<'_>,
) -> Result<Run> {
    if !rows.is_sorted_by(|a, b| a.0 < b.0) {
        rows.sort_by(|a, b| a.0.cmp(&b.0));
    }
    if skipped.is_empty() || older_live.is_empty() {
        return Ok(rows);
    }
    // The scan already answered for the keys it read.
    let mut read = rows.iter().map(|(key, _)| key).peekable();
    let unread: Vec<&Bytes> = older_live
        .iter()
        .filter(|key| {
            while read.next_if(|row| row < key).is_some() {}
            read.peek() != Some(key)
        })
        .collect();
    let keys = sst.in_skipped_blocks(&unread, skipped);
    if keys.is_empty() {
        return Ok(rows);
    }

    // A key this file holds a visible version of, but didn't return, has its
    // newest one in a skipped block: no match. It is a tombstone here. One a
    // range tombstone hides isn't found, as the scan left it out too; an older
    // source's version of it is hidden as well.
    let needles: Vec<&[u8]> = keys.iter().map(|key| key.as_ref()).collect();
    let found = sst.multi_get_versioned(&needles, at)?;
    let decided: Run = keys
        .into_iter()
        .zip(found)
        .filter(|(_, value)| value.is_some())
        .map(|(key, _)| (key.clone(), None))
        .collect();
    Ok(merge_disjoint(rows, decided))
}

/// The keys left live once a newer run, sorted by user key, lies over the
/// sorted keys `live`: the run's rows replace those of the same key, and its
/// tombstones drop them.
fn overlay_live(live: Vec<Bytes>, newer: &Run) -> Vec<Bytes> {
    let mut out = Vec::with_capacity(live.len() + newer.len());
    let mut live = live.into_iter().peekable();
    for (key, value) in newer {
        while let Some(older) = live.next_if(|older| older < key) {
            out.push(older);
        }
        live.next_if(|older| older == key);
        if value.is_some() {
            out.push(key.clone());
        }
    }
    out.extend(live);
    out
}

/// Merge two runs sorted by user key that share no key.
fn merge_disjoint(a: Run, b: Run) -> Run {
    if b.is_empty() {
        return a;
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut a, mut b) = (a.into_iter().peekable(), b.into_iter().peekable());
    while let (Some(x), Some(y)) = (a.peek(), b.peek()) {
        let next = if x.0 < y.0 { a.next() } else { b.next() };
        out.extend(next);
    }
    out.extend(a);
    out.extend(b);
    out
}
