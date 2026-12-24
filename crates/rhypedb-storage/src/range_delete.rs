//! Transactional range deletes: one record deletes every key in `[from, to)`.
//!
//! [`LsmCore::delete_range`](crate::lsm::LsmCore::delete_range) buffers a range
//! in a transaction; its commit writes a *range tombstone* `(from, to,
//! version)` instead of one tombstone per key, so neither the delete nor its
//! commit costs more when the range holds more rows.
//!
//! # The rule
//!
//! A range tombstone at version `r` hides an entry of user key `k` at version
//! `v` from a reader at snapshot `S` when `from <= k < to` and `v < r <= S`.
//! Keys are compared as USER keys. A read's *cover* of `k` is the highest `r <=
//! S` over every range tombstone holding `k`, in EVERY source of its view; an
//! entry is hidden when its version is below the cover.
//!
//! The rule uses versions only, never which source a tombstone or an entry came
//! from. So it needs no argument about source order, about the same row being
//! present twice (a WAL replayed over an SST that already holds its rows), or
//! about which files a lookup was able to skip: bloom filters, key ranges, zone
//! maps and block pruning only ever decide which POINT entries are read. The
//! range tombstones of every source are in memory and always consulted.
//!
//! `v < r` is strict, so a put in the same transaction as the delete, which
//! shares its version, is not hidden by it. That is right for a put made after
//! the delete; one made before it is taken out of the transaction's buffer when
//! the range is recorded.
//!
//! # In a transaction
//!
//! What callers may rely on (jkbase's mail store does), in every mix of puts,
//! deletes and overlapping range deletes, and after a flush, a compaction and a
//! reopen:
//! 1. writes the transaction buffered in the range BEFORE the range delete are
//!    deleted too, whether or not `end_statement` ran in between;
//! 2. writes it makes in the range AFTER the range delete survive the commit;
//! 3. after `end_statement`, its own reads see the range as missing, and a later
//!    write in the range shows after the next `end_statement`.
//!
//! `record_delete_range` removes the buffered writes the range holds (all but
//! the highest object id's, which becomes a deletion: see "Object ids") and adds
//! the range to the transaction's set of ranges. All its ranges commit at one
//! version, so the set is kept as a union of disjoint ranges ([`RangeUnion`]).
//! Removing needs the buffered keys in order: an ordered set of them is built
//! at the transaction's first range delete and kept up from then on, so each
//! buffered write is removed at most once and a transaction without range
//! deletes pays nothing.
//!
//! `end_statement` applies the statement's ranges to the writes of finished
//! statements, then adds the statement's surviving writes, then adds its ranges
//! to the finished statements' union. Within a statement that order is exact:
//! a write the range should remove is no longer in the buffer. A read through
//! the transaction takes, for each key, a finished statement's write if there is
//! one; else nothing, if a finished statement's range holds the key; else the
//! snapshot.
//!
//! # Reads
//!
//! Each source exposes its range tombstones as immutable [`TombstoneSet`]s. A
//! set answers "the newest tombstone at or below `S` that holds `k`" in
//! `O(log² n)`, with `O(n log n)` memory however the ranges overlap: a segment
//! tree over the sorted bounds, each node listing its tombstones by version. (A
//! list of disjoint fragments, each with its versions, is quadratic for nested
//! ranges.)
//!
//! An SST has at most one set, decoded when it is opened. A memtable has a short
//! list of them, merged in doubling sizes as tombstones arrive ([`TombstoneLog`]),
//! so `n` inserts cost `O(n log² n)` in total and a reader sees at most `log n`
//! sets. Appends happen only under the commit lock, before the version is
//! published, so a reader that takes its snapshot and then its view finds every
//! tombstone its snapshot includes.
//!
//! A view keeps the non-empty sets of its SSTs and frozen memtables in one list,
//! built when the view is published. A read in a store with no range tombstones
//! therefore pays one empty-list test and one atomic load of the active
//! memtable's count, once per call and not per source or per row.
//!
//! With tombstones present, a [`ReadCover`] collects the sets once per call.
//! - **Point reads** (`get`, `get_at`, `multi_get_at`) compare the version of
//!   the entry found with the cover. A source whose highest ENTRY version is
//!   below the cover is not searched at all: whatever it holds for the key is
//!   hidden. (An SST records that version apart from the highest version it
//!   holds, which counts its tombstones: a file holding rows and the delete that
//!   hides them could otherwise never be skipped.)
//! - **Scans** check each key's newest visible entry as the source yields it,
//!   through a cursor that remembers the cover between two neighbouring bounds,
//!   so a row costs a comparison or two. A hidden entry leaves its source as a
//!   deleted key, exactly as a point tombstone does, or not at all. Both are
//!   sound under the newest-source-wins merge, because any older entry of that
//!   key has a lower version and is hidden by the same tombstone in its own
//!   source.
//! - **Whole sources are skipped** when one tombstone above the source's highest
//!   entry version holds every key that can start with the scanned prefix (never
//!   for an empty or all-`FF` prefix, which no exclusive bound can enclose).
//! - **Bounded scans** (`scan_chunk_raw` and what is built on it) also seek past
//!   a covered run: in a source whose highest entry version is below the cover,
//!   the walk returns the first two covered keys it meets as deleted keys, then
//!   jumps to the tombstone's `to` (from the second, so that a delete of a single
//!   row costs no seek). Hidden entries it walks over instead (in a source holding
//!   something newer than the delete) are returned as deleted keys too. So every
//!   jump and every hidden entry met takes a place in the window and counts in
//!   `visited`, and a chunk's work stays bounded however many small ranges were
//!   deleted. What a jump passes over is not live at this snapshot, so
//!   `high_water` need not name it, and `!more` still proves that nothing live
//!   follows.
//! - **`scan_range`** merges its sources by key, newest version first, and asks
//!   the cover about the entry that decides a key. Each source that had the key
//!   then learns what hid it, and from its second key in a row under the same
//!   tombstone it seeks to that tombstone's far end (`to` forward, `from` in
//!   reverse), again only if the tombstone is above the source's highest entry
//!   version. The transaction's finished range deletes are asked first. They
//!   hide every stored entry, so any source may seek past them, and none of the
//!   statement writes, which came later. The scan shares that set, as it was
//!   when the scan began.
//! - **`live_object_ids`** merges per-source id summaries, which carry no
//!   versions. A source that some range tombstone in the view could affect (it
//!   reaches both the object keyspace and the source's own keys) is summarised
//!   by walking its object keys with the cover instead. Other sources use their
//!   summary. The highest id (`object_id_census`) is taken from the summary in
//!   either case, because the walk seeks past hidden ids.
//!
//! ## Seeking past a run
//!
//! Sources are sorted by `user_key ‖ !version` as raw bytes, where a key `p`
//! that prefixes a bound `b = p‖…` can sort AFTER `b` although `p < b`. Jumping
//! from a covered key `c` to `to` skips the raw positions between them. Every
//! entry there has a user key below `to`, but one below `from`, which the
//! tombstone does not hold, can be there too, if it is a strict prefix of `c`.
//! A keyspace with no stored key a prefix of another has none, and the bounded
//! scans already require that. The unbounded prefix scans allow such keys, so
//! they never jump; they skip whole sources only, which is decided on user keys.
//! (A stored prefix of `to` can come after the jump although it is below `to`,
//! so the cursor checks both of its bounds at every key.)
//!
//! In reverse the jump goes to `from`, and a stored prefix of `from`, which is
//! live, can sort after it. `scan_range` finds its upper bound with such a key in
//! mind already, so a jump is the same seek with `from` as the bound.
//!
//! # Conflicts: first committer wins
//!
//! A commit fails with `WriteConflict` when a transaction that committed after
//! its snapshot
//! 1. wrote a key inside one of its ranges, whether or not it could see the key
//!    (unchecked puts included);
//! 2. deleted a range overlapping one of its ranges; or
//! 3. deleted a range holding a key it wrote or read-guarded. Unchecked puts are
//!    exempt, as they are from every check of their own transaction: the put
//!    commits at a higher version and is visible.
//!
//! Conflict tokens (`record_conflict_token`) are names, not stored keys. Ranges
//! neither match them nor are matched by them. (A token passed to
//! `record_read_guard` is an ordinary guarded key here: a range holding its bytes
//! conflicts, which is at worst a needless retry.)
//!
//! Cases 2 and 3 need the ranges of recent commits. They are kept in the commit
//! log beside the key fingerprints, count toward its capacity by the size of
//! their bounds, and are trimmed with them.
//!
//! Case 1 needs the KEYS of recent commits, and the log holds 64-bit
//! fingerprints. So there is a second log, of key bytes ([`KeyLog`]):
//! - It is off until the store uses range deletes: from open in a store that has
//!   used them, otherwise from the first `delete_range` in the process. A store
//!   that never does pays one atomic load per commit.
//! - It starts under the commit lock, at the version last committed. It knows
//!   nothing about earlier commits, so a range delete with an older snapshot is
//!   refused with `WriteConflict`. A retry has a newer snapshot.
//! - Each commit's keys are copied into one buffer, before the commit lock is
//!   taken when the log is seen to be on. A commit that saw it off looks again
//!   under the lock and copies them there if it has started meanwhile: no commit
//!   can fall between the log's start and its first entry. A commit that finds
//!   the log off and has ranges of its own (recorded on the transaction without
//!   `delete_range`) starts it there. Copying keeps the count exact and pins no
//!   caller's allocation.
//! - Entries go as soon as no open transaction predates them, as in the main
//!   log. At most [`MAX_KEY_LOG_BYTES`] are kept; beyond that the oldest are
//!   dropped and its own `trimmed_through` moves, which refuses only RANGE
//!   DELETES with older snapshots. Point-only transactions never consult it.
//! - Keys are unsorted. A range delete compares them all, once, so its check is
//!   linear in the keys written while it was open (and bounded by the cap), and
//!   not in the rows it deletes. Sorting would charge every commit instead.
//!
//! The alternative was to ask the tree itself whether the range holds an entry
//! newer than the snapshot. It needs no second log, but the active memtable can
//! only be asked by walking its part of the range, under the commit lock, so
//! the cost would grow with the rows deleted.
//!
//! # Files
//!
//! **WAL.** A `RangeDelete` record (type 4): the key is `from`, the value `to`.
//! It is counted by the transaction's commit footer like any other, so it is
//! replayed or dropped with the rest of its transaction.
//!
//! **SST.** Versions 9 (plain) and 10 (LZ4) are 7 and 8 plus a required meta
//! section holding the file's range tombstones and a CRC of them. The meta
//! block's highest version includes them, so version recovery and the order by
//! highest version do too; the section also holds the highest ENTRY version, for
//! skipping. A new VERSION, not just a section: readers skip
//! sections they don't know, so an older release would bring the rows back.
//! The writer is given its tombstones at creation, because the version is in
//! the header.
//!
//! **Flush.** A memtable holding only range tombstones is not empty: it rotates,
//! and becomes an SST with no entries. Tombstones count toward the flush size.
//! The WAL is fsynced before the first SST of a flush is published, even when
//! commits are not (`sync_on_commit: false`). Otherwise a power failure could
//! leave an SST holding a delete beside a WAL that kept only an older put of the
//! same key, which replays into a newer source.
//!
//! **Compaction** of a run of SSTs, with `m` the GC horizon (no read, in
//! progress or to come, is at an older version), taken ONCE, after the inputs
//! are captured, and used for every decision:
//! - an entry is dropped when a tombstone AMONG THE INPUTS at version `r <= m`
//!   hides it: every reader, now and later, sees `r`;
//! - tombstones above `m` are kept as they are. Of those at or below `m`, only
//!   the newest matters at each key, so they are rewritten as disjoint pieces;
//! - when the run starts at the oldest SST, a tombstone `r <= m` is dropped if no
//!   source outside the run holds an entry below `r`. The ones it hides among
//!   the inputs have just been dropped, and no older source exists. Newer
//!   sources normally hold only newer entries, but a WAL replayed over SSTs that
//!   already hold its rows, or a damaged one, can break that, and dropping `r`
//!   would then bring back the whole range. So it is checked, not assumed: every
//!   source knows its lowest version. One committed to later is above `r`;
//! - the output's highest version is the inputs', even if the entry or tombstone
//!   that had it is dropped, so a reopen never issues a version twice.
//!
//! **Object ids.** The engine never hands out an object id twice: at open it
//! continues past the highest id any stored entry names. A range tombstone names
//! none, so wherever a range delete makes entries go, the highest object id among
//! them stays as a point tombstone: in a merge, one per type (see
//! `lsm::compaction::high_water`), and in a transaction that takes back its own
//! writes.
//!
//! A merge is discarded as empty only if it has neither entries nor tombstones,
//! and then only if it need not keep the mark described next.
//!
//! Merges are chosen by size, and a tombstone is tiny beside the rows it hides,
//! so on size alone a delete of gigabytes would wait as long as a few small rows
//! for its space to come back. A file holding tombstones is therefore weighed as
//! its own size plus that of the older data they cover (from the block indexes),
//! which puts it level with the files it would shrink.
//!
//! # Older releases must refuse the store
//!
//! An older release does not refuse a WAL record type it doesn't know. It takes
//! the record for a torn tail and TRUNCATES the WAL there, losing committed
//! data. It does refuse an SST of a version it doesn't know, before it looks at
//! the WAL. So:
//!
//! *Invariant.* From before the first `RangeDelete` record is written to the
//! WAL, at least one live SST has version 9 or 10.
//!
//! The first commit with a range delete establishes it. It checks for conflicts
//! first, so that a transaction that only fails leaves no mark. Then, holding the
//! flush lock for writing (a commit holds it for reading, so it lets go, marks
//! the store and starts over), it confirms it still owns the directory, writes an
//! SST of the new version with no entries and no tombstones, fsyncs it, and
//! publishes it in the manifest. Only then does it write its WAL record.
//! Compaction preserves it: the output of a merge with a version 9 or 10 input
//! is version 9 or 10, and is kept even when it is empty. A snapshot links every
//! live SST, so it carries the mark too.
//!
//! The mark is permanent. Once a store has used a range delete, releases before
//! this one refuse to open it, even after compaction has dropped every range
//! tombstone. Taking it away again would need proof that no range delete remains
//! in the WAL, at every crash point, for a downgrade nobody has asked for. A
//! store that never used one is written exactly as before.
//!
//! The same trap is closed for the future: a WAL record whose CRC is right but
//! whose type is unknown (checked in that order: garbage in a torn tail must stay
//! a torn tail), and a WAL header of an unknown version, now fail
//! `open` with `UnsupportedWal` and leave the file alone.

mod cover;
mod log;
mod merge;
mod set;
mod union;

#[cfg(test)]
mod tests;

use bytes::Bytes;

pub use cover::ReadAt;
pub(crate) use cover::{CoverCursor, CoveredRun, OwnedCoverCursor, ReadCover};
pub(crate) use log::TombstoneLog;
pub(crate) use merge::MergedRanges;
pub(crate) use set::TombstoneSet;
pub(crate) use union::RangeUnion;

/// Heap bytes a range tombstone costs beyond its two keys, counted into a
/// memtable's size: the struct itself (two `Bytes` and a version), its bounds
/// in the set's sorted list, and a dozen or so tree slots.
pub(crate) const TOMBSTONE_OVERHEAD: usize = 256;

/// One committed range delete: every entry of a user key in `[from, to)` with a
/// version below `version` is deleted at `version`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RangeTombstone {
    pub(crate) from: Bytes,
    pub(crate) to: Bytes,
    pub(crate) version: u64,
}

/// The smallest key above every key that starts with `prefix`, or `None` when
/// there is none (an empty prefix, or one of `FF` bytes only).
pub(crate) fn prefix_end(prefix: &[u8]) -> Option<Vec<u8>> {
    let last = prefix.iter().rposition(|&b| b != 0xFF)?;
    let mut end = prefix[..=last].to_vec();
    end[last] += 1;
    Some(end)
}
