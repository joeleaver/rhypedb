//! Read snapshots: the version a read sees, held so compaction keeps it.
//!
//! Compaction drops the versions of a key that no reader can need, and it
//! learns what readers need from the registered snapshots alone. A read that
//! used a bare version number could therefore find a row *missing*: overwrite
//! the key, flush and compact while the read is under way, and the version it
//! was after is gone (GH #126). So a read version only ever travels as a
//! [`ReadSnapshot`], which registers itself when taken and unregisters on
//! drop, and every versioned read of the tree takes one by reference.
//!
//! # How a hold is registered
//!
//! Reads take a snapshot each, so registering must cost next to nothing and
//! must not make reader threads contend. [`ReadHolds`] is an array of slots,
//! each on its own cache line and each holding one snapshot's version, or
//! [`FREE`]. A reader
//!
//! 1. claims a free slot by swapping in `low`, the visible version it just
//!    loaded, and then
//! 2. loads the visible version AGAIN; that second load is its snapshot.
//!
//! Compaction's side ([`TransactionManager::gc_horizon`]) loads the visible
//! version, `w`, then reads every slot, and takes the minimum of them all.
//! The horizon is never above the snapshot of any read that is, or will be,
//! in progress:
//!
//! - **It saw the slot.** Then the horizon is at most `low`, and `low` is at
//!   most the snapshot, since the visible version only grows.
//! - **It missed the slot** (read it before the claim). Then `w` was loaded
//!   before the claim, and the snapshot after it, so the snapshot is at least
//!   `w`, and the horizon is at most `w`.
//!
//! "Before" and "after" there are in the single total order of sequentially
//! consistent operations, which is why the claim, the reader's second load and
//! compaction's loads are all `SeqCst`. With weaker orderings the reader's
//! second load could be satisfied before its claim was visible, and neither
//! case would hold. (Publishing a version needs no more than `Release`: two
//! `SeqCst` loads of one atomic never go backwards in that order, whatever
//! stored it.) No step waits or retries, whatever commits do meanwhile.
//!
//! When every slot is taken, a hold goes into a locked map instead. There the
//! version is loaded and registered under one hold of the lock, exactly as
//! [`TransactionManager::begin`] does, and the same two cases apply.
//!
//! # What a hold does not do
//!
//! It pins version GC and nothing else. Read holds are kept apart from the
//! transactions' snapshots, which also decide how much of the conflict log a
//! commit keeps, so however long a read lasts it never makes a writer wait,
//! conflict or fail, nor the conflict log grow. The snapshot of a transaction is
//! the exception: whoever keeps a clone of it (an open range scan does) keeps
//! the conflict log's entries since then, up to the log's size limit.
//!
//! [`TransactionManager::gc_horizon`]: crate::mvcc::TransactionManager::gc_horizon
//! [`TransactionManager::begin`]: crate::mvcc::TransactionManager::begin

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use parking_lot::RwLock;

/// Refcounted snapshot registry behind a lock: version → number of holds on
/// it. Used for transactions, and for the reads that found no free slot.
pub(crate) type SharedHolds = Arc<RwLock<HashMap<u64, u64>>>;

/// How many reads can hold a snapshot at once before registering one takes a
/// lock. Costs 128 bytes each, per open tree.
const SLOTS: usize = 64;

/// A slot nobody holds. Larger than every version, so the minimum over the
/// slots needs no special case for it.
const FREE: u64 = u64::MAX;

/// One registered read: its version, or [`FREE`]. Aligned (and, inside its
/// `Arc`, sized) so no two slots share a cache line.
#[repr(align(64))]
struct Slot(AtomicU64);

/// A consistent point in time to read at, held against compaction.
///
/// Obtained from [`LsmCore::read_snapshot`](crate::lsm::LsmCore::read_snapshot)
/// or, for a transaction's own, from
/// [`Transaction::snapshot`](crate::mvcc::Transaction::snapshot), and passed
/// by reference to the `*_at` reads of the same tree. For as long as it exists,
/// that tree's compaction keeps every version those reads can see; it is
/// released on drop. It holds nothing in any other tree, so never read one tree
/// at a snapshot of another.
///
/// Keep it for exactly as long as the reads that must agree with one another,
/// and no longer: compaction keeps every version written since the oldest
/// snapshot held, so one kept in a cache or across an idle wait makes the files
/// grow. To remember *which* version something was read at, keep
/// [`version()`](Self::version), which holds nothing (and which no read takes).
///
/// It owns its hold, so it can move to another thread or into a longer-lived
/// iterator. It is not `Clone`; share one behind a reference or an `Arc`.
#[must_use = "dropping a snapshot releases it: compaction may then drop what it would have read"]
pub struct ReadSnapshot {
    version: u64,
    hold: Hold,
}

/// Where a snapshot is registered, and so how it is released.
enum Hold {
    /// Its own slot. The `Arc` is of the one slot, not the registry, so that
    /// counting its references touches no cache line other threads use.
    Slot(Arc<Slot>),
    /// One count in a locked registry.
    Shared(SharedHolds),
    /// Not registered itself: covered by this one, at an older version.
    Under(Arc<ReadSnapshot>),
}

impl ReadSnapshot {
    /// The version this snapshot reads at: it sees every commit up to and
    /// including it, and none after.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// A snapshot at `version`, a later one than this, covered by this one's
    /// hold: the hold lasts until both are dropped. For reading what a commit
    /// did, at its version: take a snapshot before committing, and read at the
    /// commit's version through it.
    ///
    /// Sound because a hold on a version keeps every later one as well. Reading
    /// at a later version without a hold from before it was committed would
    /// not be: another commit and a compaction could already have replaced it.
    ///
    /// # Panics
    ///
    /// If `version` is older than this snapshot, whose hold does not cover it.
    pub fn at_later(self: &Arc<Self>, version: u64) -> ReadSnapshot {
        assert!(
            version >= self.version,
            "a snapshot of version {} does not hold version {version}",
            self.version
        );
        ReadSnapshot {
            version,
            hold: Hold::Under(Arc::clone(self)),
        }
    }

    /// Take a hold in `holds` on the version `visible` names. It is loaded
    /// under the registry's lock, so no reader of the registry can miss the
    /// hold and have seen a newer visible version (see
    /// [`TransactionManager::begin`](crate::mvcc::TransactionManager::begin)).
    pub(crate) fn register_shared(holds: &SharedHolds, visible: &AtomicU64) -> Self {
        let mut active = holds.write();
        let version = visible.load(Ordering::Acquire);
        *active.entry(version).or_insert(0) += 1;
        drop(active);
        Self {
            version,
            hold: Hold::Shared(Arc::clone(holds)),
        }
    }
}

impl Drop for ReadSnapshot {
    fn drop(&mut self) {
        match &self.hold {
            // `Release`: this thread's reads come before the slot is free.
            Hold::Slot(slot) => slot.0.store(FREE, Ordering::Release),
            Hold::Shared(holds) => {
                let mut active = holds.write();
                if let Some(count) = active.get_mut(&self.version) {
                    *count -= 1;
                    if *count == 0 {
                        active.remove(&self.version);
                    }
                }
            }
            // Released with the last reference to the snapshot that holds it.
            Hold::Under(_) => {}
        }
    }
}

impl fmt::Debug for ReadSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = f.debug_struct("ReadSnapshot");
        out.field("version", &self.version);
        if let Hold::Under(base) = &self.hold {
            out.field("held_by", base);
        }
        out.finish()
    }
}

/// The registered read snapshots of one tree. See the module docs.
pub(crate) struct ReadHolds {
    slots: Box<[Arc<Slot>]>,
    /// Holds taken while every slot was in use.
    overflow: SharedHolds,
}

impl ReadHolds {
    pub(crate) fn new() -> Self {
        Self {
            slots: (0..SLOTS)
                .map(|_| Arc::new(Slot(AtomicU64::new(FREE))))
                .collect(),
            overflow: SharedHolds::default(),
        }
    }

    /// Take a snapshot of the version `visible` names.
    #[inline]
    pub(crate) fn acquire(&self, visible: &AtomicU64) -> ReadSnapshot {
        let low = visible.load(Ordering::Acquire);
        let first = SLOT_HINT.get();
        for i in 0..SLOTS {
            let at = (first + i) % SLOTS;
            let slot = &self.slots[at];
            // Look before claiming: a failed swap would still take the
            // holder's cache line away from it.
            if slot.0.load(Ordering::Relaxed) != FREE
                || slot
                    .0
                    .compare_exchange(FREE, low, Ordering::SeqCst, Ordering::Relaxed)
                    .is_err()
            {
                continue;
            }
            if i != 0 {
                SLOT_HINT.set(at);
            }
            return ReadSnapshot {
                // Must come after the claim: see the module docs.
                version: visible.load(Ordering::SeqCst),
                hold: Hold::Slot(Arc::clone(slot)),
            };
        }
        ReadSnapshot::register_shared(&self.overflow, visible)
    }

    /// Call `f` with the version and number of holds of each registration.
    /// For garbage collection, the visible version must have been loaded
    /// (`SeqCst`) before this is called: see the module docs.
    pub(crate) fn for_each(&self, mut f: impl FnMut(u64, u64)) {
        for slot in &self.slots {
            let version = slot.0.load(Ordering::SeqCst);
            if version != FREE {
                f(version, 1);
            }
        }
        for (&version, &count) in self.overflow.read().iter() {
            f(version, count);
        }
    }
}

thread_local! {
    /// Where this thread looks for a free slot first: where it last found
    /// one, so that threads settle on slots of their own. Only a hint, and
    /// shared by every tree the thread reads.
    static SLOT_HINT: Cell<usize> = {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        Cell::new(NEXT.fetch_add(1, Ordering::Relaxed) % SLOTS)
    };
}

#[cfg(test)]
mod tests;
