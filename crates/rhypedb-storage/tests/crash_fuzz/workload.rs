use bytes::Bytes;
use rhypedb_storage::crash_inject::Site;
use rhypedb_storage::lsm::{LsmConfig, LsmTree};
use rhypedb_storage::SstCompression;
use rhypedb_storage::mvcc::Transaction;
use std::path::Path;

/// Keys are `k0000`..`k0031` — a small bounded keyspace so the oracle can read
/// the entire recovered state by enumeration (catching lost AND resurrected
/// keys), and so updates/tombstones/resurrection are all exercised.
pub(crate) const KEYSPACE: u64 = 32;

/// Deterministic harness config: NO auto-flush (`memtable_flush_size =
/// usize::MAX`) and no background compaction — the workload drives commits and
/// flushes explicitly, so the only actor is the test thread and the crash point
/// is exactly controlled. fsync on every commit, so "torn ⇒ discarded" is a
/// deterministic outcome rather than depending on kernel writeback timing.
pub(crate) fn harness_config(dir: &Path) -> LsmConfig {
    LsmConfig {
        data_dir: dir.to_path_buf(),
        memtable_flush_size: usize::MAX, // never auto-flush; flushes are explicit
        compact_trigger_ssts: usize::MAX, // no auto-compaction in Inc 1/2
        zone_extractor: None,
        sync_on_commit: true,
        background_compaction: false,
        block_compression: SstCompression::None,
    }
}

pub(crate) fn key(i: u64) -> Vec<u8> {
    format!("k{i:04}").into_bytes()
}

// ---------------------------------------------------------------------------
// Deterministic workload generator (SplitMix64 — reproducible forever, no dep
// on an external RNG whose algorithm could change a stored corpus).
// ---------------------------------------------------------------------------

pub(crate) struct Rng {
    state: u64,
    /// Whether [`gen_writes`] deletes ranges. Most seeds do; the rest keep
    /// covering a store that never has.
    ranges: bool,
}

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Rng { state: seed, ranges: !seed.is_multiple_of(4) }
    }

    pub(crate) fn without_ranges(seed: u64) -> Self {
        Rng { state: seed, ranges: false }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// One write of a transaction, over key indexes.
#[derive(Debug, Clone)]
pub(crate) enum Write {
    /// `None` is a point delete.
    Set(u64, Option<Bytes>),
    /// Every key from the first index up to, not including, the second.
    DeleteRange(u64, u64),
}

/// A transaction's writes, in order.
pub(crate) type Writes = Vec<Write>;

pub(crate) fn gen_writes(rng: &mut Rng) -> Writes {
    let n = 1 + rng.below(3); // 1..=3 writes per txn
    let mut out = Writes::new();
    for _ in 0..n {
        if rng.ranges && rng.below(4) == 0 {
            out.push(gen_range(rng));
            continue;
        }
        let idx = rng.below(KEYSPACE);
        if rng.below(10) < 3 {
            out.push(Write::Set(idx, None)); // tombstone
        } else {
            let v = Bytes::from(format!("v{}", rng.next_u64()));
            out.push(Write::Set(idx, Some(v)));
        }
    }
    out
}

pub(crate) fn gen_range(rng: &mut Rng) -> Write {
    let from = rng.below(KEYSPACE);
    Write::DeleteRange(from, from + 1 + rng.below(KEYSPACE / 3))
}

/// An open transaction with `writes` made in it.
pub(crate) fn begin_writes(db: &LsmTree, writes: &Writes) -> Transaction {
    let mut txn = db.begin_txn();
    for write in writes {
        match write {
            Write::Set(idx, Some(v)) => db.put(&mut txn, &key(*idx), v.clone()).unwrap(),
            Write::Set(idx, None) => db.delete(&mut txn, &key(*idx)).unwrap(),
            Write::DeleteRange(from, to) => {
                db.delete_range(&mut txn, &key(*from), &key(*to)).unwrap()
            }
        }
    }
    txn
}

pub(crate) fn apply_writes(db: &LsmTree, writes: &Writes) {
    db.commit(&mut begin_writes(db, writes)).unwrap();
}

/// Apply a committed transaction's writes to the shadow, in order (the last
/// write of a key wins, and a range delete takes what came before it).
pub(crate) fn apply_to_shadow(shadow: &mut [Option<Bytes>], writes: &Writes) {
    for write in writes {
        match write {
            Write::Set(idx, val) => shadow[*idx as usize] = val.clone(),
            Write::DeleteRange(from, to) => {
                let to = (*to as usize).min(shadow.len());
                shadow[*from as usize..to].fill(None);
            }
        }
    }
}

pub(crate) fn commit_random_txn(db: &LsmTree, rng: &mut Rng, shadow: &mut [Option<Bytes>]) {
    let writes = gen_writes(rng);
    apply_writes(db, &writes);
    apply_to_shadow(shadow, &writes);
}

pub(crate) fn read_keyspace(db: &LsmTree) -> Vec<Option<Bytes>> {
    let snap = db.read_snapshot();
    (0..KEYSPACE).map(|i| db.get_at(&snap, &key(i)).unwrap()).collect()
}

pub(crate) fn is_flush_site(s: Site) -> bool {
    matches!(
        s,
        Site::FlushAfterMemtableRotate
            | Site::FlushAfterSstFinish
            | Site::FlushAfterSstRegister
            | Site::FlushBeforeWalReplace
            | Site::FlushAfterWalReplace
    )
}

/// `Commit` footer record size: 21-byte header + 0-byte key + 8-byte count.
/// Tearing this many bytes off the WAL tail un-terminates the trailing batch.
pub(crate) const FOOTER_BYTES: u64 = 21 + 8;
