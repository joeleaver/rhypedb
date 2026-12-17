use bytes::Bytes;
use rhypedb_storage::SstCompression;
use rhypedb_storage::crash_inject::Site;
use rhypedb_storage::lsm::{LsmConfig, LsmTree};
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

fn key(i: u64) -> Vec<u8> {
    format!("k{i:04}").into_bytes()
}

// ---------------------------------------------------------------------------
// Deterministic workload generator (SplitMix64 — reproducible forever, no dep
// on an external RNG whose algorithm could change a stored corpus).
// ---------------------------------------------------------------------------

pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// A transaction's writes: `(key index, Some(value) | None==tombstone)`.
pub(crate) type Writes = Vec<(u64, Option<Bytes>)>;

pub(crate) fn gen_writes(rng: &mut Rng) -> Writes {
    let n = 1 + rng.below(3); // 1..=3 writes per txn
    let mut out = Writes::new();
    for _ in 0..n {
        let idx = rng.below(KEYSPACE);
        if rng.below(10) < 3 {
            out.push((idx, None)); // tombstone
        } else {
            let v = Bytes::from(format!("v{}", rng.next_u64()));
            out.push((idx, Some(v)));
        }
    }
    out
}

pub(crate) fn apply_writes(db: &LsmTree, writes: &Writes) {
    let mut txn = db.begin_txn();
    for (idx, val) in writes {
        match val {
            Some(v) => db.put(&mut txn, &key(*idx), v.clone()).unwrap(),
            None => db.delete(&mut txn, &key(*idx)).unwrap(),
        }
    }
    db.commit(&mut txn).unwrap();
}

/// Apply a committed transaction's writes to the shadow (same-key last-write
/// wins, matching the memtable + recovery semantics).
pub(crate) fn apply_to_shadow(shadow: &mut [Option<Bytes>], writes: &Writes) {
    for (idx, val) in writes {
        shadow[*idx as usize] = val.clone();
    }
}

pub(crate) fn commit_random_txn(db: &LsmTree, rng: &mut Rng, shadow: &mut [Option<Bytes>]) {
    let writes = gen_writes(rng);
    apply_writes(db, &writes);
    apply_to_shadow(shadow, &writes);
}

pub(crate) fn read_keyspace(db: &LsmTree) -> Vec<Option<Bytes>> {
    let snap = db.read_snapshot();
    (0..KEYSPACE)
        .map(|i| db.get_at(&snap, &key(i)).unwrap())
        .collect()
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
