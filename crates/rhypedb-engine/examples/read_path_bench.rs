//! What the hot read paths cost, single- and multi-threaded: taking a read
//! snapshot on its own, storage point gets, engine object gets and one-hop
//! link traversals, from SSTs and from the memtable.
//!
//! Every read registers the snapshot it reads at, so compaction keeps the
//! versions it needs (see `rhypedb_storage::snapshot`). This measures that
//! registration where it is the largest share of the work.
//!
//! Run with: `cargo run --release --example read_path_bench`
//! Prints one tab-separated line per case: name, threads, ns per operation
//! (wall time x threads / operations). Compare builds by running them in turn,
//! several times, and taking each case's minimum or median.

use std::hint::black_box;
use std::sync::Barrier;
use std::time::{Duration, Instant};

use bytes::Bytes;
use rhypedb_engine::database::{Database, OpenOptions};
use rhypedb_engine::object::{FieldMap, Value};
use rhypedb_schema::parser::parse_schema;

const USERS: u64 = 5_000;
const LINKS: u64 = 5;
const THREADS: [usize; 4] = [1, 2, 4, 8];

/// Run `op(i)` on `threads` threads, `iters` times each, after a short warm-up.
fn bench(name: &str, threads: usize, iters: u64, op: impl Fn(u64) + Sync) {
    let start = Barrier::new(threads);
    let total: Duration = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads as u64)
            .map(|t| {
                let (op, start) = (&op, &start);
                s.spawn(move || {
                    let mut x = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(t + 1);
                    let mut next = || {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x
                    };
                    for _ in 0..iters / 20 {
                        op(next());
                    }
                    start.wait();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        op(next());
                    }
                    t0.elapsed()
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).sum()
    });
    // The mean thread's time over its own operations.
    let ns = total.as_nanos() as f64 / (threads as f64 * iters as f64);
    println!("{name}\t{threads}\t{ns:.1}");
}

fn main() {
    let schema = parse_schema("type User {\n  name: String\n  age: u32\n  follows: [User]\n}\n").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let options = OpenOptions { sync_on_commit: false, ..OpenOptions::default() };
    let db = Database::open_with_options(schema, dir.path(), options).unwrap();
    let mut ids = Vec::new();
    for i in 0..USERS {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(format!("user-{i}")));
        f.insert("age".into(), Value::U32((i % 90) as u32));
        ids.push(db.create("User", f).unwrap().id);
    }
    for (i, &id) in ids.iter().enumerate() {
        for k in 1..=LINKS {
            let to = ids[(i + k as usize * 37) % ids.len()];
            db.link("User", id, "follows", to, None).unwrap();
        }
    }
    let raw_key = |i: u64| format!("bench:{i:08}").into_bytes();
    let tree = db.storage();
    let put_raw = |step: usize| {
        let mut txn = tree.begin_txn();
        for i in (0..USERS).step_by(step) {
            tree.put(&mut txn, &raw_key(i), Bytes::from(vec![7u8; 64])).unwrap();
        }
        tree.commit(&mut txn).unwrap();
    };
    put_raw(1);
    // Half the reads below are of keys in SSTs, half of keys in the memtable.
    tree.flush().unwrap();
    tree.compact().unwrap();
    put_raw(2);
    for &id in ids.iter().step_by(2) {
        let mut f = FieldMap::new();
        f.insert("age".into(), Value::U32(7));
        db.update("User", id, f).unwrap();
    }

    let raw_keys: Vec<Vec<u8>> = (0..USERS).map(raw_key).collect();
    let pick = |x: u64| ids[(x % USERS) as usize];
    for threads in THREADS {
        bench("snapshot", threads, 2_000_000, |_| {
            drop(black_box(tree.read_snapshot()));
        });
        bench("storage_get", threads, 300_000, |x| {
            let i = (x % USERS) as usize;
            black_box(tree.get_at(&tree.read_snapshot(), &raw_keys[i]).unwrap().unwrap());
        });
        bench("engine_get", threads, 200_000, |x| {
            black_box(db.get("User", pick(x)).unwrap());
        });
        bench("engine_links", threads, 100_000, |x| {
            black_box(db.get_links("User", pick(x), "follows").unwrap());
        });
    }
}
