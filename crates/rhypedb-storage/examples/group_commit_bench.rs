//! What a commit costs, alone and with others: commits per second, WAL fsyncs
//! per commit, and the median and 99th percentile latency, for 1, 4 and 16
//! threads, with an fsync per commit, without, and in memory.
//!
//! ```bash
//! cargo run --release -p rhypedb-storage --example group_commit_bench -- \
//!     [--dir DIR] [--secs S] [--threads 1,4,16] [--modes sync,nosync,memory] [--think-us N]
//! ```
//!
//! Each transaction puts two 200-byte rows under keys of its own, so nothing
//! conflicts. `--dir` must be on the disk to measure (a tmpfs has no real
//! fsync); `--think-us` is work each thread does between its commits. Compare
//! runs made on the same machine at the same load, alternating.

use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use rhypedb_storage::lsm::{LsmConfig, LsmTree};

struct Args {
    dir: std::path::PathBuf,
    secs: f64,
    threads: Vec<usize>,
    modes: Vec<String>,
    think: Duration,
}

fn args() -> Args {
    let mut args = Args {
        dir: std::env::temp_dir(),
        secs: 2.0,
        threads: vec![1, 4, 16],
        modes: ["sync", "nosync", "memory"].map(String::from).to_vec(),
        think: Duration::ZERO,
    };
    let mut given = std::env::args().skip(1);
    while let Some(name) = given.next() {
        let value = given.next().unwrap_or_else(|| panic!("{name} needs a value"));
        match name.as_str() {
            "--dir" => args.dir = value.into(),
            "--secs" => args.secs = value.parse().unwrap(),
            "--threads" => args.threads = value.split(',').map(|n| n.parse().unwrap()).collect(),
            "--modes" => args.modes = value.split(',').map(String::from).collect(),
            "--think-us" => args.think = Duration::from_micros(value.parse().unwrap()),
            _ => panic!("unknown argument {name}"),
        }
    }
    args
}

fn commit_one(tree: &LsmTree, thread: usize, i: u64) -> Duration {
    let value = Bytes::from(vec![i as u8; 200]);
    let mut txn = tree.begin_txn();
    for part in ["a", "b"] {
        let key = format!("{thread:02}:{i:012}:{part}");
        tree.put(&mut txn, key.as_bytes(), value.clone()).unwrap();
    }
    let start = Instant::now();
    tree.commit(&mut txn).unwrap();
    start.elapsed()
}

/// Work that keeps the thread busy, as a sleep would not.
fn think(time: Duration) {
    let start = Instant::now();
    while start.elapsed() < time {
        std::hint::spin_loop();
    }
}

fn run(args: &Args, mode: &str, threads: usize) {
    let dir = tempfile::tempdir_in(&args.dir).unwrap();
    let mut config = LsmConfig::new(dir.path());
    config.sync_on_commit = mode == "sync";
    // Flushes and compactions are not what is measured.
    config.memtable_flush_size = 256 << 20;
    config.compact_trigger_ssts = usize::MAX;
    let tree = match mode {
        "memory" => LsmTree::open_in_memory(config).unwrap(),
        "sync" | "nosync" => LsmTree::open(config).unwrap(),
        _ => panic!("unknown mode {mode}"),
    };

    let (barrier, stop) = (Barrier::new(threads + 1), AtomicBool::new(false));
    let (mut latencies, elapsed) = std::thread::scope(|s| {
        let committers: Vec<_> = (0..threads)
            .map(|thread| {
                let (tree, barrier, stop) = (&tree, &barrier, &stop);
                s.spawn(move || {
                    let mut latencies = Vec::new();
                    barrier.wait();
                    for i in 0.. {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        latencies.push(commit_one(tree, thread, i));
                        think(args.think);
                    }
                    latencies
                })
            })
            .collect();
        barrier.wait();
        let start = Instant::now();
        std::thread::sleep(Duration::from_secs_f64(args.secs));
        stop.store(true, Ordering::Relaxed);
        let latencies: Vec<Duration> =
            committers.into_iter().flat_map(|t| t.join().unwrap()).collect();
        (latencies, start.elapsed())
    });

    latencies.sort_unstable();
    let commits = latencies.len();
    let percentile = |p: f64| latencies[((commits - 1) as f64 * p) as usize].as_secs_f64() * 1e6;
    println!(
        "{mode:>7} {threads:>8} {:>12.0} {:>15.3} {:>10.1} {:>10.1}",
        commits as f64 / elapsed.as_secs_f64(),
        tree.wal_syncs() as f64 / commits as f64,
        percentile(0.5),
        percentile(0.99),
    );
}

fn main() {
    let args = args();
    println!("   mode  threads    commits/s  fsyncs/commit     p50 µs     p99 µs");
    for mode in &args.modes {
        for &threads in &args.threads {
            run(&args, mode, threads);
        }
    }
}
