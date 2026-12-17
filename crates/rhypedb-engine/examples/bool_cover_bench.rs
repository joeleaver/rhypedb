//! GH #98 measurement: what `@indexed(cover: false)` saves on `Bool` flag
//! indexes, and what it costs a filter on them.
//!
//! A mail-shaped `Message` (small header rows, ~600 bytes each, under the
//! default `cover_max_bytes`) with three `Bool @indexed` flags, built twice:
//! once with covering flag indexes (the default) and once with
//! `@indexed(cover: false)`. Reports the flag indexes' bytes, the store's
//! size after a compaction, and filter latency for a page of unread mail, a
//! rare flag, and half the store.
//!
//! ```text
//! cargo run --release -p rhypedb-engine --example bool_cover_bench -- [messages]
//! ```

use std::time::{Duration, Instant};

use rhypedb_engine::database::{Database, OpenOptions};
use rhypedb_engine::object::{FieldMap, Value};
use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::zone::CompareOp;

const ITERS: usize = 50;
const FLAGS: [&str; 3] = ["seen", "flagged", "draft"];

fn schema(cover: bool) -> String {
    let flag = if cover { "@indexed" } else { "@indexed(cover: false)" };
    format!(
        "type Message {{
            date: u64 @indexed
            seen: Bool {flag}
            flagged: Bool {flag}
            draft: Bool {flag}
            subject: String
            from: String
            snippet: String
        }}"
    )
}

fn build(dir: &std::path::Path, cover: bool, n: u64) -> std::sync::Arc<Database> {
    let db = Database::open_with_options(
        parse_schema(&schema(cover)).unwrap(),
        dir,
        OpenOptions { background_cover_refresh: false, ..Default::default() },
    )
    .unwrap();
    let ids: Vec<u64> = (0..n).collect();
    for chunk in ids.chunks(1000) {
        let rows: Vec<FieldMap> = chunk
            .iter()
            .map(|&i| {
                let mut f = FieldMap::new();
                f.insert("date".into(), Value::U64(1_700_000_000_000 + i * 60_000));
                f.insert("seen".into(), Value::Bool(i % 2 == 0));
                f.insert("flagged".into(), Value::Bool(i % 50 == 0));
                f.insert("draft".into(), Value::Bool(i % 200 == 0));
                f.insert("subject".into(), Value::String(format!("Re: quarterly planning thread {i}")));
                f.insert("from".into(), Value::String(format!("Sender {} <sender{}@example.com>", i % 97, i % 97)));
                f.insert("snippet".into(), Value::String(format!("{i} ").repeat(8) + &"lorem ipsum ".repeat(40)));
                f
            })
            .collect();
        db.create_batch("Message", rows).unwrap();
    }
    db.storage().flush().unwrap();
    db.storage().compact().unwrap();
    db
}

fn flag_index_bytes(db: &Database) -> usize {
    let type_id = db.type_ids()["Message"];
    let snap = db.storage().read_snapshot();
    FLAGS
        .iter()
        .map(|f| {
            let prefix = KeyBuilder::field_index_prefix(type_id, db.field_ids()[&format!("Message.{f}")]);
            let mut bytes = 0;
            let mut start = prefix.to_vec();
            loop {
                let chunk = db.storage().scan_chunk_raw(&snap, &prefix, &start, 65_536).unwrap();
                bytes += chunk.live.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>();
                match chunk.high_water {
                    Some(hw) if chunk.more => {
                        start = hw.to_vec();
                        start.push(0);
                    }
                    _ => return bytes,
                }
            }
        })
        .sum()
}

fn dir_bytes(path: &std::path::Path) -> u64 {
    std::fs::read_dir(path)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            let meta = e.metadata().unwrap();
            if meta.is_dir() { dir_bytes(&e.path()) } else { meta.len() }
        })
        .sum()
}

/// p50 of `ITERS` runs of a flag filter, and how many rows it returned.
fn time_filter(db: &Database, field: &str, value: bool, limit: Option<usize>) -> (Duration, usize) {
    let run = || db.filter_scan_bool("Message", field, CompareOp::Eq, value, limit).unwrap().len();
    let rows = run();
    let mut samples: Vec<Duration> = (0..ITERS)
        .map(|_| {
            let t = Instant::now();
            std::hint::black_box(run());
            t.elapsed()
        })
        .collect();
    samples.sort_unstable();
    (samples[ITERS / 2], rows)
}

fn main() {
    let n: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(100_000);
    println!("== @indexed(cover: false) on 3 Bool flags: {n} messages ==");
    let queries: [(&str, &str, bool, Option<usize>); 4] = [
        ("unread, first 50", "seen", false, Some(50)),
        ("flagged (2%)", "flagged", true, None),
        ("drafts (0.5%)", "draft", true, None),
        ("unread, all (50%)", "seen", false, None),
    ];
    for cover in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let db = build(dir.path(), cover, n);
        println!(
            "{}: flag indexes {:.1} MB, store {:.1} MB after compaction",
            if cover { "covered (default)" } else { "cover: false" },
            flag_index_bytes(&db) as f64 / 1e6,
            dir_bytes(dir.path()) as f64 / 1e6
        );
        for (label, field, value, limit) in queries {
            let (p50, rows) = time_filter(&db, field, value, limit);
            println!("  {label:<20} rows={rows:<6} p50={:>9.3} ms", p50.as_secs_f64() * 1e3);
        }
    }
}
