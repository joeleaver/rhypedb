//! Full-text search benchmark (issue #16 acceptance: 100k short documents,
//! single-term query p50 under 5 ms).
//!
//! Builds a deterministic corpus of `N` short documents (Zipf-distributed
//! vocabulary, ~12 words each — the shape of note titles / short bodies),
//! ingests them through the normal write path (the index is maintained in
//! each object's transaction), then measures `Database::fulltext_search`
//! latency for: a rare term, a mid-frequency term, the most common term,
//! a two-term OR, a required-term pair, a prefix, and a phrase. Also reports
//! the ingest rate, the index's row counts and key bytes, and the store's
//! size on disk after a flush.
//!
//! Run with:
//! `cargo run --release -p rhypedb-engine --example fulltext_bench [-- N [WORDS]]`
//! (release matters — debug tokenization/decoding is ~10× slower). `WORDS`
//! (default 12) sets the words per document: ~150 is the shape of mail
//! bodies, where the posting keys dominate the store (GH #98).

use std::time::{Duration, Instant};

use rhypedb_engine::database::{Database, OpenOptions};
use rhypedb_engine::object::{FieldMap, Value};
use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::FulltextLayout;

const VOCAB: usize = 20_000;
const DEFAULT_WORDS_PER_DOC: usize = 12;
const QUERY_ITERS: usize = 200;

/// splitmix64
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Word `i` of the vocabulary (`w0`, `w1`, … — analyzed as-is).
fn word(i: usize) -> String {
    format!("w{i}")
}

/// Zipf(s=1.0) rank sampler over VOCAB via inverse CDF on a precomputed table.
struct Zipf {
    cdf: Vec<f64>,
}
impl Zipf {
    fn new(n: usize) -> Self {
        let mut cdf = Vec::with_capacity(n);
        let mut acc = 0.0;
        for i in 1..=n {
            acc += 1.0 / i as f64;
            cdf.push(acc);
        }
        for v in &mut cdf {
            *v /= acc;
        }
        Self { cdf }
    }
    fn sample(&self, u: f64) -> usize {
        self.cdf.partition_point(|&c| c < u).min(self.cdf.len() - 1)
    }
}

fn percentile(samples: &mut [Duration], p: f64) -> Duration {
    samples.sort_unstable();
    let idx = ((samples.len() as f64 - 1.0) * p).round() as usize;
    samples[idx]
}

fn bench_query(db: &Database, label: &str, q: &str, k: usize) -> Duration {
    // Warm once (page cache / allocator), then time.
    let first = db.fulltext_search("Doc", "body", q, k, None, None).unwrap();
    let mut samples = Vec::with_capacity(QUERY_ITERS);
    let mut hits = 0;
    for _ in 0..QUERY_ITERS {
        let t = Instant::now();
        let r = db.fulltext_search("Doc", "body", q, k, None, None).unwrap();
        samples.push(t.elapsed());
        hits = r.hits.len();
    }
    let p50 = percentile(&mut samples, 0.50);
    let p99 = percentile(&mut samples, 0.99);
    println!(
        "  {label:<28} {q:<24} postings={:<7} hits={:<4} p50={:>8.3} ms  p99={:>8.3} ms",
        first.postings_scanned,
        hits,
        p50.as_secs_f64() * 1e3,
        p99.as_secs_f64() * 1e3,
    );
    p50
}

/// `(rows, key bytes, value bytes)` under `prefix`, counted in bounded
/// chunks (a mail-sized index has millions of rows).
fn rows_and_bytes(db: &Database, prefix: &[u8]) -> (usize, usize, usize) {
    let snap = db.storage().read_snapshot();
    let (mut rows, mut keys, mut values) = (0, 0, 0);
    let mut start = prefix.to_vec();
    loop {
        let chunk = db.storage().scan_chunk_raw(&snap, prefix, &start, 65_536).unwrap();
        rows += chunk.live.len();
        keys += chunk.live.iter().map(|(k, _)| k.len()).sum::<usize>();
        values += chunk.live.iter().map(|(_, v)| v.len()).sum::<usize>();
        match chunk.high_water {
            Some(hw) if chunk.more => {
                start = hw.to_vec();
                start.push(0);
            }
            _ => return (rows, keys, values),
        }
    }
}

/// Number of files under `path`.
fn file_count(path: &std::path::Path) -> usize {
    std::fs::read_dir(path)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            if e.metadata().unwrap().is_dir() { file_count(&e.path()) } else { 1 }
        })
        .sum()
}

/// Total size of the files under `path`.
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

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(100_000);
    let words_per_doc: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_WORDS_PER_DOC);
    println!("== rhypedb full-text benchmark: {n} docs × ~{words_per_doc} words, vocab {VOCAB} (Zipf) ==");

    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema("type Doc { body: String @fulltext  n: u32 }").unwrap();
    let db = Database::open_with_options(
        schema,
        dir.path(),
        OpenOptions {
            background_cover_refresh: false,
            ..Default::default()
        },
    )
    .unwrap();

    // ---- Corpus + ingest (batches of 500 through create_batch) ----
    let zipf = Zipf::new(VOCAB);
    let mut rng = Rng(0x5EED_F00D);
    let mut docs: Vec<String> = Vec::with_capacity(n);
    for _ in 0..n {
        let words: Vec<String> = (0..words_per_doc).map(|_| word(zipf.sample(rng.f64()))).collect();
        docs.push(words.join(" "));
    }
    // Plant one phrase + one rare word for the phrase / rare-term queries.
    docs[n / 2] = format!("{} distributed consensus protocol", docs[n / 2]);
    docs[n / 3] = format!("{} distributed consensus", docs[n / 3]);
    docs[n / 4] = format!("{} zebrafish", docs[n / 4]);

    let t = Instant::now();
    for chunk in docs.chunks(500) {
        let rows: Vec<FieldMap> = chunk
            .iter()
            .enumerate()
            .map(|(i, body)| {
                let mut f = FieldMap::new();
                f.insert("body".into(), Value::String(body.clone()));
                f.insert("n".into(), Value::U32(i as u32));
                f
            })
            .collect();
        db.create_batch("Doc", rows).unwrap();
    }
    let ingest = t.elapsed();
    println!(
        "ingest: {n} docs in {:.2} s ({:.0} docs/s, index maintained in-txn)",
        ingest.as_secs_f64(),
        n as f64 / ingest.as_secs_f64()
    );
    let type_id = db.type_ids()["Doc"];
    let field_id = db.field_ids()["Doc.body"];
    let [postings_prefix, docs_prefix] = FulltextLayout::CURRENT.all_generations_prefixes(type_id, field_id);
    let (postings, posting_key_bytes, posting_value_bytes) = rows_and_bytes(&db, &postings_prefix);
    let (docs, doc_key_bytes, _) = rows_and_bytes(&db, &docs_prefix);
    let stats = db.fulltext_field("Doc", "body").unwrap().stats.snapshot();
    println!(
        "index ({:?} layout): {postings} posting rows ({:.1} B key, {:.1} B value avg), \
         {docs} document rows ({:.1} B key avg), avg {:.2} tokens/doc",
        FulltextLayout::CURRENT,
        posting_key_bytes as f64 / postings.max(1) as f64,
        posting_value_bytes as f64 / postings.max(1) as f64,
        doc_key_bytes as f64 / docs.max(1) as f64,
        stats.total_tokens as f64 / stats.doc_count.max(1) as f64
    );
    // Flush and compact, so the queries read an SST-resident index in a
    // steady state: without the compaction, how many overlapping files a
    // scan merges depends on where the flushes happened to fall.
    db.storage().flush().unwrap();
    println!("store on disk after flush: {:.1} MB", dir_bytes(dir.path()) as f64 / 1e6);
    db.storage().compact().unwrap();
    println!(
        "store on disk after compaction: {:.1} MB in {} files",
        dir_bytes(dir.path()) as f64 / 1e6,
        file_count(dir.path())
    );

    // ---- Queries ----
    println!("queries (k=20, {QUERY_ITERS} iterations each, after flush):");
    let rare = bench_query(&db, "rare term (df≈1)", "zebrafish", 20);
    let mid = bench_query(&db, "mid term (rank 200)", &word(199), 20);
    let mid2 = bench_query(&db, "mid term (rank 50)", &word(49), 20);
    let common = bench_query(&db, "most common term (rank 0)", &word(0), 20);
    bench_query(&db, "two-term OR", &format!("{} {}", word(199), word(3000)), 20);
    bench_query(&db, "two required terms", &format!("+{} +{}", word(5), word(40)), 20);
    bench_query(&db, "prefix", "w1999*", 20);
    bench_query(&db, "phrase", "\"distributed consensus\"", 20);
    bench_query(&db, "phrase (3 words)", "\"distributed consensus protocol\"", 20);

    println!();
    let target = Duration::from_millis(5);
    for (label, p50) in [("rare", rare), ("mid-200", mid), ("mid-50", mid2), ("most-common", common)] {
        println!(
            "  single-term {label:<12} p50 {:>8.3} ms  → {}",
            p50.as_secs_f64() * 1e3,
            if p50 < target { "PASS (< 5 ms)" } else { "over 5 ms" }
        );
    }
}
