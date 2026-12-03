//! Full-text reads and index maintenance on the core: the analyzed field
//! lookup, the indexed and stored words of an object, staging a write's
//! posting changes, and `fulltext_search` / `fulltext_candidates`.

use std::collections::HashMap;

use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::fulltext::{
    FulltextField, FulltextSearchResult, StatsDelta, encode_term, tokenize_for_index,
};
use crate::object::{FieldMap, Value};

use super::DatabaseCore;

// =====================================================================
// FULL-TEXT SEARCH (see `crate::fulltext`)
// =====================================================================

impl DatabaseCore {
    /// The `@fulltext` metadata for `type_name.field_name`, if that field
    /// carries the directive in the live schema.
    pub fn fulltext_field(&self, type_name: &str, field_name: &str) -> Option<&FulltextField> {
        self.fulltext_fields
            .get(type_name)?
            .iter()
            .find(|f| f.name == field_name)
    }

    /// Words a write of `fields` to `type_name` will analyze into full-text
    /// postings: for each `@fulltext` field set to a string, its word count
    /// capped at [`MAX_ANALYZED_WORDS`](crate::fulltext::MAX_ANALYZED_WORDS).
    /// One segmentation pass, no allocation — cheap enough for a governor to
    /// charge BEFORE the write, so a large value is refused rather than
    /// indexed. `0` for a type without `@fulltext` fields.
    pub fn fulltext_index_words(&self, type_name: &str, fields: &FieldMap) -> u64 {
        use unicode_segmentation::UnicodeSegmentation;
        let Some(ffs) = self.fulltext_fields.get(type_name) else {
            return 0;
        };
        ffs.iter()
            .filter_map(|ff| match fields.get(&ff.name) {
                Some(Value::String(text)) => {
                    Some(text.unicode_words().take(crate::fulltext::MAX_ANALYZED_WORDS).count() as u64)
                }
                _ => None,
            })
            .sum()
    }

    /// Indexed words currently stored for objects `ids` of `type_name` — the `doc_len` of
    /// every `@fulltext` field (only those named in `fields`, when given) — which is the
    /// posting work a delete, or an update of those fields, will do to tombstone the old
    /// value. One point read per (object, field); a governor charges it BEFORE the write.
    /// `0` for a type without `@fulltext` fields.
    pub fn fulltext_stored_words(
        &self,
        type_name: &str,
        ids: &[u64],
        fields: Option<&FieldMap>,
    ) -> EngineResult<u64> {
        let Some(ffs) = self.fulltext_fields.get(type_name) else {
            return Ok(0);
        };
        let ffs: Vec<&FulltextField> = ffs
            .iter()
            .filter(|ff| fields.is_none_or(|f| f.contains_key(&ff.name)))
            .collect();
        if ffs.is_empty() {
            return Ok(0);
        }
        let type_id = self.resolve_type_id(type_name)?;
        let snapshot = self.storage.read_snapshot();
        let mut total = 0u64;
        for &id in ids {
            for ff in &ffs {
                let key = KeyBuilder::fulltext_doc(type_id, ff.field_id, ff.generation, id);
                if let Some(v) = self.storage.get_at(snapshot, &key)? {
                    total = total.saturating_add(crate::fulltext::decode_doc_len(&v).unwrap_or(0) as u64);
                }
            }
        }
        Ok(total)
    }

    /// Apply the corpus-stat deltas of a transaction that just COMMITTED.
    /// Never called on the abort path — the index rows didn't land, so the
    /// stats must not move either.
    pub(super) fn apply_fulltext_delta(&self, delta: &StatsDelta) {
        if delta.is_empty() {
            return;
        }
        for (&(type_id, field_id), &(docs, tokens)) in delta.iter() {
            if let Some(stats) = self.fulltext_stats.get(&(type_id, field_id)) {
                stats.apply(docs, tokens);
            }
        }
    }

    /// Stage the full-text index difference between an object's old and new
    /// value of one `@fulltext` field (`None` = null/absent = not a document).
    ///
    /// Only the difference is written: postings for terms that disappeared
    /// are tombstoned, postings whose `(positions, doc_len)` changed (or are
    /// new) are put, unchanged ones are left alone, and the `l:` row moves
    /// only when the length does. The transaction's write buffer coalesces
    /// per key, so this is also the minimal write set at commit.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_fulltext_update(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_id: u64,
        ff: &FulltextField,
        object_id: u64,
        old_text: Option<&str>,
        new_text: Option<&str>,
        ft_delta: &mut StatsDelta,
    ) -> EngineResult<()> {
        use std::collections::BTreeMap;
        let doc_key = KeyBuilder::fulltext_doc(type_id, ff.field_id, ff.generation, object_id);
        // The old value is only "indexed" if its `l:` row exists. An object
        // written before `@fulltext` was added (not yet backfilled) has a
        // value but no rows: diffing against its text would skip the terms it
        // shares with the new value (never indexed → never findable) and
        // charge the stats for a document they never counted. Treat it as
        // `None` so the new value is staged in full — which also makes a
        // concurrent backfill of the same object a harmless (conflict-
        // detected) duplicate rather than a divergence.
        let old_had_string = old_text.is_some();
        let old_indexed = old_had_string && self.storage.get(txn, &doc_key)?.is_some();
        let old_text = if old_indexed { old_text } else { None };
        let old_doc = old_text.map(|t| tokenize_for_index(ff, t));
        let new_doc = new_text.map(|t| tokenize_for_index(ff, t));
        let old_terms: BTreeMap<&str, &Vec<u32>> = old_doc
            .iter()
            .flat_map(|d| d.terms.iter().map(|(t, p)| (t.as_str(), p)))
            .collect();
        let new_terms: BTreeMap<&str, &Vec<u32>> = new_doc
            .iter()
            .flat_map(|d| d.terms.iter().map(|(t, p)| (t.as_str(), p)))
            .collect();
        let old_len = old_doc.as_ref().map(|d| d.doc_len);
        let new_len = new_doc.as_ref().map(|d| d.doc_len);

        for term in old_terms.keys() {
            if !new_terms.contains_key(term) {
                self.storage.delete(
                    txn,
                    &KeyBuilder::fulltext_posting(
                        type_id,
                        ff.field_id,
                        ff.generation,
                        &encode_term(term),
                        object_id,
                    ),
                )?;
            }
        }
        if let Some(new_doc) = &new_doc {
            for (term, positions) in &new_doc.terms {
                let unchanged =
                    old_terms.get(term.as_str()) == Some(&positions) && old_len == new_len;
                if unchanged {
                    continue;
                }
                self.storage.put(
                    txn,
                    &KeyBuilder::fulltext_posting(
                        type_id,
                        ff.field_id,
                        ff.generation,
                        &encode_term(term),
                        object_id,
                    ),
                    crate::fulltext::posting::encode_posting(
                        new_doc.doc_len,
                        positions,
                        ff.positions,
                    ),
                )?;
            }
        }
        match (old_len, new_len) {
            (_, Some(len)) if old_len != new_len => {
                self.storage
                    .put(txn, &doc_key, crate::fulltext::encode_doc_len(len))?;
            }
            // String → null: tombstone the `l:` row even when the object was
            // never indexed, so a concurrent backfill of this object conflicts
            // with us rather than indexing the value we just removed (see
            // `database/fulltext_build.rs`).
            (_, None) if old_had_string => self.storage.delete(txn, &doc_key)?,
            _ => {}
        }
        ft_delta.add(
            type_id,
            ff.field_id,
            new_len.is_some() as i64 - old_len.is_some() as i64,
            new_len.unwrap_or(0) as i64 - old_len.unwrap_or(0) as i64,
        );
        Ok(())
    }

    /// Ranked full-text search over one `@fulltext` field.
    ///
    /// `query_text` uses the `.matches` mini-language (`+required`,
    /// `"a phrase"`, `prefix*`, see [`crate::fulltext::query`]); results are
    /// the top `k` by BM25 (score desc, id asc). `restrict`, when given,
    /// limits the candidates to that id set BEFORE the top-k cut. Reads one
    /// snapshot. A convenience over [`Self::fulltext_candidates`] +
    /// [`FulltextCandidates::score`](crate::fulltext::FulltextCandidates::score);
    /// see those for the limits and errors.
    pub fn fulltext_search(
        &self,
        type_name: &str,
        field_name: &str,
        query_text: &str,
        k: usize,
        restrict: Option<&std::collections::HashSet<u64>>,
        max_postings: Option<u64>,
    ) -> EngineResult<FulltextSearchResult> {
        let limits = crate::fulltext::FulltextLimits {
            max_postings,
            ..Default::default()
        };
        let candidates = self.fulltext_candidates(type_name, field_name, query_text, limits)?;
        Ok(FulltextSearchResult {
            hits: candidates.score(restrict, k, None)?,
            postings_scanned: candidates.postings_scanned,
        })
    }

    /// Collect every posting a full-text query needs, at one snapshot, ready
    /// to rank (the first half of [`Self::fulltext_search`]).
    ///
    /// A prefix clause expands to every indexed term starting with the
    /// prefix (one range scan) and is scored as a single term over the
    /// merged postings; more than
    /// [`MAX_PREFIX_EXPANSION`](crate::fulltext::MAX_PREFIX_EXPANSION)
    /// distinct terms is an [`EngineError::FulltextPrefixTooBroad`] asking
    /// for a longer prefix — raised during the scan, or at scoring when
    /// `limits.defer_prefix_cap` is set. Its rows count against
    /// `max_postings` like any other.
    ///
    /// `limits.max_postings`, when given, caps the posting rows the scan may
    /// examine across all its terms, tombstones included: the check runs
    /// after each chunk and BEFORE any of that chunk's postings is decoded,
    /// so a stop-word query over a huge corpus fails closed with
    /// [`EngineError::FulltextScanBudgetExceeded`] instead of materializing
    /// every posting. `limits.deadline` is checked before every chunk
    /// ([`EngineError::FulltextDeadlineExceeded`]).
    ///
    /// Errors: [`EngineError::FulltextNotEnabled`] when the field has no
    /// `@fulltext`; [`EngineError::FulltextIndexBuilding`] while its backfill
    /// runs; [`EngineError::FulltextQuery`] for a malformed query or a phrase
    /// against a `positions: false` field; the usual type/field resolution
    /// errors; [`EngineError::FulltextIndexCorrupt`] if a posting row fails
    /// to decode.
    pub fn fulltext_candidates(
        &self,
        type_name: &str,
        field_name: &str,
        query_text: &str,
        limits: crate::fulltext::FulltextLimits,
    ) -> EngineResult<crate::fulltext::FulltextCandidates> {
        self.check_not_migrated()?;
        let type_id = self.resolve_type_id(type_name)?;
        let Some(ff) = self.fulltext_field(type_name, field_name) else {
            // Distinguish "no such field" from "field without the directive".
            let type_def = self
                .schema
                .get_type(type_name)
                .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;
            if let Some(err) = self.field_retired_error(type_name, field_name) {
                return Err(err);
            }
            if type_def.get_field(field_name).is_none() {
                return Err(EngineError::FieldNotFound {
                    type_name: type_name.into(),
                    field: field_name.into(),
                });
            }
            return Err(EngineError::FulltextNotEnabled {
                type_name: type_name.into(),
                field: field_name.into(),
            });
        };
        // The index is only searchable once the backfill has covered every
        // object; until then the caller gets the progress (and `GET /status`
        // reports it). A Dropping state can't occur here — such a field is
        // no longer in the schema.
        if ff.progress.state() != crate::fulltext::BuildState::Built {
            return Err(EngineError::FulltextIndexBuilding {
                type_name: type_name.into(),
                field: field_name.into(),
                indexed: ff.progress.visited(),
                total: ff.progress.total(),
            });
        }
        let parsed = crate::fulltext::query::parse_query(query_text, ff.analyzer)
            .map_err(|e| EngineError::FulltextQuery(e.to_string()))?;
        if parsed.needs_positions() && !ff.positions {
            return Err(EngineError::FulltextQuery(format!(
                "phrase queries need stored positions, but '{type_name}.{field_name}' is declared \
                 @fulltext(positions: false)"
            )));
        }
        let snapshot = self.storage.read_snapshot();
        // Positions are only needed for terms that take part in a phrase;
        // every other posting decodes header-only (no per-posting Vec), which
        // is what keeps a high-df term's scan allocation-free.
        let phrase_terms: std::collections::HashSet<&str> = parsed
            .clauses
            .iter()
            .filter(|c| c.is_phrase())
            .flat_map(|c| c.terms.iter().map(String::as_str))
            .collect();
        // Prefix clauses' posting keys (`"cam*"`) → their analyzed prefix.
        let prefix_keys: HashMap<&str, &str> = parsed
            .clauses
            .iter()
            .filter_map(|c| c.prefix_text().map(|p| (c.terms[0].as_str(), p)))
            .collect();
        let corrupt = |detail: String| EngineError::FulltextIndexCorrupt {
            type_name: type_name.into(),
            field: field_name.into(),
            detail,
        };
        let mut postings: HashMap<String, crate::fulltext::search::PostingList> = HashMap::new();
        let mut prefix_terms: HashMap<String, Vec<crate::fulltext::search::PostingList>> =
            HashMap::new();
        let mut postings_scanned = 0u64;
        for key in parsed.distinct_terms() {
            if let Some(&prefix) = prefix_keys.get(key) {
                // Prefix expansion: one range scan over every term starting
                // with the prefix (the escaping is prefix-preserving, see
                // `encode_term_prefix`), grouped by term. Prefixes never take
                // part in a phrase, so header-only decode.
                let range = KeyBuilder::fulltext_term_prefix(
                    type_id,
                    ff.field_id,
                    ff.generation,
                    &crate::fulltext::encode_term_prefix(prefix),
                );
                let mut per_term: Vec<crate::fulltext::search::PostingList> = Vec::new();
                let mut current_term: Option<Bytes> = None;
                self.scan_fulltext_postings(
                    snapshot,
                    &range,
                    limits,
                    &mut postings_scanned,
                    type_name,
                    field_name,
                    |key_bytes, value, _scanned| {
                        let term = KeyBuilder::fulltext_posting_term(&key_bytes)
                            .ok_or_else(|| corrupt(format!("posting key without a terminated term ({} bytes)", key_bytes.len())))?;
                        if current_term.as_deref() != Some(term) {
                            // Undeferred, the cap is enforced here so a short
                            // prefix over a huge vocabulary stops scanning;
                            // deferred, an absolute ceiling still bounds the scan.
                            let cap = if limits.defer_prefix_cap {
                                crate::fulltext::MAX_PREFIX_EXPANSION_SCAN
                            } else {
                                crate::fulltext::MAX_PREFIX_EXPANSION
                            };
                            if per_term.len() >= cap {
                                return Err(EngineError::FulltextPrefixTooBroad {
                                    term: key.to_string(),
                                    cap,
                                });
                            }
                            per_term.push(Vec::new());
                            current_term = Some(key_bytes.slice_ref(term));
                        }
                        let object_id = KeyBuilder::fulltext_object_id(&key_bytes)
                            .ok_or_else(|| corrupt(format!("posting key too short ({} bytes)", key_bytes.len())))?;
                        let (doc_len, tf) = crate::fulltext::posting::decode_posting_header(&value)
                            .map_err(|e| corrupt(format!("posting for prefix {prefix:?}*, object {object_id}: {e}")))?;
                        per_term
                            .last_mut()
                            .expect("a term group was opened above")
                            .push((object_id, crate::fulltext::Posting { doc_len, tf, positions: Vec::new() }));
                        Ok(())
                    },
                )?;
                prefix_terms.insert(key.to_string(), per_term);
            } else {
                let prefix = KeyBuilder::fulltext_term_prefix(
                    type_id,
                    ff.field_id,
                    ff.generation,
                    &encode_term(key),
                );
                let with_positions = phrase_terms.contains(key);
                let mut list = Vec::new();
                // Positions decoded for a phrase word are charged as rows too, BEFORE they
                // are decoded: a high-frequency document carries up to MAX_ANALYZED_WORDS.
                self.scan_fulltext_postings(
                    snapshot,
                    &prefix,
                    limits,
                    &mut postings_scanned,
                    type_name,
                    field_name,
                    |key_bytes, value, scanned| {
                        let object_id = KeyBuilder::fulltext_object_id(&key_bytes)
                            .ok_or_else(|| corrupt(format!("posting key too short ({} bytes)", key_bytes.len())))?;
                        let posting = if with_positions {
                            let (_, tf) = crate::fulltext::posting::decode_posting_header(&value)
                                .map_err(|e| corrupt(format!("posting for term {key:?}, object {object_id}: {e}")))?;
                            *scanned = scanned.saturating_add(tf as u64);
                            if let Some(limit) = limits.max_postings
                                && *scanned > limit
                            {
                                return Err(EngineError::FulltextScanBudgetExceeded {
                                    type_name: type_name.into(),
                                    field: field_name.into(),
                                    limit,
                                });
                            }
                            crate::fulltext::posting::decode_posting(&value)
                        } else {
                            crate::fulltext::posting::decode_posting_header(&value).map(|(doc_len, tf)| {
                                crate::fulltext::Posting {
                                    doc_len,
                                    tf,
                                    positions: Vec::new(),
                                }
                            })
                        }
                        .map_err(|e| corrupt(format!("posting for term {key:?}, object {object_id}: {e}")))?;
                        list.push((object_id, posting));
                        Ok(())
                    },
                )?;
                postings.insert(key.to_string(), list);
            }
        }
        Ok(crate::fulltext::FulltextCandidates {
            type_name: type_name.into(),
            field_name: field_name.into(),
            parsed,
            postings,
            prefix_terms,
            stats: ff.stats.snapshot(),
            postings_scanned,
        })
    }

    /// Walk every live posting row under `prefix` at `snapshot` in bounded,
    /// tombstone-correct chunks (`scan_chunk_raw`, which reports the tombstones
    /// it walks; `*_limited` scans hide them) and hand each `(key, value)` on.
    ///
    /// `postings_scanned` is charged per RAW row visited — tombstones too, a
    /// long run of them is real merge work — and checked against
    /// `limits.max_postings` after each chunk BEFORE any of that chunk's rows
    /// are visited (decoding is where the per-posting allocation happens), so
    /// a stop-word over a huge corpus is refused after ~one chunk of merge
    /// work with [`EngineError::FulltextScanBudgetExceeded`]. The chunk size
    /// shrinks to the remaining budget (+1, to detect the overrun).
    /// `limits.deadline` is checked before every chunk.
    #[allow(clippy::too_many_arguments)]
    fn scan_fulltext_postings(
        &self,
        snapshot: u64,
        prefix: &Bytes,
        limits: crate::fulltext::FulltextLimits,
        postings_scanned: &mut u64,
        type_name: &str,
        field_name: &str,
        mut visit: impl FnMut(Bytes, Bytes, &mut u64) -> EngineResult<()>,
    ) -> EngineResult<()> {
        const POSTING_SCAN_CHUNK: usize = 4096;
        let mut start = prefix.clone();
        loop {
            if let Some(deadline) = limits.deadline
                && crate::time::Instant::now() >= deadline
            {
                return Err(EngineError::FulltextDeadlineExceeded {
                    type_name: type_name.into(),
                    field: field_name.into(),
                });
            }
            let want = match limits.max_postings {
                Some(limit) => {
                    let remaining = limit.saturating_sub(*postings_scanned) as usize;
                    remaining.saturating_add(1).min(POSTING_SCAN_CHUNK)
                }
                None => POSTING_SCAN_CHUNK,
            };
            let chunk = self.storage.scan_chunk_raw(snapshot, prefix, &start, want)?;
            *postings_scanned += chunk.visited as u64;
            if let Some(limit) = limits.max_postings
                && *postings_scanned > limit
            {
                return Err(EngineError::FulltextScanBudgetExceeded {
                    type_name: type_name.into(),
                    field: field_name.into(),
                    limit,
                });
            }
            for (key, value) in chunk.live {
                visit(key, value, postings_scanned)?;
            }
            match chunk.high_water {
                Some(hw) if chunk.more => {
                    let mut next = hw.to_vec();
                    next.push(0);
                    start = Bytes::from(next);
                }
                _ => return Ok(()),
            }
        }
    }
}
