//! Query-side behaviour: prefix expansion, scan budgets, deadlines and
//! visibility-aware scoring.

use super::*;

#[test]
fn scan_budget_refuses_before_decoding() {
    let dir = TempDir::new().unwrap();
    let db = open(&dir);
    for t in ["a", "b", "c", "d"] {
        note(&db, "common word", "z", t);
    }
    let err = db
        .fulltext_search("Note", "title", "common", 10, None, Some(3))
        .unwrap_err();
    assert!(matches!(err, EngineError::FulltextScanBudgetExceeded { limit: 3, .. }), "{err}");
    // Exactly at the budget is fine; a second term adds to the same budget.
    assert_eq!(db.fulltext_search("Note", "title", "common", 10, None, Some(4)).unwrap().hits.len(), 4);
    assert!(db.fulltext_search("Note", "title", "common word", 10, None, Some(7)).is_err());
    assert_eq!(
        db.fulltext_search("Note", "title", "common word", 10, None, Some(8)).unwrap().postings_scanned,
        8
    );
}

#[test]
fn prefix_terms_expand_over_the_index_and_score_as_one_term() {
    let dir = TempDir::new().unwrap();
    let db = open(&dir);
    let a = note(&db, "camera", "x", "a");
    let b = note(&db, "cameras and a camera", "x", "b");
    let c = note(&db, "the campaign", "x", "c");
    let d = note(&db, "calm", "x", "d");
    let _e = note(&db, "nothing here", "x", "e");

    // `cam*` covers camera / cameras / campaign, not calm. Ranking is
    // BM25 over the merged expansion: a (tf 1, len 1) beats b (tf 2, len 4)
    // on length normalization, and both beat c (tf 1, len 2).
    assert_eq!(ids(&db, "title", "cam*", 10), vec![a, b, c]);
    assert_eq!(ids(&db, "title", "cam*", 1), vec![a]);
    // `ca*` widens to calm too; `camp*` narrows to the campaign; exact prefix
    // of a whole term still matches that term.
    assert_eq!(ids(&db, "title", "ca*", 10).len(), 4);
    assert_eq!(ids(&db, "title", "camp*", 10), vec![c]);
    assert_eq!(ids(&db, "title", "campaign*", 10), vec![c]);
    // Case/diacritics fold on the prefix too.
    assert_eq!(ids(&db, "title", "CAMP*", 10), vec![c]);
    // Required prefix intersects; optional prefix unions; both with terms.
    assert_eq!(ids(&db, "title", "+cam* +campaign", 10), vec![c]);
    let mut got = ids(&db, "title", "cam* calm", 10);
    got.sort_unstable();
    assert_eq!(got, vec![a, b, c, d]);
    // Prefix and exact term of the same text are different clauses.
    assert!(ids(&db, "title", "cam", 10).is_empty());
    assert_eq!(ids(&db, "title", "+cam +cam*", 10), Vec::<u64>::new());
    // Nothing under the prefix → empty, not an error.
    assert!(ids(&db, "title", "zz*", 10).is_empty());
    // Restrict applies before top-k, as for terms.
    let restrict: HashSet<u64> = [c, d].into_iter().collect();
    let hits = db.fulltext_search("Note", "title", "cam*", 10, Some(&restrict), None).unwrap();
    assert_eq!(hits.hits.iter().map(|h| h.object_id).collect::<Vec<_>>(), vec![c]);
    // Posting rows are charged to the budget: 4 rows under cam* (a, b×2, c).
    assert_eq!(hits.postings_scanned, 4);
    assert!(matches!(
        db.fulltext_search("Note", "title", "cam*", 10, None, Some(3)).unwrap_err(),
        EngineError::FulltextScanBudgetExceeded { limit: 3, .. }
    ));
    assert!(db.fulltext_search("Note", "title", "cam*", 10, None, Some(4)).is_ok());

    // ONE idf for the expansion: `cam*` scores document a exactly like an
    // index where every expansion were the same word would.
    let prefix_score = |q: &str, id: u64| {
        db.fulltext_search("Note", "title", q, 10, None, None)
            .unwrap()
            .hits
            .into_iter()
            .find(|h| h.object_id == id)
            .map(|h| h.score)
    };
    // df(cam*) = 3 docs vs df(camera) = 2: the exact term is rarer, so it
    // scores a HIGHER than the prefix does (a single-clause idf, not a sum
    // over expansions — a sum would make the prefix score exceed the term's).
    assert!(prefix_score("camera", a).unwrap() > prefix_score("cam*", a).unwrap());

    // Writes keep the expansion live: a delete and an update are reflected.
    db.delete("Note", c).unwrap();
    let mut got = ids(&db, "title", "cam*", 10);
    got.sort_unstable();
    assert_eq!(got, vec![a, b]);
    db.update("Note", d, fields(&[("title", s("camcorder"))])).unwrap();
    assert!(ids(&db, "title", "camc*", 10) == vec![d]);
}

#[test]
fn prefix_terms_under_english_are_stemmed_like_terms() {
    let dir = TempDir::new().unwrap();
    let db = open_sdl(&dir, ENGLISH);
    let a = note(&db, "security cameras", "x", "a");
    let b = note(&db, "tables and chairs", "x", "b");
    // The index holds stems (camera, tabl); the prefix text is stemmed the
    // same way, so a whole inflected word plus `*` still finds them —
    // where an unstemmed `cameras`/`tables` prefix would miss.
    assert_eq!(ids(&db, "title", "cameras*", 10), vec![a]);
    assert_eq!(ids(&db, "title", "tables*", 10), vec![b]);
    assert_eq!(ids(&db, "title", "table*", 10), vec![b]);
    assert_eq!(ids(&db, "title", "tab*", 10), vec![b]);
    assert_eq!(ids(&db, "title", "secur*", 10), vec![a]);
}

#[test]
fn prefix_expansion_cap_and_syntax_errors_are_clear() {
    let dir = TempDir::new().unwrap();
    let db = open(&dir);
    // 64 distinct terms under `tx*` is fine; the 65th tips it over.
    for i in 0..crate::fulltext::MAX_PREFIX_EXPANSION {
        note(&db, &format!("tx{i:03}"), "x", &format!("k{i}"));
    }
    assert_eq!(ids(&db, "title", "tx*", 1000).len(), crate::fulltext::MAX_PREFIX_EXPANSION);
    note(&db, "tx999", "x", "last");
    let err = db.fulltext_search("Note", "title", "tx*", 1000, None, None).unwrap_err();
    assert!(
        matches!(err, EngineError::FulltextPrefixTooBroad { ref term, cap: 64 } if term == "tx*")
            && err.to_string().contains("\"tx*\"") && err.to_string().contains("longer prefix"),
        "{err}"
    );
    // A longer prefix under the cap works again; the cap counts DISTINCT
    // terms, so many documents sharing a term are fine.
    assert_eq!(ids(&db, "title", "tx00*", 1000).len(), 10);
    for i in 0..100 {
        note(&db, "tx000", "x", &format!("dup{i}"));
    }
    assert_eq!(ids(&db, "title", "tx00*", 1000).len(), 110);
    assert_eq!(ids(&db, "title", "tx000*", 1000).len(), 101);
    // Syntax errors surface verbatim as FulltextQuery.
    for (q, needle) in [
        ("*", "too short"),
        ("c*", "too short"),
        ("tx000 x*", "too short"),
        ("\"tx000 tx*\"", "inside a phrase"),
    ] {
        let err = db.fulltext_search("Note", "title", q, 10, None, None).unwrap_err();
        assert!(matches!(err, EngineError::FulltextQuery(ref m) if m.contains(needle)), "{q:?}: {err}");
    }
    // A prefix on a positions:false field is fine (no positions needed).
    note(&db, "x", "camera", "pf");
    assert_eq!(ids(&db, "body", "cam*", 10).len(), 1);
}

/// `score_visible` ranks as if invisible documents did not exist: a visible
/// document's score, the rows under `k`, and the prefix-expansion cap are
/// identical whether or not invisible documents contain the query terms.
#[test]
fn score_visible_ignores_invisible_documents_entirely() {
    use crate::fulltext::FulltextLimits;
    let deferred = FulltextLimits { defer_prefix_cap: true, ..Default::default() };
    let visible_hits = |db: &Database, q: &str, visible: &HashSet<u64>, k: usize| {
        db.fulltext_candidates("Note", "title", q, deferred)
            .unwrap()
            .score_visible(visible, k, None)
            .map(|hits| hits.into_iter().map(|h| (h.object_id, h.score)).collect::<Vec<_>>())
    };

    // Two databases whose VISIBLE documents are identical; one also holds
    // invisible documents full of the query terms.
    let (d1, d2) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let (clean, noisy) = (open(&d1), open(&d2));
    let mine_clean = [note(&clean, "zebra crossing", "x", "a"), note(&clean, "quiet street", "x", "b")];
    let mine_noisy = [note(&noisy, "zebra crossing", "x", "a"), note(&noisy, "quiet street", "x", "b")];
    assert_eq!(mine_clean, mine_noisy, "same ids, so results compare directly");
    for i in 0..5 {
        note(&noisy, "zebra zebra zebra", "x", &format!("secret{i}"));
    }
    for i in 0..crate::fulltext::MAX_PREFIX_EXPANSION {
        note(&noisy, &format!("zq{i:03}"), "x", &format!("pfx{i}"));
    }
    let visible: HashSet<u64> = mine_clean.into_iter().collect();

    // Scores + k: the invisible zebras neither change the BM25 score nor
    // crowd the one visible match out of `k: 1`.
    for (q, k) in [("zebra", 1), ("zebra quiet", 10), ("+zebra crossing", 5), ("\"zebra crossing\"", 3)] {
        assert_eq!(
            visible_hits(&noisy, q, &visible, k).unwrap(),
            visible_hits(&clean, q, &visible, k).unwrap(),
            "{q:?}"
        );
    }
    assert_eq!(visible_hits(&noisy, "zebra", &visible, 1).unwrap().len(), 1);
    // …while the unrestricted ranking over the same postings does see them.
    let all = noisy.fulltext_candidates("Note", "title", "zebra", deferred).unwrap();
    assert_ne!(all.score(None, 1, None).unwrap()[0].object_id, mine_noisy[0]);

    // The prefix cap counts only terms in visible documents: 64 invisible
    // `zq…` terms don't make `zq*` an error for someone who can't see them…
    assert_eq!(visible_hits(&noisy, "zq*", &visible, 10).unwrap(), vec![]);
    // …but undeferred (and unrestricted) it is still refused.
    note(&noisy, "zq999", "x", "pfx-last");
    assert!(matches!(
        noisy.fulltext_search("Note", "title", "zq*", 10, None, None),
        Err(EngineError::FulltextPrefixTooBroad { .. })
    ));
    // Visible terms still count toward the deferred cap.
    let every: HashSet<u64> = noisy.fulltext_candidates("Note", "title", "zq*", deferred).unwrap().candidate_ids().into_iter().collect();
    assert!(matches!(visible_hits(&noisy, "zq*", &every, 10), Err(EngineError::FulltextPrefixTooBroad { .. })));
}

#[test]
fn candidate_scan_charges_tombstones_and_honours_the_deadline() {
    use crate::fulltext::FulltextLimits;
    let dir = TempDir::new().unwrap();
    let db = open(&dir);
    let keep = note(&db, "needle", "x", "keep");
    let doomed: Vec<u64> = (0..50).map(|i| note(&db, "needle", "x", &format!("d{i}"))).collect();
    for id in doomed {
        db.delete("Note", id).unwrap();
    }
    // Tombstoned postings are examined work: charged, and budgeted.
    let c = db.fulltext_candidates("Note", "title", "needle", FulltextLimits::default()).unwrap();
    assert_eq!(c.candidate_ids(), vec![keep]);
    assert!(c.postings_scanned > 1, "tombstones counted: {}", c.postings_scanned);
    let tight = FulltextLimits { max_postings: Some(10), ..Default::default() };
    assert!(matches!(
        db.fulltext_candidates("Note", "title", "needle", tight),
        Err(EngineError::FulltextScanBudgetExceeded { .. })
    ));
    // A passed deadline fails closed before scanning.
    let late = FulltextLimits {
        deadline: Some(std::time::Instant::now() - std::time::Duration::from_millis(1)),
        ..Default::default()
    };
    assert!(matches!(
        db.fulltext_candidates("Note", "title", "needle", late),
        Err(EngineError::FulltextDeadlineExceeded { .. })
    ));
    // Scoring work counts every clause's walk of its postings.
    let c = db.fulltext_candidates("Note", "title", "needle needle \"needle x\"", FulltextLimits::default()).unwrap();
    assert!(c.scoring_work() >= 2, "{}", c.scoring_work());
}

#[test]
fn deferred_prefix_cap_still_has_an_absolute_scan_ceiling() {
    use crate::fulltext::{FulltextLimits, MAX_PREFIX_EXPANSION_SCAN};
    let dir = TempDir::new().unwrap();
    let db = open(&dir);
    for i in 0..=MAX_PREFIX_EXPANSION_SCAN {
        note(&db, &format!("qq{i:05}"), "x", &format!("k{i}"));
    }
    // No posting budget, no deadline (the governor-off shape): the deferred
    // scan is still refused past the absolute ceiling.
    let deferred = FulltextLimits { defer_prefix_cap: true, ..Default::default() };
    assert!(matches!(
        db.fulltext_candidates("Note", "title", "qq*", deferred),
        Err(EngineError::FulltextPrefixTooBroad { ref term, cap }) if term == "qq*" && cap == MAX_PREFIX_EXPANSION_SCAN
    ));
    // A narrower prefix under the ceiling scans (100 terms: past the visible cap of 64).
    assert!(db.fulltext_candidates("Note", "title", "qq001*", deferred).is_ok());
}

/// Phrase matching walks positions: the scan charges decoded positions before decoding
/// them, `scoring_work` charges the walk (Σ tf₀ × (words − 1)), and scoring stops at the
/// deadline — so many phrases over high-frequency documents can't run unbudgeted.
#[test]
fn phrase_position_work_is_charged_and_deadline_bounded() {
    use crate::fulltext::FulltextLimits;
    let dir = TempDir::new().unwrap();
    let db = open(&dir);
    let body = "a ".repeat(2000) + &"b ".repeat(2000);
    for i in 0..3 {
        note(&db, &body, "x", &format!("t{i}"));
    }
    // 3 postings for `b` + 3 for `a`, plus 2000 positions each for the phrase words.
    let c = db.fulltext_candidates("Note", "title", "\"b a\"", FulltextLimits::default()).unwrap();
    assert!(c.postings_scanned >= 6 + 6 * 2000, "positions charged: {}", c.postings_scanned);
    // The scan refuses before decoding past the budget.
    let tight = FulltextLimits { max_postings: Some(4000), ..Default::default() };
    assert!(matches!(
        db.fulltext_candidates("Note", "title", "\"b a\"", tight),
        Err(EngineError::FulltextScanBudgetExceeded { .. })
    ));
    // Each repeated phrase clause is charged its own position walk.
    let one = db.fulltext_candidates("Note", "title", "\"b a\"", FulltextLimits::default()).unwrap().scoring_work();
    let four = db
        .fulltext_candidates("Note", "title", "\"b a\" \"b a\" \"b a\" \"b a\"", FulltextLimits::default())
        .unwrap()
        .scoring_work();
    assert!(one >= 3 * 2000 && four >= 4 * one - 8, "{one} {four}");
    // A passed deadline stops scoring.
    let many: Vec<u64> = (0..2000).map(|i| note(&db, "b a", "x", &format!("m{i}"))).collect();
    assert_eq!(many.len(), 2000);
    let c = db.fulltext_candidates("Note", "title", "\"b a\"", FulltextLimits::default()).unwrap();
    let past = Some(std::time::Instant::now() - std::time::Duration::from_millis(1));
    assert!(matches!(c.score(None, 10, past), Err(EngineError::FulltextDeadlineExceeded { .. })));
    assert_eq!(c.score(None, 10, None).unwrap().len(), 10);
}

#[test]
fn stored_words_measure_what_a_delete_or_update_will_tombstone() {
    let dir = TempDir::new().unwrap();
    let db = open(&dir);
    let a = note(&db, "one two three", "four five", "a");
    let b = note(&db, "six", "seven eight", "b");
    assert_eq!(db.fulltext_stored_words("Note", &[a], None).unwrap(), 5);
    assert_eq!(db.fulltext_stored_words("Note", &[a, b], None).unwrap(), 8);
    // Only the fields an update touches.
    let only_title = fields(&[("title", s("x"))]);
    assert_eq!(db.fulltext_stored_words("Note", &[a, b], Some(&only_title)).unwrap(), 4);
    let non_ft = fields(&[("n", Value::I64(2))]);
    assert_eq!(db.fulltext_stored_words("Note", &[a], Some(&non_ft)).unwrap(), 0);
    assert_eq!(db.fulltext_stored_words("Owner", &[a], None).unwrap(), 0);
}
