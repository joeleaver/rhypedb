use super::*;

// --- Query governor: end-to-end enforcement through real queries. ---

#[test]
fn governor_clamps_limit() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());
    for i in 0..5 {
        create_user(&db, &format!("User{i}"), 20 + i);
    }
    let limits = crate::governor::GovernorLimits {
        max_limit: 2,
        ..crate::governor::GovernorLimits::UNLIMITED
    };
    let q = parse_query("User.limit(100)").unwrap();
    match execute(&gov_ctx(&db, limits), &q).unwrap() {
        QueryOutput::Objects(objs) => {
            assert_eq!(objs.len(), 2, ".limit(100) clamped to max_limit=2")
        }
        _ => panic!("expected Objects"),
    }
}

#[test]
fn governor_forbids_unindexed_scan_over_cap() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());
    for i in 0..5 {
        create_user(&db, &format!("User{i}"), 20 + i);
    }
    let tight = crate::governor::GovernorLimits {
        max_rows_scanned: 3,
        ..crate::governor::GovernorLimits::UNLIMITED
    };
    // A type of 5 rows exceeds the 3-row budget -> fail closed BEFORE
    // materializing (the count-gate refuses it), never silently truncating.
    let err = execute(&gov_ctx(&db, tight), &parse_query("User").unwrap()).unwrap_err();
    assert!(matches!(err, QueryError::ResourceLimitExceeded(_)), "got {err:?}");
    // A leading `.limit(2)` bounds the walk itself: the listing is streamed in
    // tombstone-correct chunks and stops after 2 live rows, so it examines 2
    // rows, fits the budget, and returns exactly the first 2 (see
    // `leading_limit_stops_the_stream_at_the_first_n_live_rows` for the
    // tombstone case that once made this pushdown unsafe).
    match execute(&gov_ctx(&db, tight), &parse_query("User.limit(2)").unwrap()).unwrap() {
        QueryOutput::Objects(objs) => {
            assert_eq!(objs.iter().map(|o| o.id).collect::<Vec<_>>(), vec![1, 2])
        }
        other => panic!("expected Objects, got {other:?}"),
    }
    // A type WITHIN the budget scans fully and correctly.
    let roomy = crate::governor::GovernorLimits {
        max_rows_scanned: 10,
        ..crate::governor::GovernorLimits::UNLIMITED
    };
    match execute(&gov_ctx(&db, roomy), &parse_query("User").unwrap()).unwrap() {
        QueryOutput::Objects(objs) => assert_eq!(objs.len(), 5),
        _ => panic!("expected Objects"),
    }
}

#[test]
fn governor_scan_gate_never_truncates_across_tombstones() {
    // Regression for the adversarial-review HIGH: the old scan_type_limited
    // pushdown returned FEWER live rows than exist when leading (low-id) rows
    // were tombstoned. The count-then-scan gate must be tombstone-correct.
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());
    let mut ids = Vec::new();
    for i in 0..20 {
        ids.push(create_user(&db, &format!("User{i}"), 20 + i).id);
    }
    // Delete the 5 LOWEST ids (tombstones, pre-compaction) — the exact shape
    // that made the limited scan under-return.
    for id in ids.iter().take(5) {
        db.delete("User", *id).unwrap();
    }
    // 15 live, budget 100 -> full correct scan returns ALL 15 (not 15 minus the
    // tombstones in the low slots).
    let g = crate::governor::GovernorLimits {
        max_rows_scanned: 100,
        ..crate::governor::GovernorLimits::UNLIMITED
    };
    match execute(&gov_ctx(&db, g), &parse_query("User").unwrap()).unwrap() {
        QueryOutput::Objects(objs) => assert_eq!(objs.len(), 15, "no silent truncation"),
        _ => panic!("expected Objects"),
    }
    // And it matches the governor-disabled (embedded) result exactly.
    match execute(&ExecContext::new(&db, None), &parse_query("User").unwrap()).unwrap() {
        QueryOutput::Objects(objs) => assert_eq!(objs.len(), 15),
        _ => panic!("expected Objects"),
    }
}

#[test]
fn governor_caps_traversal_depth() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());
    let u = create_user(&db, "Root", 30);
    let limits = crate::governor::GovernorLimits {
        max_depth: 1,
        ..crate::governor::GovernorLimits::UNLIMITED
    };
    // Two hops exceeds the 1-hop budget (fires before the 2nd hop runs, so it
    // needs no graph data).
    let two_hop = format!("User.get({}).friends.friends", u.id);
    let err = execute(&gov_ctx(&db, limits), &parse_query(&two_hop).unwrap()).unwrap_err();
    assert!(matches!(err, QueryError::ResourceLimitExceeded(_)), "got {err:?}");
    // One hop is within budget.
    let one_hop = format!("User.get({}).friends", u.id);
    assert!(execute(&gov_ctx(&db, limits), &parse_query(&one_hop).unwrap()).is_ok());
}

#[test]
fn governor_caps_result_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());
    for i in 0..5 {
        create_user(&db, &format!("User{i}"), 20 + i);
    }
    // Row budget off, result ceiling = 2. A 5-row listing exceeds it.
    let limits = crate::governor::GovernorLimits {
        max_result_rows: 2,
        ..crate::governor::GovernorLimits::UNLIMITED
    };
    let err = execute(&gov_ctx(&db, limits), &parse_query("User").unwrap()).unwrap_err();
    assert!(matches!(err, QueryError::ResourceLimitExceeded(_)), "got {err:?}");
    assert!(execute(&gov_ctx(&db, limits), &parse_query("User.limit(2)").unwrap()).is_ok());
}

#[test]
fn governor_enforces_wall_clock_deadline() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());
    for i in 0..3 {
        create_user(&db, &format!("User{i}"), 20 + i);
    }
    // Arm the deadline in the past so any governor checkpoint (here: the scan's
    // row charge) trips it deterministically.
    let limits = crate::governor::GovernorLimits {
        max_duration: std::time::Duration::from_millis(1),
        ..crate::governor::GovernorLimits::UNLIMITED
    };
    let mut ctx = ExecContext::new(&db, None);
    ctx.governor =
        Governor::new(limits, std::time::Instant::now() - std::time::Duration::from_secs(1));
    let err = execute(&ctx, &parse_query("User").unwrap()).unwrap_err();
    assert!(matches!(err, QueryError::ResourceLimitExceeded(_)), "got {err:?}");
    assert!(format!("{err}").contains("time budget"));
}

#[test]
fn governor_disabled_by_default_is_unbounded() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());
    for i in 0..5 {
        create_user(&db, &format!("User{i}"), 20 + i);
    }
    // ExecContext::new => Governor::disabled(): a full listing returns all rows,
    // exactly as before the governor existed (embedded/library path unchanged).
    match execute(&ExecContext::new(&db, None), &parse_query("User").unwrap()).unwrap() {
        QueryOutput::Objects(objs) => assert_eq!(objs.len(), 5),
        _ => panic!("expected Objects"),
    }
}
