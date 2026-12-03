//! Migration status semantics and plan selection: id allocation, the active
//! plan for a type, and which plan a kind change may resume.

use super::test_support::*;
use super::*;

#[test]
fn migration_status_byte_roundtrips_and_semantics() {
    for s in [
        MigrationStatus::Pending,
        MigrationStatus::Running,
        MigrationStatus::Completed,
        MigrationStatus::Cancelled,
        MigrationStatus::Failed,
        MigrationStatus::AwaitingConverter,
    ] {
        assert_eq!(MigrationStatus::from_byte(s.to_byte()), Some(s));
    }
    assert_eq!(MigrationStatus::from_byte(0x7F), None);
    // Quiesce released ONLY by Completed + Cancelled; Failed holds it.
    assert!(!MigrationStatus::Completed.quiesces());
    assert!(!MigrationStatus::Cancelled.quiesces());
    assert!(MigrationStatus::Failed.quiesces());
    assert!(MigrationStatus::AwaitingConverter.quiesces());
    assert!(MigrationStatus::Running.quiesces());
    // Terminal: Completed, Cancelled, Failed (no auto-resume).
    assert!(MigrationStatus::Failed.is_terminal());
    assert!(!MigrationStatus::AwaitingConverter.is_terminal());
    assert!(MigrationStatus::Running.is_drivable());
    assert!(MigrationStatus::Pending.is_drivable());
    assert!(!MigrationStatus::Failed.is_drivable());
}

#[test]
fn next_migration_id_self_heals_against_max_plan() {
    let mut p1 = sample_plan();
    p1.plan_id = 1;
    let mut p5 = sample_plan();
    p5.plan_id = 5;
    // Counter behind the real max plan id (torn counter bump) → heal to max+1.
    assert_eq!(next_migration_id(2, &[p1.clone(), p5.clone()]), 6);
    // Counter ahead of all plans → counter+1.
    assert_eq!(next_migration_id(10, &[p1, p5]), 11);
    // Fresh DB: no plans, no counter.
    assert_eq!(next_migration_id(0, &[]), 1);
}

#[test]
fn active_plan_for_type_matches_unsettled_any_field() {
    let plan = |id: u64, field: &str, status: MigrationStatus| {
        let mut p = sample_plan();
        p.plan_id = id;
        p.type_name = "User".into();
        p.field_name = field.into();
        p.status = status;
        p
    };
    // Unsettled blocks the TYPE regardless of field (the worker rewrites
    // the whole blob); settled (Completed / Cancelled) does not.
    assert_eq!(
        active_plan_for_type(&[plan(1, "age", MigrationStatus::Running)], "User"),
        Some(("User.age".into(), 1))
    );
    // A different field of the same type still blocks.
    assert_eq!(
        active_plan_for_type(&[plan(2, "score", MigrationStatus::AwaitingConverter)], "User"),
        Some(("User.score".into(), 2))
    );
    assert_eq!(
        active_plan_for_type(&[plan(3, "age", MigrationStatus::Completed)], "User"),
        None
    );
    assert_eq!(
        active_plan_for_type(&[plan(4, "age", MigrationStatus::Cancelled)], "User"),
        None
    );
    // Different type → no match.
    assert_eq!(
        active_plan_for_type(&[plan(5, "age", MigrationStatus::Running)], "Post"),
        None
    );
}

#[test]
fn resumable_plan_for_kind_change_licenses_unsettled_matching_direction() {
    let plan = |id: u64, status: MigrationStatus, src: u8, target: u8| {
        let mut p = sample_plan();
        p.plan_id = id;
        p.type_name = "User".into();
        p.field_name = "age".into();
        p.status = status;
        p.src_kind = src;
        p.target_kind = target;
        p
    };
    use kind_byte::{SCALAR_F64, SCALAR_I64};
    // Any unsettled status (incl. Failed/AwaitingConverter) licenses the
    // exact src->target mismatch — otherwise a Failed plan bricks the type
    // (can't reopen with target schema).
    for st in [
        MigrationStatus::Running,
        MigrationStatus::Pending,
        MigrationStatus::Failed,
        MigrationStatus::AwaitingConverter,
    ] {
        assert_eq!(
            resumable_plan_for_kind_change(
                &[plan(1, st, SCALAR_I64, SCALAR_F64)],
                "User",
                "age",
                SCALAR_I64,
                SCALAR_F64
            ),
            Some(1),
            "{st:?} should license its own kind change"
        );
    }
    // Settled plan does not license.
    assert_eq!(
        resumable_plan_for_kind_change(
            &[plan(2, MigrationStatus::Completed, SCALAR_I64, SCALAR_F64)],
            "User",
            "age",
            SCALAR_I64,
            SCALAR_F64
        ),
        None
    );
    // Direction mismatch does not license (guards against masking a real
    // accidental kind change).
    assert_eq!(
        resumable_plan_for_kind_change(
            &[plan(3, MigrationStatus::Running, SCALAR_I64, SCALAR_F64)],
            "User",
            "age",
            SCALAR_I64,
            kind_byte::SCALAR_U32
        ),
        None
    );
}
