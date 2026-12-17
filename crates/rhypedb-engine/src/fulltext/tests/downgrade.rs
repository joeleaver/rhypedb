//! A downgrade to a rhypedb from before GH #98 part-way through the layout
//! migration, and the upgrade after it.
//!
//! The older release is emulated faithfully. Its marker decoding and its
//! open-time decision ([`pre_98`]) are copied verbatim from master `fc35f40`
//! and applied to the stored marker bytes. What it then does (a backfill
//! and a sweep in the fixed layout) is what this build does with the fixed
//! layout pinned, except that its sweep never sees compact rows; so those
//! are set aside before that run and put back after it.

use super::*;
use crate::database::fulltext_test_layout;
use crate::fulltext::BuildState;

/// The older release's marker handling, copied from master `fc35f40`
/// (`fulltext/build.rs` and `database/fulltext_build/plan.rs`).
mod pre_98 {
    use bytes::Bytes;

    use crate::fulltext::BuildState;

    const MARKER_FORMAT: u8 = 1;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct BuildMarker {
        pub state: BuildState,
        pub generation: u32,
        pub cursor: u64,
        pub positions: bool,
        pub stale_generations: bool,
        pub analyzer: String,
    }

    impl BuildMarker {
        pub fn encode(&self) -> Bytes {
            let mut out = Vec::with_capacity(1 + 1 + 4 + 8 + 1 + 1 + 2 + self.analyzer.len());
            out.push(MARKER_FORMAT);
            out.push(self.state as u8);
            out.extend_from_slice(&self.generation.to_be_bytes());
            out.extend_from_slice(&self.cursor.to_be_bytes());
            out.push(self.positions as u8);
            out.push(self.stale_generations as u8);
            out.extend_from_slice(&(self.analyzer.len() as u16).to_be_bytes());
            out.extend_from_slice(self.analyzer.as_bytes());
            Bytes::from(out)
        }

        pub fn decode(bytes: &[u8]) -> Option<Self> {
            if bytes.len() < 18 || bytes[0] != MARKER_FORMAT {
                return None;
            }
            let state = BuildState::from_byte(bytes[1])?;
            let generation = u32::from_be_bytes(bytes[2..6].try_into().ok()?);
            let cursor = u64::from_be_bytes(bytes[6..14].try_into().ok()?);
            let positions = match bytes[14] {
                0 => false,
                1 => true,
                _ => return None,
            };
            let stale_generations = match bytes[15] {
                0 => false,
                1 => true,
                _ => return None,
            };
            let len = u16::from_be_bytes(bytes[16..18].try_into().ok()?) as usize;
            if bytes.len() != 18 + len {
                return None;
            }
            let analyzer = std::str::from_utf8(&bytes[18..]).ok()?.to_string();
            Some(Self {
                state,
                generation,
                cursor,
                positions,
                stale_generations,
                analyzer,
            })
        }

        pub fn matches_config(&self, analyzer: &str, positions: bool) -> bool {
            self.analyzer == analyzer && self.positions == positions
        }
    }

    /// `plan_fulltext_open`'s decision for a field that still has its
    /// directive (before the empty-type shortcut, which does not apply to a
    /// type with objects). A marker it cannot decode was deleted and is
    /// `None` here.
    pub fn plan(prior: Option<BuildMarker>, definition: &str, positions: bool) -> BuildMarker {
        match prior {
            Some(m) if m.matches_config(definition, positions) && m.state != BuildState::Dropping => m,
            Some(m) => BuildMarker {
                state: BuildState::Building,
                generation: m.generation.wrapping_add(1),
                cursor: 0,
                positions,
                stale_generations: true,
                analyzer: definition.to_string(),
            },
            None => BuildMarker {
                state: BuildState::Building,
                generation: 0,
                cursor: 0,
                positions,
                stale_generations: false,
                analyzer: definition.to_string(),
            },
        }
    }
}

/// Every live row (posting and document) of `Note`'s full-text fields in
/// one layout.
fn rows_in(db: &Database, layout: FulltextLayout) -> Vec<(bytes::Bytes, bytes::Bytes)> {
    let type_id = db.type_ids()["Note"];
    let snap = db.storage().read_snapshot();
    let mut rows = Vec::new();
    for field in ["title", "body"] {
        let field_id = db.field_ids()[&format!("Note.{field}")];
        for prefix in layout.all_generations_prefixes(type_id, field_id) {
            rows.extend(db.storage().scan_prefix_at(&snap, &prefix).unwrap());
        }
    }
    rows
}

/// Open the store as the older release does: its decision on each stored
/// marker, then its backfill and sweep, which touch no compact row.
/// `during` runs while that release owns the store, after its rebuild.
///
/// The stored markers are read through a database of this build that runs
/// no builder: it leaves a marker of the current layout as it is.
fn as_pre_98_release(dir: &TempDir, during: impl FnOnce(&Database)) {
    let compact_rows = {
        let db = open_no_build(dir, SCHEMA);
        let compact_rows = rows_in(&db, FulltextLayout::Compact);
        let snap = db.storage().read_snapshot();
        let mut txn = db.storage().begin_txn();
        for (key, value) in db
            .storage()
            .scan_prefix_at(&snap, &KeyBuilder::catalog_fulltext_marker_prefix())
            .unwrap()
        {
            let prior = pre_98::BuildMarker::decode(&value)
                .expect("the older release decodes every marker this build writes");
            let (_, field_id) = KeyBuilder::catalog_fulltext_marker_ids(&key).unwrap();
            let field = ["title", "body"]
                .into_iter()
                .find(|f| db.field_ids()[&format!("Note.{f}")] == field_id)
                .unwrap();
            let ff = db.fulltext_field("Note", field).unwrap();
            let decided = pre_98::plan(Some(prior.clone()), ff.analyzer.definition(), ff.positions);
            assert_eq!(
                (decided.generation, decided.stale_generations, decided.state),
                (prior.generation + 1, true, BuildState::Building),
                "the older release must take its analyzer-change path, not reuse {prior:?}"
            );
            db.storage().put(&mut txn, &key, decided.encode()).unwrap();
        }
        db.storage().commit(&mut txn).unwrap();
        compact_rows
    };
    fulltext_test_layout::with(FulltextLayout::Fixed, || {
        let db = open(dir);
        assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
        let mut txn = db.storage().begin_txn();
        db.storage().put_batch(&mut txn, &compact_rows).unwrap();
        db.storage().commit(&mut txn).unwrap();
        during(&db);
    });
}

/// A store migrating to the compact layout is downgraded before the
/// migration ends, with writes on both sides: the older release serves
/// exactly a clean build's results, and so does this build after the
/// upgrade back, with every leftover row swept.
#[test]
fn a_downgrade_mid_migration_serves_correct_results_both_ways() {
    let dir = TempDir::new().unwrap();
    let mut rows: Vec<(u64, Option<String>, String)> = Vec::new();
    // A store as a rhypedb from before #98 left it.
    fulltext_test_layout::with(FulltextLayout::Fixed, || {
        let db = open(&dir);
        for i in 0..40u64 {
            let title = format!("invoice {i} common w{}", i % 7);
            let id = note(&db, &title, "b", &format!("t{i}"));
            rows.push((id, Some(title), format!("t{i}")));
        }
    });
    let set_title = |rows: &mut Vec<(u64, Option<String>, String)>, id: u64, t: &str| {
        rows.iter_mut().find(|r| r.0 == id).unwrap().1 = Some(t.into());
    };
    let (edited, deleted, edited_old) = (rows[3].0, rows[4].0, rows[5].0);

    // This build opens it and is stopped before its backfill: the marker is
    // compact, generation 1, and the edits below reach the compact rows only.
    let db = open_no_build(&dir, SCHEMA);
    for (_, m) in markers(&db) {
        assert_eq!((m.layout, m.generation, m.state), (FulltextLayout::Compact, 1, BuildState::Building));
    }
    db.update("Note", edited, fields(&[("title", s("rewritten upgrade"))])).unwrap();
    set_title(&mut rows, edited, "rewritten upgrade");
    db.delete("Note", deleted).unwrap();
    rows.retain(|r| r.0 != deleted);
    drop(db);

    // The older release.
    as_pre_98_release(&dir, |db| {
        let expected: Vec<(u64, Option<&str>, &str)> =
            rows.iter().map(|(id, t, tag)| (*id, t.as_deref(), tag.as_str())).collect();
        let (_clean_dir, clean) = clean_build(SCHEMA, &expected);
        for (field, q) in [("title", "invoice"), ("title", "rewritten"), ("title", "\"invoice 4\""), ("title", "w3"), ("body", "b")] {
            assert_eq!(scored(db, field, q), scored(&clean, field, q), "older release, {field}: {q}");
        }
        assert_eq!(ids(db, "title", "upgrade", 5), vec![edited]);
        // An edit the compact rows never see.
        db.update("Note", edited_old, fields(&[("title", s("rewritten downgrade"))])).unwrap();
    });
    set_title(&mut rows, edited_old, "rewritten downgrade");

    // And this build again.
    let db = open(&dir);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    for (_, m) in markers(&db) {
        // The older release went to 2; the compact leftovers sit at 1.
        assert_eq!(
            (m.layout, m.generation, m.state, m.stale_generations),
            (FulltextLayout::Compact, 3, BuildState::Built, false)
        );
    }
    let expected: Vec<(u64, Option<&str>, &str)> =
        rows.iter().map(|(id, t, tag)| (*id, t.as_deref(), tag.as_str())).collect();
    let (_clean_dir, clean) = clean_build(SCHEMA, &expected);
    for field in ["title", "body"] {
        assert_eq!(raw_rows(&db, field), raw_rows(&clean, field), "{field}");
        assert_eq!(stats(&db, field), stats(&clean, field), "{field}");
    }
    assert!(rows_in(&db, FulltextLayout::Fixed).is_empty());
    for (field, q) in [("title", "invoice"), ("title", "rewritten"), ("title", "upgrade"), ("title", "downgrade"), ("body", "b")] {
        assert_eq!(scored(&db, field, q), scored(&clean, field, q), "{field}: {q}");
    }
    assert_eq!(ids(&db, "title", "downgrade", 5), vec![edited_old]);
}
