//! The `Type.get_many([id, ...])` source, through the public parser and
//! executor (the path the server and every embedder use): its id semantics
//! match the engine's `Database::get_many`, it chains like any set source
//! (filters, traversals, ranking, writes, paging), it is governed per id, a
//! list of many thousands of ids works, and security rules apply to every
//! object it returns exactly as they do to `Type.get(id)`.

use std::sync::Arc;
use std::time::Duration;

use rhypedb_authz::{Principal, RulesProgram};
use rhypedb_engine::database::Database;
use rhypedb_engine::object::{FieldMap, Value};
use rhypedb_engine::time::Instant;
use rhypedb_engine::vectorizer::Vectorizer;
use rhypedb_query::executor::{ExecContext, QueryOutput, execute};
use rhypedb_query::parser::parse_query;
use rhypedb_query::{Governor, GovernorLimits, QueryError, QueryResult};
use rhypedb_schema::parser::parse_schema;

const SDL: &str = r#"
type Person {
    name: String
    age: u64
    ownerUid: String
    friends: [Person]
}
type Doc {
    title: String
    v: Vector<4>
}
"#;

fn open(dir: &std::path::Path) -> Arc<Database> {
    Database::open(parse_schema(SDL).unwrap(), dir).unwrap()
}

fn run(ctx: &ExecContext<'_>, q: &str) -> QueryResult<QueryOutput> {
    execute(ctx, &parse_query(q).unwrap())
}

fn person(db: &Database, name: &str, age: u64, owner: &str) -> u64 {
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String(name.into()));
    f.insert("age".into(), Value::U64(age));
    f.insert("ownerUid".into(), Value::String(owner.into()));
    db.create("Person", f).unwrap().id
}

/// The ids of a row-returning result, in result order.
fn ids(out: QueryResult<QueryOutput>) -> Vec<u64> {
    match out.unwrap() {
        QueryOutput::Objects(o) => o.iter().map(|o| o.id).collect(),
        QueryOutput::Scored(r) => r.iter().map(|(o, _)| o.id).collect(),
        QueryOutput::Single(o) => vec![o.id],
        other => panic!("expected rows, got {other:?}"),
    }
}

fn list(ids: &[u64]) -> String {
    ids.iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn friends_of(db: &Database, id: u64) -> Vec<u64> {
    db.get_links("Person", id, "friends")
        .unwrap()
        .into_iter()
        .map(|(t, _)| t)
        .collect()
}

fn age_of(db: &Database, id: u64) -> u64 {
    let mut obj = db.get("Person", id).unwrap();
    obj.ensure_fields_deserialized();
    match obj.fields.get("age") {
        Some(Value::U64(a)) => *a,
        other => panic!("{other:?}"),
    }
}

#[test]
fn ids_are_sorted_deduplicated_and_missing_ones_skipped_like_the_engine() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ctx = ExecContext::new(&db, None);
    let p: Vec<u64> = (0..5)
        .map(|i| person(&db, &format!("p{i}"), i, "u"))
        .collect();
    db.delete("Person", p[2]).unwrap();

    let asked = [p[4], p[0], p[3], p[0], 987_654_321, p[2], p[4], p[1]];
    let got = ids(run(&ctx, &format!("Person.get_many([{}])", list(&asked))));
    assert_eq!(got, vec![p[0], p[1], p[3], p[4]]);
    let engine: Vec<u64> = db
        .get_many("Person", &asked)
        .unwrap()
        .iter()
        .map(|o| o.id)
        .collect();
    assert_eq!(got, engine, "the source must match Database::get_many");

    // Rows carry their fields, like `get`.
    match run(&ctx, &format!("Person.get_many([{}])", p[1])).unwrap() {
        QueryOutput::Objects(o) => {
            assert_eq!(o[0].fields.get("name"), Some(&Value::String("p1".into())))
        }
        other => panic!("{other:?}"),
    }
    assert!(ids(run(&ctx, "Person.get_many([])")).is_empty());
    assert!(ids(run(&ctx, "Person.get_many([987654321])")).is_empty());
    // An unknown type is an error, as for any source.
    assert!(run(&ctx, "Nope.get_many([1])").is_err());
}

#[test]
fn chains_filters_traversals_and_paging() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ctx = ExecContext::new(&db, None);
    let p: Vec<u64> = (0..6)
        .map(|i| person(&db, &format!("p{i}"), i * 10, "u"))
        .collect();
    let set = format!("Person.get_many([{}])", list(&[p[5], p[1], p[3], p[4]]));

    assert_eq!(
        ids(run(&ctx, &format!("{set}.filter(.age >= 30)"))),
        vec![p[3], p[4], p[5]]
    );
    assert_eq!(ids(run(&ctx, &format!("{set}.limit(2)"))), vec![p[1], p[3]]);
    assert_eq!(
        ids(run(&ctx, &format!("{set}.offset(1).limit(2)"))),
        vec![p[3], p[4]]
    );
    assert_eq!(
        ids(run(&ctx, &format!("{set}.offset(9)"))),
        Vec::<u64>::new()
    );

    // Traversal: from the set's members to their friends.
    db.link("Person", p[1], "friends", p[0], None).unwrap();
    db.link("Person", p[3], "friends", p[2], None).unwrap();
    db.link("Person", p[0], "friends", p[5], None).unwrap(); // p0 is outside the set
    let mut friends = ids(run(&ctx, &format!("{set}.friends")));
    friends.sort_unstable();
    assert_eq!(friends, vec![p[0], p[2]]);
    assert_eq!(
        ids(run(
            &ctx,
            &format!("{set}.filter(.age == 10).friends.friends")
        )),
        vec![p[5]]
    );
}

#[test]
fn similar_ranks_only_within_the_set() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(SDL).unwrap();
    let db = Database::open(schema.clone(), dir.path()).unwrap();
    let vectorizer = Vectorizer::new(
        Arc::clone(db.storage()),
        schema,
        db.type_ids().clone(),
        db.field_ids().clone(),
    )
    .unwrap();
    let ctx = ExecContext::new(&db, Some(&vectorizer));
    let vectors: [[f32; 4]; 5] = [
        [1.0, 0.0, 0.0, 0.0], // d0: the global nearest to the query
        [0.8, 0.6, 0.0, 0.0], // d1: the nearest inside the set
        [0.0, 1.0, 0.0, 0.0], // d2
        [0.0, 0.0, 1.0, 0.0], // d3
        [0.0, 0.0, 0.0, 1.0], // d4
    ];
    let d: Vec<u64> = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(format!("d{i}")));
            let id = db.create("Doc", f).unwrap().id;
            vectorizer.ingest_vector("Doc", id, "v", v).unwrap();
            id
        })
        .collect();
    let query = "[1.0, 0.0, 0.0, 0.0]";

    // Globally d0 wins; restricted to the set, the true top-1 within it is d1.
    assert_eq!(
        ids(run(&ctx, &format!("Doc.similar(.v, {query}, k: 1)"))),
        vec![d[0]]
    );
    let set = format!("Doc.get_many([{}])", list(&[d[3], d[1], d[2]]));
    assert_eq!(
        ids(run(&ctx, &format!("{set}.similar(.v, {query}, k: 1)"))),
        vec![d[1]]
    );
    // A k larger than the set returns exactly the set's members, best first.
    let all = ids(run(&ctx, &format!("{set}.similar(.v, {query}, k: 10)")));
    assert_eq!(all.len(), 3);
    assert_eq!(all[0], d[1]);
    assert!(
        all.iter().all(|id| [d[1], d[2], d[3]].contains(id)),
        "{all:?}"
    );
    // Missing ids narrow nothing in; an all-missing set ranks nothing.
    assert!(
        ids(run(
            &ctx,
            &format!("Doc.get_many([987654]).similar(.v, {query}, k: 3)")
        ))
        .is_empty()
    );
}

#[test]
fn writes_act_on_the_existing_members_and_skip_missing_ids() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ctx = ExecContext::new(&db, None);
    let p: Vec<u64> = (0..4)
        .map(|i| person(&db, &format!("p{i}"), i, "u"))
        .collect();
    let missing = 987_654_321;

    // Update: every existing member, the missing id skipped (no ObjectNotFound).
    let set = format!("Person.get_many([{}])", list(&[p[2], missing, p[0]]));
    assert_eq!(
        ids(run(&ctx, &format!("{set}.update({{ age: 50 }})"))),
        vec![p[0], p[2]]
    );
    assert_eq!(
        (age_of(&db, p[0]), age_of(&db, p[1]), age_of(&db, p[2])),
        (50, 1, 50)
    );
    // A filter after the set is part of the guard: only the matching member is written.
    let out = run(
        &ctx,
        &format!(
            "Person.get_many([{}]).filter(.age == 1).update({{ age: 7 }})",
            list(&[p[1], p[2]])
        ),
    );
    assert_eq!(ids(out), vec![p[1]]);
    assert_eq!((age_of(&db, p[1]), age_of(&db, p[2])), (7, 50));

    // Link / unlink every member to a target.
    let link = format!(
        "Person.get_many([{}, {missing}]).link(Person.get({}))",
        list(&[p[0], p[1]]),
        p[3]
    );
    run(&ctx, &link).unwrap();
    for src in [p[0], p[1]] {
        assert_eq!(friends_of(&db, src), vec![p[3]]);
    }
    run(
        &ctx,
        &format!("Person.get_many([{}]).unlink(Person.get({}))", p[0], p[3]),
    )
    .unwrap();
    assert!(friends_of(&db, p[0]).is_empty());
    assert_eq!(friends_of(&db, p[1]), vec![p[3]]);

    // Delete: the existing members go, the missing id is no error.
    run(
        &ctx,
        &format!(
            "Person.get_many([{}, {missing}]).delete()",
            list(&[p[0], p[2]])
        ),
    )
    .unwrap();
    assert!(db.get("Person", p[0]).is_err() && db.get("Person", p[2]).is_err());
    assert!(db.get("Person", p[1]).is_ok() && db.get("Person", p[3]).is_ok());
}

fn governed(max_rows_scanned: usize) -> Governor {
    Governor::new(
        GovernorLimits {
            max_rows_scanned,
            max_duration: Duration::from_secs(60),
            ..GovernorLimits::DEFAULT
        },
        Instant::now(),
    )
}

#[test]
fn every_listed_id_is_charged_to_the_governor() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let p: Vec<u64> = (0..3)
        .map(|i| person(&db, &format!("p{i}"), i, "u"))
        .collect();
    // Ten ids (three real, seven missing) fit a budget of ten; eleven do not —
    // missing and duplicate ids are probes too.
    let mut asked = p.clone();
    asked.extend(1_000_000..1_000_007);
    let q = format!("Person.get_many([{}])", list(&asked));
    let mut ctx = ExecContext::new(&db, None);
    ctx.governor = governed(10);
    assert_eq!(ids(run(&ctx, &q)), p);
    asked.push(p[0]);
    let q = format!("Person.get_many([{}])", list(&asked));
    ctx.governor = governed(10);
    assert!(matches!(
        run(&ctx, &q),
        Err(QueryError::ResourceLimitExceeded(_))
    ));
}

#[test]
fn a_list_of_thousands_of_ids_works_under_the_default_governor() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let rows: Vec<FieldMap> = (0..10_000u64)
        .map(|i| {
            let mut f = FieldMap::new();
            f.insert("age".into(), Value::U64(i));
            f
        })
        .collect();
    let mut created: Vec<u64> = db
        .create_batch("Person", rows)
        .unwrap()
        .iter()
        .map(|o| o.id)
        .collect();
    created.sort_unstable();
    // Every id, newest first, interleaved with as many ids that don't exist.
    let mut asked: Vec<u64> = created
        .iter()
        .rev()
        .flat_map(|&id| [id, id + 1_000_000_000])
        .collect();
    asked.push(created[0]);
    let q = format!("Person.get_many([{}])", list(&asked));
    assert!(
        q.len() > 100_000,
        "a sizeable query text: {} bytes",
        q.len()
    );
    let mut ctx = ExecContext::new(&db, None);
    ctx.governor = Governor::new(GovernorLimits::DEFAULT, Instant::now());
    assert_eq!(ids(run(&ctx, &q)), created);
    assert_eq!(
        ids(run(&ctx, &format!("{q}.filter(.age < 10)"))),
        created[..10].to_vec()
    );
}

fn rules_ctx<'a>(db: &'a Database, src: &str, uid: &str) -> ExecContext<'a> {
    let mut ctx = ExecContext::new(db, None);
    ctx.rules = Some(Arc::new(RulesProgram::compile(src, db.schema()).unwrap()));
    ctx.principal = Principal::new_authenticated(uid, serde_json::Value::Null);
    ctx
}

#[test]
fn security_rules_apply_to_every_member_as_for_get() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let mine = person(&db, "mine", 1, "u1");
    let theirs = person(&db, "theirs", 2, "u2");
    let also_mine = person(&db, "also-mine", 3, "u1");
    let rules = r#"
        match Person {
            allow read: if request.auth.uid == resource.ownerUid;
            allow update, delete: if request.auth.uid == resource.ownerUid;
        }
    "#;
    let u1 = rules_ctx(&db, rules, "u1");
    let set = format!("Person.get_many([{}])", list(&[theirs, also_mine, mine]));

    // Read: unreadable members are dropped, exactly like an unreadable `get`.
    assert_eq!(ids(run(&u1, &set)), vec![mine, also_mine]);
    assert!(ids(run(&u1, &format!("Person.get({theirs})"))).is_empty());
    assert_eq!(
        ids(run(&u1, &format!("{set}.filter(.age >= 2)"))),
        vec![also_mine]
    );
    assert_eq!(ids(run(&u1, &format!("{set}.limit(1)"))), vec![mine]);

    // Write straight after the source: each named member is gated by the write rule, as a
    // point `get(id).delete()` is — a denied member refuses the statement.
    assert!(matches!(
        run(&u1, &format!("{set}.delete()")),
        Err(QueryError::PermissionDenied(_))
    ));
    assert!(matches!(
        run(&u1, &format!("Person.get({theirs}).delete()")),
        Err(QueryError::PermissionDenied(_))
    ));
    assert!(db.get("Person", theirs).is_ok());
    // Members the principal may write are written; the returned rows pass the read rule.
    let own = format!("Person.get_many([{}])", list(&[mine, also_mine]));
    assert_eq!(
        ids(run(&u1, &format!("{own}.update({{ age: 9 }})"))),
        vec![mine, also_mine]
    );
    assert_eq!(age_of(&db, also_mine), 9);
    // The owner of the other row can delete it through the same source.
    let u2 = rules_ctx(&db, rules, "u2");
    run(&u2, &format!("Person.get_many([{theirs}]).delete()")).unwrap();
    assert!(db.get("Person", theirs).is_err());
}
