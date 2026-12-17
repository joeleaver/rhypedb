use super::*;
use crate::parser::parse_query;
use rhypedb_engine::object::{FieldMap, Value};
use rhypedb_schema::parser::parse_schema;

mod and_driver;
mod and_equivalence;
mod covers;
mod filter;
mod governor;
mod ordered;
mod planner;
mod read_holds;
mod scan;
mod search;
mod traverse_fusion;
mod write;

/// 1:1 fusion reads each source's to-one peer id out of the bytes it carries
/// (a reverse-edge cover, or a covered object). These pin that a peer missing
/// from those bytes is resolved through the edge index rather than dropped,
/// and that relinks are reflected — the two ways it used to return the wrong
/// targets.
mod fusion_peer;

fn test_db(dir: &std::path::Path) -> std::sync::Arc<Database> {
    let schema = parse_schema(
        r#"
            type User {
                name: String
                age: u32
                active: Bool
                friends: [User] @on_delete(remove)
            }
            "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

fn create_user(db: &Database, name: &str, age: u32) -> Object {
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String(name.into()));
    f.insert("age".into(), Value::U32(age));
    f.insert("active".into(), Value::Bool(true));
    db.create("User", f).unwrap()
}

fn product_db(dir: &std::path::Path) -> std::sync::Arc<Database> {
    let schema = parse_schema(
        r#"
            type Product {
                name: String
                price: f64
                big: u64
                rating: i32
                delta: i64
            }
            "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

/// A context with the governor armed from `limits` (deadline relative to now).
fn gov_ctx<'a>(
    db: &'a Database,
    limits: crate::governor::GovernorLimits,
) -> ExecContext<'a> {
    let mut ctx = ExecContext::new(db, None);
    ctx.governor = Governor::new(limits, rhypedb_engine::time::Instant::now());
    ctx
}
