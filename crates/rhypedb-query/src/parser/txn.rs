//! The `transaction { ... }` block: an ordered list of writes committed as one.
//!
//! ```text
//! transaction = "transaction" "{" [ stmt ( ";" stmt )* [ ";" ] ] "}"
//! stmt        = "let" "$" NAME "=" IDENT ".create(" txn_object ")"
//!             | IDENT ".create(" txn_object ")"
//!             | IDENT ".get(" idref ")" ( ".filter(" predicate ")" )* "." write
//! write       = "update(" txn_object ")"
//!             | "delete()"
//!             | "link("   [ "." FIELD "," ] IDENT ".get(" idref ")" [ "," object ] ")"
//!             | "unlink(" [ "." FIELD "," ] IDENT ".get(" idref ")" ")"
//! idref       = ID | "$" NAME
//! txn_object  = "{" ( IDENT ":" ( literal | "$" NAME ) "," )* "}"
//! ```
//!
//! `$name` refers to the object the `let $name = ...` create makes. Each
//! statement is a point write: the `.filter(...)` steps, ANDed, are its guard,
//! which must hold on the object or the whole transaction aborts. Whether the
//! names resolve (bound once, before use) is checked by the executor, which
//! applies the same rules to every form of a transaction.

use std::collections::HashMap;

use super::Parser;
use crate::ast::{IdRef, Predicate, Transaction, TxnOp, TxnValue};
use crate::error::QueryResult;

/// The block's keyword.
const KEYWORD: &str = "transaction";

impl Parser<'_> {
    /// Whether the input at the cursor starts a `transaction { ... }` block
    /// (the keyword, then `{`). Nothing else can start that way: a query
    /// starts with a type name, which is never followed by `{`.
    pub(super) fn at_transaction(&self) -> bool {
        let rest = self.input[self.pos..].trim_start();
        rest.strip_prefix(KEYWORD)
            .is_some_and(|after| after.trim_start().starts_with('{'))
    }

    /// The whole block (the cursor at the keyword).
    pub(super) fn parse_transaction(&mut self) -> QueryResult<Transaction> {
        self.expect_str(KEYWORD)?;
        self.expect_char('{')?;
        let mut ops = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some('}') {
                self.advance();
                break;
            }
            ops.push(self.parse_txn_stmt()?);
            self.skip_ws();
            match self.peek() {
                Some(';') => {
                    self.advance();
                }
                Some('}') => {}
                _ => return Err(self.error("expected ';' or '}' after a transaction statement")),
            }
        }
        Ok(Transaction { ops })
    }

    fn parse_txn_stmt(&mut self) -> QueryResult<TxnOp> {
        self.skip_ws();
        let bind = if self.peek_keyword("let") {
            self.expect_str("let")?;
            let name = self.parse_ref_name()?;
            self.expect_char('=')?;
            Some(name)
        } else {
            None
        };
        let type_name = self.parse_ident()?;
        self.expect_char('.')?;
        let method = self.parse_ident()?;
        match method.as_str() {
            "create" => {
                self.expect_char('(')?;
                let fields = self.parse_txn_object()?;
                self.expect_char(')')?;
                Ok(TxnOp::Create {
                    bind,
                    type_name,
                    fields,
                })
            }
            _ if bind.is_some() => Err(self.error("only a create can be bound with `let`")),
            "get" => {
                self.expect_char('(')?;
                let id = self.parse_idref()?;
                self.expect_char(')')?;
                self.parse_txn_write(type_name, id)
            }
            other => Err(self.error(format!(
                "a transaction statement is `T.create(...)` or `T.get(id)...` followed by a \
                 write, not `.{other}`"
            ))),
        }
    }

    /// The guards and the write after `T.get(id)`.
    fn parse_txn_write(&mut self, type_name: String, id: IdRef) -> QueryResult<TxnOp> {
        let mut guard: Option<Predicate> = None;
        loop {
            self.expect_char('.')?;
            let step = self.parse_ident()?;
            match step.as_str() {
                "filter" => {
                    self.expect_char('(')?;
                    let p = self.parse_predicate()?;
                    self.expect_char(')')?;
                    guard = Some(match guard {
                        Some(prev) => Predicate::And(Box::new(prev), Box::new(p)),
                        None => p,
                    });
                }
                "update" => {
                    self.expect_char('(')?;
                    let fields = self.parse_txn_object()?;
                    self.expect_char(')')?;
                    return Ok(TxnOp::Update {
                        type_name,
                        id,
                        fields,
                        guard,
                    });
                }
                "delete" => {
                    self.expect_char('(')?;
                    self.expect_char(')')?;
                    return Ok(TxnOp::Delete {
                        type_name,
                        id,
                        guard,
                    });
                }
                "link" | "unlink" => {
                    self.expect_char('(')?;
                    let field_name = self.parse_txn_link_field()?;
                    let target_type = self.parse_ident()?;
                    self.expect_char('.')?;
                    self.expect_str("get")?;
                    self.expect_char('(')?;
                    let target = self.parse_idref()?;
                    self.expect_char(')')?;
                    self.skip_ws();
                    let is_link = step == "link";
                    let edge_fields = if is_link && self.peek() == Some(',') {
                        self.advance();
                        self.parse_object()?
                    } else {
                        HashMap::new()
                    };
                    self.expect_char(')')?;
                    return Ok(if is_link {
                        TxnOp::Link {
                            source_type: type_name,
                            source: id,
                            field_name,
                            target_type,
                            target,
                            edge_fields,
                            guard,
                        }
                    } else {
                        TxnOp::Unlink {
                            source_type: type_name,
                            source: id,
                            field_name,
                            target_type,
                            target,
                            guard,
                        }
                    });
                }
                other => {
                    return Err(self.error(format!(
                        "`.{other}` is not allowed in a transaction: a statement is \
                         `T.get(id)`, optional `.filter(...)` guards, then one of \
                         `.update`, `.delete`, `.link`, `.unlink`"
                    )));
                }
            }
        }
    }

    /// An optional leading `.field,` in `.link(...)` / `.unlink(...)`.
    fn parse_txn_link_field(&mut self) -> QueryResult<Option<String>> {
        self.skip_ws();
        if self.peek() != Some('.') {
            return Ok(None);
        }
        self.advance();
        let field = self.parse_ident()?;
        self.expect_char(',')?;
        Ok(Some(field))
    }

    /// An object id or a `$name` reference.
    fn parse_idref(&mut self) -> QueryResult<IdRef> {
        self.skip_ws();
        if self.peek() == Some('$') {
            Ok(IdRef::Ref(self.parse_ref_name()?))
        } else {
            Ok(IdRef::Id(self.parse_id()?))
        }
    }

    /// `$name`, returning `name`.
    fn parse_ref_name(&mut self) -> QueryResult<String> {
        self.expect_char('$')?;
        // No whitespace between `$` and the name.
        if !self.peek().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            return Err(self.error("expected a name after '$'"));
        }
        self.parse_ident()
    }

    /// An object body whose values may also be `$name` references.
    fn parse_txn_object(&mut self) -> QueryResult<HashMap<String, TxnValue>> {
        self.expect_char('{')?;
        let mut fields = HashMap::new();
        loop {
            self.skip_ws();
            if self.peek() == Some('}') {
                self.advance();
                break;
            }
            let name = self.parse_ident()?;
            self.expect_char(':')?;
            self.skip_ws();
            let value = if self.peek() == Some('$') {
                TxnValue::Ref(self.parse_ref_name()?)
            } else {
                TxnValue::Lit(self.parse_literal()?)
            };
            if fields.insert(name.clone(), value).is_some() {
                return Err(self.error(format!("field '{name}' is given twice")));
            }
            self.skip_ws();
            if self.peek() == Some(',') {
                self.advance();
            }
        }
        Ok(fields)
    }

    /// Whether the cursor is at the word `kw` followed by whitespace or `$`, so
    /// neither a type `letter` nor a type `let` (`let.get(1)`) is taken for it.
    fn peek_keyword(&self, kw: &str) -> bool {
        self.input[self.pos..]
            .strip_prefix(kw)
            .is_some_and(|rest| rest.starts_with(|c: char| c.is_whitespace() || c == '$'))
    }
}

#[cfg(test)]
#[path = "txn_tests.rs"]
mod tests;
