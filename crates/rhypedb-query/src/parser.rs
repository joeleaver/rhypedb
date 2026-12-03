use crate::ast::*;
use crate::error::{QueryError, QueryResult};

mod id_list;
mod lex;
mod link;
mod order;
mod predicate;
mod txn;

/// Parse a query string into a Query AST.
///
/// Grammar (informal):
/// ```text
/// query     = source ("." step)*
/// source    = IDENT ".get(" ID ")"
///           | IDENT ".get_many([" (ID ("," ID)* [","])? "])"
///           | IDENT ".filter(" predicate ")"
///           | IDENT ".create(" object ")"
///           | IDENT
/// step      = "filter(" predicate ")"
///           | "similar(" field "," vector "," "k:" INT ("," ("ef"|"rerank") ":" INT)* ")"
///           | "matches(" field "," STRING "," "k:" INT ")"
///           | "update(" object ")"
///           | "delete()"
///           | "link(" ["." FIELD ","] IDENT ".get(" ID ")" ["," object] ")"
///           | "unlink(" ["." FIELD ","] IDENT ".get(" ID ")" ")"
///           | "order_by(" "." FIELD ["," ("asc"|"desc")] ")"
///           | "after(" STRING ")"
///           | "limit(" INT ")"
///           | "offset(" INT ")"
///           | IDENT                          (traverse)
/// predicate = "." FIELD_PATH OP literal
///           | "." FIELD_PATH ".contains(" STRING ")"
/// object    = "{" (IDENT ":" literal ",")* "}"
/// literal   = STRING | INT | FLOAT | "true" | "false" | "null"
/// ID        = unsigned decimal in the u64 range (no sign, fraction or exponent)
/// ```
pub fn parse_query(input: &str) -> QueryResult<Query> {
    let mut p = Parser::new(input);
    let query = p.parse_query()?;
    p.skip_ws();
    if !p.is_eof() {
        return Err(p.error("unexpected trailing input"));
    }
    Ok(query)
}

/// Parse a statement: a query (as [`parse_query`]) or a `transaction { ... }`
/// block (see the `txn` module for its grammar).
pub fn parse_statement(input: &str) -> QueryResult<Statement> {
    let mut p = Parser::new(input);
    let statement = if p.at_transaction() {
        Statement::Transaction(p.parse_transaction()?)
    } else {
        Statement::Query(p.parse_query()?)
    };
    p.skip_ws();
    if !p.is_eof() {
        return Err(p.error("unexpected trailing input"));
    }
    Ok(statement)
}

/// Parse a predicate on its own, as `.filter(...)` takes it (`.rev == 3 && .open == true`).
/// The wire form of a transaction writes an operation's guard this way.
pub fn parse_predicate(input: &str) -> QueryResult<Predicate> {
    let mut p = Parser::new(input);
    p.skip_ws();
    let predicate = p.parse_predicate()?;
    p.skip_ws();
    if !p.is_eof() {
        return Err(p.error("unexpected trailing input"));
    }
    Ok(predicate)
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
}

impl Parser<'_> {
    fn parse_query(&mut self) -> QueryResult<Query> {
        let source = self.parse_source()?;
        let mut steps = Vec::new();

        // Pipeline semantics: steps apply left-to-right, so `.limit(N).offset(M)`
        // means "take N then skip M" (= N-M rows) — almost always a pagination
        // mistake. Reject an offset that follows a limit on the SAME collection.
        // A `traverse`/`similar` in between changes which collection limit and
        // offset act on, so it resets the check. `.offset(M).limit(N)` reads as
        // "skip M, take N" and yields the expected page.
        let mut saw_limit = false;
        loop {
            self.skip_ws();
            if self.peek() != Some('.') {
                break;
            }

            self.advance(); // consume '.'

            self.skip_ws();
            let ident = self.parse_ident()?;

            self.skip_ws();
            let step = if self.peek() == Some('(') {
                self.parse_function_step(&ident)?
            } else {
                // Bare identifier = relationship traversal.
                Step::Traverse {
                    field_name: ident,
                }
            };

            match &step {
                Step::Limit { .. } => saw_limit = true,
                Step::Traverse { .. } | Step::Similar { .. } | Step::Matches { .. } => {
                    saw_limit = false
                }
                Step::Offset { .. } if saw_limit => {
                    return Err(self.error(
                        "`.offset(...)` must come before `.limit(...)`: `.limit(N).offset(M)` \
                         takes N rows then skips M. For pagination use `.offset(M).limit(N)`.",
                    ));
                }
                _ => {}
            }

            steps.push(step);
        }

        order::check_order_steps(&source, &steps).map_err(|message| self.error(message))?;
        Ok(Query { source, steps })
    }

    fn parse_source(&mut self) -> QueryResult<Source> {
        let type_name = self.parse_ident()?;

        self.skip_ws();
        if self.peek() != Some('.') {
            return Ok(Source::All { type_name });
        }

        let saved = self.pos;
        self.advance(); // consume '.'

        let method = self.parse_ident()?;
        self.skip_ws();

        match method.as_str() {
            "get" => {
                self.expect_char('(')?;
                let id = self.parse_id()?;
                self.expect_char(')')?;
                Ok(Source::Get { type_name, id })
            }
            "get_many" => {
                // Type.get_many([id, ...])
                self.expect_char('(')?;
                let ids = self.parse_id_list()?;
                self.expect_char(')')?;
                Ok(Source::GetMany { type_name, ids })
            }
            "filter" => {
                self.expect_char('(')?;
                let predicate = self.parse_predicate()?;
                self.expect_char(')')?;
                Ok(Source::Filter {
                    type_name,
                    predicate,
                })
            }
            "create" => {
                self.expect_char('(')?;
                let fields = self.parse_object()?;
                self.expect_char(')')?;
                Ok(Source::Create { type_name, fields })
            }
            "create_batch" => {
                // Type.create_batch([{...}, {...}, ...])
                self.expect_char('(')?;
                self.skip_ws();
                self.expect_char('[')?;
                let mut rows = Vec::new();
                self.skip_ws();
                if self.peek() != Some(']') {
                    rows.push(self.parse_object()?);
                    self.skip_ws();
                    while self.peek() == Some(',') {
                        self.advance();
                        self.skip_ws();
                        // Allow a trailing comma before ']'.
                        if self.peek() == Some(']') {
                            break;
                        }
                        rows.push(self.parse_object()?);
                        self.skip_ws();
                    }
                }
                self.expect_char(']')?;
                self.skip_ws();
                self.expect_char(')')?;
                Ok(Source::CreateBatch { type_name, rows })
            }
            _ => {
                // Not a source-level method — backtrack and treat as Type.traverse.
                self.pos = saved;
                Ok(Source::All { type_name })
            }
        }
    }

    fn parse_function_step(&mut self, name: &str) -> QueryResult<Step> {
        match name {
            "filter" => {
                self.expect_char('(')?;
                let predicate = self.parse_predicate()?;
                self.expect_char(')')?;
                Ok(Step::Filter { predicate })
            }
            "similar" => {
                self.expect_char('(')?;
                self.expect_char('.')?;
                let field_name = self.parse_ident()?;
                self.expect_char(',')?;

                // Detect text string vs raw vector.
                self.skip_ws();
                let query = if self.peek() == Some('"') {
                    SimilarQuery::Text(self.parse_string_literal()?)
                } else {
                    SimilarQuery::Vector(self.parse_vector_literal()?)
                };

                self.expect_char(',')?;
                self.skip_ws();
                self.expect_str("k:")?;
                let k = self.parse_count()?;

                // Optional trailing named params: `, ef: N` and `, rerank: N`,
                // in any order. A bare `.similar(.f, q, k: N)` parses exactly as
                // before (the loop sees no comma and exits immediately).
                let mut ef = None;
                let mut rerank = None;
                loop {
                    self.skip_ws();
                    if self.peek() != Some(',') {
                        break;
                    }
                    self.advance(); // consume ','
                    self.skip_ws();
                    if self.peek() == Some(')') {
                        break; // tolerate a trailing comma
                    }
                    let name = self.parse_ident()?;
                    self.skip_ws();
                    self.expect_char(':')?;
                    let n = self.parse_count()?;
                    match name.as_str() {
                        "ef" => {
                            if ef.is_some() {
                                return Err(self.error("duplicate 'ef' parameter"));
                            }
                            if n == 0 {
                                return Err(self.error("ef must be >= 1"));
                            }
                            ef = Some(n);
                        }
                        "rerank" => {
                            if rerank.is_some() {
                                return Err(self.error("duplicate 'rerank' parameter"));
                            }
                            rerank = Some(n);
                        }
                        other => {
                            return Err(self.error(format!(
                                "unknown similar() parameter '{other}' \
                                 (expected 'ef' or 'rerank')"
                            )));
                        }
                    }
                }
                self.expect_char(')')?;
                Ok(Step::Similar {
                    field_name,
                    query,
                    k,
                    ef,
                    rerank,
                })
            }
            "matches" => {
                self.expect_char('(')?;
                self.skip_ws();
                self.expect_char('.')?;
                let field_name = self.parse_ident()?;
                self.skip_ws();
                self.expect_char(',')?;
                self.skip_ws();
                if self.peek() != Some('"') {
                    return Err(self.error("matches() query must be a string literal"));
                }
                let query = self.parse_string_literal()?;
                self.skip_ws();
                self.expect_char(',')?;
                self.skip_ws();
                self.expect_str("k:")?;
                let k = self.parse_count()?;
                self.skip_ws();
                if self.peek() == Some(',') {
                    self.advance();
                    self.skip_ws();
                    if self.peek() != Some(')') {
                        let name = self.parse_ident()?;
                        return Err(self.error(format!(
                            "unknown matches() parameter '{name}' (only `k:` is accepted)"
                        )));
                    }
                }
                self.expect_char(')')?;
                Ok(Step::Matches {
                    field_name,
                    query,
                    k,
                })
            }
            "update" => {
                self.expect_char('(')?;
                let fields = self.parse_object()?;
                self.expect_char(')')?;
                Ok(Step::Update { fields })
            }
            "delete" => {
                self.expect_char('(')?;
                self.expect_char(')')?;
                Ok(Step::Delete)
            }
            "link" => self.parse_link_args(),
            "unlink" => self.parse_unlink_args(),
            "order_by" => self.parse_order_by_args(),
            "after" => {
                self.expect_char('(')?;
                self.skip_ws();
                let cursor = self.parse_string_literal()?;
                self.expect_char(')')?;
                Ok(Step::After { cursor })
            }
            "limit" => {
                self.expect_char('(')?;
                let count = self.parse_count()?;
                self.expect_char(')')?;
                Ok(Step::Limit { count })
            }
            "offset" => {
                self.expect_char('(')?;
                let count = self.parse_count()?;
                self.expect_char(')')?;
                Ok(Step::Offset { count })
            }
            _ => Err(QueryError::UnknownFunction(name.into())),
        }
    }
}

#[cfg(test)]
mod order_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod unsigned_tests;
