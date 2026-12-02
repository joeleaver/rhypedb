//! Predicates (`.filter(...)` bodies) and vector literals.

use super::Parser;
use crate::ast::*;
use crate::error::QueryResult;

impl Parser<'_> {
    /// Predicate grammar with standard boolean precedence (`&&` binds tighter
    /// than `||`) and parenthesized grouping, both left-associative:
    /// ```text
    /// predicate = and_term ("||" | "or" and_term)*
    /// and_term  = factor   ("&&" | "and" factor)*
    /// factor    = "(" predicate ")" | atom
    /// ```
    pub(super) fn parse_predicate(&mut self) -> QueryResult<Predicate> {
        let mut left = self.parse_and_term()?;
        loop {
            self.skip_ws();
            let remaining = &self.input[self.pos..];
            if remaining.starts_with("||") {
                self.pos += 2;
            } else if remaining.starts_with("or ") {
                self.pos += 3;
            } else {
                break;
            }
            let right = self.parse_and_term()?;
            left = Predicate::Or(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    pub(super) fn parse_and_term(&mut self) -> QueryResult<Predicate> {
        let mut left = self.parse_predicate_factor()?;
        loop {
            self.skip_ws();
            let remaining = &self.input[self.pos..];
            if remaining.starts_with("&&") {
                self.pos += 2;
            } else if remaining.starts_with("and ") {
                self.pos += 4;
            } else {
                break;
            }
            let right = self.parse_predicate_factor()?;
            left = Predicate::And(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    pub(super) fn parse_predicate_factor(&mut self) -> QueryResult<Predicate> {
        self.skip_ws();
        if self.peek() == Some('(') {
            self.advance(); // consume '('
            let inner = self.parse_predicate()?;
            self.expect_char(')')?;
            Ok(inner)
        } else {
            self.parse_predicate_atom()
        }
    }

    pub(super) fn parse_predicate_atom(&mut self) -> QueryResult<Predicate> {
        self.expect_char('.')?;

        // Parse field path (e.g., "name" or "tags.name").
        let mut path = self.parse_ident()?;
        while self.peek() == Some('.') {
            let saved = self.pos;
            self.advance();
            // Check if next is an ident (part of field path) or something else.
            if let Some(ch) = self.peek() {
                if ch.is_alphabetic() || ch == '_' {
                    let next = self.parse_ident()?;
                    // A `.contains(` segment is the predicate method, not part
                    // of the path — stop here and let the atom parser take it.
                    if next == "contains" && self.peek() == Some('(') {
                        self.pos = saved;
                        break;
                    }
                    // Check if the next thing is an operator — if so, this was the field path.
                    self.skip_ws();
                    let ahead = &self.input[self.pos..];
                    if ahead.starts_with("==")
                        || ahead.starts_with("!=")
                        || ahead.starts_with("<=")
                        || ahead.starts_with(">=")
                        || ahead.starts_with('<')
                        || ahead.starts_with('>')
                        || ahead.starts_with(".contains(")
                    {
                        path = format!("{path}.{next}");
                    } else {
                        // Not a comparison — backtrack, this dot was something else.
                        self.pos = saved;
                        break;
                    }
                } else {
                    self.pos = saved;
                    break;
                }
            } else {
                self.pos = saved;
                break;
            }
        }

        self.skip_ws();
        // `.field.contains("needle")` — the substring predicate method.
        if self.input[self.pos..].starts_with(".contains(") {
            self.pos += ".contains(".len();
            self.skip_ws();
            if self.peek() != Some('"') {
                return Err(self.error("contains() takes a string literal"));
            }
            let needle = self.parse_string_literal()?;
            self.skip_ws();
            self.expect_char(')')?;
            return Ok(Predicate::Contains {
                field_path: path,
                needle,
            });
        }
        let op = self.parse_compare_op()?;
        let value = self.parse_literal()?;

        Ok(Predicate::Compare {
            field_path: path,
            op,
            value,
        })
    }

    pub(super) fn parse_compare_op(&mut self) -> QueryResult<CompareOp> {
        self.skip_ws();
        let remaining = &self.input[self.pos..];

        if remaining.starts_with("==") {
            self.pos += 2;
            Ok(CompareOp::Eq)
        } else if remaining.starts_with("!=") {
            self.pos += 2;
            Ok(CompareOp::Ne)
        } else if remaining.starts_with("<=") {
            self.pos += 2;
            Ok(CompareOp::Le)
        } else if remaining.starts_with(">=") {
            self.pos += 2;
            Ok(CompareOp::Ge)
        } else if remaining.starts_with('<') {
            self.pos += 1;
            Ok(CompareOp::Lt)
        } else if remaining.starts_with('>') {
            self.pos += 1;
            Ok(CompareOp::Gt)
        } else {
            Err(self.error("expected comparison operator"))
        }
    }

    pub(super) fn parse_vector_literal(&mut self) -> QueryResult<Vec<f32>> {
        self.expect_char('[')?;
        let mut values = Vec::new();

        loop {
            self.skip_ws();
            if self.peek() == Some(']') {
                self.advance();
                break;
            }

            let lit = self.parse_number()?;
            let val = match lit {
                Literal::Float(f) => f as f32,
                Literal::Int(i) => i as f32,
                _ => return Err(self.error("expected number in vector")),
            };
            values.push(val);

            self.skip_ws();
            if self.peek() == Some(',') {
                self.advance();
            }
        }

        Ok(values)
    }
}
