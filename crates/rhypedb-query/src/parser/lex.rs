//! Cursor primitives and lexical rules: whitespace, identifiers, numbers,
//! strings, literals and object bodies.

use std::collections::HashMap;
use std::str::FromStr;

use super::Parser;
use crate::ast::Literal;
use crate::error::{QueryError, QueryResult};

impl<'a> Parser<'a> {
    pub(super) fn new(input: &'a str) -> Self {
        Self { input, pos: 0 }
    }

    pub(super) fn is_eof(&self) -> bool {
        self.pos >= self.input.len()
    }

    pub(super) fn peek(&self) -> Option<char> {
        self.input[self.pos..].chars().next()
    }

    pub(super) fn advance(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    pub(super) fn skip_ws(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.advance();
            } else {
                break;
            }
        }
    }

    pub(super) fn expect_char(&mut self, expected: char) -> QueryResult<()> {
        self.skip_ws();
        match self.advance() {
            Some(ch) if ch == expected => Ok(()),
            Some(ch) => Err(self.error(format!("expected '{expected}', got '{ch}'"))),
            None => Err(self.error(format!("expected '{expected}', got EOF"))),
        }
    }

    pub(super) fn expect_str(&mut self, s: &str) -> QueryResult<()> {
        self.skip_ws();
        if self.input[self.pos..].starts_with(s) {
            self.pos += s.len();
            Ok(())
        } else {
            Err(self.error(format!("expected '{s}'")))
        }
    }

    pub(super) fn parse_ident(&mut self) -> QueryResult<String> {
        self.skip_ws();
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_alphanumeric() || ch == '_' {
                self.advance();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.error("expected identifier"));
        }
        Ok(self.input[start..self.pos].to_string())
    }

    /// One object id (`Type.get(ID)`, a link target's `.get(ID)`, each entry
    /// of `get_many([...])`): an unsigned decimal in the full `u64` range.
    pub(super) fn parse_id(&mut self) -> QueryResult<u64> {
        self.parse_unsigned("an object id")
    }

    /// A count (`limit` / `offset` / `k` / `ef` / `rerank`): an unsigned
    /// decimal that fits a `usize`. A negative would otherwise wrap to a huge
    /// `usize` (an unbounded limit, or a `k` that overflows the vectorizer's
    /// candidate math).
    pub(super) fn parse_count(&mut self) -> QueryResult<usize> {
        self.parse_unsigned("a count")
    }

    /// An unsigned decimal integer of type `T`, the one parser behind every
    /// id and count position. `what` names the position in errors. A sign, a
    /// fraction, an exponent or an out-of-range value is a parse error, never
    /// wrapped or truncated into some other number.
    fn parse_unsigned<T: FromStr>(&mut self, what: &str) -> QueryResult<T> {
        self.skip_ws();
        match self.peek() {
            Some('-') => return Err(self.error(format!("{what} cannot be negative"))),
            Some('+') => return Err(self.error(format!("{what} takes no sign"))),
            _ => {}
        }
        let start = self.pos;
        while matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
            self.advance();
        }
        if self.pos == start {
            return Err(self.error(format!("expected {what} (an unsigned integer)")));
        }
        if matches!(self.peek(), Some('.' | 'e' | 'E')) {
            return Err(self.error(format!("{what} must be a whole number")));
        }
        self.input[start..self.pos]
            .parse()
            .map_err(|_| self.error(format!("{what} is too large")))
    }

    pub(super) fn parse_number(&mut self) -> QueryResult<Literal> {
        self.skip_ws();
        let start = self.pos;
        if self.peek() == Some('-') {
            self.advance();
        }
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                self.advance();
            } else {
                break;
            }
        }
        let mut is_float = false;
        if self.peek() == Some('.') {
            is_float = true;
            self.advance();
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() {
                    self.advance();
                } else {
                    break;
                }
            }
        }

        // Optional exponent `[eE][+-]?digits` (so `1e5`, `1.2e-3`, `-3E+2` parse
        // as floats). Only consumed when at least one exponent digit follows;
        // otherwise the `e` is left in place so a bare integer still parses.
        if matches!(self.peek(), Some('e' | 'E')) {
            let exp_start = self.pos;
            self.advance();
            if matches!(self.peek(), Some('+' | '-')) {
                self.advance();
            }
            let mut saw_digit = false;
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() {
                    saw_digit = true;
                    self.advance();
                } else {
                    break;
                }
            }
            if saw_digit {
                is_float = true;
            } else {
                self.pos = exp_start; // not a valid exponent — rewind
            }
        }

        if is_float {
            let val: f64 = self.input[start..self.pos]
                .parse()
                .map_err(|_| self.error("invalid float"))?;
            Ok(Literal::Float(val))
        } else {
            let val: i64 = self.input[start..self.pos]
                .parse()
                .map_err(|_| self.error("invalid integer"))?;
            Ok(Literal::Int(val))
        }
    }

    pub(super) fn parse_string_literal(&mut self) -> QueryResult<String> {
        self.skip_ws();
        self.expect_char('"')?;
        let mut out = String::new();
        while let Some(ch) = self.peek() {
            match ch {
                '"' => {
                    self.advance(); // consume closing quote
                    return Ok(out);
                }
                '\\' => {
                    self.advance(); // consume the backslash
                    match self.peek() {
                        Some('"') => {
                            out.push('"');
                            self.advance();
                        }
                        Some('\\') => {
                            out.push('\\');
                            self.advance();
                        }
                        Some('n') => {
                            out.push('\n');
                            self.advance();
                        }
                        Some('t') => {
                            out.push('\t');
                            self.advance();
                        }
                        Some('r') => {
                            out.push('\r');
                            self.advance();
                        }
                        // Unknown escape: preserve the backslash + char verbatim
                        // (lenient — e.g. a Windows path `C:\foo` survives).
                        Some(other) => {
                            out.push('\\');
                            out.push(other);
                            self.advance();
                        }
                        None => return Err(self.error("unterminated string (trailing backslash)")),
                    }
                }
                _ => {
                    out.push(ch);
                    self.advance();
                }
            }
        }
        Err(self.error("unterminated string"))
    }

    pub(super) fn parse_literal(&mut self) -> QueryResult<Literal> {
        self.skip_ws();
        match self.peek() {
            Some('"') => Ok(Literal::String(self.parse_string_literal()?)),
            // A raw JSON container literal (object/array) for a `Json` field.
            Some('{') | Some('[') => Ok(Literal::Json(self.parse_json_container()?)),
            Some(ch) if ch.is_ascii_digit() || ch == '-' => self.parse_number(),
            Some('t') => {
                self.expect_str("true")?;
                Ok(Literal::Bool(true))
            }
            Some('f') => {
                self.expect_str("false")?;
                Ok(Literal::Bool(false))
            }
            Some('n') => {
                self.expect_str("null")?;
                Ok(Literal::Null)
            }
            _ => Err(self.error("expected literal value")),
        }
    }

    /// Parse a raw JSON container (`{ … }` or `[ … ]`) in value position. Scans a
    /// balanced span (tracking string state + escapes so braces/brackets inside
    /// strings don't count), then hands the substring to `serde_json` for full
    /// validation. Only containers reach here; scalar JSON values are written
    /// with the ordinary string/number/bool literals and coerced by field type.
    pub(super) fn parse_json_container(&mut self) -> QueryResult<serde_json::Value> {
        self.skip_ws();
        let start = self.pos;
        let mut depth = 0usize;
        let mut in_string = false;
        let mut escaped = false;
        loop {
            let Some(ch) = self.advance() else {
                return Err(self.error("unterminated JSON literal"));
            };
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            match ch {
                '"' => in_string = true,
                '{' | '[' => depth += 1,
                '}' | ']' => {
                    // depth is ≥ 1 here (the first char opened a container).
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
        }
        let text = &self.input[start..self.pos];
        serde_json::from_str(text).map_err(|e| self.error(format!("invalid JSON literal: {e}")))
    }

    pub(super) fn parse_object(&mut self) -> QueryResult<HashMap<String, Literal>> {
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
            let value = self.parse_literal()?;
            fields.insert(name, value);

            self.skip_ws();
            if self.peek() == Some(',') {
                self.advance();
            }
        }

        Ok(fields)
    }

    pub(super) fn error(&self, msg: impl Into<String>) -> QueryError {
        QueryError::Parse {
            pos: self.pos,
            message: msg.into(),
        }
    }
}
