//! `.order_by(.field[, asc|desc])` and the rules on where ordering steps may
//! sit in a pipeline.

use super::Parser;
use crate::ast::{Source, Step};
use crate::error::QueryResult;

impl Parser<'_> {
    /// The arguments of `.order_by(...)`, after its name.
    pub(super) fn parse_order_by_args(&mut self) -> QueryResult<Step> {
        self.expect_char('(')?;
        self.expect_char('.')?;
        let field_name = self.parse_ident()?;
        self.skip_ws();
        let descending = if self.peek() == Some(',') {
            self.advance();
            self.skip_ws();
            let at = self.pos;
            match self.parse_ident()?.as_str() {
                "asc" => false,
                "desc" => true,
                other => {
                    self.pos = at;
                    return Err(self.error(format!(
                        "`.order_by` takes `asc` or `desc` after the field, not `{other}`"
                    )));
                }
            }
        } else {
            false
        };
        self.expect_char(')')?;
        Ok(Step::OrderBy { field_name, descending })
    }
}

/// Where ordering steps may sit:
///
/// * one `.order_by` per query, on a set (not on a create) and not after a
///   ranked step (`.similar` / `.matches` order their rows by score);
/// * after it, only `.after(...)` (directly after it, at most once), then
///   `.offset` and `.limit`: a page is the end of a pipeline;
/// * `.after` only right after `.order_by`.
pub(super) fn check_order_steps(source: &Source, steps: &[Step]) -> Result<(), String> {
    let Some(at) = steps.iter().position(|s| matches!(s, Step::OrderBy { .. })) else {
        return match steps.iter().any(|s| matches!(s, Step::After { .. })) {
            true => Err("`.after(...)` must directly follow `.order_by(...)`".into()),
            false => Ok(()),
        };
    };
    if matches!(source, Source::Create { .. } | Source::CreateBatch { .. }) {
        return Err("`.order_by(...)` orders a set of rows; a create returns one object".into());
    }
    if steps[..at].iter().any(|s| matches!(s, Step::Similar { .. } | Step::Matches { .. })) {
        return Err("`.order_by(...)` cannot follow `.similar(...)` or `.matches(...)`: \
                    their rows are ordered by score"
            .into());
    }
    if steps[..at].iter().any(|s| matches!(s, Step::After { .. })) {
        return Err("`.after(...)` must directly follow `.order_by(...)`".into());
    }
    for (i, step) in steps.iter().enumerate().skip(at + 1) {
        match step {
            Step::After { .. } if i == at + 1 => {}
            Step::After { .. } => {
                return Err("`.after(...)` must directly follow `.order_by(...)`".into());
            }
            Step::Offset { .. } | Step::Limit { .. } => {}
            Step::OrderBy { .. } => {
                return Err("a query takes one `.order_by(...)`; it orders by one field".into());
            }
            _ => {
                return Err("only `.after(...)`, `.offset(...)` and `.limit(...)` may follow \
                            `.order_by(...)`: filter, traverse or write before ordering"
                    .into());
            }
        }
    }
    Ok(())
}
