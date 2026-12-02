//! The `origin` member of a `POST /query` body.
//!
//! A write origin is an opaque `u64` loop-breaker tag stamped on every change
//! event the query's writes produce (see `rhypedb_wire::protocol::origin`). On
//! HTTP it travels as a **decimal string**, the same form the change-event
//! payload uses for it, so the full 64-bit range survives a JavaScript client
//! (a JSON number past 2^53 would already have lost precision before it was
//! sent). A JSON number is therefore refused rather than guessed at, as is
//! anything that is not a canonical unsigned decimal.

/// Parse the optional `origin` member: absent or `null` is an untagged query;
/// a decimal string of a `u64` is that origin; anything else is an error
/// message for a `400`.
pub(crate) fn parse(origin: Option<&serde_json::Value>) -> Result<Option<u64>, String> {
    match origin {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => parse_decimal(s).map(Some),
        Some(other) => Err(format!(
            "origin must be a decimal string (an unsigned 64-bit integer, e.g. \"42\"), got {other}"
        )),
    }
}

/// A canonical unsigned decimal: ASCII digits only (no sign, no whitespace, no
/// leading zeros except `"0"` itself), within `u64`.
fn parse_decimal(s: &str) -> Result<u64, String> {
    let canonical = !s.is_empty()
        && s.bytes().all(|b| b.is_ascii_digit())
        && (s == "0" || !s.starts_with('0'));
    if !canonical {
        return Err(format!(
            "origin must be a decimal string (an unsigned 64-bit integer, e.g. \"42\"), got {s:?}"
        ));
    }
    s.parse::<u64>()
        .map_err(|_| format!("origin {s:?} does not fit in an unsigned 64-bit integer"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn absent_and_null_are_untagged() {
        assert_eq!(parse(None), Ok(None));
        assert_eq!(parse(Some(&json!(null))), Ok(None));
    }

    #[test]
    fn decimal_strings_parse_losslessly() {
        assert_eq!(parse(Some(&json!("0"))), Ok(Some(0)));
        assert_eq!(parse(Some(&json!("42"))), Ok(Some(42)));
        assert_eq!(
            parse(Some(&json!("9007199254740993"))),
            Ok(Some(9_007_199_254_740_993))
        );
        assert_eq!(parse(Some(&json!("18446744073709551615"))), Ok(Some(u64::MAX)));
    }

    #[test]
    fn everything_else_is_refused() {
        for bad in [
            json!(42),
            json!(-1),
            json!(1.5),
            json!(true),
            json!([]),
            json!({}),
            json!(""),
            json!("-1"),
            json!("+1"),
            json!(" 1"),
            json!("1 "),
            json!("01"),
            json!("0x10"),
            json!("1e3"),
            json!("18446744073709551616"),
        ] {
            assert!(parse(Some(&bad)).is_err(), "{bad} must be refused");
        }
    }
}
