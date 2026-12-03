//! Parsing and range checks for individual tuning values (env strings, file
//! integers), each warning and falling back when a value is out of range.

#[cfg(doc)]
use rhypedb_query::GovernorLimits;

pub(super) fn env_truthy(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

/// Parse an env string to an integer, warning (and dropping to `None`) if present
/// but unparseable — matching the existing `RHYPEDB_EF`/`RHYPEDB_RERANK` contract.
pub(super) fn env_int(name: &str, raw: Option<&str>) -> Option<i64> {
    let s = raw.map(str::trim).filter(|s| !s.is_empty())?;
    match s.parse::<i64>() {
        Ok(n) => Some(n),
        Err(_) => {
            eprintln!("WARNING: {name}=\"{s}\" is not an integer; ignoring it.");
            None
        }
    }
}

/// Validate a resolved `ef` (must be >= 1) — warn + drop otherwise.
pub(super) fn finalize_ef(raw: Option<i64>) -> Option<usize> {
    match raw {
        Some(n) if n >= 1 => Some(n as usize),
        Some(n) => {
            eprintln!("WARNING: ef must be >= 1 (got {n}); ignoring it.");
            None
        }
        None => None,
    }
}

/// Validate a resolved `rerank` — `0` (or negative) means off → `None`.
pub(super) fn finalize_rerank(raw: Option<i64>) -> Option<usize> {
    match raw {
        Some(n) if n > 0 => Some(n as usize),
        _ => None,
    }
}

/// Parse a block-compression setting (`"lz4"`/`"none"`, case-insensitive). An
/// empty/whitespace value is treated as unset (`None` → fall through to the
/// lower layer); an unrecognized value warns and falls through.
pub(super) fn parse_compression(
    source: &str,
    raw: Option<&str>,
) -> Option<rhypedb_storage::SstCompression> {
    let s = raw.map(str::trim).filter(|s| !s.is_empty())?;
    match s.to_ascii_lowercase().as_str() {
        "lz4" => Some(rhypedb_storage::SstCompression::Lz4),
        "none" | "off" => Some(rhypedb_storage::SstCompression::None),
        other => {
            eprintln!(
                "WARNING: {source}=\"{other}\" is not a valid block compression \
                 (expected \"lz4\" or \"none\"); ignoring it."
            );
            None
        }
    }
}

/// Resolve one governor knob (rows / limit / depth / result-rows) from its env var:
/// absent → `default`; `>= 0` → that value (`0` disables THAT dimension, per
/// [`GovernorLimits`]); negative or unparseable → warn + keep `default`.
pub(super) fn governor_knob(name: &str, raw: Option<&str>, default: usize) -> usize {
    match env_int(name, raw) {
        None => default,
        Some(n) if n >= 0 => n as usize,
        Some(n) => {
            eprintln!("WARNING: {name} must be >= 0 (got {n}); using the default {default}.");
            default
        }
    }
}

/// A positive-or-default knob (cache size, drain/quiesce seconds): warn + use the
/// default if the file value is < 1.
pub(super) fn positive_or_default(name: &str, v: Option<i64>, default: u64) -> u64 {
    match v {
        Some(n) if n >= 1 => n as u64,
        Some(n) => {
            eprintln!("WARNING: {name} must be >= 1 (got {n}); using the default {default}.");
            default
        }
        None => default,
    }
}
