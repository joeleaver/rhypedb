//! The on-disk `rhypedb.toml` layer: its shape and how it is loaded.

use serde::Deserialize;
use std::path::PathBuf;

/// The on-disk `rhypedb.toml`. Every field optional (a file may set any subset);
/// unknown keys are rejected (a typo like `admin_tocken` fails loud). `ef`/`rerank`/
/// `cache_max_entries` are `i64` so a NEGATIVE value is a range check in `resolve`
/// (warn + ignore), while a wrong TYPE (e.g. `ef = "x"`) is a loud parse error.
#[derive(Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FileConfig {
    pub schema: Option<PathBuf>,
    pub data_dir: Option<PathBuf>,
    pub listen: Option<String>,
    pub tcp_listen: Option<String>,
    pub no_sync: Option<bool>,
    pub restore_from: Option<PathBuf>,
    pub restore_from_force: Option<bool>,
    pub admin_token: Option<String>,
    pub ef: Option<i64>,
    pub rerank: Option<i64>,
    pub cache_max_entries: Option<i64>,
    // i64 (not u64) so a negative value range-checks to warn+default in `resolve`,
    // consistent with the other tuning knobs, instead of being a fatal type error.
    pub graceful_drain_secs: Option<i64>,
    pub worker_quiesce_budget_secs: Option<i64>,
    /// `"lz4"` (default) or `"none"`. Per-block SST compression for newly
    /// written files. An unrecognized value warns and falls through.
    pub block_compression: Option<String>,
    // ---- P4 data-plane authz (all optional; absent ⇒ authz off, engine unchanged) ----
    /// Path to the project's `rules.rhype` security rules. Compiled against the live schema at
    /// startup (a malformed file is a fatal, fail-closed error). Absent ⇒ rules off.
    pub rules: Option<PathBuf>,
    /// Path to the project's JWKS (public Ed25519 keys) used to verify end-user JWTs offline.
    /// Required when `rules` is set. Absent ⇒ no token is ever verified (every request anonymous).
    pub auth_jwks: Option<PathBuf>,
    /// Optional issuer / audience pins (defense-in-depth on top of per-project `kid` scoping).
    pub auth_iss: Option<String>,
    pub auth_aud: Option<String>,
    /// `[vectorizer]` — background embedding pipeline knobs (issue #18). Absent
    /// or any absent sub-key falls back to `VectorizerConfig::default()` /
    /// `EmbedOptions::default()`. See [`VectorizerFileConfig`].
    pub vectorizer: Option<VectorizerFileConfig>,
}

/// The `[vectorizer]` table of `rhypedb.toml`. Every field optional; an
/// out-of-range value (e.g. `batch_size = 0`) is warned about and ignored,
/// same convention as the other tuning knobs in [`FileConfig`].
#[derive(Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VectorizerFileConfig {
    /// Jobs claimed per embed call. See `VectorizerConfig::batch_size`.
    pub batch_size: Option<i64>,
    /// Token limit per text, forwarded to `EmbedOptions::max_length`.
    pub max_length: Option<i64>,
    /// ONNX intra-op threads, forwarded to `EmbedOptions::intra_threads`.
    pub intra_threads: Option<i64>,
    /// Where model files are cached, forwarded to `EmbedOptions::cache_dir`.
    pub cache_dir: Option<PathBuf>,
    /// Prefer the int8-quantized model variant, forwarded to
    /// `EmbedOptions::quantized`.
    pub quantized: Option<bool>,
    /// ONNX Runtime's CPU memory arena, forwarded to `EmbedOptions::cpu_arena`.
    pub cpu_arena: Option<bool>,
    /// ANN candidates the cross-encoder scores per text query; forwarded to
    /// `VectorizerConfig::rerank_candidates` (default `min(k * 3, 48)`).
    pub rerank_candidates: Option<i64>,
    /// Load the reranker from a local directory instead of downloading it;
    /// forwarded to `RerankOptions::model_dir` (legacy env
    /// `RHYPEDB_RERANKER_DIR`).
    pub reranker_dir: Option<PathBuf>,
    /// Use the full-precision reranker instead of the int8 build; forwarded
    /// to `RerankOptions::fp32` (legacy env `RHYPEDB_RERANKER_FP32`).
    pub reranker_fp32: Option<bool>,
    /// Cross-encoder reranking of `.similar` text search (a second, ~280MB
    /// model, one forward pass per candidate — expensive enough that it
    /// defaults to off). `"off"` (any case), empty, or absent = `CrossEncoder::Off`; any other
    /// string is the reranker model name (`CrossEncoder::On { model }`) —
    /// today exactly one is supported
    /// (`rhypedb_engine::vectorizer::DEFAULT_RERANKER_MODEL`, currently
    /// `"bge-reranker-base"`); any other value fails the (lazy, fail-soft)
    /// load. See `VectorizerConfig::cross_encoder`.
    pub cross_encoder: Option<String>,
}

/// Strip the source-snippet lines (the ones containing `|`) from a rendered toml
/// error, keeping the `line N, column M` location and the trailing message. A toml
/// error echoes the offending SOURCE LINE, which for a malformed `admin_token = …`
/// would leak the secret to stderr — so it must never be printed verbatim.
fn redact_toml_error(rendered: &str) -> String {
    let kept: Vec<&str> = rendered
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.contains('|'))
        .collect();
    if kept.is_empty() {
        "parse error".to_string()
    } else {
        kept.join(": ")
    }
}

/// Load + parse a `rhypedb.toml`. Every failure (unreadable, invalid TOML,
/// unknown key, wrong-typed value) is a fatal, legible error naming the FILE. The
/// parse error is REDACTED of its source snippet so file contents (e.g. a secret
/// on the offending line) never reach the log.
pub fn load_config_file(path: &std::path::Path) -> Result<FileConfig, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read config file {}: {e}", path.display()))?;
    toml::from_str(&text).map_err(|e| {
        format!(
            "invalid config file {}: {}",
            path.display(),
            redact_toml_error(&e.to_string())
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_rejects_unknown_key_and_bad_type() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.toml");

        std::fs::write(&p, "admin_tocken = \"x\"").unwrap();
        let err = load_config_file(&p).unwrap_err();
        assert!(err.contains("invalid config file"), "{err}");

        std::fs::write(&p, "ef = \"not-an-int\"").unwrap();
        assert!(load_config_file(&p).is_err());

        std::fs::write(&p, "data_dir = \"/ok\"\nlisten = \"a:1\"").unwrap();
        let ok = load_config_file(&p).unwrap();
        assert_eq!(ok.data_dir, Some(PathBuf::from("/ok")));
    }

    #[test]
    fn load_missing_file_is_error() {
        assert!(load_config_file(std::path::Path::new("/no/such/rhypedb.toml")).is_err());
    }

    #[test]
    fn toml_parse_error_does_not_leak_secret() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.toml");
        // Unterminated string on the admin_token line — toml renders the source line.
        std::fs::write(&p, "admin_token = \"SUPERSECRET").unwrap();
        let err = load_config_file(&p).unwrap_err();
        assert!(!err.contains("SUPERSECRET"), "secret leaked into error: {err}");
        assert!(err.contains("invalid config file"), "{err}");
        // A wrong-typed token value must also not echo the value.
        std::fs::write(&p, "admin_token = 12345\nlisten = [\"oops\"]").unwrap();
        let err = load_config_file(&p).unwrap_err();
        assert!(!err.contains("oops"), "value leaked: {err}");
    }

    #[test]
    fn vectorizer_unknown_key_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.toml");
        std::fs::write(&p, "[vectorizer]\nbatch_sizee = 32").unwrap();
        assert!(load_config_file(&p).is_err());
    }
}
