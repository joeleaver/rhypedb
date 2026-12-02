//! Resolution of the file-only `[vectorizer]` table into the engine's
//! `VectorizerConfig`.

use super::FileConfig;

/// Resolve the `[vectorizer]` table (file-only, no CLI/env layer) into an
/// engine `VectorizerConfig`, starting from `VectorizerConfig::default()` and
/// overriding only the sub-keys that are present and in range. An out-of-range
/// value (e.g. `batch_size = 0`) is warned about and the default for that ONE
/// knob is kept — matches the file's other tuning knobs.
pub(super) fn resolve_vectorizer_config(
    file: Option<&FileConfig>,
) -> rhypedb_engine::vectorizer::VectorizerConfig {
    let mut cfg = rhypedb_engine::vectorizer::VectorizerConfig::default();
    let Some(vz) = file.and_then(|f| f.vectorizer.as_ref()) else {
        return cfg;
    };
    if let Some(n) = vz.batch_size {
        if n >= 1 {
            cfg.batch_size = n as usize;
        } else {
            eprintln!(
                "WARNING: vectorizer.batch_size must be >= 1 (got {n}); using the default {}.",
                cfg.batch_size
            );
        }
    }
    if let Some(n) = vz.max_length {
        if n >= 1 {
            cfg.embed.max_length = n as usize;
        } else {
            eprintln!(
                "WARNING: vectorizer.max_length must be >= 1 (got {n}); using the default {}.",
                cfg.embed.max_length
            );
        }
    }
    if let Some(n) = vz.intra_threads {
        if n >= 1 {
            cfg.embed.intra_threads = n as usize;
        } else {
            eprintln!(
                "WARNING: vectorizer.intra_threads must be >= 1 (got {n}); using the default {}.",
                cfg.embed.intra_threads
            );
        }
    }
    if let Some(dir) = &vz.cache_dir {
        cfg.embed.cache_dir = Some(dir.clone());
        // One cache for both models, unless the reranker is loaded from disk.
        cfg.reranker.cache_dir = Some(dir.clone());
    }
    if let Some(q) = vz.quantized {
        cfg.embed.quantized = q;
    }
    if let Some(a) = vz.cpu_arena {
        cfg.embed.cpu_arena = a;
    }
    if let Some(n) = vz.rerank_candidates {
        if n >= 1 {
            cfg.rerank_candidates = Some(n as usize);
        } else {
            eprintln!(
                "WARNING: vectorizer.rerank_candidates must be >= 1 (got {n}); using the \
                 default (min(k * 3, 48))."
            );
        }
    }
    if let Some(dir) = &vz.reranker_dir {
        cfg.reranker.model_dir = Some(dir.clone());
    }
    if let Some(fp32) = vz.reranker_fp32 {
        cfg.reranker.fp32 = fp32;
    }
    // `"off"` (or absent, handled by the `let Some(vz)` above returning early)
    // means Off; any other string is the reranker model name. The name is NOT
    // validated here — a bad name fails soft with `UnsupportedModel` when the
    // reranker is first lazily loaded, recorded under `vectorizer.reranker_error`
    // on `GET /status`, exactly like every other model-load failure.
    match vz.cross_encoder.as_deref().map(str::trim) {
        None => {}
        Some(v) if v.eq_ignore_ascii_case("off") => {}
        Some("") => {
            eprintln!(
                "WARNING: vectorizer.cross_encoder is empty; treating it as \"off\" \
                 (name a reranker model, e.g. \"{}\", to turn the cross-encoder on).",
                rhypedb_engine::vectorizer::DEFAULT_RERANKER_MODEL
            );
        }
        Some(model) => {
            if model != rhypedb_engine::vectorizer::DEFAULT_RERANKER_MODEL {
                // Kept as configured (the engine fails the load soft and reports
                // it under `vectorizer.reranker_error`), but say so NOW rather
                // than leaving a typo to surface as silently un-reranked results.
                eprintln!(
                    "WARNING: vectorizer.cross_encoder = \"{model}\" is not a supported \
                     reranker model (supported: \"{}\"); the reranker will fail to load \
                     and `.similar` text search will run WITHOUT the cross-encoder.",
                    rhypedb_engine::vectorizer::DEFAULT_RERANKER_MODEL
                );
            }
            cfg.cross_encoder =
                rhypedb_engine::vectorizer::CrossEncoder::On { model: model.to_string() };
        }
    }
    cfg
}

#[cfg(test)]
mod tests {
    use crate::config::tests::file;
    use crate::config::{CliLayer, EnvLayer, resolve};
    use std::path::PathBuf;

    #[test]
    fn vectorizer_defaults_with_no_file() {
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), None);
        let d = rhypedb_engine::vectorizer::VectorizerConfig::default();
        assert_eq!(c.vectorizer.batch_size, d.batch_size);
        assert_eq!(c.vectorizer.embed.max_length, d.embed.max_length);
        assert_eq!(c.vectorizer.embed.intra_threads, d.embed.intra_threads);
        assert_eq!(c.vectorizer.embed.quantized, d.embed.quantized);
        assert_eq!(c.vectorizer.embed.cache_dir, None);
    }

    #[test]
    fn vectorizer_file_overrides_and_out_of_range_warns_and_defaults() {
        let f = file(
            r#"
            [vectorizer]
            batch_size = 64
            max_length = 128
            intra_threads = 4
            cache_dir = "/var/cache/rhypedb-models"
            quantized = false
            cpu_arena = false
            rerank_candidates = 24
            reranker_dir = "/opt/reranker"
            reranker_fp32 = true
        "#,
        );
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.vectorizer.batch_size, 64);
        assert_eq!(c.vectorizer.embed.max_length, 128);
        assert_eq!(c.vectorizer.embed.intra_threads, 4);
        assert!(!c.vectorizer.embed.cpu_arena);
        assert_eq!(c.vectorizer.embed.cache_dir, Some(PathBuf::from("/var/cache/rhypedb-models")));
        assert!(!c.vectorizer.embed.quantized);
        assert_eq!(c.vectorizer.rerank_candidates, Some(24));
        assert_eq!(c.vectorizer.reranker.model_dir, Some(PathBuf::from("/opt/reranker")));
        assert!(c.vectorizer.reranker.fp32);
        // The shared cache dir also serves a downloaded reranker.
        assert_eq!(c.vectorizer.reranker.cache_dir, Some(PathBuf::from("/var/cache/rhypedb-models")));

        // Out-of-range rerank_candidates warns and keeps the default.
        let f = file("[vectorizer]\nrerank_candidates = 0");
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.vectorizer.rerank_candidates, None);

        // Out-of-range batch_size warns and falls back to the default rather
        // than a fatal error (consistent with ef/rerank/cache_max_entries).
        let f = file("[vectorizer]\nbatch_size = 0");
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(
            c.vectorizer.batch_size,
            rhypedb_engine::vectorizer::VectorizerConfig::default().batch_size
        );
    }

    #[test]
    fn vectorizer_cross_encoder_defaults_off_and_can_be_turned_on() {
        use rhypedb_engine::vectorizer::CrossEncoder;

        // Absent -> Off (no reranker model ever loaded).
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), None);
        assert_eq!(c.vectorizer.cross_encoder, CrossEncoder::Off);

        // Explicit `"off"` -> Off, in any case — `"Off"` must not silently
        // become a reranker model NAMED "Off" that fails to load on every query.
        for spelling in ["off", "Off", "OFF"] {
            let f = file(&format!("[vectorizer]\ncross_encoder = \"{spelling}\""));
            let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
            assert_eq!(c.vectorizer.cross_encoder, CrossEncoder::Off, "{spelling}");
        }

        // Any other string is the reranker model name.
        let f = file(r#"[vectorizer]
cross_encoder = "bge-reranker-base""#);
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(
            c.vectorizer.cross_encoder,
            CrossEncoder::On { model: "bge-reranker-base".into() }
        );

        // An empty string is Off (with a warning), not a model named "".
        let f = file("[vectorizer]
cross_encoder = \"\"");
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.vectorizer.cross_encoder, CrossEncoder::Off);

        // An unsupported name is passed through verbatim (warned about at
        // resolve time; the engine fails the load soft with `UnsupportedModel`
        // and reports it on /status).
        let f = file(r#"[vectorizer]
cross_encoder = "some-other-model""#);
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(
            c.vectorizer.cross_encoder,
            CrossEncoder::On { model: "some-other-model".into() }
        );
    }
}
