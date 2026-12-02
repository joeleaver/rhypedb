//! Test seams for downstream crates' tests, behind the `test-support` feature
//! (see `Cargo.toml`). Nothing here is part of the supported API.

use rhypedb_embed::{EmbedError, EmbedOptions, Embedder};

use crate::vectorizer::Vectorizer;

impl Vectorizer {
    /// Replace how this vectorizer builds the embedder for a model name, so a
    /// test can run the embedding worker (`process_pending`) on a
    /// deterministic in-process [`Embedder`] instead of loading an ONNX model.
    /// Affects only embedders not yet loaded.
    pub fn set_embedder_loader<F>(&self, loader: F)
    where
        F: Fn(&str, &EmbedOptions) -> Result<Box<dyn Embedder>, EmbedError>
            + Send
            + Sync
            + 'static,
    {
        *self.embedder_loader.lock() = Box::new(loader);
    }
}
