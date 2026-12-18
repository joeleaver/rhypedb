//! Test seams for downstream crates' tests, behind the `test-support` feature
//! (see `Cargo.toml`). Nothing here is part of the supported API.

use std::path::Path;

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

/// Damage the row stored under `user_key` in the SST files of the closed
/// database at `data_dir`: its key length becomes one that runs past its block,
/// so neither it nor the rest of the block can be read. The row must have been
/// flushed, uncompressed. Opening reads each file's last block, so a row there
/// makes the database refuse to open.
///
/// Close the database, and everything that holds its storage, first: Windows
/// refuses to overwrite a mapped file. That includes keys and values read from
/// it, which point into the mapping: copy them out first.
pub fn damage_row(data_dir: &Path, user_key: &[u8]) {
    // An entry: `[key_len u32][value_len u32][user_key][version u64][value]`.
    let key_len = (user_key.len() as u32 + 8).to_be_bytes();
    let mut damaged = 0;
    for file in std::fs::read_dir(data_dir.join("sst")).unwrap() {
        let path = file.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "sst") {
            continue;
        }
        let mut bytes = std::fs::read(&path).unwrap();
        let row = bytes
            .windows(8 + user_key.len())
            .position(|w| w[..4] == key_len && w[8..] == *user_key);
        if let Some(at) = row {
            bytes[at] = 0x7F;
            std::fs::write(&path, bytes).unwrap();
            damaged += 1;
        }
    }
    assert!(damaged > 0, "no uncompressed SST file holds the row");
}
