//! GH #70: under `onnx-dynamic`, an ONNX Runtime library that can't be used
//! must make the embedder and reranker loads fail with
//! `EmbedError::Unavailable`, not deadlock inside ort.
//!
//! Before the fix, the first load called into ort, ort's own library load
//! failed, and building the error for that failure re-entered ort's loader:
//! the calling thread hung forever, and so did process exit. Each load here
//! therefore runs on its own thread under a deadline. A load that misses it
//! aborts the process: the hang this guards against also blocks a normal
//! exit, so failing the test and returning would hang the run anyway.
//!
//! `ORT_DYLIB_PATH` is process-wide, so the cases run in order in one test,
//! in a test binary of their own that nothing else in this crate shares.
//!
//! Run with:
//! `cargo test -p rhypedb-embed --no-default-features --features onnx-dynamic --test onnx_dynamic_unloadable`

#![cfg(feature = "onnx-dynamic")]

use std::sync::mpsc;
use std::time::Duration;

use rhypedb_embed::{
    EmbedError, EmbedOptions, EmbedResult, FastEmbedder, FastReranker, RerankOptions,
};

/// Far longer than a refused load takes (it never reaches the network); a
/// load still running at this point is the deadlock.
const DEADLINE: Duration = Duration::from_secs(120);

/// Runs `load` on its own thread and returns its result, or aborts the whole
/// process if it hasn't returned by [`DEADLINE`].
fn within_deadline<T: Send + 'static>(
    what: &str,
    load: impl FnOnce() -> EmbedResult<T> + Send + 'static,
) -> EmbedResult<T> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(load());
    });
    match rx.recv_timeout(DEADLINE) {
        Ok(result) => result,
        Err(_) => {
            eprintln!(
                "{what} did not return within {DEADLINE:?}: it is hung inside ort \
                 (GH #70). Aborting, since the hang also blocks process exit."
            );
            std::process::abort();
        }
    }
}

/// The message of an `Unavailable` error, failing the test on anything else.
fn unavailable_message<T>(what: &str, result: EmbedResult<T>) -> String {
    match result {
        Err(EmbedError::Unavailable(message)) => message,
        Err(other) => panic!("{what}: expected EmbedError::Unavailable, got {other:?}"),
        Ok(_) => panic!("{what}: loaded although no usable ONNX Runtime exists"),
    }
}

/// Loads both an embedder and a reranker with `ORT_DYLIB_PATH` as it is now,
/// and returns both `Unavailable` messages. Neither load needs the network:
/// the embedder's cache dir is empty, and the reranker reads an empty model
/// dir. The runtime check must refuse both before either is touched.
fn load_both(case: &str) -> [String; 2] {
    let cache = tempfile::tempdir().unwrap();
    let options = EmbedOptions {
        cache_dir: Some(cache.path().to_path_buf()),
        ..EmbedOptions::default()
    };
    let embedder = within_deadline(&format!("{case}: embedder load"), move || {
        FastEmbedder::with_options("all-MiniLM-L6-v2", &options).map(drop)
    });

    let model_dir = tempfile::tempdir().unwrap();
    let rerank = RerankOptions {
        model_dir: Some(model_dir.path().to_path_buf()),
        ..RerankOptions::default()
    };
    let reranker = within_deadline(&format!("{case}: reranker load"), move || {
        FastReranker::with_options(&rerank).map(drop)
    });

    [
        unavailable_message(&format!("{case}: embedder"), embedder),
        unavailable_message(&format!("{case}: reranker"), reranker),
    ]
}

/// A shared library every test machine has that is not ONNX Runtime.
fn non_onnx_library() -> &'static str {
    if cfg!(target_os = "windows") {
        "kernel32.dll"
    } else if cfg!(target_vendor = "apple") {
        "/usr/lib/libSystem.B.dylib"
    } else {
        "libc.so.6"
    }
}

#[test]
fn unloadable_onnx_runtime_is_reported_not_hung() {
    // Case 1: nothing at the configured path.
    let missing_dir = tempfile::tempdir().unwrap();
    let missing = missing_dir.path().join("libonnxruntime-missing.so");
    // SAFETY: this is the only test in this binary, and no other thread of
    // ours is running while the environment is changed.
    unsafe { std::env::set_var("ORT_DYLIB_PATH", &missing) };
    for message in load_both("missing library") {
        assert!(
            message.contains(&missing.display().to_string()),
            "the error must name the library that could not be loaded: {message}"
        );
        assert!(
            message.contains("ORT_DYLIB_PATH"),
            "the error must say how to fix it: {message}"
        );
    }

    // A refused load caches nothing: asking again checks again, and is
    // refused again rather than hanging.
    let again = within_deadline("missing library: second embedder load", || {
        FastEmbedder::with_options("all-MiniLM-L6-v2", &EmbedOptions::default()).map(drop)
    });
    assert!(unavailable_message("second load", again).contains(&missing.display().to_string()));

    // Case 2: a real library that is not ONNX Runtime.
    let other = non_onnx_library();
    // SAFETY: as above.
    unsafe { std::env::set_var("ORT_DYLIB_PATH", other) };
    for message in load_both("not ONNX Runtime") {
        assert!(message.contains("OrtGetApiBase"), "{message}");
        assert!(message.contains(other), "{message}");
    }
}
