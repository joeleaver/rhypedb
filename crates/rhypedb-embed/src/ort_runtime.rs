//! Loading the ONNX Runtime library ourselves under `onnx-dynamic` (GH #70).
//!
//! With ort's `load-dynamic` feature, ort finds and loads the runtime lazily,
//! on its first API call, inside the `OnceLock` initializer behind
//! `ort::api()`. If that load fails (no library at `ORT_DYLIB_PATH` or on the
//! loader path, a library without `OrtGetApiBase`, or one older than ort
//! supports), ort builds an `ort::Error` for it, and every `ort::Error` is
//! created through the C API's `CreateStatus`, which calls `ort::api()` again.
//! That re-enters the `OnceLock` from inside its own initializer, and the
//! thread deadlocks. Process exit then blocks too, in ort's exit handler.
//! `ort::init_from` has the same flaw: its failure path also builds an
//! `ort::Error` before any API exists.
//!
//! So no ort call can report that the runtime is unusable. This module does
//! the check without ort: it resolves the library path exactly as ort would,
//! loads it with `libloading`, and checks everything ort's own loader checks.
//! Only a library that passes is handed to ort, and it is handed over in an
//! order in which no ort error path can re-enter the loader:
//!
//! 1. `ort::set_api` installs the API table we validated, so `ort::api()`
//!    never runs ort's own loader at all. From here on, building an
//!    `ort::Error` works.
//! 2. `ort::init_from` with the same path records the library as ort's
//!    dylib, which ort's execution-provider registration looks symbols up
//!    in. It can only fail if the file changed since our check, and then it
//!    fails with a normal error, because the API is already installed.
//!
//! The library we validated is kept loaded for the life of the process, as
//! ort keeps its own: the installed API table points into it.
//!
//! The path comes from `ORT_DYLIB_PATH`, as for ort's own lazy load. A
//! program that instead points ort at a library with its own
//! `ort::init_from` call must also set `ORT_DYLIB_PATH` to that library.

use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::{EmbedError, EmbedResult};

/// The runtime's file name when `ORT_DYLIB_PATH` is unset or empty, as in
/// ort's `setup_api`.
#[cfg(target_os = "windows")]
const DEFAULT_LIBRARY: &str = "onnxruntime.dll";
#[cfg(target_vendor = "apple")]
const DEFAULT_LIBRARY: &str = "libonnxruntime.dylib";
#[cfg(not(any(target_os = "windows", target_vendor = "apple")))]
const DEFAULT_LIBRARY: &str = "libonnxruntime.so";

/// The validated library whose API table was given to `ort::set_api`, and
/// the path it was loaded from. Set once and never dropped, because ort calls
/// into the library for the rest of the process.
static INSTALLED: OnceLock<(libloading::Library, PathBuf)> = OnceLock::new();

/// Whether ort has the runtime: set after both steps succeed. Held as a lock
/// so concurrent first loads check and install once, in order.
static READY: Mutex<bool> = Mutex::new(false);

/// Makes sure ort can use an ONNX Runtime library before anything calls into
/// ort. Returns `EmbedError::Unavailable` naming the library and the reason
/// when it can't; nothing is cached on failure, so a later call checks again
/// (for example after the library is installed).
pub(crate) fn ensure_loaded() -> EmbedResult<()> {
    let mut ready = READY.lock().unwrap_or_else(|e| e.into_inner());
    if *ready {
        return Ok(());
    }

    if INSTALLED.get().is_none() {
        let path = resolve_library_path().map_err(EmbedError::Unavailable)?;
        let (library, api) = open_and_validate(&path).map_err(EmbedError::Unavailable)?;
        // SAFETY: `api` is the non-null table `GetApi(ORT_API_VERSION)`
        // returned, from a runtime whose minor version is at least that API
        // version, so it holds at least `size_of::<OrtApi>()` bytes; it lives
        // in `library`, which `INSTALLED` keeps loaded from here on.
        let table = unsafe { (*api).clone() };
        // Store the library before ort can see the table, so the table never
        // outlives it. `set` cannot fail: `READY` serializes this block.
        let _ = INSTALLED.set((library, path));
        // `false` means an API was installed before ours (by another user of
        // ort in this process). Ort then already has a working table.
        let _ = ort::set_api(table);
    }
    // Always the path whose API table was installed, even on a retry after
    // `init_from` failed and `ORT_DYLIB_PATH` has changed since: the table
    // and the library ort looks symbols up in must be the same runtime.
    let (_, path) = INSTALLED.get().expect("installed above");

    // The builder is only for configuring ort's environment, which fastembed
    // does itself; recording the library is the part we need.
    let _builder = ort::init_from(path).map_err(|e| {
        EmbedError::Unavailable(format!(
            "ONNX Runtime at `{}` passed its checks but ort could not load it: {e}",
            path.display()
        ))
    })?;
    *ready = true;
    Ok(())
}

/// The library path ort would load: `ORT_DYLIB_PATH` if set and non-empty,
/// else the platform's default name. A relative path is taken next to the
/// current executable if a file is there, else passed to the system loader
/// as given (which searches its own path).
fn resolve_library_path() -> Result<PathBuf, String> {
    let configured = match std::env::var("ORT_DYLIB_PATH") {
        Ok(s) if !s.is_empty() => PathBuf::from(s),
        _ => PathBuf::from(DEFAULT_LIBRARY),
    };
    if configured.is_absolute() {
        return Ok(configured);
    }
    // ort panics if it can't find the executable; we report it instead.
    let exe = std::env::current_exe().map_err(|e| {
        format!(
            "cannot resolve the ONNX Runtime path `{}`: the current executable's \
             location is unknown ({e}); set ORT_DYLIB_PATH to an absolute path",
            configured.display()
        )
    })?;
    let beside_exe = exe.parent().map(|dir| dir.join(&configured));
    Ok(match beside_exe {
        Some(candidate) if candidate.exists() => candidate,
        _ => configured,
    })
}

/// Loads `path` and checks it the way ort's loader does: it exports
/// `OrtGetApiBase`, its version is at least the API version ort was built
/// for, and it hands out that API version. Returns the library and the API
/// table it hands out.
fn open_and_validate(
    path: &Path,
) -> Result<(libloading::Library, *const ort::sys::OrtApi), String> {
    let shown = path.display();
    let hint = "set ORT_DYLIB_PATH to a compatible ONNX Runtime library";

    // SAFETY: loading a library runs its initializers. This is the library ort
    // would load itself; we only load it first.
    let library = unsafe { libloading::Library::new(path) }
        .map_err(|e| format!("cannot load ONNX Runtime from `{shown}`: {e}; {hint}"))?;

    // SAFETY: `OrtGetApiBase` has this signature in every ONNX Runtime
    // release; ort declares it the same way.
    let get_api_base = unsafe {
        library.get::<unsafe extern "system" fn() -> *const ort::sys::OrtApiBase>(b"OrtGetApiBase")
    }
    .map_err(|e| {
        format!("`{shown}` is not an ONNX Runtime library (no `OrtGetApiBase`: {e}); {hint}")
    })?;
    // SAFETY: a no-argument call into the library's exported C function.
    let base = unsafe { get_api_base() };
    if base.is_null() {
        return Err(format!(
            "`{shown}` returned no ONNX Runtime API base; {hint}"
        ));
    }

    // SAFETY: `base` is non-null and points at the library's static
    // `OrtApiBase`; `GetVersionString` returns a static NUL-terminated string.
    let version = unsafe {
        let ptr = ((*base).GetVersionString)();
        if ptr.is_null() {
            return Err(format!("`{shown}` reports no ONNX Runtime version; {hint}"));
        }
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    };
    let minor = runtime_minor_version(&version);
    if minor < ort::MINOR_VERSION {
        return Err(format!(
            "ONNX Runtime at `{shown}` is version {version}; this build of rhypedb \
             needs 1.{needed}.x or newer; {hint}",
            needed = ort::MINOR_VERSION,
        ));
    }

    // SAFETY: as above; `GetApi` returns a pointer to a static table, or null
    // if the requested API version is unsupported.
    let api = unsafe { ((*base).GetApi)(ort::sys::ORT_API_VERSION) };
    if api.is_null() {
        return Err(format!(
            "ONNX Runtime {version} at `{shown}` does not provide API version {}; {hint}",
            ort::sys::ORT_API_VERSION
        ));
    }
    Ok((library, api))
}

/// The minor number of an ONNX Runtime version string such as `1.22.0`,
/// parsed as ort parses it: anything unparsable counts as 0 (too old).
fn runtime_minor_version(version: &str) -> u32 {
    version
        .split('.')
        .nth(1)
        .and_then(|minor| minor.parse().ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minor_version_parses_like_ort() {
        assert_eq!(runtime_minor_version("1.22.0"), 22);
        assert_eq!(runtime_minor_version("1.16.3"), 16);
        assert_eq!(runtime_minor_version("1.24.1-dev"), 24);
        // Unparsable minors count as 0, so they are refused as too old.
        assert_eq!(runtime_minor_version("1"), 0);
        assert_eq!(runtime_minor_version(""), 0);
        assert_eq!(runtime_minor_version("1.x.0"), 0);
    }

    #[test]
    fn missing_library_is_refused_without_ort() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(DEFAULT_LIBRARY);
        let err = open_and_validate(&path).unwrap_err();
        assert!(err.contains("cannot load ONNX Runtime"), "{err}");
        assert!(err.contains(&path.display().to_string()), "{err}");
    }
}
