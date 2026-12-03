//! The sibling staging dir and atomic swap that make the offline import
//! all-or-nothing.

use std::path::{Path, PathBuf};

/// Refuse a non-empty target dir without `--force`. The target is NOT modified
/// here — the import stages into a sibling dir and only swaps in at the end.
pub(super) fn guard_target(dir: &Path, force: bool) -> Result<(), String> {
    if dir.exists() {
        let non_empty = std::fs::read_dir(dir)
            .map(|mut d| d.next().is_some())
            .unwrap_or(true);
        if non_empty && !force {
            return Err(format!(
                "{} exists and is not empty (use --force to overwrite)",
                dir.display()
            ));
        }
    }
    Ok(())
}

/// A staging dir under the target's parent (same filesystem → atomic rename).
pub(super) fn staging_path(data_dir: &Path) -> Result<PathBuf, String> {
    let parent = parent_or_cwd(data_dir);
    std::fs::create_dir_all(&parent)
        .map_err(|e| format!("create parent of {}: {e}", data_dir.display()))?;
    Ok(parent.join(format!(".rhypedb-import-{}", unique_suffix(data_dir))))
}

/// Atomically install the fully-built `staging` dir at `data_dir`. If the target
/// already exists it is moved aside first (and restored on a mid-swap failure),
/// so the operation never leaves a half-installed dir.
pub(super) fn swap_into_place(staging: &Path, data_dir: &Path) -> Result<(), String> {
    if data_dir.exists() {
        let backup = parent_or_cwd(data_dir).join(format!(".rhypedb-old-{}", unique_suffix(data_dir)));
        std::fs::rename(data_dir, &backup)
            .map_err(|e| format!("move {} aside: {e}", data_dir.display()))?;
        match std::fs::rename(staging, data_dir) {
            Ok(()) => {
                let _ = std::fs::remove_dir_all(&backup);
                Ok(())
            }
            Err(e) => {
                // Restore the original so a failed swap is not destructive.
                let _ = std::fs::rename(&backup, data_dir);
                Err(format!("install import at {}: {e}", data_dir.display()))
            }
        }
    } else {
        std::fs::rename(staging, data_dir)
            .map_err(|e| format!("install import at {}: {e}", data_dir.display()))
    }
}

fn parent_or_cwd(p: &Path) -> PathBuf {
    p.parent()
        .filter(|x| !x.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn unique_suffix(data_dir: &Path) -> String {
    let name = data_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "data".into());
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{name}-{}-{nanos}", std::process::id())
}

/// Removes the staging dir on drop unless disarmed — so any early return from
/// `run_import` cleans up the partial staging dir and leaves the target intact.
pub(super) struct StagingGuard {
    path: PathBuf,
    armed: bool,
}
impl StagingGuard {
    pub(super) fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }
    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }
}
impl Drop for StagingGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}
