// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::os::unix::fs::symlink;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::PeError;

static TMP_LINK_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedExecutionRoot {
    pub staging_dir: PathBuf,
    pub linked_game_entries: Vec<String>,
    pub overlaid_shims: Vec<String>,
}

fn resolve_target_path(path: &Path) -> Result<PathBuf, PeError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|source| PeError::Io {
                path: path.to_path_buf(),
                source,
            })?
            .join(path)
    };

    let mut ancestor = abs.clone();
    let mut suffix = Vec::new();
    while !ancestor.exists() {
        let Some(name) = ancestor.file_name() else {
            break;
        };
        suffix.push(name.to_os_string());
        if !ancestor.pop() {
            break;
        }
    }

    let mut resolved = if ancestor.exists() {
        fs::canonicalize(&ancestor).map_err(|source| PeError::Io {
            path: ancestor,
            source,
        })?
    } else {
        ancestor
    };

    for part in suffix.into_iter().rev() {
        match Path::new(&part).components().next() {
            Some(Component::ParentDir) => {
                if let Some(parent) = resolved.parent() {
                    resolved = parent.to_path_buf();
                }
            }
            Some(Component::CurDir) | None => {}
            Some(Component::Normal(seg)) => resolved.push(seg),
            Some(Component::RootDir | Component::Prefix(_)) => resolved = PathBuf::from(part),
        }
    }
    Ok(resolved)
}

fn read_sorted_entries(dir: &Path) -> Result<Vec<(String, PathBuf)>, PeError> {
    let mut entries = Vec::new();
    let iter = fs::read_dir(dir).map_err(|source| PeError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    for item in iter {
        let entry = item.map_err(|source| PeError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| PeError::NonUtf8FileName { path: path.clone() })?;
        entries.push((name, path));
    }
    entries.sort_by(|left, right| {
        left.0
            .to_ascii_lowercase()
            .cmp(&right.0.to_ascii_lowercase())
            .then_with(|| left.0.cmp(&right.0))
    });
    Ok(entries)
}

fn remove_staging_entry(path: &Path) -> Result<(), PeError> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_dir() => {
            fs::remove_dir_all(path).map_err(|source| PeError::Io {
                path: path.to_path_buf(),
                source,
            })
        }
        Ok(_) => fs::remove_file(path).map_err(|source| PeError::Io {
            path: path.to_path_buf(),
            source,
        }),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(source) => Err(PeError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn clear_colliding_directory(link_path: &Path) -> Result<(), PeError> {
    match fs::symlink_metadata(link_path) {
        Ok(meta) if meta.file_type().is_dir() => {
            fs::remove_dir_all(link_path).map_err(|source| PeError::Io {
                path: link_path.to_path_buf(),
                source,
            })
        }
        Ok(_) => Ok(()),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(source) => Err(PeError::Io {
            path: link_path.to_path_buf(),
            source,
        }),
    }
}

fn place_symlink_atomically(
    staging_dir: &Path,
    target: &Path,
    link_path: &Path,
) -> Result<(), PeError> {
    clear_colliding_directory(link_path)?;

    let seq = TMP_LINK_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = staging_dir.join(format!(".uvr-stage-{}-{seq}", std::process::id()));
    symlink(target, &tmp_path).map_err(|source| PeError::Io {
        path: tmp_path.clone(),
        source,
    })?;

    if let Err(source) = fs::rename(&tmp_path, link_path) {
        if let Err(cleanup_err) = fs::remove_file(&tmp_path) {
            eprintln!(
                "uvr-pe: failed to remove temporary symlink {}: {cleanup_err}",
                tmp_path.display()
            );
        }
        return Err(PeError::Io {
            path: link_path.to_path_buf(),
            source,
        });
    }
    Ok(())
}

fn prune_stale_entries(staging_dir: &Path, desired: &BTreeSet<String>) -> Result<(), PeError> {
    for (name, path) in read_sorted_entries(staging_dir)? {
        if !desired.contains(&name) {
            remove_staging_entry(&path)?;
        }
    }
    Ok(())
}

fn ensure_staging_disjoint_from_game(
    canonical_game_dir: &Path,
    candidate_staging_dir: &Path,
) -> Result<(), PeError> {
    if candidate_staging_dir.starts_with(canonical_game_dir)
        || canonical_game_dir.starts_with(candidate_staging_dir)
    {
        return Err(PeError::StagingInsideGameDir {
            game_dir: canonical_game_dir.to_path_buf(),
            staging_dir: candidate_staging_dir.to_path_buf(),
        });
    }
    Ok(())
}

pub fn prepare_execution_root(
    game_dir: &Path,
    shim_dir: &Path,
    staging_dir: &Path,
) -> Result<PreparedExecutionRoot, PeError> {
    let canonical_game_dir = fs::canonicalize(game_dir).map_err(|source| PeError::Io {
        path: game_dir.to_path_buf(),
        source,
    })?;
    let canonical_shim_dir = fs::canonicalize(shim_dir).map_err(|source| PeError::Io {
        path: shim_dir.to_path_buf(),
        source,
    })?;

    let resolved_staging = resolve_target_path(staging_dir)?;
    ensure_staging_disjoint_from_game(&canonical_game_dir, &resolved_staging)?;

    fs::create_dir_all(staging_dir).map_err(|source| PeError::Io {
        path: staging_dir.to_path_buf(),
        source,
    })?;
    let canonical_staging_dir = fs::canonicalize(staging_dir).map_err(|source| PeError::Io {
        path: staging_dir.to_path_buf(),
        source,
    })?;
    ensure_staging_disjoint_from_game(&canonical_game_dir, &canonical_staging_dir)?;

    let shim_entries: Vec<(String, PathBuf)> = read_sorted_entries(&canonical_shim_dir)?
        .into_iter()
        .filter(|(name, path)| {
            path.is_file()
                && Path::new(name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"))
        })
        .collect();
    let shim_lower_names: BTreeSet<String> = shim_entries
        .iter()
        .map(|(name, _)| name.to_ascii_lowercase())
        .collect();

    let game_entries: Vec<(String, PathBuf)> = read_sorted_entries(&canonical_game_dir)?
        .into_iter()
        .filter(|(name, _)| !shim_lower_names.contains(&name.to_ascii_lowercase()))
        .collect();

    let mut desired = BTreeSet::new();
    for (name, _) in &game_entries {
        desired.extend([name.clone()]);
    }
    for (name, _) in &shim_entries {
        desired.extend([name.clone()]);
    }

    prune_stale_entries(&canonical_staging_dir, &desired)?;

    let mut linked_game_entries = Vec::with_capacity(game_entries.len());
    for (name, target) in game_entries {
        place_symlink_atomically(
            &canonical_staging_dir,
            &target,
            &canonical_staging_dir.join(&name),
        )?;
        linked_game_entries.push(name);
    }

    let mut overlaid_shims = Vec::with_capacity(shim_entries.len());
    for (name, target) in shim_entries {
        place_symlink_atomically(
            &canonical_staging_dir,
            &target,
            &canonical_staging_dir.join(&name),
        )?;
        overlaid_shims.push(name);
    }

    Ok(PreparedExecutionRoot {
        staging_dir: canonical_staging_dir,
        linked_game_entries,
        overlaid_shims,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::error::PeError;
    use crate::staging::prepare_execution_root;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct StagingTestDir {
        root: PathBuf,
    }

    impl StagingTestDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "uvr-pe-staging-{label}-{}-{seq}",
                std::process::id()
            ));
            if let Err(err) = fs::create_dir_all(&root) {
                panic!("failed to create temp dir {}: {err}", root.display());
            }
            Self { root }
        }
    }

    impl Drop for StagingTestDir {
        fn drop(&mut self) {
            if self.root.exists()
                && let Err(err) = fs::remove_dir_all(&self.root)
            {
                eprintln!("failed to remove temp dir {}: {err}", self.root.display());
            }
        }
    }

    #[test]
    fn prunes_stale_regular_files_and_dirs_in_staging_without_touching_game_dir() {
        let dir = StagingTestDir::new("resilience");
        let game_dir = dir.root.join("game");
        let game_assets = game_dir.join("assets");
        let shim_dir = dir.root.join("shims");
        let staging_dir = dir.root.join("staging");
        for path in [&game_assets, &shim_dir, &staging_dir] {
            if let Err(err) = fs::create_dir_all(path) {
                panic!("failed to create {}: {err}", path.display());
            }
        }

        if let Err(err) = fs::write(game_dir.join("title.exe"), b"exe") {
            panic!("failed to write title.exe: {err}");
        }
        if let Err(err) = fs::write(game_dir.join("data.pak"), b"game-pak") {
            panic!("failed to write data.pak: {err}");
        }
        if let Err(err) = fs::write(game_assets.join("keep.bin"), b"immutable-asset") {
            panic!("failed to write keep.bin: {err}");
        }
        if let Err(err) = fs::write(shim_dir.join("xmem.dll"), b"shim-xmem") {
            panic!("failed to write shim xmem.dll: {err}");
        }

        if let Err(err) = fs::write(staging_dir.join("runtime.log"), b"wine-output") {
            panic!("failed to write runtime.log: {err}");
        }
        if let Err(err) = fs::write(staging_dir.join("data.pak"), b"overwritten-in-staging") {
            panic!("failed to write colliding data.pak: {err}");
        }
        let stale_cache = staging_dir.join("shader_cache");
        if let Err(err) = fs::create_dir_all(&stale_cache) {
            panic!("failed to create stale shader_cache: {err}");
        }
        if let Err(err) = fs::write(stale_cache.join("entry.bin"), b"cached") {
            panic!("failed to write stale shader_cache entry: {err}");
        }
        let colliding_shim_dir = staging_dir.join("xmem.dll");
        if let Err(err) = fs::create_dir_all(&colliding_shim_dir) {
            panic!("failed to create colliding xmem.dll dir: {err}");
        }
        if let Err(err) = fs::write(colliding_shim_dir.join("junk"), b"junk") {
            panic!("failed to write colliding xmem.dll/junk: {err}");
        }
        if let Err(err) = symlink(&game_assets, staging_dir.join("stale-assets-link")) {
            panic!("failed to create stale symlink to game_assets: {err}");
        }

        assert!(matches!(
            prepare_execution_root(&game_dir, &shim_dir, &dir.root),
            Err(PeError::StagingInsideGameDir { .. })
        ));

        let prepared = match prepare_execution_root(&game_dir, &shim_dir, &staging_dir) {
            Ok(prepared) => prepared,
            Err(err) => panic!("prepare_execution_root failed on dirty staging dir: {err}"),
        };
        assert_eq!(prepared.overlaid_shims, vec![String::from("xmem.dll")]);
        assert!(!staging_dir.join("runtime.log").exists());
        assert!(!staging_dir.join("shader_cache").exists());
        assert!(!staging_dir.join("stale-assets-link").exists());
        assert!(staging_dir.join("data.pak").is_symlink());
        assert!(staging_dir.join("xmem.dll").is_symlink());

        let pak_bytes = match fs::read(staging_dir.join("data.pak")) {
            Ok(bytes) => bytes,
            Err(err) => panic!("failed to read staged data.pak: {err}"),
        };
        assert_eq!(pak_bytes, b"game-pak");

        let asset_bytes = match fs::read(game_assets.join("keep.bin")) {
            Ok(bytes) => bytes,
            Err(err) => panic!("failed to read game_dir asset: {err}"),
        };
        assert_eq!(asset_bytes, b"immutable-asset");
    }
}
