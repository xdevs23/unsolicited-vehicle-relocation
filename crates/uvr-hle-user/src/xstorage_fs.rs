// SPDX-License-Identifier: MIT

use std::env;
use std::fs;
use std::io;
use std::mem::{offset_of, size_of};
use std::path::{Path, PathBuf};

use crate::error::HRESULT_E_FAIL;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct SpaceInfo {
    pub(crate) available_free: u64,
    pub(crate) total_free: u64,
    pub(crate) used: u64,
    pub(crate) total: u64,
}

const _: () = {
    assert!(size_of::<SpaceInfo>() == 32);
    assert!(offset_of!(SpaceInfo, available_free) == 0);
    assert!(offset_of!(SpaceInfo, total_free) == 8);
    assert!(offset_of!(SpaceInfo, used) == 16);
    assert!(offset_of!(SpaceInfo, total) == 24);
};

pub(crate) fn env_wineprefix() -> Option<PathBuf> {
    env::var_os("WINEPREFIX")
        .filter(|raw| !raw.is_empty())
        .map(PathBuf::from)
}

pub(crate) fn resolve_backing_dir(
    configured_dir: Option<&Path>,
    wineprefix: Option<&Path>,
) -> Result<PathBuf, u64> {
    if let Some(dir) = configured_dir {
        fs::create_dir_all(dir).map_err(|err| {
            eprintln!(
                "uvr-hle-user: xstorage failed to create backing dir {}: {err}",
                dir.display()
            );
            HRESULT_E_FAIL
        })?;
        return Ok(dir.to_path_buf());
    }
    if let Some(prefix) = wineprefix {
        let p_drive = prefix.join("dosdevices").join("p:");
        match fs::metadata(&p_drive) {
            Ok(meta) if meta.is_dir() => return Ok(p_drive),
            Ok(_) => {
                eprintln!(
                    "uvr-hle-user: xstorage dosdevices/p: is not a directory: {}",
                    p_drive.display()
                );
            }
            Err(err) => {
                eprintln!(
                    "uvr-hle-user: xstorage failed to inspect dosdevices/p: {}: {err}",
                    p_drive.display()
                );
            }
        }
    }
    Err(HRESULT_E_FAIL)
}

fn resolve_z_root(wineprefix: Option<&Path>) -> Result<PathBuf, u64> {
    let Some(prefix) = wineprefix else {
        return Ok(PathBuf::from("/"));
    };
    let z_drive = prefix.join("dosdevices").join("z:");
    match fs::symlink_metadata(&z_drive) {
        Ok(_) => fs::canonicalize(&z_drive).map_err(|err| {
            eprintln!(
                "uvr-hle-user: xstorage failed to canonicalize dosdevices/z: {}: {err}",
                z_drive.display()
            );
            HRESULT_E_FAIL
        }),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(PathBuf::from("/")),
        Err(err) => {
            eprintln!(
                "uvr-hle-user: xstorage failed to inspect dosdevices/z: {}: {err}",
                z_drive.display()
            );
            Err(HRESULT_E_FAIL)
        }
    }
}

pub(crate) fn resolve_guest_path(
    backing_dir: &Path,
    wineprefix: Option<&Path>,
) -> Result<String, u64> {
    let canonical_backing = fs::canonicalize(backing_dir).map_err(|err| {
        eprintln!(
            "uvr-hle-user: xstorage failed to canonicalize backing dir {}: {err}",
            backing_dir.display()
        );
        HRESULT_E_FAIL
    })?;
    if let Some(prefix) = wineprefix {
        let p_drive = prefix.join("dosdevices").join("p:");
        if fs::canonicalize(&p_drive).is_ok_and(|target| target == canonical_backing) {
            return Ok(String::from("P:\\"));
        }
    }
    let z_root = resolve_z_root(wineprefix)?;
    let relative = canonical_backing.strip_prefix(&z_root).map_err(|_| {
        eprintln!(
            "uvr-hle-user: xstorage backing dir {} is outside dosdevices/z: target {}",
            canonical_backing.display(),
            z_root.display()
        );
        HRESULT_E_FAIL
    })?;
    let utf8 = relative.to_str().ok_or_else(|| {
        eprintln!(
            "uvr-hle-user: xstorage backing dir {} is not valid UTF-8",
            canonical_backing.display()
        );
        HRESULT_E_FAIL
    })?;
    let stripped = utf8.trim_matches('/');
    if stripped.is_empty() {
        Ok(String::from("Z:\\"))
    } else {
        Ok(format!("Z:\\{}\\", stripped.replace('/', "\\")))
    }
}

pub(crate) fn directory_used_bytes(root: &Path) -> io::Result<u64> {
    let mut total = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == io::ErrorKind::NotFound && dir != root => continue,
            Err(err) => return Err(err),
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                Err(err) => return Err(err),
            };
            let path = entry.path();
            let meta = match fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                Err(err) => return Err(err),
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    Ok(total)
}

pub(crate) fn compute_space_info(
    backing_dir: &Path,
    quota_bytes: Option<u64>,
) -> Result<SpaceInfo, u64> {
    let used_bytes = directory_used_bytes(backing_dir).map_err(|err| {
        eprintln!(
            "uvr-hle-user: xstorage failed to measure usage in {}: {err}",
            backing_dir.display()
        );
        HRESULT_E_FAIL
    })?;
    let vfs = rustix::fs::statvfs(backing_dir).map_err(|err| {
        eprintln!(
            "uvr-hle-user: xstorage statvfs failed for {}: {err}",
            backing_dir.display()
        );
        HRESULT_E_FAIL
    })?;
    let block_size = if vfs.f_frsize > 0 {
        vfs.f_frsize
    } else {
        vfs.f_bsize
    };
    let host_free = vfs.f_bavail.saturating_mul(block_size);
    let total_bytes = quota_bytes.unwrap_or_else(|| host_free.saturating_add(used_bytes));
    let quota_free = total_bytes.saturating_sub(used_bytes);
    let available_free_bytes = quota_free.min(host_free);
    Ok(SpaceInfo {
        available_free: available_free_bytes,
        total_free: quota_free,
        used: used_bytes,
        total: total_bytes,
    })
}
