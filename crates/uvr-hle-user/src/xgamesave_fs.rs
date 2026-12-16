// SPDX-License-Identifier: MIT

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rustix::fs::FlockOperation;

use crate::xgamesave_repo::SaveStoreError;

pub(crate) const LOCK_FILE_NAME: &str = ".lock";
pub(crate) const DELETE_TOMBSTONE_DOT_PREFIX: &str = ".del.";
const MAX_TMP_CREATE_ATTEMPTS: usize = 64;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) enum BoundedReadError {
    NotFound,
    Oversized,
    Io(io::Error),
}

pub(crate) fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, BoundedReadError> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Err(BoundedReadError::NotFound);
        }
        Err(err) => return Err(BoundedReadError::Io(err)),
    };
    let meta = file.metadata().map_err(BoundedReadError::Io)?;
    if meta.len() > max_bytes {
        return Err(BoundedReadError::Oversized);
    }
    let mut bytes = Vec::new();
    let cap = max_bytes.saturating_add(1);
    let read_len = file
        .take(cap)
        .read_to_end(&mut bytes)
        .map_err(BoundedReadError::Io)?;
    if u64::try_from(read_len).unwrap_or(u64::MAX) > max_bytes {
        return Err(BoundedReadError::Oversized);
    }
    Ok(bytes)
}

pub(crate) fn fsync_dir(dir: &Path) -> Result<(), SaveStoreError> {
    let file = File::open(dir).map_err(|err| map_io_error(dir.to_path_buf(), err))?;
    file.sync_all()
        .map_err(|err| map_io_error(dir.to_path_buf(), err))
}

fn create_unique_tmp_file(
    parent_dir: &Path,
    tmp_prefix: &str,
) -> Result<(PathBuf, File), SaveStoreError> {
    let pid = std::process::id();
    let mut last_path = PathBuf::new();
    for _ in 0..MAX_TMP_CREATE_ATTEMPTS {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent_dir.join(format!("{tmp_prefix}.{pid}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                last_path = tmp_path;
            }
            Err(err) => return Err(map_io_error(tmp_path, err)),
        }
    }
    Err(map_io_error(
        last_path,
        io::Error::from(io::ErrorKind::AlreadyExists),
    ))
}

pub(crate) fn atomic_write_durable(
    parent_dir: &Path,
    tmp_prefix: &str,
    final_name: &str,
    data: &[u8],
) -> Result<(), SaveStoreError> {
    fs::create_dir_all(parent_dir).map_err(|err| map_io_error(parent_dir.to_path_buf(), err))?;
    let (tmp_path, mut file) = create_unique_tmp_file(parent_dir, tmp_prefix)?;
    let final_path = parent_dir.join(final_name);
    let write_res = file
        .write_all(data)
        .and_then(|()| file.sync_all())
        .map_err(|err| map_io_error(tmp_path.clone(), err))
        .and_then(|()| {
            drop(file);
            fs::rename(&tmp_path, &final_path).map_err(|err| map_io_error(final_path.clone(), err))
        });
    if let Err(err) = write_res {
        if let Err(rm_err) = fs::remove_file(&tmp_path)
            && rm_err.kind() != io::ErrorKind::NotFound
        {
            eprintln!(
                "uvr-hle-user: failed to clean up temp save file {}: {rm_err}",
                tmp_path.display()
            );
        }
        return Err(err);
    }
    fsync_dir(parent_dir)
}

fn flock_exclusive(file: &File, path: &Path) -> Result<(), SaveStoreError> {
    loop {
        match rustix::fs::flock(file, FlockOperation::LockExclusive) {
            Ok(()) => return Ok(()),
            Err(rustix::io::Errno::INTR) => {}
            Err(errno) => return Err(map_io_error(path.to_path_buf(), io::Error::from(errno))),
        }
    }
}

fn lock_inode_matches(file: &File, lock_path: &Path) -> Result<Option<bool>, SaveStoreError> {
    let fd_meta = file
        .metadata()
        .map_err(|err| map_io_error(lock_path.to_path_buf(), err))?;
    match fs::metadata(lock_path) {
        Ok(path_meta) => Ok(Some(
            path_meta.dev() == fd_meta.dev() && path_meta.ino() == fd_meta.ino(),
        )),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(map_io_error(lock_path.to_path_buf(), err)),
    }
}

pub(crate) fn lock_container_dir(dir: &Path) -> Result<File, SaveStoreError> {
    let lock_path = dir.join(LOCK_FILE_NAME);
    loop {
        fs::create_dir_all(dir).map_err(|err| map_io_error(dir.to_path_buf(), err))?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|err| map_io_error(lock_path.clone(), err))?;
        flock_exclusive(&file, &lock_path)?;
        if lock_inode_matches(&file, &lock_path)? == Some(true) {
            return Ok(file);
        }
    }
}

pub(crate) fn try_lock_existing_container_dir(dir: &Path) -> Result<Option<File>, SaveStoreError> {
    let lock_path = dir.join(LOCK_FILE_NAME);
    loop {
        if !dir.exists() {
            return Ok(None);
        }
        let file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
        {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(map_io_error(lock_path, err)),
        };
        flock_exclusive(&file, &lock_path)?;
        match lock_inode_matches(&file, &lock_path)? {
            Some(true) => return Ok(Some(file)),
            Some(false) => {}
            None => return Ok(None),
        }
    }
}

pub(crate) fn rename_dir_to_tombstone(
    scid_path: &Path,
    dir: &Path,
) -> Result<Option<PathBuf>, SaveStoreError> {
    let pid = std::process::id();
    let mut last_path = PathBuf::new();
    for _ in 0..MAX_TMP_CREATE_ATTEMPTS {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tombstone = scid_path.join(format!("{DELETE_TOMBSTONE_DOT_PREFIX}{pid}.{seq}"));
        if tombstone.exists() {
            last_path = tombstone;
            continue;
        }
        match fs::rename(dir, &tombstone) {
            Ok(()) => return Ok(Some(tombstone)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err)
                if err.kind() == io::ErrorKind::AlreadyExists
                    || err.kind() == io::ErrorKind::DirectoryNotEmpty =>
            {
                last_path = tombstone;
            }
            Err(err) => return Err(map_io_error(dir.to_path_buf(), err)),
        }
    }
    Err(map_io_error(
        last_path,
        io::Error::from(io::ErrorKind::AlreadyExists),
    ))
}

pub(crate) fn available_fs_bytes(root: &Path) -> Result<u64, SaveStoreError> {
    let mut current = Some(root);
    while let Some(candidate) = current {
        match rustix::fs::statvfs(candidate) {
            Ok(vfs) => return Ok(vfs.f_bavail.saturating_mul(vfs.f_frsize)),
            Err(rustix::io::Errno::NOENT) => {
                current = candidate
                    .parent()
                    .filter(|parent| !parent.as_os_str().is_empty());
            }
            Err(errno) => {
                return Err(map_io_error(
                    candidate.to_path_buf(),
                    io::Error::from(errno),
                ));
            }
        }
    }
    let fallback = Path::new(".");
    rustix::fs::statvfs(fallback)
        .map(|vfs| vfs.f_bavail.saturating_mul(vfs.f_frsize))
        .map_err(|errno| map_io_error(fallback.to_path_buf(), io::Error::from(errno)))
}

fn is_storage_full(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::StorageFull
        || err.raw_os_error() == Some(rustix::io::Errno::NOSPC.raw_os_error())
        || err.raw_os_error() == Some(rustix::io::Errno::DQUOT.raw_os_error())
}

pub(crate) fn map_io_error(path: PathBuf, source: io::Error) -> SaveStoreError {
    if is_storage_full(&source) {
        SaveStoreError::StorageFull { path, source }
    } else {
        SaveStoreError::Io { path, source }
    }
}
