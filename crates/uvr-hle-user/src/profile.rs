// SPDX-License-Identifier: MIT

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::UserError;

fn env_data_dir() -> Option<PathBuf> {
    env::var_os("UVR_DATA_DIR")
        .filter(|raw| !raw.is_empty())
        .map(PathBuf::from)
}

pub(crate) fn env_save_dir() -> Option<PathBuf> {
    env_data_dir().map(|dir| dir.join("saves"))
}

pub(crate) fn env_storage_dir() -> Option<PathBuf> {
    env_data_dir().map(|dir| dir.join("storage"))
}

pub(crate) fn create_save_dir(base: &Path) -> Result<PathBuf, UserError> {
    let saves = base.join("saves");
    fs::create_dir_all(&saves).map_err(|source| UserError::SaveDirIo {
        path: saves.clone(),
        source,
    })?;
    Ok(saves)
}

pub(crate) fn create_storage_dir(base: &Path) -> Result<PathBuf, UserError> {
    let storage = base.join("storage");
    fs::create_dir_all(&storage).map_err(|source| UserError::StorageDirIo {
        path: storage.clone(),
        source,
    })?;
    Ok(storage)
}

pub(crate) fn prepare_env_data_dirs() {
    if let Some(base) = env_data_dir() {
        if let Err(err) = create_save_dir(&base) {
            eprintln!("uvr-hle-user: {err}");
        }
        if let Err(err) = create_storage_dir(&base) {
            eprintln!("uvr-hle-user: {err}");
        }
    }
}
