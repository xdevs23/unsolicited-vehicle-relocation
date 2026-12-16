// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::xgamesave_fs::{
    BoundedReadError, DELETE_TOMBSTONE_DOT_PREFIX, LOCK_FILE_NAME, atomic_write_durable,
    available_fs_bytes, fsync_dir, lock_container_dir, map_io_error, read_bounded_file,
    rename_dir_to_tombstone, try_lock_existing_container_dir,
};
use crate::xgamesave_manifest::{ManifestData, decode_manifest, encode_manifest};
use crate::xgamesave_repo::{
    ManifestCorruption, SaveContainerRecord, SaveContainerSummary, SaveKey, SaveStore,
    SaveStoreError, SaveUpdateOp,
};
use crate::xgamesave_store::QUOTA_BYTES;

const MANIFEST_FILE_NAME: &str = "manifest.bin";
const BLOBS_DIR_NAME: &str = "blobs";
const BLOB_EXTENSION: &str = ".blob";
const BLOB_TMP_PREFIX: &str = ".tmp";
const BLOB_TMP_DOT_PREFIX: &str = ".tmp.";
const MANIFEST_TMP_PREFIX: &str = ".manifest.tmp";
const MANIFEST_TMP_DOT_PREFIX: &str = ".manifest.tmp.";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const MAX_SAVE_FILE_BYTES: u64 = {
    assert!(QUOTA_BYTES >= 0);
    QUOTA_BYTES.cast_unsigned()
};

const fn is_safe_byte(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_' || byte == b'-'
}

const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

pub(crate) fn encode_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for &byte in raw.as_bytes() {
        if is_safe_byte(byte) {
            out.push(char::from(byte));
        } else {
            out.push('%');
            out.push(char::from(HEX_UPPER[usize::from(byte >> 4)]));
            out.push(char::from(HEX_UPPER[usize::from(byte & 0x0F)]));
        }
    }
    out
}

pub(crate) fn decode_name(encoded: &str) -> Option<String> {
    if encoded.is_empty() {
        return None;
    }
    let bytes = encoded.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0usize;
    while idx < bytes.len() {
        let byte = bytes[idx];
        if byte == b'%' {
            let hi = hex_nibble(*bytes.get(idx.checked_add(1)?)?)?;
            let lo = hex_nibble(*bytes.get(idx.checked_add(2)?)?)?;
            let decoded = (hi << 4) | lo;
            if is_safe_byte(decoded) {
                return None;
            }
            out.push(decoded);
            idx = idx.checked_add(3)?;
        } else if is_safe_byte(byte) {
            out.push(byte);
            idx = idx.checked_add(1)?;
        } else {
            return None;
        }
    }
    String::from_utf8(out).ok()
}

pub(crate) struct FsSaveStore {
    root: PathBuf,
}

impl FsSaveStore {
    pub(crate) const fn new(root: PathBuf) -> Self {
        Self { root }
    }

    fn scid_dir(&self, scid: &SaveKey) -> PathBuf {
        self.root.join(encode_name(scid.as_str()))
    }

    fn container_dir(&self, scid: &SaveKey, container_name: &SaveKey) -> PathBuf {
        self.scid_dir(scid)
            .join(encode_name(container_name.as_str()))
    }

    fn commit_locked(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
        display_name: Option<&str>,
        last_modified_unix: i64,
        ops: &BTreeMap<SaveKey, SaveUpdateOp>,
    ) -> Result<(), SaveStoreError> {
        let scid_path = self.scid_dir(scid);
        let dir = scid_path.join(encode_name(container_name.as_str()));
        let blobs_dir = dir.join(BLOBS_DIR_NAME);
        let existing = read_manifest(&dir.join(MANIFEST_FILE_NAME))?;
        let prior_hashes: HashSet<[u8; 32]> = existing
            .as_ref()
            .map(|manifest| manifest.entries.values().copied().collect())
            .unwrap_or_default();
        let next_entries = existing
            .as_ref()
            .map(|manifest| manifest.entries.clone())
            .unwrap_or_default();
        let resolved_display_name = display_name
            .map(ToOwned::to_owned)
            .or_else(|| existing.map(|manifest| manifest.display_name))
            .unwrap_or_else(|| container_name.as_str().to_owned());

        let mut next_manifest = ManifestData {
            display_name: resolved_display_name,
            last_modified_unix,
            entries: next_entries,
        };
        let mut staged_new_blobs = Vec::new();
        let stage_res = stage_and_commit_manifest(
            &dir,
            &blobs_dir,
            &mut next_manifest,
            ops,
            &prior_hashes,
            &mut staged_new_blobs,
        );
        if let Err(err) = stage_res {
            remove_staged_blobs(&staged_new_blobs);
            return Err(err);
        }

        fsync_dir(&scid_path)?;
        fsync_dir(&self.root)?;
        prune_container_files(&dir, &blobs_dir, &next_manifest.entries);
        Ok(())
    }
}

impl SaveStore for FsSaveStore {
    fn list_container_summaries(
        &self,
        scid: &SaveKey,
    ) -> Result<BTreeMap<SaveKey, SaveContainerSummary>, SaveStoreError> {
        let dir = self.scid_dir(scid);
        let entries = match fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
            Err(err) => return Err(map_io_error(dir, err)),
        };
        let mut containers = BTreeMap::new();
        for entry_res in entries {
            let entry = entry_res.map_err(|err| map_io_error(dir.clone(), err))?;
            let file_type = match entry.file_type() {
                Ok(ft) => ft,
                Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                Err(err) => return Err(map_io_error(entry.path(), err)),
            };
            if !file_type.is_dir() {
                continue;
            }
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if name_str.starts_with(DELETE_TOMBSTONE_DOT_PREFIX) {
                continue;
            }
            let Some(container_key) = decode_name(name_str).and_then(|s| SaveKey::new(s).ok())
            else {
                continue;
            };
            match self.read_container_summary(scid, &container_key) {
                Ok(Some(summary)) => {
                    drop(containers.insert(container_key, summary));
                }
                Ok(None) => {}
                Err(
                    err @ (SaveStoreError::CorruptManifest { .. }
                    | SaveStoreError::MissingBlob { .. }
                    | SaveStoreError::CorruptBlob { .. }),
                ) => {
                    eprintln!(
                        "uvr-hle-user: skipping corrupt save container {} in {}: {err}",
                        container_key.as_str(),
                        scid.as_str()
                    );
                }
                Err(err) => return Err(err),
            }
        }
        Ok(containers)
    }

    fn read_container_summary(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<Option<SaveContainerSummary>, SaveStoreError> {
        let dir = self.container_dir(scid, container_name);
        let Some(manifest) = read_manifest(&dir.join(MANIFEST_FILE_NAME))? else {
            return Ok(None);
        };
        let blobs_dir = dir.join(BLOBS_DIR_NAME);
        let blob_sizes = manifest
            .entries
            .into_iter()
            .map(|(blob_name, expected_hash)| {
                let size = read_blob_size(&blobs_dir, blob_name.as_str(), expected_hash)?;
                Ok((blob_name, size))
            })
            .collect::<Result<BTreeMap<_, _>, SaveStoreError>>()?;
        Ok(Some(SaveContainerSummary {
            display_name: manifest.display_name,
            last_modified_unix: manifest.last_modified_unix,
            blob_sizes,
        }))
    }

    fn get_container(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<Option<SaveContainerRecord>, SaveStoreError> {
        let dir = self.container_dir(scid, container_name);
        let Some(manifest) = read_manifest(&dir.join(MANIFEST_FILE_NAME))? else {
            return Ok(None);
        };
        let blobs_dir = dir.join(BLOBS_DIR_NAME);
        let mut blobs = BTreeMap::new();
        for (blob_name, expected_hash) in manifest.entries {
            let data = read_verified_blob(&blobs_dir, blob_name.as_str(), expected_hash)?;
            drop(blobs.insert(blob_name, data));
        }
        Ok(Some(SaveContainerRecord {
            display_name: manifest.display_name,
            last_modified_unix: manifest.last_modified_unix,
            blobs,
        }))
    }

    fn commit_container(
        &mut self,
        scid: &SaveKey,
        container_name: &SaveKey,
        display_name: Option<&str>,
        last_modified_unix: i64,
        ops: &BTreeMap<SaveKey, SaveUpdateOp>,
    ) -> Result<(), SaveStoreError> {
        let dir = self.container_dir(scid, container_name);
        let blobs_dir = dir.join(BLOBS_DIR_NAME);
        let lock = lock_container_dir(&dir)?;
        fs::create_dir_all(&blobs_dir).map_err(|err| map_io_error(blobs_dir, err))?;
        let res = self.commit_locked(scid, container_name, display_name, last_modified_unix, ops);
        drop(lock);
        res
    }

    fn delete_container(
        &mut self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<(), SaveStoreError> {
        let scid_path = self.scid_dir(scid);
        let dir = self.container_dir(scid, container_name);
        let Some(lock) = try_lock_existing_container_dir(&dir)? else {
            return Ok(());
        };
        let Some(tombstone) = rename_dir_to_tombstone(&scid_path, &dir)? else {
            drop(lock);
            return Ok(());
        };
        let res = fsync_dir(&scid_path)
            .and_then(|()| match fs::remove_dir_all(&tombstone) {
                Ok(()) => Ok(()),
                Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(err) => Err(map_io_error(tombstone, err)),
            })
            .and_then(|()| fsync_dir(&scid_path));
        drop(lock);
        res
    }

    fn available_storage_bytes(&self) -> Result<Option<u64>, SaveStoreError> {
        available_fs_bytes(&self.root).map(Some)
    }
}

fn blob_file_name(hash: &[u8; 32]) -> String {
    format!(
        "{}{BLOB_EXTENSION}",
        blake3::Hash::from_bytes(*hash).to_hex()
    )
}

fn stage_and_commit_manifest(
    dir: &Path,
    blobs_dir: &Path,
    next_manifest: &mut ManifestData,
    ops: &BTreeMap<SaveKey, SaveUpdateOp>,
    prior_hashes: &HashSet<[u8; 32]>,
    staged_new_blobs: &mut Vec<PathBuf>,
) -> Result<(), SaveStoreError> {
    for (blob_name, op) in ops {
        match op {
            SaveUpdateOp::Write(data) => {
                let hash = *blake3::hash(data).as_bytes();
                let file_name = blob_file_name(&hash);
                atomic_write_durable(blobs_dir, BLOB_TMP_PREFIX, &file_name, data)?;
                if !prior_hashes.contains(&hash) {
                    staged_new_blobs.push(blobs_dir.join(&file_name));
                }
                next_manifest.entries.extend([(blob_name.clone(), hash)]);
            }
            SaveUpdateOp::Delete => {
                drop(next_manifest.entries.remove_entry(blob_name));
            }
        }
    }
    fsync_dir(blobs_dir)?;
    let manifest_bytes = encode_manifest(
        &next_manifest.display_name,
        next_manifest.last_modified_unix,
        &next_manifest.entries,
    )?;
    atomic_write_durable(
        dir,
        MANIFEST_TMP_PREFIX,
        MANIFEST_FILE_NAME,
        &manifest_bytes,
    )
}

fn remove_staged_blobs(staged_new_blobs: &[PathBuf]) {
    for path in staged_new_blobs {
        if let Err(err) = fs::remove_file(path)
            && err.kind() != io::ErrorKind::NotFound
        {
            eprintln!(
                "uvr-hle-user: failed to roll back staged save blob {}: {err}",
                path.display()
            );
        }
    }
}

fn read_manifest(manifest_path: &Path) -> Result<Option<ManifestData>, SaveStoreError> {
    let bytes = match read_bounded_file(manifest_path, MAX_SAVE_FILE_BYTES) {
        Ok(data) => data,
        Err(BoundedReadError::NotFound) => return Ok(None),
        Err(BoundedReadError::Oversized) => {
            return Err(SaveStoreError::CorruptManifest {
                path: manifest_path.to_path_buf(),
                reason: ManifestCorruption::OversizedFile,
            });
        }
        Err(BoundedReadError::Io(err)) => {
            return Err(map_io_error(manifest_path.to_path_buf(), err));
        }
    };
    decode_manifest(&bytes)
        .map(Some)
        .map_err(|reason| SaveStoreError::CorruptManifest {
            path: manifest_path.to_path_buf(),
            reason,
        })
}

fn read_blob_size(
    blobs_dir: &Path,
    blob_name: &str,
    expected_hash: [u8; 32],
) -> Result<u64, SaveStoreError> {
    let path = blobs_dir.join(blob_file_name(&expected_hash));
    let meta = match fs::metadata(&path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Err(SaveStoreError::MissingBlob {
                path,
                blob_name: blob_name.to_owned(),
                expected_hash,
            });
        }
        Err(err) => return Err(map_io_error(path, err)),
    };
    if !meta.is_file() || meta.len() > MAX_SAVE_FILE_BYTES {
        return Err(SaveStoreError::CorruptBlob {
            path,
            blob_name: blob_name.to_owned(),
            expected_hash,
            actual_hash: [0u8; 32],
        });
    }
    Ok(meta.len())
}

fn read_verified_blob(
    blobs_dir: &Path,
    blob_name: &str,
    expected_hash: [u8; 32],
) -> Result<Vec<u8>, SaveStoreError> {
    let path = blobs_dir.join(blob_file_name(&expected_hash));
    let data = match read_bounded_file(&path, MAX_SAVE_FILE_BYTES) {
        Ok(bytes) => bytes,
        Err(BoundedReadError::NotFound) => {
            return Err(SaveStoreError::MissingBlob {
                path,
                blob_name: blob_name.to_owned(),
                expected_hash,
            });
        }
        Err(BoundedReadError::Oversized) => {
            return Err(SaveStoreError::CorruptBlob {
                path,
                blob_name: blob_name.to_owned(),
                expected_hash,
                actual_hash: [0u8; 32],
            });
        }
        Err(BoundedReadError::Io(err)) => return Err(map_io_error(path, err)),
    };
    let actual_hash = *blake3::hash(&data).as_bytes();
    if actual_hash != expected_hash {
        return Err(SaveStoreError::CorruptBlob {
            path,
            blob_name: blob_name.to_owned(),
            expected_hash,
            actual_hash,
        });
    }
    Ok(data)
}

fn prune_container_files(dir: &Path, blobs_dir: &Path, entries: &BTreeMap<SaveKey, [u8; 32]>) {
    let referenced: HashSet<String> = entries.values().map(blob_file_name).collect();
    prune_matching_files(blobs_dir, |name| {
        (name.ends_with(BLOB_EXTENSION) && !referenced.contains(name))
            || name.starts_with(BLOB_TMP_DOT_PREFIX)
    });
    prune_matching_files(dir, |name| {
        name != LOCK_FILE_NAME
            && name != MANIFEST_FILE_NAME
            && name.starts_with(MANIFEST_TMP_DOT_PREFIX)
    });
}

fn prune_matching_files(dir: &Path, should_remove: impl Fn(&str) -> bool) {
    let rd = match fs::read_dir(dir) {
        Ok(dir_iter) => dir_iter,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return,
        Err(err) => {
            eprintln!(
                "uvr-hle-user: failed to scan save dir {}: {err}",
                dir.display()
            );
            return;
        }
    };
    for entry_res in rd {
        let Ok(entry) = entry_res else {
            continue;
        };
        if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
            continue;
        }
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        if should_remove(name_str) {
            let path = entry.path();
            if let Err(err) = fs::remove_file(&path)
                && err.kind() != io::ErrorKind::NotFound
            {
                eprintln!(
                    "uvr-hle-user: failed to prune stale save file {}: {err}",
                    path.display()
                );
            }
        }
    }
}
