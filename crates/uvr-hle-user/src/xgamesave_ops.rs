// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::HRESULT_E_INVALIDARG;
use crate::profile::env_save_dir;
use crate::xgamesave_callbacks::{BlobInfoItem, ContainerInfoItem};
use crate::xgamesave_disk::FsSaveStore;
use crate::xgamesave_repo::{
    MemorySaveStore, SaveContainerSummary, SaveKey, SaveStore, SaveStoreError, SaveUpdateOp,
};
use crate::xgamesave_store::{
    BlobSnapshot, HRESULT_E_FAIL, HRESULT_E_GS_BLOB_NOT_FOUND, HRESULT_E_GS_INVALID_CONTAINER_NAME,
    HRESULT_E_GS_OUT_OF_LOCAL_STORAGE, QUOTA_BYTES, RAW_GAME_SAVE_BLOB_SIZE,
};

pub(crate) struct ContainerLocation {
    pub(crate) provider: u64,
    pub(crate) scid: SaveKey,
    pub(crate) name: SaveKey,
}

pub(crate) struct PreparedCommit {
    pub(crate) scid: SaveKey,
    pub(crate) container_name: SaveKey,
    pub(crate) display_name: Option<String>,
    pub(crate) staged: BTreeMap<SaveKey, SaveUpdateOp>,
}

pub(crate) fn open_store_for_root(save_root: Option<PathBuf>) -> Arc<dyn SaveStore> {
    match save_root {
        Some(root) => Arc::new(FsSaveStore::new(root)),
        None => Arc::new(MemorySaveStore::default()),
    }
}

pub(crate) fn open_default_store() -> Arc<dyn SaveStore> {
    open_store_for_root(env_save_dir())
}

pub(crate) fn parse_container_key(name: String) -> Result<SaveKey, u64> {
    SaveKey::new(name).map_err(|_| HRESULT_E_GS_INVALID_CONTAINER_NAME)
}

pub(crate) fn remaining_quota_in_store(store: &dyn SaveStore, scid: &SaveKey) -> Result<i64, u64> {
    let containers = store
        .list_container_summaries(scid)
        .map_err(|err| save_error_to_hresult(&err))?;
    let used = used_bytes_in_containers(&containers);
    let used_i64 = i64::try_from(used).unwrap_or(i64::MAX);
    let console_remaining = QUOTA_BYTES.saturating_sub(used_i64).max(0);
    let remaining = match store
        .available_storage_bytes()
        .map_err(|err| save_error_to_hresult(&err))?
    {
        Some(fs_avail) => console_remaining.min(i64::try_from(fs_avail).unwrap_or(i64::MAX)),
        None => console_remaining,
    };
    Ok(remaining)
}

pub(crate) fn delete_container_in_store(
    store: &dyn SaveStore,
    scid: &SaveKey,
    name_key: &SaveKey,
) -> Result<(), u64> {
    store
        .delete_container(scid, name_key)
        .map_err(|err| save_error_to_hresult(&err))
}

pub(crate) fn container_info_in_store(
    store: &dyn SaveStore,
    scid: &SaveKey,
    name_key: &SaveKey,
) -> Result<Option<ContainerInfoItem>, u64> {
    let Some(summary) = store
        .read_container_summary(scid, name_key)
        .map_err(|err| save_error_to_hresult(&err))?
    else {
        return Ok(None);
    };
    container_info_item(name_key.as_str(), &summary).map(Some)
}

pub(crate) fn list_container_infos_in_store(
    store: &dyn SaveStore,
    scid: &SaveKey,
    prefix: &str,
) -> Result<VecDeque<ContainerInfoItem>, u64> {
    let containers = store
        .list_container_summaries(scid)
        .map_err(|err| save_error_to_hresult(&err))?;
    let mut infos = VecDeque::new();
    for (name, summary) in &containers {
        if name.as_str().starts_with(prefix) {
            infos.push_back(container_info_item(name.as_str(), summary)?);
        }
    }
    Ok(infos)
}

pub(crate) fn list_blob_infos_in_store(
    store: &dyn SaveStore,
    scid: &SaveKey,
    name: &SaveKey,
    prefix: &str,
) -> Result<VecDeque<BlobInfoItem>, u64> {
    let Some(summary) = store
        .read_container_summary(scid, name)
        .map_err(|err| save_error_to_hresult(&err))?
    else {
        return Ok(VecDeque::new());
    };
    let mut infos = VecDeque::new();
    for (key, &len) in &summary.blob_sizes {
        if key.as_str().starts_with(prefix)
            && let Ok(size) = u32::try_from(len)
        {
            infos.push_back(BlobInfoItem {
                name: key.as_str().to_owned(),
                size,
            });
        }
    }
    Ok(infos)
}

pub(crate) fn snapshot_blobs_in_store(
    store: &dyn SaveStore,
    scid: &SaveKey,
    name: &SaveKey,
    requested_names: Option<&[String]>,
) -> Result<Vec<BlobSnapshot>, u64> {
    let stored = store
        .get_container(scid, name)
        .map_err(|err| save_error_to_hresult(&err))?;
    if let Some(names) = requested_names {
        return names
            .iter()
            .map(|blob_name| {
                let data = stored
                    .as_ref()
                    .and_then(|cont| cont.blobs.get(blob_name.as_str()))
                    .ok_or(HRESULT_E_GS_BLOB_NOT_FOUND)?;
                Ok(BlobSnapshot {
                    name: blob_name.clone(),
                    data: data.clone(),
                })
            })
            .collect();
    }
    Ok(stored.map_or_else(Vec::new, |cont| {
        cont.blobs
            .into_iter()
            .map(|(blob_name, data)| BlobSnapshot {
                name: blob_name.into_string(),
                data,
            })
            .collect()
    }))
}

pub(crate) fn commit_update_in_store(
    store: &dyn SaveStore,
    prepared: &PreparedCommit,
) -> Result<(u64, u64), u64> {
    let containers = store
        .list_container_summaries(&prepared.scid)
        .map_err(|err| save_error_to_hresult(&err))?;
    let projected_used =
        projected_scid_bytes(&containers, &prepared.container_name, &prepared.staged);
    let quota_u64 = u64::try_from(QUOTA_BYTES).map_err(|_| HRESULT_E_INVALIDARG)?;
    if projected_used > quota_u64 {
        return Err(HRESULT_E_GS_OUT_OF_LOCAL_STORAGE);
    }
    let (write_ops, write_bytes) = prepared.staged.values().fold((0u64, 0u64), |acc, op| {
        if let SaveUpdateOp::Write(data) = op {
            (
                acc.0.saturating_add(1),
                acc.1.saturating_add(usize_to_u64(data.len())),
            )
        } else {
            acc
        }
    });
    let now = now_unix_secs();
    store
        .commit_container(
            &prepared.scid,
            &prepared.container_name,
            prepared.display_name.as_deref(),
            now,
            &prepared.staged,
        )
        .map_err(|err| save_error_to_hresult(&err))?;
    Ok((write_ops, write_bytes))
}

pub(crate) fn packed_blobs_size(blobs: &[BlobSnapshot]) -> Result<usize, u64> {
    let mut total = blobs
        .len()
        .checked_mul(RAW_GAME_SAVE_BLOB_SIZE)
        .ok_or(HRESULT_E_INVALIDARG)?;
    for blob in blobs {
        let data_len_u32 = u32::try_from(blob.data.len()).map_err(|_| HRESULT_E_INVALIDARG)?;
        let data_len = usize::try_from(data_len_u32).map_err(|_| HRESULT_E_INVALIDARG)?;
        let name_len = blob.name.len().checked_add(1).ok_or(HRESULT_E_INVALIDARG)?;
        total = total
            .checked_add(name_len)
            .and_then(|acc| acc.checked_add(data_len))
            .ok_or(HRESULT_E_INVALIDARG)?;
    }
    Ok(total)
}

fn container_info_item(
    name: &str,
    summary: &SaveContainerSummary,
) -> Result<ContainerInfoItem, u64> {
    let blob_count = u32::try_from(summary.blob_sizes.len()).map_err(|_| HRESULT_E_INVALIDARG)?;
    Ok(ContainerInfoItem {
        name: name.to_owned(),
        display_name: summary.display_name.clone(),
        blob_count,
        total_size: summary.total_bytes(),
        last_modified_unix: summary.last_modified_unix,
    })
}

fn used_bytes_in_containers(containers: &BTreeMap<SaveKey, SaveContainerSummary>) -> u64 {
    containers
        .values()
        .fold(0u64, |acc, cont| acc.saturating_add(cont.total_bytes()))
}

fn projected_scid_bytes(
    containers: &BTreeMap<SaveKey, SaveContainerSummary>,
    container_name: &SaveKey,
    staged: &BTreeMap<SaveKey, SaveUpdateOp>,
) -> u64 {
    let existing = containers.get(container_name).map(|cont| &cont.blob_sizes);
    let mut projected = used_bytes_in_containers(containers);
    for (blob_name, op) in staged {
        let old_len = existing
            .and_then(|blobs| blobs.get(blob_name))
            .copied()
            .unwrap_or(0);
        projected = projected.saturating_sub(old_len);
        if let SaveUpdateOp::Write(data) = op {
            projected = projected.saturating_add(usize_to_u64(data.len()));
        }
    }
    projected
}

fn usize_to_u64(len: usize) -> u64 {
    u64::try_from(len).unwrap_or(u64::MAX)
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_secs()).ok())
        .unwrap_or(0)
}

const fn save_error_to_hresult(err: &SaveStoreError) -> u64 {
    match err {
        SaveStoreError::InvalidKey | SaveStoreError::LengthOverflow => HRESULT_E_INVALIDARG,
        SaveStoreError::StorageFull { .. } => HRESULT_E_GS_OUT_OF_LOCAL_STORAGE,
        SaveStoreError::CorruptManifest { .. }
        | SaveStoreError::MissingBlob { .. }
        | SaveStoreError::CorruptBlob { .. }
        | SaveStoreError::Io { .. } => HRESULT_E_FAIL,
    }
}
