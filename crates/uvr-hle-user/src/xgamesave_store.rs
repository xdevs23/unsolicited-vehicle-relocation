// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::HRESULT_E_INVALIDARG;
use crate::profile::env_save_dir;
use crate::xasync_types::CONTINUATION_TOKEN_ID_MASK;
use crate::xgamesave_callbacks::{BlobInfoItem, ContainerInfoItem, PendingEnumeration};
use crate::xgamesave_disk::FsSaveStore;
use crate::xgamesave_repo::{
    MemorySaveStore, SaveContainerRecord, SaveContainerSummary, SaveKey, SaveStore, SaveStoreError,
    SaveUpdateOp,
};

pub(crate) const XGAMESAVE_CONTINUATION_TOKEN_PREFIX: u64 = 0x4753_0000_0000_0000;
pub(crate) const HRESULT_E_FAIL: u64 = 0x8000_4005;
pub(crate) const HRESULT_E_GS_INVALID_CONTAINER_NAME: u64 = 0x8083_0001;
pub(crate) const HRESULT_E_GS_OUT_OF_LOCAL_STORAGE: u64 = 0x8083_0003;
pub(crate) const HRESULT_E_GS_PROVIDED_BUFFER_TOO_SMALL: u64 = 0x8083_0007;
pub(crate) const HRESULT_E_GS_BLOB_NOT_FOUND: u64 = 0x8083_0008;

pub(crate) const QUOTA_BYTES: i64 = 256 * 1024 * 1024;
pub(crate) const RAW_GAME_SAVE_BLOB_SIZE: usize = 24;

#[derive(Clone)]
pub(crate) struct BlobSnapshot {
    pub(crate) name: String,
    pub(crate) data: Vec<u8>,
}

struct ContainerHandleEntry {
    provider: u64,
    scid: SaveKey,
    name: SaveKey,
}

struct UpdateHandleEntry {
    container: u64,
    display_name: Option<String>,
    staged: BTreeMap<SaveKey, SaveUpdateOp>,
    committed: bool,
}

pub(crate) struct GameSaveTables {
    next_handle: u64,
    next_enumeration_id: u64,
    providers: HashMap<u64, SaveKey>,
    containers: HashMap<u64, ContainerHandleEntry>,
    updates: HashMap<u64, UpdateHandleEntry>,
    pending_reads: HashMap<u64, Vec<BlobSnapshot>>,
    pending_enumerations: HashMap<u64, PendingEnumeration>,
    store: Box<dyn SaveStore>,
}

impl GameSaveTables {
    pub(crate) fn new() -> Self {
        Self::with_save_root(env_save_dir())
    }

    pub(crate) fn with_save_root(save_root: Option<PathBuf>) -> Self {
        let store: Box<dyn SaveStore> = match save_root {
            Some(root) => Box::new(FsSaveStore::new(root)),
            None => Box::new(MemorySaveStore::default()),
        };
        Self::with_store(store)
    }

    pub(crate) fn with_store(store: Box<dyn SaveStore>) -> Self {
        Self {
            next_handle: 1,
            next_enumeration_id: 1,
            providers: HashMap::new(),
            containers: HashMap::new(),
            updates: HashMap::new(),
            pending_reads: HashMap::new(),
            pending_enumerations: HashMap::new(),
            store,
        }
    }

    fn alloc_handle(&mut self) -> Result<u64, u64> {
        let handle = self.next_handle;
        self.next_handle = handle.checked_add(1).ok_or(HRESULT_E_INVALIDARG)?;
        Ok(handle)
    }

    pub(crate) fn open_provider(&mut self, scid: String) -> Result<u64, u64> {
        let scid_key = SaveKey::new(scid).map_err(|_| HRESULT_E_INVALIDARG)?;
        let handle = self.alloc_handle()?;
        drop(self.providers.insert(handle, scid_key));
        Ok(handle)
    }

    pub(crate) fn close_provider(&mut self, provider: u64) {
        if self.providers.remove(&provider).is_none() {
            return;
        }
        self.containers
            .retain(|_, entry| entry.provider != provider);
        self.updates
            .retain(|_, entry| self.containers.contains_key(&entry.container));
        self.pending_enumerations
            .retain(|_, pending| pending.provider != provider);
    }

    pub(crate) fn remaining_quota(&self, provider: u64) -> Result<i64, u64> {
        let scid = self.providers.get(&provider).ok_or(HRESULT_E_INVALIDARG)?;
        let containers = self
            .store
            .list_container_summaries(scid)
            .map_err(|err| save_error_to_hresult(&err))?;
        let used = used_bytes_in_containers(&containers);
        let used_i64 = i64::try_from(used).unwrap_or(i64::MAX);
        let console_remaining = QUOTA_BYTES.saturating_sub(used_i64).max(0);
        let remaining = match self
            .store
            .available_storage_bytes()
            .map_err(|err| save_error_to_hresult(&err))?
        {
            Some(fs_avail) => console_remaining.min(i64::try_from(fs_avail).unwrap_or(i64::MAX)),
            None => console_remaining,
        };
        Ok(remaining)
    }

    pub(crate) fn delete_container(&mut self, provider: u64, name: &str) -> Result<(), u64> {
        let name_key = parse_container_key(name.to_owned())?;
        let scid = self.provider_scid(provider)?;
        self.store
            .delete_container(&scid, &name_key)
            .map_err(|err| save_error_to_hresult(&err))
    }

    pub(crate) fn container_info(
        &self,
        provider: u64,
        name: &str,
    ) -> Result<Option<ContainerInfoItem>, u64> {
        let name_key = parse_container_key(name.to_owned())?;
        let scid = self.provider_scid(provider)?;
        let Some(summary) = self
            .store
            .read_container_summary(&scid, &name_key)
            .map_err(|err| save_error_to_hresult(&err))?
        else {
            return Ok(None);
        };
        container_info_item(name_key.as_str(), &summary).map(Some)
    }

    pub(crate) fn list_container_infos_by_prefix(
        &self,
        provider: u64,
        prefix: &str,
    ) -> Result<VecDeque<ContainerInfoItem>, u64> {
        let scid = self.provider_scid(provider)?;
        let containers = self
            .store
            .list_container_summaries(&scid)
            .map_err(|err| save_error_to_hresult(&err))?;
        let mut infos = VecDeque::new();
        for (name, summary) in &containers {
            if name.as_str().starts_with(prefix) {
                infos.push_back(container_info_item(name.as_str(), summary)?);
            }
        }
        Ok(infos)
    }

    pub(crate) fn insert_enumeration(&mut self, pending: PendingEnumeration) -> Result<u64, u64> {
        let id = self.next_enumeration_id;
        if id == 0 || id > CONTINUATION_TOKEN_ID_MASK {
            return Err(HRESULT_E_INVALIDARG);
        }
        self.next_enumeration_id = id.checked_add(1).ok_or(HRESULT_E_INVALIDARG)?;
        let token = XGAMESAVE_CONTINUATION_TOKEN_PREFIX | id;
        drop(self.pending_enumerations.insert(token, pending));
        Ok(token)
    }

    pub(crate) fn has_enumeration(&self, token: u64) -> bool {
        self.pending_enumerations.contains_key(&token)
    }

    pub(crate) fn enumeration_mut(&mut self, token: u64) -> Option<&mut PendingEnumeration> {
        self.pending_enumerations.get_mut(&token)
    }

    pub(crate) fn remove_enumeration(&mut self, token: u64) -> Option<PendingEnumeration> {
        self.pending_enumerations.remove(&token)
    }

    pub(crate) fn create_container(&mut self, provider: u64, name: String) -> Result<u64, u64> {
        let name_key = parse_container_key(name)?;
        let scid = self.provider_scid(provider)?;
        let handle = self.alloc_handle()?;
        let entry = ContainerHandleEntry {
            provider,
            scid,
            name: name_key,
        };
        drop(self.containers.insert(handle, entry));
        Ok(handle)
    }

    pub(crate) fn close_container(&mut self, container: u64) {
        if self.containers.remove(&container).is_some() {
            self.updates.retain(|_, entry| entry.container != container);
        }
    }

    pub(crate) fn list_blob_infos_by_prefix(
        &self,
        container: u64,
        prefix: &str,
    ) -> Result<(u64, VecDeque<BlobInfoItem>), u64> {
        let entry = self
            .containers
            .get(&container)
            .ok_or(HRESULT_E_INVALIDARG)?;
        let provider = entry.provider;
        let Some(summary) = self
            .store
            .read_container_summary(&entry.scid, &entry.name)
            .map_err(|err| save_error_to_hresult(&err))?
        else {
            return Ok((provider, VecDeque::new()));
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
        Ok((provider, infos))
    }

    pub(crate) fn validate_container(&self, container: u64) -> Result<(), u64> {
        self.containers
            .contains_key(&container)
            .then_some(())
            .ok_or(HRESULT_E_INVALIDARG)
    }

    pub(crate) fn snapshot_blobs(
        &self,
        container: u64,
        requested_names: Option<&[String]>,
    ) -> Result<Vec<BlobSnapshot>, u64> {
        let stored = self.load_container(container)?;
        if let Some(names) = requested_names {
            return names
                .iter()
                .map(|name| {
                    let data = stored
                        .as_ref()
                        .and_then(|cont| cont.blobs.get(name.as_str()))
                        .ok_or(HRESULT_E_GS_BLOB_NOT_FOUND)?;
                    Ok(BlobSnapshot {
                        name: name.clone(),
                        data: data.clone(),
                    })
                })
                .collect();
        }
        Ok(stored.map_or_else(Vec::new, |cont| {
            cont.blobs
                .into_iter()
                .map(|(name, data)| BlobSnapshot {
                    name: name.into_string(),
                    data,
                })
                .collect()
        }))
    }

    fn load_container(&self, container: u64) -> Result<Option<SaveContainerRecord>, u64> {
        let entry = self
            .containers
            .get(&container)
            .ok_or(HRESULT_E_INVALIDARG)?;
        self.store
            .get_container(&entry.scid, &entry.name)
            .map_err(|err| save_error_to_hresult(&err))
    }

    pub(crate) fn store_pending_read(&mut self, async_ptr: u64, blobs: Vec<BlobSnapshot>) {
        drop(self.pending_reads.insert(async_ptr, blobs));
    }

    pub(crate) fn pending_read_required_size(&self, async_ptr: u64) -> Option<Result<usize, u64>> {
        self.pending_reads
            .get(&async_ptr)
            .map(|blobs| packed_blobs_size(blobs))
    }

    pub(crate) fn take_pending_read(&mut self, async_ptr: u64) -> Option<Vec<BlobSnapshot>> {
        self.pending_reads.remove(&async_ptr)
    }

    pub(crate) fn create_update(
        &mut self,
        container: u64,
        display_name: Option<String>,
    ) -> Result<u64, u64> {
        self.validate_container(container)?;
        let handle = self.alloc_handle()?;
        let entry = UpdateHandleEntry {
            container,
            display_name,
            staged: BTreeMap::new(),
            committed: false,
        };
        drop(self.updates.insert(handle, entry));
        Ok(handle)
    }

    pub(crate) fn close_update(&mut self, update: u64) {
        drop(self.updates.remove(&update));
    }

    pub(crate) fn stage_op(
        &mut self,
        update: u64,
        blob_name: String,
        op: SaveUpdateOp,
    ) -> Result<(), u64> {
        let blob_key = SaveKey::new(blob_name).map_err(|_| HRESULT_E_INVALIDARG)?;
        let entry = self.updates.get_mut(&update).ok_or(HRESULT_E_INVALIDARG)?;
        if entry.committed {
            return Err(HRESULT_E_INVALIDARG);
        }
        drop(entry.staged.insert(blob_key, op));
        Ok(())
    }

    pub(crate) fn validate_update(&self, update: u64) -> Result<(), u64> {
        let entry = self.updates.get(&update).ok_or(HRESULT_E_INVALIDARG)?;
        (!entry.committed && self.containers.contains_key(&entry.container))
            .then_some(())
            .ok_or(HRESULT_E_INVALIDARG)
    }

    pub(crate) fn commit_update(&mut self, update: u64) -> Result<(u64, u64), u64> {
        self.validate_update(update)?;
        let container_handle = self.updates[&update].container;
        let entry_ref = &self.containers[&container_handle];
        let (scid, container_name) = (entry_ref.scid.clone(), entry_ref.name.clone());
        let containers = self
            .store
            .list_container_summaries(&scid)
            .map_err(|err| save_error_to_hresult(&err))?;
        let update_ref = self.updates.get(&update).ok_or(HRESULT_E_INVALIDARG)?;
        let projected_used = projected_scid_bytes(&containers, &container_name, &update_ref.staged);
        let quota_u64 = u64::try_from(QUOTA_BYTES).map_err(|_| HRESULT_E_INVALIDARG)?;
        if projected_used > quota_u64 {
            return Err(HRESULT_E_GS_OUT_OF_LOCAL_STORAGE);
        }
        let (write_ops, write_bytes) = update_ref.staged.values().fold((0u64, 0u64), |acc, op| {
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
        self.store
            .commit_container(
                &scid,
                &container_name,
                update_ref.display_name.as_deref(),
                now,
                &update_ref.staged,
            )
            .map_err(|err| save_error_to_hresult(&err))?;
        let update_entry = self.updates.get_mut(&update).ok_or(HRESULT_E_INVALIDARG)?;
        update_entry.staged.clear();
        update_entry.committed = true;
        Ok((write_ops, write_bytes))
    }

    fn provider_scid(&self, provider: u64) -> Result<SaveKey, u64> {
        self.providers
            .get(&provider)
            .cloned()
            .ok_or(HRESULT_E_INVALIDARG)
    }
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

fn parse_container_key(name: String) -> Result<SaveKey, u64> {
    SaveKey::new(name).map_err(|_| HRESULT_E_GS_INVALID_CONTAINER_NAME)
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
