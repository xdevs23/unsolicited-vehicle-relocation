// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap};

use crate::error::HRESULT_E_INVALIDARG;
use crate::xasync_types::CONTINUATION_TOKEN_ID_MASK;
use crate::xgamesave_callbacks::PendingEnumeration;
pub(crate) use crate::xgamesave_ops::{
    ContainerLocation, PreparedCommit, packed_blobs_size, parse_container_key,
};
use crate::xgamesave_repo::{SaveKey, SaveUpdateOp};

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
    committing: bool,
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
}

impl GameSaveTables {
    pub(crate) fn new() -> Self {
        Self {
            next_handle: 1,
            next_enumeration_id: 1,
            providers: HashMap::new(),
            containers: HashMap::new(),
            updates: HashMap::new(),
            pending_reads: HashMap::new(),
            pending_enumerations: HashMap::new(),
        }
    }

    fn alloc_handle(&mut self) -> Result<u64, u64> {
        let handle = self.next_handle;
        self.next_handle = handle.checked_add(1).ok_or(HRESULT_E_FAIL)?;
        Ok(handle)
    }

    pub(crate) fn open_provider(&mut self, scid: String) -> Result<u64, u64> {
        let scid_key = SaveKey::new(scid).map_err(|_| HRESULT_E_INVALIDARG)?;
        let handle = self.alloc_handle()?;
        if self.providers.insert(handle, scid_key).is_some() {
            return Err(HRESULT_E_FAIL);
        }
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

    pub(crate) fn resolve_provider(&self, provider: u64) -> Result<SaveKey, u64> {
        self.providers
            .get(&provider)
            .cloned()
            .ok_or(HRESULT_E_INVALIDARG)
    }

    pub(crate) fn resolve_container(&self, container: u64) -> Result<ContainerLocation, u64> {
        let entry = self
            .containers
            .get(&container)
            .ok_or(HRESULT_E_INVALIDARG)?;
        Ok(ContainerLocation {
            provider: entry.provider,
            scid: entry.scid.clone(),
            name: entry.name.clone(),
        })
    }

    pub(crate) fn insert_enumeration(&mut self, pending: PendingEnumeration) -> Result<u64, u64> {
        let id = self.next_enumeration_id;
        if id == 0 || id > CONTINUATION_TOKEN_ID_MASK {
            return Err(HRESULT_E_FAIL);
        }
        self.next_enumeration_id = id.checked_add(1).ok_or(HRESULT_E_FAIL)?;
        let token = XGAMESAVE_CONTINUATION_TOKEN_PREFIX | id;
        if self.pending_enumerations.insert(token, pending).is_some() {
            return Err(HRESULT_E_FAIL);
        }
        Ok(token)
    }

    pub(crate) fn has_enumeration(&self, token: u64) -> bool {
        self.pending_enumerations.contains_key(&token)
    }

    pub(crate) fn enumeration_mut(&mut self, token: u64) -> Option<&mut PendingEnumeration> {
        self.pending_enumerations.get_mut(&token)
    }

    pub(crate) fn remove_enumeration(&mut self, token: u64) {
        self.pending_enumerations.retain(|&id, _| id != token);
    }

    pub(crate) fn create_container(&mut self, provider: u64, name: String) -> Result<u64, u64> {
        let name_key = parse_container_key(name)?;
        let scid = self.resolve_provider(provider)?;
        let handle = self.alloc_handle()?;
        let entry = ContainerHandleEntry {
            provider,
            scid,
            name: name_key,
        };
        if self.containers.insert(handle, entry).is_some() {
            return Err(HRESULT_E_FAIL);
        }
        Ok(handle)
    }

    pub(crate) fn close_container(&mut self, container: u64) {
        if self.containers.remove(&container).is_some() {
            self.updates.retain(|_, entry| entry.container != container);
        }
    }

    pub(crate) fn store_pending_read(&mut self, async_ptr: u64, blobs: Vec<BlobSnapshot>) {
        if self.pending_reads.insert(async_ptr, blobs).is_some() {
            eprintln!("uvr-hle-user: overwriting pending save read 0x{async_ptr:016x}");
        }
    }

    pub(crate) fn remove_pending_read(&mut self, async_ptr: u64) {
        self.pending_reads.retain(|&ptr, _| ptr != async_ptr);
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
        if !self.containers.contains_key(&container) {
            return Err(HRESULT_E_INVALIDARG);
        }
        let handle = self.alloc_handle()?;
        let entry = UpdateHandleEntry {
            container,
            display_name,
            staged: BTreeMap::new(),
            committing: false,
            committed: false,
        };
        if self.updates.insert(handle, entry).is_some() {
            return Err(HRESULT_E_FAIL);
        }
        Ok(handle)
    }

    pub(crate) fn close_update(&mut self, update: u64) {
        self.updates.retain(|&id, _| id != update);
    }

    pub(crate) fn stage_op(
        &mut self,
        update: u64,
        blob_name: String,
        op: SaveUpdateOp,
    ) -> Result<(), u64> {
        let blob_key = SaveKey::new(blob_name).map_err(|_| HRESULT_E_INVALIDARG)?;
        let entry = self.updates.get_mut(&update).ok_or(HRESULT_E_INVALIDARG)?;
        if entry.committed || entry.committing {
            return Err(HRESULT_E_INVALIDARG);
        }
        entry.staged.extend([(blob_key, op)]);
        Ok(())
    }

    pub(crate) fn begin_commit_update(&mut self, update: u64) -> Result<PreparedCommit, u64> {
        let entry = self.updates.get(&update).ok_or(HRESULT_E_INVALIDARG)?;
        if entry.committed || entry.committing {
            return Err(HRESULT_E_INVALIDARG);
        }
        let container_entry = self
            .containers
            .get(&entry.container)
            .ok_or(HRESULT_E_INVALIDARG)?;
        let prepared = PreparedCommit {
            scid: container_entry.scid.clone(),
            container_name: container_entry.name.clone(),
            display_name: entry.display_name.clone(),
            staged: entry.staged.clone(),
        };
        if let Some(entry_mut) = self.updates.get_mut(&update) {
            entry_mut.committing = true;
        }
        Ok(prepared)
    }

    pub(crate) fn finish_commit_update(&mut self, update: u64, succeeded: bool) {
        if let Some(entry) = self.updates.get_mut(&update) {
            entry.committing = false;
            if succeeded {
                entry.staged.clear();
                entry.committed = true;
            }
        }
    }
}
