// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::ffi::CString;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ApiModule, ApiStatus, ComDispatcher, SymbolKey};

use crate::error::HRESULT_S_OK;
use crate::xgameruntime::XGameRuntimeModule;
use crate::xgamesave_callbacks::{BlobInfoItem, ContainerInfoItem};
use crate::xgamesave_ops::{
    commit_update_in_store, container_info_in_store, delete_container_in_store,
    list_blob_infos_in_store, list_container_infos_in_store, open_store_for_root,
    parse_container_key, remaining_quota_in_store, snapshot_blobs_in_store,
};
use crate::xgamesave_repo::{SaveStore, SaveUpdateOp};
use crate::xgamesave_store::{BlobSnapshot, GameSaveTables};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) struct TempDir {
    pub(super) root: PathBuf,
}

impl TempDir {
    pub(super) fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "uvr-hle-user-xgr-{label}-{}-{seq}",
            std::process::id()
        ));
        if let Err(err) = fs::create_dir_all(&root) {
            panic!("failed to create temp dir {}: {err}", root.display());
        }
        Self { root }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if self.root.exists()
            && let Err(err) = fs::remove_dir_all(&self.root)
        {
            eprintln!("failed to remove temp dir {}: {err}", self.root.display());
        }
    }
}

pub(super) fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

pub(super) fn cstr(text: &str) -> CString {
    match CString::new(text) {
        Ok(val) => val,
        Err(err) => panic!("invalid CString {text:?}: {err}"),
    }
}

pub(super) fn com_hr(
    m: &XGameRuntimeModule,
    iface: u32,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> u64 {
    m.invoke_com(iface, handle, slot, args).return_value
}

pub(super) fn query_api(
    module: &XGameRuntimeModule,
    api_id: &[u8; 16],
    iid: &[u8; 16],
    expected_iface: ComInterfaceId,
) -> u64 {
    let mut out_ppv: u64 = 0;
    let res = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[
            ptr_u64(api_id.as_ptr()),
            ptr_u64(iid.as_ptr()),
            ptr_u64(&raw mut out_ppv),
        ],
    );
    assert_eq!(res.status, ApiStatus::Ok);
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(created) = res.created_object else {
        panic!("QueryApiImpl returned no object for {expected_iface:?}");
    };
    assert_eq!(created.iface_id, expected_iface.as_u32());
    created.handle
}

pub(super) struct TestSaveTables {
    tables: GameSaveTables,
    store: Arc<dyn SaveStore>,
}

impl TestSaveTables {
    pub(super) fn with_save_root(save_root: Option<PathBuf>) -> Self {
        Self {
            tables: GameSaveTables::new(),
            store: open_store_for_root(save_root),
        }
    }

    pub(super) fn with_store(store: Box<dyn SaveStore>) -> Self {
        Self {
            tables: GameSaveTables::new(),
            store: Arc::from(store),
        }
    }

    pub(super) fn open_provider(&mut self, scid: String) -> Result<u64, u64> {
        self.tables.open_provider(scid)
    }

    pub(super) fn create_container(&mut self, provider: u64, name: String) -> Result<u64, u64> {
        self.tables.create_container(provider, name)
    }

    pub(super) fn create_update(
        &mut self,
        container: u64,
        display_name: Option<String>,
    ) -> Result<u64, u64> {
        self.tables.create_update(container, display_name)
    }

    pub(super) fn stage_op(
        &mut self,
        update: u64,
        blob_name: String,
        op: SaveUpdateOp,
    ) -> Result<(), u64> {
        self.tables.stage_op(update, blob_name, op)
    }

    pub(super) fn commit_update(&mut self, update: u64) -> Result<(u64, u64), u64> {
        let prepared = self.tables.begin_commit_update(update)?;
        let res = commit_update_in_store(self.store.as_ref(), &prepared);
        self.tables.finish_commit_update(update, res.is_ok());
        res
    }

    pub(super) fn remaining_quota(&self, provider: u64) -> Result<i64, u64> {
        let scid = self.tables.resolve_provider(provider)?;
        remaining_quota_in_store(self.store.as_ref(), &scid)
    }

    pub(super) fn delete_container(&mut self, provider: u64, name: &str) -> Result<(), u64> {
        let name_key = parse_container_key(name.to_owned())?;
        let scid = self.tables.resolve_provider(provider)?;
        delete_container_in_store(self.store.as_ref(), &scid, &name_key)
    }

    pub(super) fn container_info(
        &self,
        provider: u64,
        name: &str,
    ) -> Result<Option<ContainerInfoItem>, u64> {
        let name_key = parse_container_key(name.to_owned())?;
        let scid = self.tables.resolve_provider(provider)?;
        container_info_in_store(self.store.as_ref(), &scid, &name_key)
    }

    pub(super) fn list_container_infos_by_prefix(
        &self,
        provider: u64,
        prefix: &str,
    ) -> Result<VecDeque<ContainerInfoItem>, u64> {
        let scid = self.tables.resolve_provider(provider)?;
        list_container_infos_in_store(self.store.as_ref(), &scid, prefix)
    }

    pub(super) fn list_blob_infos_by_prefix(
        &self,
        container: u64,
        prefix: &str,
    ) -> Result<(u64, VecDeque<BlobInfoItem>), u64> {
        let loc = self.tables.resolve_container(container)?;
        let infos = list_blob_infos_in_store(self.store.as_ref(), &loc.scid, &loc.name, prefix)?;
        Ok((loc.provider, infos))
    }

    pub(super) fn snapshot_blobs(
        &self,
        container: u64,
        requested_names: Option<&[String]>,
    ) -> Result<Vec<BlobSnapshot>, u64> {
        let loc = self.tables.resolve_container(container)?;
        snapshot_blobs_in_store(self.store.as_ref(), &loc.scid, &loc.name, requested_names)
    }
}
