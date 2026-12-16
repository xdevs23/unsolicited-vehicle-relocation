// SPDX-License-Identifier: MIT

use std::ffi::CString;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ApiModule, ApiStatus, ComDispatcher, SymbolKey};

use crate::error::HRESULT_S_OK;
use crate::xgameruntime::XGameRuntimeModule;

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
