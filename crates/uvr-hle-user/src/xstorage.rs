// SPDX-License-Identifier: MIT

use std::path::PathBuf;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::write_aligned;
use uvr_runtime_core::{ComCallOutcome, ComInvokeOutcome};

use crate::error::{
    HRESULT_E_ABORT, HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_E_POINTER,
    HRESULT_S_OK,
};
use crate::xasync_queue::XAsyncTaskQueueState;
use crate::xgameruntime::com_outcome;
use crate::xgr_wire::{
    complete_async_hr, query_single_interface, take_async_status, write_cstr_buffer,
};
use crate::xstorage_fs::{SpaceInfo, compute_space_info, resolve_backing_dir, resolve_guest_path};

pub(crate) const API_XSTORAGE: [u8; 16] = [
    0xd4, 0xf4, 0xfa, 0xf4, 0x04, 0x2d, 0xce, 0x4f, 0xb3, 0xe0, 0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84,
];
pub(crate) const IID_XSTORAGE_2026: [u8; 16] = [
    0x0c, 0xe1, 0xa4, 0x41, 0x7e, 0x5a, 0xd9, 0x41, 0x8c, 0x37, 0x37, 0xbd, 0xe6, 0x2a, 0x07, 0xd6,
];
pub(crate) const IID_XSTORAGE_LEGACY: [u8; 16] = [
    0xdf, 0x11, 0x94, 0xd2, 0x94, 0x07, 0x53, 0x45, 0x8b, 0x27, 0x95, 0xfc, 0x02, 0xd0, 0xf7, 0x5d,
];

pub(crate) struct XStorageState {
    backing_dir: Option<PathBuf>,
    wineprefix: Option<PathBuf>,
    quota_bytes: Option<u64>,
}

impl XStorageState {
    pub(crate) const fn new(
        backing_dir: Option<PathBuf>,
        wineprefix: Option<PathBuf>,
        quota_bytes: Option<u64>,
    ) -> Self {
        Self {
            backing_dir,
            wineprefix,
            quota_bytes,
        }
    }

    pub(crate) fn invoke_com(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        match slot {
            0 => ComInvokeOutcome::Completed(query_single_interface(
                handle,
                ComInterfaceId::XPersistentLocalStorageApi,
                &[IID_XSTORAGE_2026, IID_XSTORAGE_LEGACY, API_XSTORAGE],
                args,
            )),
            3 => ComInvokeOutcome::Completed(self.get_path_size(args)),
            4 => ComInvokeOutcome::Completed(self.get_path(args)),
            5 => ComInvokeOutcome::Completed(self.get_space_info(args)),
            6 => self.prompt_user_for_space_async(args, xasync),
            7 => ComInvokeOutcome::Completed(take_async_status(args, xasync)),
            _ => ComInvokeOutcome::Completed(com_outcome(HRESULT_E_NOTIMPL, None)),
        }
    }

    fn resolve_path(&self) -> Result<String, u64> {
        let dir = resolve_backing_dir(self.backing_dir.as_deref(), self.wineprefix.as_deref())?;
        resolve_guest_path(&dir, self.wineprefix.as_deref())
    }

    fn resolve_space_info(&self) -> Result<SpaceInfo, u64> {
        let dir = resolve_backing_dir(self.backing_dir.as_deref(), self.wineprefix.as_deref())?;
        compute_space_info(&dir, self.quota_bytes)
    }

    fn get_path_size(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&out_size_ptr) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_size_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let path = match self.resolve_path() {
            Ok(path) => path,
            Err(hr) => return com_outcome(hr, None),
        };
        let Some(required_len) = path.len().checked_add(1) else {
            return com_outcome(HRESULT_E_FAIL, None);
        };
        let Ok(required) = u64::try_from(required_len) else {
            return com_outcome(HRESULT_E_FAIL, None);
        };
        // SAFETY: Guest `XPersistentLocalStorageGetPathSize` passes a writable `size_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_size_ptr, required) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn get_path(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&buf_size), Some(&buf_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let path = match self.resolve_path() {
            Ok(path) => path,
            Err(hr) => return com_outcome(hr, None),
        };
        write_cstr_buffer(
            &path,
            buf_size,
            buf_ptr,
            args.get(2).copied(),
            HRESULT_E_FAIL,
        )
    }

    fn get_space_info(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&out_info_ptr) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_info_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let info = match self.resolve_space_info() {
            Ok(info) => info,
            Err(hr) => return com_outcome(hr, None),
        };
        // SAFETY: Guest `XPersistentLocalStorageGetSpaceInfo` passes a writable 32-byte 8-byte-aligned `XPersistentLocalStorageSpaceInfo *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<SpaceInfo>(out_info_ptr, info) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn prompt_user_for_space_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&requested_bytes), Some(&async_ptr)) = (args.first(), args.get(1)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let hr = match self.resolve_space_info() {
            Ok(info) if requested_bytes <= info.available_free => HRESULT_S_OK,
            Ok(_) => HRESULT_E_ABORT,
            Err(err_hr) => err_hr,
        };
        complete_async_hr(async_ptr, hr, xasync)
    }
}
