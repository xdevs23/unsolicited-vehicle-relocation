// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{read_bytes, write_aligned};
use uvr_runtime_core::{
    ComCallOutcome, ComInvokeOutcome, CreatedComObject, GuestCallbackResult, TelemetrySink,
};

use crate::error::{
    HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_NOTIMPL, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::xasync_queue::{XAsyncTaskQueueState, completion_to_outcome, fault_outcome};
use crate::xgameruntime::{IID_IUNKNOWN_BYTES, com_outcome};
use crate::xgamesave_callbacks::{PendingItems, begin_enumeration, continue_enumeration};
use crate::xgamesave_io::{read_optional_utf8_cstr, read_utf8_cstr};
use crate::xgamesave_store::GameSaveTables;
use crate::xgr_wire::{take_async_status, take_async_u64};

pub(crate) const API_XGAMESAVE: [u8; 16] = [
    0x58, 0x3f, 0x4c, 0x70, 0x29, 0xe6, 0xc2, 0x4c, 0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2,
];
pub(crate) const IID_XGAMESAVE: [u8; 16] = [
    0xaf, 0xf3, 0xff, 0x1b, 0x4a, 0xf1, 0xa3, 0x40, 0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9,
];

pub(crate) struct XGameSaveState {
    pub(crate) tables: Mutex<GameSaveTables>,
    pub(crate) telemetry: Arc<OnceLock<Arc<dyn TelemetrySink>>>,
}

impl XGameSaveState {
    pub(crate) fn new(telemetry: Arc<OnceLock<Arc<dyn TelemetrySink>>>) -> Self {
        Self {
            tables: Mutex::new(GameSaveTables::new()),
            telemetry,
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
            0 => ComInvokeOutcome::Completed(query_xgamesave_interface(handle, args)),
            3 => ComInvokeOutcome::Completed(self.initialize_provider(args)),
            4 => self.initialize_provider_async(args, xasync),
            5 | 9 => ComInvokeOutcome::Completed(take_async_u64(args, xasync)),
            6 => ComInvokeOutcome::Completed(self.close_provider(args)),
            7 => ComInvokeOutcome::Completed(self.get_remaining_quota(args)),
            8 => self.get_remaining_quota_async(args, xasync),
            10 => ComInvokeOutcome::Completed(self.delete_container(args)),
            11 => self.delete_container_async(args, xasync),
            12 | 29 => ComInvokeOutcome::Completed(take_async_status(args, xasync)),
            13 => self.get_container_info(args),
            14 => self.enumerate_container_info(args),
            15 => self.enumerate_container_info_by_name(args),
            16 => ComInvokeOutcome::Completed(self.create_container(args)),
            17 => ComInvokeOutcome::Completed(self.close_container(args)),
            18 => self.enumerate_blob_info(args),
            19 => self.enumerate_blob_info_by_name(args),
            20 => ComInvokeOutcome::Completed(self.read_blob_data(args)),
            21 => self.read_blob_data_async(args, xasync),
            22 => ComInvokeOutcome::Completed(self.read_blob_data_result(args, xasync)),
            23 => ComInvokeOutcome::Completed(self.create_update(args)),
            24 => ComInvokeOutcome::Completed(self.close_update(args)),
            25 => ComInvokeOutcome::Completed(self.submit_blob_write(args)),
            26 => ComInvokeOutcome::Completed(self.submit_blob_delete(args)),
            27 => ComInvokeOutcome::Completed(self.submit_update(args)),
            28 => self.submit_update_async(args, xasync),
            _ => ComInvokeOutcome::Completed(com_outcome(HRESULT_E_NOTIMPL, None)),
        }
    }

    pub(crate) fn continue_guest_callback(&self, cb_res: GuestCallbackResult) -> ComInvokeOutcome {
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        continue_enumeration(&mut tables, cb_res)
    }

    fn initialize_provider(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&user), Some(&scid_ptr), Some(&out_provider)) =
            (args.first(), args.get(1), args.get(3))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if user == 0 || scid_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        if out_provider == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        // SAFETY: Guest `XGameSaveInitializeProvider` passes a NUL-terminated UTF-8 `configurationId` C string.
        let Ok(scid) = (unsafe { read_utf8_cstr(scid_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let provider_handle = match tables.open_provider(scid) {
            Ok(id) => id,
            Err(hr) => return com_outcome(hr, None),
        };
        drop(tables);
        // SAFETY: Guest `XGameSaveInitializeProvider` passes a writable `XGameSaveProviderHandle *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_provider, provider_handle) }.is_err() {
            if let Ok(mut tables) = self.tables.lock() {
                tables.close_provider(provider_handle);
            }
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn initialize_provider_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&user), Some(&scid_ptr), Some(&async_ptr)) =
            (args.first(), args.get(1), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if user == 0 || scid_ptr == 0 || async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        // SAFETY: Guest `XGameSaveInitializeProviderAsync` passes a NUL-terminated UTF-8 `configurationId` C string.
        let Ok(scid) = (unsafe { read_utf8_cstr(scid_ptr) }) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        let provider_handle = match tables.open_provider(scid) {
            Ok(id) => id,
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        drop(tables);
        let res =
            xasync.enqueue_async_completion(async_ptr, HRESULT_S_OK, provider_handle, Vec::new());
        if res.is_err()
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.close_provider(provider_handle);
        }
        completion_to_outcome(res)
    }

    fn close_provider(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&provider) = args.first()
            && provider != 0
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.close_provider(provider);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn get_remaining_quota(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&provider), Some(&out_quota)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_quota == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let Ok(tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let quota = match tables.remaining_quota(provider) {
            Ok(val) => val,
            Err(hr) => return com_outcome(hr, None),
        };
        drop(tables);
        // SAFETY: Guest `XGameSaveGetRemainingQuota` passes a writable `int64_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<i64>(out_quota, quota) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn get_remaining_quota_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&provider), Some(&async_ptr)) = (args.first(), args.get(1)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let Ok(tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        let quota = match tables.remaining_quota(provider) {
            Ok(val) => val,
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        drop(tables);
        completion_to_outcome(xasync.enqueue_async_completion(
            async_ptr,
            HRESULT_S_OK,
            quota.cast_unsigned(),
            Vec::new(),
        ))
    }

    fn delete_container(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&provider), Some(&name_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XGameSaveDeleteContainer` passes a NUL-terminated UTF-8 container name C string.
        let Ok(name) = (unsafe { read_utf8_cstr(name_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        match tables.delete_container(provider, &name) {
            Ok(()) => com_outcome(HRESULT_S_OK, None),
            Err(hr) => com_outcome(hr, None),
        }
    }

    fn delete_container_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&provider), Some(&name_ptr), Some(&async_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        // SAFETY: Guest `XGameSaveDeleteContainerAsync` passes a NUL-terminated UTF-8 container name C string.
        let Ok(name) = (unsafe { read_utf8_cstr(name_ptr) }) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        if let Err(err_hr) = tables.delete_container(provider, &name) {
            return ComInvokeOutcome::Completed(com_outcome(err_hr, None));
        }
        drop(tables);
        completion_to_outcome(xasync.enqueue_async_completion(
            async_ptr,
            HRESULT_S_OK,
            0,
            Vec::new(),
        ))
    }

    fn enumerate_container_info_by_name(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&provider), Some(&prefix_ptr), Some(&context), Some(&callback)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        // SAFETY: Guest `XGameSaveEnumerateContainerInfoByName` passes an optional NUL-terminated UTF-8 prefix C string.
        let Ok(prefix) = (unsafe { read_optional_utf8_cstr(prefix_ptr) }) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        self.enumerate_container_with_prefix(
            provider,
            prefix.as_deref().unwrap_or(""),
            context,
            callback,
        )
    }

    fn get_container_info(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&provider), Some(&name_ptr), Some(&context), Some(&callback)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if callback == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        // SAFETY: Guest `XGameSaveGetContainerInfo` passes a NUL-terminated UTF-8 container name C string.
        let Ok(name) = (unsafe { read_utf8_cstr(name_ptr) }) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        let info = match tables.container_info(provider, &name) {
            Ok(Some(item)) => item,
            Ok(None) => return ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None)),
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        begin_enumeration(
            &mut tables,
            provider,
            PendingItems::Containers(VecDeque::from([info])),
            callback,
            context,
        )
    }

    fn enumerate_container_info(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&provider), Some(&context), Some(&callback)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        self.enumerate_container_with_prefix(provider, "", context, callback)
    }

    fn enumerate_container_with_prefix(
        &self,
        provider: u64,
        prefix: &str,
        context: u64,
        callback: u64,
    ) -> ComInvokeOutcome {
        if callback == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        let infos = match tables.list_container_infos_by_prefix(provider, prefix) {
            Ok(list) => list,
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        begin_enumeration(
            &mut tables,
            provider,
            PendingItems::Containers(infos),
            callback,
            context,
        )
    }

    fn create_container(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&provider), Some(&name_ptr), Some(&out_container)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_container == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        // SAFETY: Guest `XGameSaveCreateContainer` passes a NUL-terminated UTF-8 container name C string.
        let Ok(name) = (unsafe { read_utf8_cstr(name_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let container_handle = match tables.create_container(provider, name) {
            Ok(id) => id,
            Err(hr) => return com_outcome(hr, None),
        };
        drop(tables);
        // SAFETY: Guest `XGameSaveCreateContainer` passes a writable `XGameSaveContainerHandle *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_container, container_handle) }.is_err() {
            if let Ok(mut tables) = self.tables.lock() {
                tables.close_container(container_handle);
            }
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn close_container(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&container) = args.first()
            && container != 0
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.close_container(container);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn enumerate_blob_info(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&container), Some(&context), Some(&callback)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        self.enumerate_blob_with_prefix(container, "", context, callback)
    }

    fn enumerate_blob_info_by_name(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&container), Some(&prefix_ptr), Some(&context), Some(&callback)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        // SAFETY: Guest `XGameSaveEnumerateBlobInfoByName` passes an optional NUL-terminated UTF-8 prefix C string.
        let Ok(prefix) = (unsafe { read_optional_utf8_cstr(prefix_ptr) }) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        self.enumerate_blob_with_prefix(
            container,
            prefix.as_deref().unwrap_or(""),
            context,
            callback,
        )
    }

    fn enumerate_blob_with_prefix(
        &self,
        container: u64,
        prefix: &str,
        context: u64,
        callback: u64,
    ) -> ComInvokeOutcome {
        if callback == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        let (provider, infos) = match tables.list_blob_infos_by_prefix(container, prefix) {
            Ok(pair) => pair,
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        begin_enumeration(
            &mut tables,
            provider,
            PendingItems::Blobs(infos),
            callback,
            context,
        )
    }
}

fn query_xgamesave_interface(handle: u64, args: &[u64]) -> ComCallOutcome {
    let (Some(&riid_ptr), Some(&ppv_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if ppv_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    // SAFETY: Caller passes a valid `REFIID` pointer for `QueryInterface`.
    let Ok(riid) = (unsafe { read_bytes::<16>(riid_ptr) }) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if riid == IID_XGAMESAVE || riid == API_XGAMESAVE || riid == IID_IUNKNOWN_BYTES {
        return com_outcome(
            HRESULT_S_OK,
            Some(CreatedComObject {
                iface_id: ComInterfaceId::XGameSaveApi.as_u32(),
                handle,
                out_arg_index: 1,
                flags: 0,
            }),
        );
    }
    // SAFETY: Caller passes a writable `void **` out slot; clear to NULL on `E_NOINTERFACE`.
    if unsafe { write_aligned::<u64>(ppv_ptr, 0) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_E_NOINTERFACE, None)
}
