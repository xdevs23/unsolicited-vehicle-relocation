// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::mem::{offset_of, size_of};
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{ComCallOutcome, ComInvokeOutcome};

use crate::error::{
    HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER, HRESULT_E_GAMESTORE_NETWORK_ERROR,
    HRESULT_E_ILLEGAL_METHOD_CALL, HRESULT_E_INSUFFICIENT_BUFFER, HRESULT_E_INVALIDARG,
    HRESULT_E_NOTIMPL, HRESULT_E_PENDING, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::title_config::TitleConfig;
use crate::xasync_queue::{XAsyncTaskQueueState, completion_to_outcome, fault_outcome};
use crate::xgameruntime::com_outcome;
use crate::xgamesave_io::read_utf8_cstr;
use crate::xgr_wire::{
    complete_async_hr, next_nonzero_id, peek_async_status, query_single_interface,
    take_async_status, take_async_u64, validate_guest_utf8_cstr, write_cstr_buffer,
    write_registration_token,
};

const MAX_STORE_ID_CSTR_BYTES: usize = 256;

pub(crate) const API_XSTORE: [u8; 16] = [
    0xac, 0x12, 0xd1, 0x0d, 0x24, 0x7c, 0x8c, 0x44, 0xb9, 0x2b, 0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c,
];
pub(crate) const IID_XSTORE: [u8; 16] = [
    0x3c, 0x80, 0x9d, 0xb0, 0x14, 0x24, 0x05, 0x4a, 0x82, 0xc6, 0x66, 0xdf, 0xdc, 0x9e, 0x9a, 0x44,
];
pub(crate) const IID_XSTORE_DURABLES: [u8; 16] = [
    0xa5, 0xfe, 0x42, 0x2d, 0x1d, 0xe7, 0x76, 0x4b, 0x97, 0xcd, 0xc5, 0x0a, 0xfb, 0xb3, 0xae, 0x5d,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct StoreGameLicense {
    pub(crate) sku_store_id: [u8; 18],
    pub(crate) is_active: u8,
    pub(crate) is_trial_owned_by_this_user: u8,
    pub(crate) is_disc_license: u8,
    pub(crate) is_trial: u8,
    pub(crate) pad0: [u8; 2],
    pub(crate) trial_seconds_remaining: u32,
    pub(crate) trial_unique_id: [u8; 64],
    pub(crate) pad1: [u8; 4],
    pub(crate) expiration: i64,
}

const _: () = {
    assert!(size_of::<StoreGameLicense>() == 104);
    assert!(offset_of!(StoreGameLicense, sku_store_id) == 0);
    assert!(offset_of!(StoreGameLicense, is_active) == 18);
    assert!(offset_of!(StoreGameLicense, is_trial_owned_by_this_user) == 19);
    assert!(offset_of!(StoreGameLicense, is_disc_license) == 20);
    assert!(offset_of!(StoreGameLicense, is_trial) == 21);
    assert!(offset_of!(StoreGameLicense, pad0) == 22);
    assert!(offset_of!(StoreGameLicense, trial_seconds_remaining) == 24);
    assert!(offset_of!(StoreGameLicense, trial_unique_id) == 28);
    assert!(offset_of!(StoreGameLicense, pad1) == 92);
    assert!(offset_of!(StoreGameLicense, expiration) == 96);
};

struct StoreTables {
    contexts: HashSet<u64>,
    product_queries: HashSet<u64>,
    licenses: HashSet<u64>,
}

impl StoreTables {
    fn new() -> Self {
        Self {
            contexts: HashSet::new(),
            product_queries: HashSet::new(),
            licenses: HashSet::new(),
        }
    }
}

pub(crate) struct XStoreState {
    package_id: String,
    store_id: Option<String>,
    next_handle: AtomicU64,
    next_token: AtomicU64,
    tables: Mutex<StoreTables>,
}

impl XStoreState {
    pub(crate) fn new(config: &TitleConfig) -> Self {
        Self {
            package_id: config.package_identifier(),
            store_id: config.store_id.clone(),
            next_handle: AtomicU64::new(1),
            next_token: AtomicU64::new(1),
            tables: Mutex::new(StoreTables::new()),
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
                ComInterfaceId::XStoreApi,
                &[IID_XSTORE, IID_XSTORE_DURABLES, API_XSTORE],
                args,
            )),
            3 => ComInvokeOutcome::Completed(self.create_context(args)),
            4 => ComInvokeOutcome::Completed(self.close_context(args)),
            5 | 37 | 40 | 60 | 62 => fail_online_async(args, 3, xasync),
            6 | 34 | 36 | 39 | 42 | 50 | 54 | 57 | 61 | 64 => {
                ComInvokeOutcome::Completed(take_async_status(args, xasync))
            }
            9 => self.query_entitled_products_async(args, xasync),
            10 | 18 | 21 | 72 => ComInvokeOutcome::Completed(take_async_u64(args, xasync)),
            15 => ComInvokeOutcome::Completed(self.enum_products_query(args)),
            16 => ComInvokeOutcome::Completed(com_outcome(0, None)),
            17 => self.next_page_async(args, xasync),
            19 => ComInvokeOutcome::Completed(self.close_products_query(args)),
            20 => self.acquire_license_for_package_async(args, xasync),
            22 => ComInvokeOutcome::Completed(self.is_license_valid(args)),
            23 => ComInvokeOutcome::Completed(self.close_license(args)),
            28 => self.query_game_license_async(args, xasync),
            29 => ComInvokeOutcome::Completed(self.query_game_license_result(args, xasync)),
            33 | 75 => fail_online_async(args, 2, xasync),
            35 | 49 => fail_online_async(args, 4, xasync),
            38 | 41 | 56 | 63 => ComInvokeOutcome::Completed(peek_async_status(args, xasync)),
            53 => fail_online_async(args, 5, xasync),
            55 => fail_online_async(args, 1, xasync),
            65 => ComInvokeOutcome::Completed(self.query_package_identifier(args)),
            66 => ComInvokeOutcome::Completed(self.register_game_license_changed(args)),
            67 | 69 => ComInvokeOutcome::Completed(com_outcome(1, None)),
            68 => ComInvokeOutcome::Completed(self.register_package_license_lost(args)),
            71 => self.acquire_license_for_durables_async(args, xasync),
            _ => ComInvokeOutcome::Completed(com_outcome(HRESULT_E_NOTIMPL, None)),
        }
    }

    fn build_game_license(&self) -> StoreGameLicense {
        let mut sku_store_id = [0u8; 18];
        if let Some(ref store_id) = self.store_id {
            let formatted = format!("{store_id}/0010");
            let bytes = formatted.as_bytes();
            let copy_len = bytes.len().min(sku_store_id.len() - 1);
            sku_store_id[..copy_len].copy_from_slice(&bytes[..copy_len]);
        }
        StoreGameLicense {
            sku_store_id,
            is_active: 1,
            is_trial_owned_by_this_user: 0,
            is_disc_license: 0,
            is_trial: 0,
            pad0: [0; 2],
            trial_seconds_remaining: 0,
            trial_unique_id: [0; 64],
            pad1: [0; 4],
            expiration: 0,
        }
    }

    fn create_context(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ctx_ptr) = args.get(1) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_ctx_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let ctx_handle = next_nonzero_id(&self.next_handle);
        if !tables.contexts.insert(ctx_handle) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        drop(tables);
        // SAFETY: Guest `XStoreCreateContext` passes a writable `XStoreContextHandle *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_ctx_ptr, ctx_handle) }.is_err() {
            if let Ok(mut tables) = self.tables.lock() {
                tables.contexts.retain(|&id| id != ctx_handle);
            }
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn close_context(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&ctx) = args.first()
            && ctx != 0
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.contexts.retain(|&id| id != ctx);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn has_context(&self, ctx: u64) -> Result<bool, ComCallOutcome> {
        let Ok(tables) = self.tables.lock() else {
            return Err(fault_outcome());
        };
        Ok(tables.contexts.contains(&ctx))
    }

    fn query_entitled_products_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&ctx), Some(&async_ptr)) = (args.first(), args.get(3)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        if !tables.contexts.contains(&ctx) {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let query_handle = next_nonzero_id(&self.next_handle);
        if !tables.product_queries.insert(query_handle) {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        drop(tables);
        let res =
            xasync.enqueue_async_completion(async_ptr, HRESULT_S_OK, query_handle, Vec::new());
        if res.is_err()
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.product_queries.retain(|&id| id != query_handle);
        }
        completion_to_outcome(res)
    }

    fn enum_products_query(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&query) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(tables) = self.tables.lock() else {
            return fault_outcome();
        };
        if !tables.product_queries.contains(&query) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn close_products_query(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&query) = args.first()
            && query != 0
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.product_queries.retain(|&id| id != query);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn acquire_license_for_package_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&ctx), Some(&pkg_id_ptr), Some(&async_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if pkg_id_ptr == 0 || async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        // SAFETY: Guest `XStoreAcquireLicenseForPackageAsync` passes a NUL-terminated UTF-8 package identifier C string.
        let Ok(pkg_id) = (unsafe { read_utf8_cstr(pkg_id_ptr) }) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        if !tables.contexts.contains(&ctx) {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        if !pkg_id.eq_ignore_ascii_case(&self.package_id) {
            drop(tables);
            return complete_async_hr(
                async_ptr,
                HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER,
                xasync,
            );
        }
        let license_handle = next_nonzero_id(&self.next_handle);
        if !tables.licenses.insert(license_handle) {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        drop(tables);
        let res =
            xasync.enqueue_async_completion(async_ptr, HRESULT_S_OK, license_handle, Vec::new());
        if res.is_err()
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.licenses.retain(|&id| id != license_handle);
        }
        completion_to_outcome(res)
    }

    fn acquire_license_for_durables_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&ctx), Some(&store_id_ptr), Some(&async_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 || !validate_guest_utf8_cstr(store_id_ptr, MAX_STORE_ID_CSTR_BYTES) {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        match self.has_context(ctx) {
            Ok(true) => {}
            Ok(false) => {
                return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
            }
            Err(outcome) => return ComInvokeOutcome::Completed(outcome),
        }
        let invalid_license_handle = next_nonzero_id(&self.next_handle);
        completion_to_outcome(xasync.enqueue_async_completion(
            async_ptr,
            HRESULT_S_OK,
            invalid_license_handle,
            Vec::new(),
        ))
    }

    fn is_license_valid(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&license) = args.first() else {
            return com_outcome(0, None);
        };
        let Ok(tables) = self.tables.lock() else {
            return fault_outcome();
        };
        com_outcome(u64::from(tables.licenses.contains(&license)), None)
    }

    fn close_license(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&license) = args.first()
            && license != 0
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.licenses.retain(|&id| id != license);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn query_game_license_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&ctx), Some(&async_ptr)) = (args.first(), args.get(1)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        match self.has_context(ctx) {
            Ok(true) => complete_async_hr(async_ptr, HRESULT_S_OK, xasync),
            Ok(false) => ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None)),
            Err(outcome) => ComInvokeOutcome::Completed(outcome),
        }
    }

    fn query_game_license_result(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComCallOutcome {
        let (Some(&async_ptr), Some(&out_license_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if async_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        if out_license_ptr == 0
            || validate_ptr_alignment::<StoreGameLicense>(out_license_ptr).is_err()
        {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let completed = match xasync.take_completed_async(async_ptr) {
            Ok(Some(entry)) => entry,
            Ok(None) => return com_outcome(HRESULT_E_PENDING, None),
            Err(hr) => return com_outcome(hr, None),
        };
        if completed.hr != HRESULT_S_OK {
            return com_outcome(completed.hr, None);
        }
        let license = self.build_game_license();
        // SAFETY: Guest `XStoreQueryGameLicenseResult` passes a writable 104-byte 8-byte-aligned `XStoreGameLicense *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<StoreGameLicense>(out_license_ptr, license) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn query_package_identifier(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&store_id_ptr), Some(&buf_size), Some(&buf_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if store_id_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        // SAFETY: Guest `XStoreQueryPackageIdentifier` passes a NUL-terminated UTF-8 store identifier C string.
        let Ok(requested) = (unsafe { read_utf8_cstr(store_id_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Some(ref configured) = self.store_id else {
            return com_outcome(HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER, None);
        };
        if !requested.eq_ignore_ascii_case(configured) {
            return com_outcome(HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER, None);
        }
        write_cstr_buffer(
            &self.package_id,
            buf_size,
            buf_ptr,
            None,
            HRESULT_E_INSUFFICIENT_BUFFER,
        )
    }

    fn next_page_async(&self, args: &[u64], xasync: &XAsyncTaskQueueState) -> ComInvokeOutcome {
        let (Some(&query), Some(&async_ptr)) = (args.first(), args.get(1)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let Ok(tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        if !tables.product_queries.contains(&query) {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        drop(tables);
        complete_async_hr(async_ptr, HRESULT_E_ILLEGAL_METHOD_CALL, xasync)
    }

    fn register_game_license_changed(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&ctx), Some(&out_token_ptr)) = (args.first(), args.get(4)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        match self.has_context(ctx) {
            Ok(true) => write_registration_token(&self.next_token, out_token_ptr),
            Ok(false) => com_outcome(HRESULT_E_INVALIDARG, None),
            Err(outcome) => outcome,
        }
    }

    fn register_package_license_lost(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&license), Some(&out_token_ptr)) = (args.first(), args.get(4)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(tables) = self.tables.lock() else {
            return fault_outcome();
        };
        if !tables.licenses.contains(&license) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        drop(tables);
        write_registration_token(&self.next_token, out_token_ptr)
    }
}

fn fail_online_async(
    args: &[u64],
    async_arg_idx: usize,
    xasync: &XAsyncTaskQueueState,
) -> ComInvokeOutcome {
    let Some(&async_ptr) = args.get(async_arg_idx) else {
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
    };
    complete_async_hr(async_ptr, HRESULT_E_GAMESTORE_NETWORK_ERROR, xasync)
}
