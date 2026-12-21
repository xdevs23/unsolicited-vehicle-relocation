// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::ffi::CStr;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComCallbackRequest, ComDispatcher, ComInvokeContext, ComInvokeOutcome,
    GuestCallbackResult, SymbolKey,
};

use crate::error::HRESULT_S_OK;
use crate::tests_xgr_support::TestSaveTables;
use crate::xasync_types::CONTINUATION_TOKEN_PREFIX_MASK;
use crate::xgameruntime::XGameRuntimeModule;
use crate::xgamesave::{API_XGAMESAVE, IID_XGAMESAVE};
use crate::xgamesave_callbacks::{RawBlobInfo, RawContainerInfo};
use crate::xgamesave_repo::{
    SaveContainerRecord, SaveContainerSummary, SaveKey, SaveStore, SaveStoreError, SaveUpdateOp,
};
use crate::xgamesave_store::XGAMESAVE_CONTINUATION_TOKEN_PREFIX;
use crate::xuser::LOCAL_USER_HANDLE;

fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

fn cstr_ptr(bytes: &[u8]) -> u64 {
    ptr_u64(bytes.as_ptr())
}

fn addr_usize(addr: u64) -> usize {
    match usize::try_from(addr) {
        Ok(val) => val,
        Err(err) => panic!("address conversion failed: {err}"),
    }
}

fn read_guest_cstr(addr: u64) -> String {
    let ptr = std::ptr::with_exposed_provenance::<std::ffi::c_char>(addr_usize(addr));
    // SAFETY: Test helper reads a NUL-terminated C string produced by `XGameSave` in this process.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    match cstr.to_str() {
        Ok(s) => s.to_owned(),
        Err(err) => panic!("invalid UTF-8 string in guest memory: {err}"),
    }
}

struct EnumHarness {
    module: XGameRuntimeModule,
    iface: u32,
    handle: u64,
    provider: u64,
}

impl EnumHarness {
    fn new() -> Self {
        let module = XGameRuntimeModule::new();
        let mut out_ppv: u64 = 0;
        let outcome = module.invoke(
            &SymbolKey::Name(String::from("QueryApiImpl")),
            &[
                ptr_u64(API_XGAMESAVE.as_ptr()),
                ptr_u64(IID_XGAMESAVE.as_ptr()),
                ptr_u64(&raw mut out_ppv),
            ],
        );
        assert_eq!(outcome.status, ApiStatus::Ok);
        assert_eq!(outcome.return_value, HRESULT_S_OK);
        let Some(created) = outcome.created_object else {
            panic!("QueryApiImpl returned no COM object for XGameSaveApi");
        };
        let mut provider: u64 = 0;
        assert_eq!(
            module
                .invoke_com(
                    created.iface_id,
                    created.handle,
                    3,
                    &[
                        LOCAL_USER_HANDLE,
                        cstr_ptr(b"scid-enum\0"),
                        0,
                        ptr_u64(&raw mut provider),
                    ],
                )
                .return_value,
            HRESULT_S_OK
        );
        Self {
            module,
            iface: ComInterfaceId::XGameSaveApi.as_u32(),
            handle: created.handle,
            provider,
        }
    }

    fn write_container_blobs(&self, container_name: &[u8], blobs: &[(&[u8], &[u8])]) -> u64 {
        let mut container: u64 = 0;
        assert_eq!(
            self.module
                .invoke_com(
                    self.iface,
                    self.handle,
                    16,
                    &[
                        self.provider,
                        cstr_ptr(container_name),
                        ptr_u64(&raw mut container),
                    ],
                )
                .return_value,
            HRESULT_S_OK
        );
        let mut update: u64 = 0;
        assert_eq!(
            self.module
                .invoke_com(
                    self.iface,
                    self.handle,
                    23,
                    &[container, 0, ptr_u64(&raw mut update)],
                )
                .return_value,
            HRESULT_S_OK
        );
        for &(blob_name, data) in blobs {
            let len = u64::try_from(data.len()).unwrap_or(0);
            assert_eq!(
                self.module
                    .invoke_com(
                        self.iface,
                        self.handle,
                        25,
                        &[update, cstr_ptr(blob_name), ptr_u64(data.as_ptr()), len],
                    )
                    .return_value,
                HRESULT_S_OK
            );
        }
        assert_eq!(
            self.module
                .invoke_com(self.iface, self.handle, 27, &[update])
                .return_value,
            HRESULT_S_OK
        );
        assert_eq!(
            self.module
                .invoke_com(self.iface, self.handle, 24, &[update])
                .return_value,
            HRESULT_S_OK
        );
        container
    }

    fn drive_enum(
        &self,
        slot: u16,
        args: &[u64],
        expected_fn: u64,
        expected_ctx: u64,
        mut on_item: impl FnMut(u64) -> u64,
    ) -> u64 {
        let mut ctx = ComInvokeContext::default();
        loop {
            match self
                .module
                .invoke_com_with_context(self.iface, self.handle, slot, args, ctx)
            {
                ComInvokeOutcome::Completed(c) => {
                    assert_eq!(c.status, ApiStatus::Ok);
                    return c.return_value;
                }
                ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallback {
                    fn_ptr,
                    args: cb_args,
                    return_value,
                    ..
                }) => {
                    assert_eq!((fn_ptr, cb_args[1]), (expected_fn, expected_ctx));
                    let last_ret = on_item(cb_args[0]);
                    assert!(last_ret == 1 || last_ret.to_le_bytes()[0] == 0);
                    return return_value;
                }
                ComInvokeOutcome::Callback(
                    ComCallbackRequest::InvokeGuestCallbackContinuation {
                        fn_ptr,
                        args: cb_args,
                        continuation_token,
                        ensure_async_worker,
                    },
                ) => {
                    assert_eq!((fn_ptr, cb_args[1]), (expected_fn, expected_ctx));
                    assert!(!ensure_async_worker);
                    let cb_ret = on_item(cb_args[0]);
                    ctx = ComInvokeContext {
                        guest_callback_result: Some(GuestCallbackResult {
                            continuation_token,
                            return_value: cb_ret,
                        }),
                        ..ComInvokeContext::default()
                    };
                }
                other @ ComInvokeOutcome::Callback(_) => {
                    panic!("unexpected enumeration outcome: {other:?}")
                }
            }
        }
    }
}

#[test]
fn xgamesave_enumerates_all_containers_and_prefixes_with_early_stop() {
    let h = EnumHarness::new();
    let c_gamma = h.write_container_blobs(b"SaveGamma\0", &[(b"g\0", b"1")]);
    let c_alpha = h.write_container_blobs(b"SaveAlpha\0", &[(b"a\0", b"22")]);
    let c_other = h.write_container_blobs(b"ConfigMain\0", &[(b"c\0", b"333")]);
    let c_beta = h.write_container_blobs(b"SaveBeta\0", &[(b"b\0", b"4444")]);
    for c in [c_gamma, c_alpha, c_other, c_beta] {
        assert_ne!(c, 0);
    }

    let cb = 0x0000_7FF0_AAAA_0001;
    let mut all_names = Vec::new();
    let hr = h.drive_enum(14, &[h.provider, 0x101, cb], cb, 0x101, |info_addr| {
        let ptr = std::ptr::with_exposed_provenance::<RawContainerInfo>(addr_usize(info_addr));
        // SAFETY: `ptr` is a live aligned `RawContainerInfo` owned by `h.module`.
        let info = unsafe { &*ptr };
        all_names.push((read_guest_cstr(info.name), info.total_size));
        1
    });
    assert_eq!(hr, HRESULT_S_OK);
    assert_eq!(
        all_names,
        vec![
            (String::from("ConfigMain"), 3),
            (String::from("SaveAlpha"), 2),
            (String::from("SaveBeta"), 4),
            (String::from("SaveGamma"), 1),
        ]
    );

    let mut pref_names = Vec::new();
    let hr_pref = h.drive_enum(
        15,
        &[h.provider, cstr_ptr(b"Save\0"), 0x202, cb],
        cb,
        0x202,
        |info_addr| {
            let ptr = std::ptr::with_exposed_provenance::<RawContainerInfo>(addr_usize(info_addr));
            // SAFETY: `ptr` is a live aligned `RawContainerInfo` owned by `h.module`.
            let info = unsafe { &*ptr };
            pref_names.push(read_guest_cstr(info.name));
            1
        },
    );
    assert_eq!(hr_pref, HRESULT_S_OK);
    assert_eq!(pref_names, vec!["SaveAlpha", "SaveBeta", "SaveGamma"]);

    let mut stopped = Vec::new();
    let hr_stop = h.drive_enum(
        15,
        &[h.provider, cstr_ptr(b"Save\0"), 0x303, cb],
        cb,
        0x303,
        |info_addr| {
            let ptr = std::ptr::with_exposed_provenance::<RawContainerInfo>(addr_usize(info_addr));
            // SAFETY: `ptr` is a live aligned `RawContainerInfo` owned by `h.module`.
            let info = unsafe { &*ptr };
            stopped.push(read_guest_cstr(info.name));
            if stopped.len() == 2 {
                0xDEAD_BEEF_FFFF_FF00
            } else {
                1
            }
        },
    );
    assert_eq!(hr_stop, HRESULT_S_OK);
    assert_eq!(stopped, vec!["SaveAlpha", "SaveBeta"]);
}

#[test]
fn xgamesave_enumerates_all_blobs_and_prefixes_with_early_stop() {
    let h = EnumHarness::new();
    let container = h.write_container_blobs(
        b"MultiBlob\0",
        &[
            (b"slot_c\0", b"ccc"),
            (b"meta\0", b"m"),
            (b"slot_a\0", b"a"),
            (b"slot_b\0", b"bb"),
        ],
    );

    let cb = 0x0000_7FF0_BBBB_0001;
    let mut all_blobs = Vec::new();
    let hr = h.drive_enum(18, &[container, 0x404, cb], cb, 0x404, |info_addr| {
        let ptr = std::ptr::with_exposed_provenance::<RawBlobInfo>(addr_usize(info_addr));
        // SAFETY: `ptr` is a live aligned `RawBlobInfo` owned by `h.module`.
        let info = unsafe { &*ptr };
        all_blobs.push((read_guest_cstr(info.name), info.size));
        1
    });
    assert_eq!(hr, HRESULT_S_OK);
    assert_eq!(
        all_blobs,
        vec![
            (String::from("meta"), 1),
            (String::from("slot_a"), 1),
            (String::from("slot_b"), 2),
            (String::from("slot_c"), 3),
        ]
    );

    let mut pref_blobs = Vec::new();
    let hr_pref = h.drive_enum(
        19,
        &[container, cstr_ptr(b"slot_\0"), 0x505, cb],
        cb,
        0x505,
        |info_addr| {
            let ptr = std::ptr::with_exposed_provenance::<RawBlobInfo>(addr_usize(info_addr));
            // SAFETY: `ptr` is a live aligned `RawBlobInfo` owned by `h.module`.
            let info = unsafe { &*ptr };
            pref_blobs.push(read_guest_cstr(info.name));
            u64::from(pref_blobs.len() != 1)
        },
    );
    assert_eq!(hr_pref, HRESULT_S_OK);
    assert_eq!(pref_blobs, vec!["slot_a"]);
}

struct OversizedBlobStore;

impl SaveStore for OversizedBlobStore {
    fn list_container_summaries(
        &self,
        _scid: &SaveKey,
    ) -> Result<BTreeMap<SaveKey, SaveContainerSummary>, SaveStoreError> {
        Ok(BTreeMap::new())
    }

    fn read_container_summary(
        &self,
        _scid: &SaveKey,
        _name: &SaveKey,
    ) -> Result<Option<SaveContainerSummary>, SaveStoreError> {
        let Ok(huge) = SaveKey::new(String::from("huge_blob")) else {
            return Err(SaveStoreError::InvalidKey);
        };
        let Ok(ok_key) = SaveKey::new(String::from("small_blob")) else {
            return Err(SaveStoreError::InvalidKey);
        };
        let blob_sizes = BTreeMap::from([(huge, u64::from(u32::MAX) + 1), (ok_key, 42)]);
        Ok(Some(SaveContainerSummary {
            display_name: String::from("Mix"),
            last_modified_unix: 0,
            blob_sizes,
        }))
    }

    fn get_container(
        &self,
        _scid: &SaveKey,
        _name: &SaveKey,
    ) -> Result<Option<SaveContainerRecord>, SaveStoreError> {
        Ok(None)
    }

    fn commit_container(
        &self,
        _scid: &SaveKey,
        _name: &SaveKey,
        _display_name: Option<&str>,
        _last_modified_unix: i64,
        _staged: &BTreeMap<SaveKey, SaveUpdateOp>,
    ) -> Result<(), SaveStoreError> {
        Ok(())
    }

    fn delete_container(&self, _scid: &SaveKey, _name: &SaveKey) -> Result<(), SaveStoreError> {
        Ok(())
    }

    fn available_storage_bytes(&self) -> Result<Option<u64>, SaveStoreError> {
        Ok(None)
    }
}

#[test]
fn xgamesave_enumeration_token_namespace_close_purge_and_oversized_blob_skip() {
    let h = EnumHarness::new();
    assert_ne!(h.write_container_blobs(b"SlotA\0", &[(b"b1\0", b"1")]), 0);
    let cb = 0x0000_7FF0_CCCC_0001;
    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        continuation_token,
        ..
    }) = h.module.invoke_com_with_context(
        h.iface,
        h.handle,
        14,
        &[h.provider, 0x606, cb],
        ComInvokeContext::default(),
    )
    else {
        panic!("expected container enumeration continuation");
    };
    assert_eq!(
        continuation_token & CONTINUATION_TOKEN_PREFIX_MASK,
        XGAMESAVE_CONTINUATION_TOKEN_PREFIX
    );

    assert_eq!(
        h.module
            .invoke_com(h.iface, h.handle, 6, &[h.provider])
            .return_value,
        HRESULT_S_OK
    );
    let stale_ctx = ComInvokeContext {
        guest_callback_result: Some(GuestCallbackResult {
            continuation_token,
            return_value: 1,
        }),
        ..ComInvokeContext::default()
    };
    assert!(matches!(
        h.module.invoke_com_with_context(h.iface, h.handle, 14, &[h.provider, 0x606, cb], stale_ctx),
        ComInvokeOutcome::Completed(c) if c.status == ApiStatus::InvalidArgument
    ));

    let mut tables = TestSaveTables::with_store(Box::new(OversizedBlobStore));
    let Ok(prov) = tables.open_provider(String::from("scid-over")) else {
        panic!("open_provider failed");
    };
    let Ok(cont) = tables.create_container(prov, String::from("Mix")) else {
        panic!("create_container failed");
    };
    let Ok((owner, blobs)) = tables.list_blob_infos_by_prefix(cont, "") else {
        panic!("list_blob_infos_by_prefix should skip oversized blob");
    };
    assert_eq!(owner, prov);
    assert_eq!(blobs.len(), 1);
    assert_eq!((blobs[0].name.as_str(), blobs[0].size), ("small_blob", 42));
}
