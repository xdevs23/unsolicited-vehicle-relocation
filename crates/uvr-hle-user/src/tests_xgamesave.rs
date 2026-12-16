// SPDX-License-Identifier: MIT

use std::ffi::CStr;
use std::slice;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::read_unaligned;
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComCallOutcome, ComCallbackRequest, ComDispatcher, ComInvokeContext,
    ComInvokeOutcome, GuestCallbackResult, SymbolKey,
};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_S_OK};
use crate::xasync_queue::API_XASYNC_TASK_QUEUE;
use crate::xgameruntime::XGameRuntimeModule;
use crate::xgamesave::{API_XGAMESAVE, IID_XGAMESAVE};
use crate::xgamesave_callbacks::{RawBlobInfo, RawContainerInfo};
use crate::xgamesave_store::{
    HRESULT_E_GS_BLOB_NOT_FOUND, HRESULT_E_GS_INVALID_CONTAINER_NAME,
    HRESULT_E_GS_PROVIDED_BUFFER_TOO_SMALL, QUOTA_BYTES,
};
use crate::xuser::LOCAL_USER_HANDLE;

#[repr(C)]
struct TestAsyncBlock {
    queue: u64,
    context: u64,
    callback: u64,
    internal: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TestGameSaveBlob {
    name: u64,
    size: u32,
    pad: u32,
    data: u64,
}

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

fn read_guest_bytes(addr: u64, len: usize) -> Vec<u8> {
    let ptr = std::ptr::with_exposed_provenance::<u8>(addr_usize(addr));
    // SAFETY: Test helper reads `len` initialized payload bytes written into a live test buffer.
    unsafe { slice::from_raw_parts(ptr, len) }.to_vec()
}

struct SaveHarness {
    module: XGameRuntimeModule,
    xasync_iface: u32,
    xasync_handle: u64,
    save_iface: u32,
    save_handle: u64,
    queue: u64,
}

impl SaveHarness {
    fn new() -> Self {
        let module = XGameRuntimeModule::new();
        let xasync_handle = Self::query_api(
            &module,
            &API_XASYNC_TASK_QUEUE,
            &API_XASYNC_TASK_QUEUE,
            ComInterfaceId::XAsyncTaskQueueApi,
        );
        let save_handle = Self::query_api(
            &module,
            &API_XGAMESAVE,
            &IID_XGAMESAVE,
            ComInterfaceId::XGameSaveApi,
        );
        let xasync_iface = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
        let mut queue: u64 = 0;
        let q_args = [0, 0, ptr_u64(&raw mut queue)];
        let hr = module
            .invoke_com(xasync_iface, xasync_handle, 12, &q_args)
            .return_value;
        assert_eq!(hr, HRESULT_S_OK);
        Self {
            module,
            xasync_iface,
            xasync_handle,
            save_iface: ComInterfaceId::XGameSaveApi.as_u32(),
            save_handle,
            queue,
        }
    }

    fn query_api(
        module: &XGameRuntimeModule,
        api_id: &[u8; 16],
        iid: &[u8; 16],
        expected: ComInterfaceId,
    ) -> u64 {
        let mut out_ppv: u64 = 0;
        let args = [
            ptr_u64(api_id.as_ptr()),
            ptr_u64(iid.as_ptr()),
            ptr_u64(&raw mut out_ppv),
        ];
        let outcome = module.invoke(&SymbolKey::Name(String::from("QueryApiImpl")), &args);
        assert_eq!(outcome.status, ApiStatus::Ok);
        assert_eq!(outcome.return_value, HRESULT_S_OK);
        let Some(created) = outcome.created_object else {
            panic!("QueryApiImpl returned no COM object for {expected:?}");
        };
        assert_eq!(created.iface_id, expected.as_u32());
        created.handle
    }

    fn save(&self, slot: u16, args: &[u64]) -> u64 {
        self.module
            .invoke_com(self.save_iface, self.save_handle, slot, args)
            .return_value
    }

    fn save_ok(&self, slot: u16, args: &[u64]) {
        assert_eq!(self.save(slot, args), HRESULT_S_OK);
    }

    fn save_ctx(&self, slot: u16, args: &[u64]) -> ComInvokeOutcome {
        self.module.invoke_com_with_context(
            self.save_iface,
            self.save_handle,
            slot,
            args,
            ComInvokeContext::default(),
        )
    }

    fn save_cont(&self, slot: u16, args: &[u64], token: u64, ret: u64) -> ComInvokeOutcome {
        let ctx = ComInvokeContext {
            guest_callback_result: Some(GuestCallbackResult {
                continuation_token: token,
                return_value: ret,
            }),
            ..ComInvokeContext::default()
        };
        self.module
            .invoke_com_with_context(self.save_iface, self.save_handle, slot, args, ctx)
    }

    fn xasync(&self, slot: u16, args: &[u64]) -> u64 {
        self.module
            .invoke_com(self.xasync_iface, self.xasync_handle, slot, args)
            .return_value
    }

    fn async_block(&self, callback: u64) -> TestAsyncBlock {
        TestAsyncBlock {
            queue: self.queue,
            context: 0,
            callback,
            internal: [0; 4],
        }
    }

    fn expect_dispatch(&self, fn_ptr: u64, async_ptr: u64) {
        let ctx = ComInvokeContext::default();
        let out = self.module.invoke_com_with_context(
            self.xasync_iface,
            self.xasync_handle,
            16,
            &[self.queue, 1, 0],
            ctx,
        );
        let expected = ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            fn_ptr, async_ptr, 0, 1,
        ));
        assert_eq!(out, expected);
    }

    fn open_provider_sync(&self, scid: &[u8]) -> u64 {
        let mut provider: u64 = 0;
        let args = [
            LOCAL_USER_HANDLE,
            cstr_ptr(scid),
            0,
            ptr_u64(&raw mut provider),
        ];
        self.save_ok(3, &args);
        provider
    }

    fn open_container(&self, provider: u64, name: &[u8]) -> u64 {
        let mut container: u64 = 0;
        self.save_ok(16, &[provider, cstr_ptr(name), ptr_u64(&raw mut container)]);
        container
    }

    fn write_two_blobs_async(&self, container: u64, display: &[u8]) -> u64 {
        let mut update: u64 = 0;
        self.save_ok(
            23,
            &[container, cstr_ptr(display), ptr_u64(&raw mut update)],
        );
        let a = b"\xDE\xAD\xBE\xEF\x01\x02";
        self.save_ok(
            25,
            &[update, cstr_ptr(b"Profile\0"), ptr_u64(a.as_ptr()), 6],
        );
        let b = b"vol=80";
        self.save_ok(
            25,
            &[update, cstr_ptr(b"Settings\0"), ptr_u64(b.as_ptr()), 6],
        );
        let mut submit_blk = self.async_block(0x0000_7FF0_0003_0000);
        let submit_ptr = ptr_u64(&raw mut submit_blk);
        self.save_ok(28, &[update, submit_ptr]);
        self.expect_dispatch(0x0000_7FF0_0003_0000, submit_ptr);
        self.save_ok(29, &[submit_ptr]);
        update
    }
}

#[test]
fn xgamesave_query_api_provider_quota_and_close_lifecycle() {
    let h = SaveHarness::new();
    let mut qi_out: u64 = 0;
    let qi_args = [ptr_u64(IID_XGAMESAVE.as_ptr()), ptr_u64(&raw mut qi_out)];
    let qi_ok = h
        .module
        .invoke_com(h.save_iface, h.save_handle, 0, &qi_args);
    assert_eq!(qi_ok.return_value, HRESULT_S_OK);
    assert!(qi_ok.created_object.is_some());

    let bad_iid = [0x5Au8; 16];
    qi_out = 0xDEAD_BEEF;
    let bad_args = [ptr_u64(bad_iid.as_ptr()), ptr_u64(&raw mut qi_out)];
    assert_eq!(h.save(0, &bad_args), HRESULT_E_NOINTERFACE);
    assert_eq!(qi_out, 0);

    let scid = b"00000000-0000-0000-0000-000000000001\0";
    let mut init_blk = h.async_block(0x0000_7FF0_0001_0000);
    let init_ptr = ptr_u64(&raw mut init_blk);
    h.save_ok(4, &[LOCAL_USER_HANDLE, cstr_ptr(scid), 0, init_ptr]);
    h.expect_dispatch(0x0000_7FF0_0001_0000, init_ptr);

    let mut provider: u64 = 0;
    h.save_ok(5, &[init_ptr, ptr_u64(&raw mut provider)]);
    assert_ne!(provider, 0);

    let mut quota_blk = h.async_block(0x0000_7FF0_0002_0000);
    let quota_ptr = ptr_u64(&raw mut quota_blk);
    h.save_ok(8, &[provider, quota_ptr]);
    h.expect_dispatch(0x0000_7FF0_0002_0000, quota_ptr);

    let mut remaining: i64 = 0;
    h.save_ok(9, &[quota_ptr, ptr_u64(&raw mut remaining)]);
    assert_eq!(remaining, QUOTA_BYTES);

    h.save_ok(6, &[provider]);
    assert_eq!(
        h.save(7, &[provider, ptr_u64(&raw mut remaining)]),
        HRESULT_E_INVALIDARG
    );
}

#[test]
fn xgamesave_async_write_and_packed_read_round_trip() {
    let h = SaveHarness::new();
    let provider = h.open_provider_sync(b"scid-main\0");
    let container = h.open_container(provider, b"Slot1\0");
    let update = h.write_two_blobs_async(container, b"Slot 1 Display\0");

    let mut remaining: i64 = 0;
    h.save_ok(7, &[provider, ptr_u64(&raw mut remaining)]);
    assert_eq!(remaining, QUOTA_BYTES - 12);

    let names = [cstr_ptr(b"Profile\0"), cstr_ptr(b"Settings\0")];
    let mut read_blk = h.async_block(0x0000_7FF0_0004_0000);
    let read_ptr = ptr_u64(&raw mut read_blk);
    h.save_ok(21, &[container, ptr_u64(names.as_ptr()), 2, read_ptr]);
    h.expect_dispatch(0x0000_7FF0_0004_0000, read_ptr);

    let mut result_size: u64 = 0;
    let sz_hr = h.xasync(4, &[read_ptr, ptr_u64(&raw mut result_size)]);
    assert_eq!(sz_hr, HRESULT_S_OK);
    assert_eq!(result_size, 2 * 24 + 8 + 6 + 9 + 6);

    let mut small = vec![0u8; 16];
    let mut out_count: u32 = 0;
    let small_args = [
        read_ptr,
        16,
        ptr_u64(small.as_mut_ptr()),
        ptr_u64(&raw mut out_count),
    ];
    assert_eq!(
        h.save(22, &small_args),
        HRESULT_E_GS_PROVIDED_BUFFER_TOO_SMALL
    );

    let mut read_buf = vec![0u8; addr_usize(result_size)];
    let buf_addr = ptr_u64(read_buf.as_mut_ptr());
    let ok_args = [read_ptr, result_size, buf_addr, ptr_u64(&raw mut out_count)];
    h.save_ok(22, &ok_args);
    assert_eq!(out_count, 2);

    // SAFETY: `read_buf` holds two packed `TestGameSaveBlob` headers at offsets 0 and 24.
    let Ok(first) = (unsafe { read_unaligned::<TestGameSaveBlob>(buf_addr) }) else {
        panic!("failed to read first blob header");
    };
    // SAFETY: `read_buf` holds the second `TestGameSaveBlob` header at offset 24.
    let Ok(second) = (unsafe { read_unaligned::<TestGameSaveBlob>(buf_addr + 24) }) else {
        panic!("failed to read second blob header");
    };
    assert_eq!(read_guest_cstr(first.name), "Profile");
    assert_eq!(first.size, 6);
    assert_eq!(read_guest_bytes(first.data, 6), b"\xDE\xAD\xBE\xEF\x01\x02");
    assert_eq!(read_guest_cstr(second.name), "Settings");
    assert_eq!(second.size, 6);
    assert_eq!(read_guest_bytes(second.data, 6), b"vol=80");
    h.save_ok(24, &[update]);
    h.save_ok(17, &[container]);
}

#[test]
fn xgamesave_info_and_enumeration_callbacks() {
    let h = SaveHarness::new();
    let provider = h.open_provider_sync(b"scid-info\0");
    let empty_expected = ComInvokeOutcome::Completed(ComCallOutcome {
        status: ApiStatus::Ok,
        return_value: HRESULT_S_OK,
        created_object: None,
    });
    assert_eq!(
        h.save_ctx(14, &[provider, 0x1234, 0x0000_7FF0_0009_0000]),
        empty_expected
    );

    let container = h.open_container(provider, b"Slot1\0");
    let update = h.write_two_blobs_async(container, b"Slot 1 Display\0");

    let info_args = [
        provider,
        cstr_ptr(b"Slot1\0"),
        0x55AA,
        0x0000_7FF0_000A_0000,
    ];
    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        fn_ptr,
        args,
        continuation_token: info_tok,
        ensure_async_worker,
    }) = h.save_ctx(13, &info_args)
    else {
        panic!("expected container info callback");
    };
    assert_eq!(
        (fn_ptr, args[1], ensure_async_worker),
        (0x0000_7FF0_000A_0000, 0x55AA, false)
    );
    let cinfo_ptr = std::ptr::with_exposed_provenance::<RawContainerInfo>(addr_usize(args[0]));
    // SAFETY: `cinfo_ptr` is a properly aligned live `RawContainerInfo` owned by `h.module`.
    let cinfo = unsafe { &*cinfo_ptr };
    assert_eq!(read_guest_cstr(cinfo.name), "Slot1");
    assert_eq!(read_guest_cstr(cinfo.display_name), "Slot 1 Display");
    assert_eq!(
        (cinfo.blob_count, cinfo.total_size, cinfo.needs_sync),
        (2, 12, 0)
    );
    assert_eq!(h.save_cont(13, &info_args, info_tok, 1), empty_expected);

    let blob_args = [container, 0x77BB, 0x0000_7FF0_000B_0000];
    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        args,
        continuation_token,
        ..
    }) = h.save_ctx(18, &blob_args)
    else {
        panic!("expected blob info continuation callback");
    };
    let binfo_ptr = std::ptr::with_exposed_provenance::<RawBlobInfo>(addr_usize(args[0]));
    // SAFETY: `binfo_ptr` is a properly aligned live `RawBlobInfo` owned by `h.module`.
    let binfo = unsafe { &*binfo_ptr };
    assert_eq!(read_guest_cstr(binfo.name), "Profile");
    assert_eq!(binfo.size, 6);

    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        args: args2,
        continuation_token: tok2,
        ..
    }) = h.save_cont(18, &blob_args, continuation_token, 1)
    else {
        panic!("expected second blob info callback");
    };
    let second_blob_ptr = std::ptr::with_exposed_provenance::<RawBlobInfo>(addr_usize(args2[0]));
    // SAFETY: `second_blob_ptr` is a properly aligned live `RawBlobInfo` owned by `h.module`.
    let second_blob = unsafe { &*second_blob_ptr };
    assert_eq!(read_guest_cstr(second_blob.name), "Settings");
    assert_eq!(second_blob.size, 6);
    assert_eq!(h.save_cont(18, &blob_args, tok2, 1), empty_expected);
    h.save_ok(24, &[update]);
}

#[test]
fn xgamesave_missing_blob_delete_and_invalid_handles() {
    let h = SaveHarness::new();
    let provider = h.open_provider_sync(b"scid-err\0");
    let mut bad_container: u64 = 0;
    let bad_args = [provider, cstr_ptr(b"\0"), ptr_u64(&raw mut bad_container)];
    assert_eq!(h.save(16, &bad_args), HRESULT_E_GS_INVALID_CONTAINER_NAME);

    let container = h.open_container(provider, b"SaveData\0");
    let missing = [cstr_ptr(b"DoesNotExist\0")];
    let mut read_blk = h.async_block(0x0000_7FF0_0005_0000);
    let read_ptr = ptr_u64(&raw mut read_blk);
    h.save_ok(21, &[container, ptr_u64(missing.as_ptr()), 1, read_ptr]);
    h.expect_dispatch(0x0000_7FF0_0005_0000, read_ptr);
    assert_eq!(h.xasync(3, &[read_ptr, 0]), HRESULT_E_GS_BLOB_NOT_FOUND);

    let mut out_count: u32 = 99;
    let res_args = [read_ptr, 0, 0, ptr_u64(&raw mut out_count)];
    assert_eq!(h.save(22, &res_args), HRESULT_E_GS_BLOB_NOT_FOUND);

    let mut update: u64 = 0;
    h.save_ok(23, &[container, 0, ptr_u64(&raw mut update)]);
    let blob_name = b"Chunk0\0";
    h.save_ok(
        25,
        &[update, cstr_ptr(blob_name), ptr_u64(b"hello".as_ptr()), 5],
    );
    h.save_ok(27, &[update]);
    assert_eq!(h.save(27, &[update]), HRESULT_E_INVALIDARG);
    h.save_ok(24, &[update]);

    let mut sync_count: u32 = 0;
    let mut sync_buf = vec![0u8; 64];
    let sync_args = [
        container,
        0,
        ptr_u64(&raw mut sync_count),
        64,
        ptr_u64(sync_buf.as_mut_ptr()),
    ];
    h.save_ok(20, &sync_args);
    assert_eq!(sync_count, 1);

    let mut del_upd: u64 = 0;
    h.save_ok(23, &[container, 0, ptr_u64(&raw mut del_upd)]);
    h.save_ok(26, &[del_upd, cstr_ptr(blob_name)]);
    h.save_ok(27, &[del_upd]);
    h.save_ok(24, &[del_upd]);

    let mut del_blk = h.async_block(0x0000_7FF0_0006_0000);
    let del_ptr = ptr_u64(&raw mut del_blk);
    h.save_ok(11, &[provider, cstr_ptr(b"SaveData\0"), del_ptr]);
    h.expect_dispatch(0x0000_7FF0_0006_0000, del_ptr);
    h.save_ok(12, &[del_ptr]);

    let mut quota: i64 = 0;
    h.save_ok(7, &[provider, ptr_u64(&raw mut quota)]);
    assert_eq!(quota, QUOTA_BYTES);

    h.save_ok(17, &[container]);
    let closed_args = [container, 0, ptr_u64(&raw mut update)];
    assert_eq!(h.save(23, &closed_args), HRESULT_E_INVALIDARG);
    let bogus_args = [0x9999, cstr_ptr(blob_name), 0, 0];
    assert_eq!(h.save(25, &bogus_args), HRESULT_E_INVALIDARG);
}
