// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU64, Ordering};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{
    read_bytes, read_unaligned, try_read_prefix, validate_ptr_alignment, write_aligned, write_slice,
};
use uvr_runtime_core::{ComCallOutcome, ComInvokeOutcome, CreatedComObject};

use crate::error::{
    HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_PENDING, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::xasync_queue::{API_XASYNC_TASK_QUEUE, XAsyncTaskQueueState, completion_to_outcome};
use crate::xdisplay::{API_XDISPLAY_HDR, IID_XDISPLAY_HDR};
use crate::xgame::{API_XGAME, IID_XGAME};
use crate::xgameruntime::{
    API_XSYSTEM_SANDBOX, IID_IUNKNOWN_BYTES, IID_XSYSTEM_SANDBOX, com_outcome,
};
use crate::xgamesave::{API_XGAMESAVE, IID_XGAMESAVE};
use crate::xgr_feature::API_XGAMERUNTIME_FEATURE;
use crate::xnetworking::{API_XNETWORKING, IID_XNETWORKING};
use crate::xpackage::{API_XPACKAGE, IID_XPACKAGE};
use crate::xspeech::{API_XSPEECH, IID_XSPEECH};
use crate::xstorage::{API_XSTORAGE, IID_XSTORAGE_2026, IID_XSTORAGE_LEGACY};
use crate::xstore::{API_XSTORE, IID_XSTORE, IID_XSTORE_DURABLES};
use crate::xuser::{API_XUSER, IID_XUSER_GAMERTAG};

const MAX_ERROR_MESSAGE_BYTES: usize = 4096;

fn matches_iid(iid: &[u8; 16], accepted: &[[u8; 16]]) -> bool {
    *iid == IID_IUNKNOWN_BYTES || accepted.contains(iid)
}

pub(crate) fn resolve_api_interface(api_id: &[u8; 16], iid: &[u8; 16]) -> Option<ComInterfaceId> {
    if *api_id == API_XSYSTEM_SANDBOX && matches_iid(iid, &[IID_XSYSTEM_SANDBOX]) {
        return Some(ComInterfaceId::XSystemSandboxApi);
    }
    if *api_id == API_XASYNC_TASK_QUEUE && matches_iid(iid, &[API_XASYNC_TASK_QUEUE]) {
        return Some(ComInterfaceId::XAsyncTaskQueueApi);
    }
    if *api_id == API_XUSER {
        if matches_iid(iid, &[API_XUSER]) {
            return Some(ComInterfaceId::XUserApi);
        }
        if *iid == IID_XUSER_GAMERTAG {
            return Some(ComInterfaceId::XUserGamertagApi);
        }
    }
    if *api_id == API_XGAMESAVE && matches_iid(iid, &[IID_XGAMESAVE, API_XGAMESAVE]) {
        return Some(ComInterfaceId::XGameSaveApi);
    }
    if *api_id == API_XNETWORKING && matches_iid(iid, &[IID_XNETWORKING, API_XNETWORKING]) {
        return Some(ComInterfaceId::XNetworkingApi);
    }
    if *api_id == API_XPACKAGE && matches_iid(iid, &[IID_XPACKAGE, API_XPACKAGE]) {
        return Some(ComInterfaceId::XPackageApi);
    }
    if *api_id == API_XSTORE && matches_iid(iid, &[IID_XSTORE, IID_XSTORE_DURABLES, API_XSTORE]) {
        return Some(ComInterfaceId::XStoreApi);
    }
    if *api_id == API_XGAME && matches_iid(iid, &[IID_XGAME, API_XGAME]) {
        return Some(ComInterfaceId::XGameApi);
    }
    if *api_id == API_XSTORAGE
        && matches_iid(iid, &[IID_XSTORAGE_2026, IID_XSTORAGE_LEGACY, API_XSTORAGE])
    {
        return Some(ComInterfaceId::XPersistentLocalStorageApi);
    }
    if *api_id == API_XDISPLAY_HDR && matches_iid(iid, &[IID_XDISPLAY_HDR, API_XDISPLAY_HDR]) {
        return Some(ComInterfaceId::XDisplayHdrApi);
    }
    if *api_id == API_XSPEECH && matches_iid(iid, &[IID_XSPEECH, API_XSPEECH]) {
        return Some(ComInterfaceId::XSpeechSynthesizerApi);
    }
    if *api_id == API_XGAMERUNTIME_FEATURE && matches_iid(iid, &[API_XGAMERUNTIME_FEATURE]) {
        return Some(ComInterfaceId::XGameRuntimeFeatureApi);
    }
    None
}

pub(crate) fn handled_xgr_interface(iface_id: u32) -> Option<ComInterfaceId> {
    match ComInterfaceId::from_u32(iface_id) {
        Some(
            iface @ (ComInterfaceId::XSystemSandboxApi
            | ComInterfaceId::XAsyncTaskQueueApi
            | ComInterfaceId::XUserApi
            | ComInterfaceId::XUserGamertagApi
            | ComInterfaceId::XGameSaveApi
            | ComInterfaceId::XNetworkingApi
            | ComInterfaceId::XPackageApi
            | ComInterfaceId::XStoreApi
            | ComInterfaceId::XGameApi
            | ComInterfaceId::XPersistentLocalStorageApi
            | ComInterfaceId::XDisplayHdrApi
            | ComInterfaceId::XSpeechSynthesizerApi
            | ComInterfaceId::XGameRuntimeFeatureApi),
        ) => Some(iface),
        _ => None,
    }
}

/// # Safety
///
/// When `addr != 0`, `addr` must point to a NUL-terminated C string readable through its
/// terminating NUL byte (or up to `MAX_ERROR_MESSAGE_BYTES` bytes).
pub(crate) unsafe fn read_optional_cstr(addr: u64) -> Option<String> {
    if addr == 0 {
        return None;
    }
    let mut bytes = Vec::new();
    for offset in 0..MAX_ERROR_MESSAGE_BYTES {
        let Ok(offset_u64) = u64::try_from(offset) else {
            break;
        };
        let Some(byte_addr) = addr.checked_add(offset_u64) else {
            break;
        };
        // SAFETY: Unavoidable across the C FFI boundary because the guest C string arrives as a
        // raw integer address; non-null and non-overflowing bounds were verified above and the
        // caller guarantees readable bytes up to the NUL terminator.
        let Ok(byte) = (unsafe { read_unaligned::<u8>(byte_addr) }) else {
            break;
        };
        if byte == 0 {
            break;
        }
        if bytes.try_reserve(1).is_err() {
            break;
        }
        bytes.push(byte);
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

pub(crate) fn validate_guest_utf8_cstr(addr: u64, max_bytes: usize) -> bool {
    if addr == 0 || max_bytes == 0 {
        return false;
    }
    // SAFETY: Guest string validation crosses the COM FFI boundary with a raw integer address; `try_read_prefix` probes readable bytes via `process_vm_readv` without faulting on unmapped or unreadable pages.
    let Ok(prefix) = (unsafe { try_read_prefix(addr, max_bytes) }) else {
        return false;
    };
    let Some(nul_pos) = prefix.iter().position(|&b| b == 0) else {
        return false;
    };
    std::str::from_utf8(&prefix[..nul_pos]).is_ok()
}

pub(crate) fn query_single_interface(
    handle: u64,
    iface: ComInterfaceId,
    accepted_iids: &[[u8; 16]],
    args: &[u64],
) -> ComCallOutcome {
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
    if riid == IID_IUNKNOWN_BYTES || accepted_iids.contains(&riid) {
        return com_outcome(
            HRESULT_S_OK,
            Some(CreatedComObject {
                iface_id: iface.as_u32(),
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

pub(crate) fn next_nonzero_id(counter: &AtomicU64) -> u64 {
    let mut id = counter.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        id = counter.fetch_add(1, Ordering::Relaxed);
    }
    id
}

pub(crate) fn write_registration_token(counter: &AtomicU64, out_token_ptr: u64) -> ComCallOutcome {
    if out_token_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    let token = next_nonzero_id(counter);
    // SAFETY: Guest registration API passes a writable `XTaskQueueRegistrationToken *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u64>(out_token_ptr, token) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

pub(crate) fn write_cstr_buffer(
    text: &str,
    buf_size: u64,
    buf_ptr: u64,
    out_used_ptr: Option<u64>,
    too_small_hr: u64,
) -> ComCallOutcome {
    let bytes = text.as_bytes();
    let Some(required_len) = bytes.len().checked_add(1) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    let Ok(required) = u64::try_from(required_len) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if buf_size < required {
        return com_outcome(too_small_hr, None);
    }
    if buf_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    let mut nul_terminated = Vec::with_capacity(required_len);
    nul_terminated.extend_from_slice(bytes);
    nul_terminated.push(0);
    // SAFETY: Caller passes a writable guest buffer of `buf_size >= required` bytes; `write_slice` validates non-null and non-overflowing bounds.
    if unsafe { write_slice(buf_ptr, &nul_terminated) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    if let Some(used_ptr) = out_used_ptr
        && used_ptr != 0
    {
        // SAFETY: Caller passes an optional writable `size_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(used_ptr, required) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
    }
    com_outcome(HRESULT_S_OK, None)
}

pub(crate) fn complete_async_hr(
    async_ptr: u64,
    hr: u64,
    xasync: &XAsyncTaskQueueState,
) -> ComInvokeOutcome {
    if async_ptr == 0 {
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
    }
    completion_to_outcome(xasync.enqueue_async_completion(async_ptr, hr, 0, Vec::new()))
}

pub(crate) fn peek_async_status(args: &[u64], xasync: &XAsyncTaskQueueState) -> ComCallOutcome {
    let Some(&async_ptr) = args.first() else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if async_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    match xasync.peek_completed_async(async_ptr) {
        Ok(Some(entry)) => com_outcome(entry.hr, None),
        Ok(None) => com_outcome(HRESULT_E_PENDING, None),
        Err(hr) => com_outcome(hr, None),
    }
}

pub(crate) fn take_async_status(args: &[u64], xasync: &XAsyncTaskQueueState) -> ComCallOutcome {
    let Some(&async_ptr) = args.first() else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if async_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    match xasync.take_completed_async(async_ptr) {
        Ok(Some(entry)) => com_outcome(entry.hr, None),
        Ok(None) => com_outcome(HRESULT_E_PENDING, None),
        Err(hr) => com_outcome(hr, None),
    }
}

pub(crate) fn take_async_u64(args: &[u64], xasync: &XAsyncTaskQueueState) -> ComCallOutcome {
    let (Some(&async_ptr), Some(&out_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if async_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    if out_ptr == 0 || validate_ptr_alignment::<u64>(out_ptr).is_err() {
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
    // SAFETY: Guest async result API passes a writable 8-byte aligned handle out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u64>(out_ptr, completed.result_u64) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}
