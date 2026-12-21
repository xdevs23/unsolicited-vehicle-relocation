// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{
    read_bytes, read_u64_slice, read_unaligned, write_aligned, write_slice, write_unaligned,
};
use uvr_runtime_core::{ComCallOutcome, CreatedComObject};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::xgameruntime::{IID_IUNKNOWN_BYTES, com_outcome};
use crate::xgamesave::{API_XGAMESAVE, IID_XGAMESAVE};
use crate::xgamesave_store::{
    BlobSnapshot, HRESULT_E_GS_PROVIDED_BUFFER_TOO_SMALL, RAW_GAME_SAVE_BLOB_SIZE,
    packed_blobs_size,
};

pub(crate) fn query_xgamesave_interface(handle: u64, args: &[u64]) -> ComCallOutcome {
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

pub(crate) fn blobs_byte_len(blobs: &[BlobSnapshot]) -> u64 {
    blobs.iter().fold(0u64, |acc, blob| {
        acc.saturating_add(u64::try_from(blob.data.len()).unwrap_or(u64::MAX))
    })
}

/// # Safety
///
/// `addr` must point to a NUL-terminated UTF-8 C string readable through its terminating NUL byte.
pub(crate) unsafe fn read_utf8_cstr(addr: u64) -> Result<String, u64> {
    if addr == 0 {
        return Err(HRESULT_E_INVALIDARG);
    }
    let mut bytes = Vec::new();
    let mut offset = 0u64;
    loop {
        let byte_addr = addr.checked_add(offset).ok_or(HRESULT_E_INVALIDARG)?;
        // SAFETY: Caller guarantees readable NUL-terminated UTF-8 bytes starting at `addr`.
        let byte = unsafe { read_unaligned::<u8>(byte_addr) }.map_err(|_| HRESULT_E_INVALIDARG)?;
        if byte == 0 {
            break;
        }
        bytes.try_reserve(1).map_err(|_| HRESULT_E_INVALIDARG)?;
        bytes.push(byte);
        offset = offset.checked_add(1).ok_or(HRESULT_E_INVALIDARG)?;
    }
    String::from_utf8(bytes).map_err(|_| HRESULT_E_INVALIDARG)
}

/// # Safety
///
/// When `addr != 0`, `addr` must point to a NUL-terminated UTF-8 C string readable through its terminating NUL byte.
pub(crate) unsafe fn read_optional_utf8_cstr(addr: u64) -> Result<Option<String>, u64> {
    if addr == 0 {
        return Ok(None);
    }
    // SAFETY: Non-null checked above; caller guarantees readable NUL-terminated UTF-8 bytes at `addr`.
    unsafe { read_utf8_cstr(addr) }.map(Some)
}

/// # Safety
///
/// When `count > 0`, `names_ptr` must be an 8-byte aligned pointer to `count` readable pointers, each pointing to a NUL-terminated UTF-8 C string.
pub(crate) unsafe fn read_blob_name_list(
    names_ptr: u64,
    count: u32,
) -> Result<Option<Vec<String>>, u64> {
    if count == 0 {
        return Ok(None);
    }
    if names_ptr == 0 {
        return Err(HRESULT_E_INVALIDARG);
    }
    let count_usize = usize::try_from(count).map_err(|_| HRESULT_E_INVALIDARG)?;
    // SAFETY: Caller guarantees `count` readable 8-byte aligned pointers at `names_ptr`.
    let name_ptrs =
        unsafe { read_u64_slice(names_ptr, count_usize) }.map_err(|_| HRESULT_E_INVALIDARG)?;
    let mut names = Vec::with_capacity(name_ptrs.len());
    for ptr in name_ptrs {
        // SAFETY: Caller guarantees each non-null pointer in `names_ptr` points to a readable NUL-terminated UTF-8 string.
        names.push(unsafe { read_utf8_cstr(ptr) }?);
    }
    Ok(Some(names))
}

/// # Safety
///
/// When `blobs` requires non-zero bytes, `dst_ptr` must point to at least `blobs_size` writable bytes owned by the caller for this call.
pub(crate) unsafe fn pack_blobs_into_guest(
    blobs: &[BlobSnapshot],
    blobs_size: u64,
    dst_ptr: u64,
) -> Result<u32, u64> {
    let required = packed_blobs_size(blobs)?;
    let required_u64 = u64::try_from(required).map_err(|_| HRESULT_E_INVALIDARG)?;
    if blobs_size < required_u64 {
        return Err(HRESULT_E_GS_PROVIDED_BUFFER_TOO_SMALL);
    }
    let count_u32 = u32::try_from(blobs.len()).map_err(|_| HRESULT_E_INVALIDARG)?;
    if required == 0 {
        return Ok(0);
    }
    if dst_ptr == 0 {
        return Err(HRESULT_E_POINTER);
    }
    let header_bytes = blobs
        .len()
        .checked_mul(RAW_GAME_SAVE_BLOB_SIZE)
        .ok_or(HRESULT_E_INVALIDARG)?;
    let mut payload_off = u64::try_from(header_bytes).map_err(|_| HRESULT_E_INVALIDARG)?;
    for (idx, blob) in blobs.iter().enumerate() {
        let name_addr = dst_ptr
            .checked_add(payload_off)
            .ok_or(HRESULT_E_INVALIDARG)?;
        let name_bytes = blob.name.as_bytes();
        let name_len_u64 = u64::try_from(name_bytes.len()).map_err(|_| HRESULT_E_INVALIDARG)?;
        let name_total_u64 = name_len_u64.checked_add(1).ok_or(HRESULT_E_INVALIDARG)?;
        let data_addr = name_addr
            .checked_add(name_total_u64)
            .ok_or(HRESULT_E_INVALIDARG)?;
        let data_len_u32 = u32::try_from(blob.data.len()).map_err(|_| HRESULT_E_INVALIDARG)?;
        let next_off = payload_off
            .checked_add(name_total_u64)
            .and_then(|acc| acc.checked_add(u64::from(data_len_u32)))
            .ok_or(HRESULT_E_INVALIDARG)?;
        let header_off = u64::try_from(
            idx.checked_mul(RAW_GAME_SAVE_BLOB_SIZE)
                .ok_or(HRESULT_E_INVALIDARG)?,
        )
        .map_err(|_| HRESULT_E_INVALIDARG)?;
        let header_addr = dst_ptr
            .checked_add(header_off)
            .ok_or(HRESULT_E_INVALIDARG)?;
        let mut raw_header = [0u8; RAW_GAME_SAVE_BLOB_SIZE];
        raw_header[0..8].copy_from_slice(&name_addr.to_le_bytes());
        raw_header[8..12].copy_from_slice(&data_len_u32.to_le_bytes());
        raw_header[16..24].copy_from_slice(&data_addr.to_le_bytes());
        // SAFETY: Caller guarantees `blobs_size >= required` writable bytes starting at `dst_ptr`, and `header_addr..header_addr + 24` lies within `[dst_ptr, dst_ptr + required)`.
        unsafe { write_slice(header_addr, &raw_header) }.map_err(|_| HRESULT_E_POINTER)?;
        // SAFETY: Caller guarantees `blobs_size >= required` writable bytes starting at `dst_ptr`, and `name_addr..name_addr + name_bytes.len()` lies within `[dst_ptr, dst_ptr + required)`.
        unsafe { write_slice(name_addr, name_bytes) }.map_err(|_| HRESULT_E_POINTER)?;
        let nul_addr = name_addr
            .checked_add(name_len_u64)
            .ok_or(HRESULT_E_INVALIDARG)?;
        // SAFETY: Caller guarantees `blobs_size >= required` writable bytes starting at `dst_ptr`, and `nul_addr` is the NUL byte immediately after `name_bytes`.
        unsafe { write_unaligned::<u8>(nul_addr, 0) }.map_err(|_| HRESULT_E_POINTER)?;
        // SAFETY: Caller guarantees `blobs_size >= required` writable bytes starting at `dst_ptr`, and `data_addr..data_addr + blob.data.len()` lies within `[dst_ptr, dst_ptr + required)`.
        unsafe { write_slice(data_addr, &blob.data) }.map_err(|_| HRESULT_E_POINTER)?;
        payload_off = next_off;
    }
    Ok(count_u32)
}
