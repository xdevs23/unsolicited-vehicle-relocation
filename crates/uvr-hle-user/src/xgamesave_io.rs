// SPDX-License-Identifier: MIT

use uvr_guest_mem::{
    arg_u32_at, read_aligned, read_slice, read_u64_slice, read_unaligned, write_aligned,
    write_slice, write_unaligned,
};
use uvr_runtime_core::{ComCallOutcome, ComInvokeOutcome, IoMetricKind};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_PENDING, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::xasync_queue::{XAsyncTaskQueueState, completion_to_outcome, fault_outcome};
use crate::xgameruntime::com_outcome;
use crate::xgamesave::XGameSaveState;
use crate::xgamesave_repo::SaveUpdateOp;
use crate::xgamesave_store::{
    BlobSnapshot, HRESULT_E_GS_PROVIDED_BUFFER_TOO_SMALL, RAW_GAME_SAVE_BLOB_SIZE,
    packed_blobs_size,
};

impl XGameSaveState {
    pub(crate) fn read_blob_data(&self, args: &[u64]) -> ComCallOutcome {
        let (
            Some(&container),
            Some(&blob_names_ptr),
            Some(&count_ptr),
            Some(&blobs_size),
            Some(&blob_data_ptr),
        ) = (
            args.first(),
            args.get(1),
            args.get(2),
            args.get(3),
            args.get(4),
        )
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if count_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        // SAFETY: Guest `XGameSaveReadBlobData` passes a readable/writable `uint32_t *countOfBlobs` pointer; `read_aligned` validates non-null, alignment, and bounds.
        let Ok(requested_count) = (unsafe { read_aligned::<u32>(count_ptr) }) else {
            return com_outcome(HRESULT_E_POINTER, None);
        };
        // SAFETY: Guest `XGameSaveReadBlobData` passes an array of `requested_count` NUL-terminated UTF-8 blob name pointers when `requested_count > 0`.
        let requested_names = match unsafe { read_blob_name_list(blob_names_ptr, requested_count) }
        {
            Ok(names) => names,
            Err(hr) => return com_outcome(hr, None),
        };
        let Ok(tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let blobs = match tables.snapshot_blobs(container, requested_names.as_deref()) {
            Ok(list) => list,
            Err(hr) => return com_outcome(hr, None),
        };
        drop(tables);
        // SAFETY: Guest `XGameSaveReadBlobData` passes a writable `blobData` buffer of `blobs_size` bytes.
        let count_written =
            match unsafe { pack_blobs_into_guest(&blobs, blobs_size, blob_data_ptr) } {
                Ok(count) => count,
                Err(hr) => return com_outcome(hr, None),
            };
        // SAFETY: Guest `XGameSaveReadBlobData` passes a writable `uint32_t *countOfBlobs` pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u32>(count_ptr, count_written) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        if count_written > 0
            && let Some(sink) = self.telemetry.get()
            && sink.metrics_enabled()
        {
            let total_bytes = blobs_byte_len(&blobs);
            sink.record_io(IoMetricKind::Read, u64::from(count_written), total_bytes);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn read_blob_data_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&container), Some(&blob_names_ptr), Some(count_u32), Some(&async_ptr)) =
            (args.first(), args.get(1), arg_u32_at(args, 2), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        // SAFETY: Guest `XGameSaveReadBlobDataAsync` passes an array of `count_u32` NUL-terminated UTF-8 blob name pointers when `count_u32 > 0`.
        let requested_names = match unsafe { read_blob_name_list(blob_names_ptr, count_u32) } {
            Ok(names) => names,
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        if let Err(hr) = tables.validate_container(container) {
            return ComInvokeOutcome::Completed(com_outcome(hr, None));
        }
        let (hr, required_size) = match tables.snapshot_blobs(container, requested_names.as_deref())
        {
            Ok(blobs) => match packed_blobs_size(&blobs) {
                Ok(size) => {
                    tables.store_pending_read(async_ptr, blobs);
                    (HRESULT_S_OK, size)
                }
                Err(err_hr) => {
                    drop(tables.take_pending_read(async_ptr));
                    (err_hr, 0)
                }
            },
            Err(err_hr) => {
                drop(tables.take_pending_read(async_ptr));
                (err_hr, 0)
            }
        };
        drop(tables);
        let res =
            xasync.enqueue_async_completion_with_size(async_ptr, hr, required_size, 0, Vec::new());
        if res.is_err()
            && let Ok(mut tables) = self.tables.lock()
        {
            drop(tables.take_pending_read(async_ptr));
        }
        completion_to_outcome(res)
    }

    pub(crate) fn read_blob_data_result(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComCallOutcome {
        let (Some(&async_ptr), Some(&blobs_size), Some(&blob_data_ptr), Some(&out_count_ptr)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if async_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        if out_count_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let Ok(tables) = self.tables.lock() else {
            return fault_outcome();
        };
        if let Some(req_result) = tables.pending_read_required_size(async_ptr) {
            let required = match req_result {
                Ok(size) => size,
                Err(hr) => return com_outcome(hr, None),
            };
            let Ok(required_u64) = u64::try_from(required) else {
                return com_outcome(HRESULT_E_INVALIDARG, None);
            };
            if blobs_size < required_u64 {
                return com_outcome(HRESULT_E_GS_PROVIDED_BUFFER_TOO_SMALL, None);
            }
        }
        drop(tables);
        let completed = match xasync.take_completed_async(async_ptr) {
            Ok(Some(entry)) => entry,
            Ok(None) => return com_outcome(HRESULT_E_PENDING, None),
            Err(hr) => return com_outcome(hr, None),
        };
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let blobs = tables.take_pending_read(async_ptr).unwrap_or_default();
        drop(tables);
        if completed.hr != HRESULT_S_OK {
            return com_outcome(completed.hr, None);
        }
        // SAFETY: Guest `XGameSaveReadBlobDataResult` passes a writable `blobData` buffer of `blobs_size` bytes.
        let count_written =
            match unsafe { pack_blobs_into_guest(&blobs, blobs_size, blob_data_ptr) } {
                Ok(count) => count,
                Err(hr) => return com_outcome(hr, None),
            };
        // SAFETY: Guest `XGameSaveReadBlobDataResult` passes a writable `uint32_t *countOfBlobs` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u32>(out_count_ptr, count_written) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        if count_written > 0
            && let Some(sink) = self.telemetry.get()
            && sink.metrics_enabled()
        {
            let total_bytes = blobs_byte_len(&blobs);
            sink.record_io(IoMetricKind::Read, u64::from(count_written), total_bytes);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn create_update(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&container), Some(&display_name_ptr), Some(&out_update)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_update == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        // SAFETY: Guest `XGameSaveCreateUpdate` passes an optional NUL-terminated UTF-8 display name C string.
        let Ok(display_name) = (unsafe { read_optional_utf8_cstr(display_name_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let update_handle = match tables.create_update(container, display_name) {
            Ok(id) => id,
            Err(hr) => return com_outcome(hr, None),
        };
        drop(tables);
        // SAFETY: Guest `XGameSaveCreateUpdate` passes a writable `XGameSaveUpdateHandle *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_update, update_handle) }.is_err() {
            if let Ok(mut tables) = self.tables.lock() {
                tables.close_update(update_handle);
            }
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn close_update(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&update) = args.first()
            && update != 0
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.close_update(update);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn submit_blob_write(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&update), Some(&blob_name_ptr), Some(&data_ptr), Some(&size_u64)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XGameSaveSubmitBlobWrite` passes a NUL-terminated UTF-8 blob name C string.
        let Ok(blob_name) = (unsafe { read_utf8_cstr(blob_name_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(size) = usize::try_from(size_u64) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XGameSaveSubmitBlobWrite` passes `size` readable bytes at `data_ptr` when `size > 0`; `read_slice` validates non-null and bounds.
        let Ok(data) = (unsafe { read_slice(data_ptr, size) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        match tables.stage_op(update, blob_name, SaveUpdateOp::Write(data)) {
            Ok(()) => com_outcome(HRESULT_S_OK, None),
            Err(hr) => com_outcome(hr, None),
        }
    }

    pub(crate) fn submit_blob_delete(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&update), Some(&blob_name_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XGameSaveSubmitBlobDelete` passes a NUL-terminated UTF-8 blob name C string.
        let Ok(blob_name) = (unsafe { read_utf8_cstr(blob_name_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        match tables.stage_op(update, blob_name, SaveUpdateOp::Delete) {
            Ok(()) => com_outcome(HRESULT_S_OK, None),
            Err(hr) => com_outcome(hr, None),
        }
    }

    pub(crate) fn submit_update(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&update) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        match tables.commit_update(update) {
            Ok((ops, bytes)) => {
                if ops > 0
                    && let Some(sink) = self.telemetry.get()
                    && sink.metrics_enabled()
                {
                    sink.record_io(IoMetricKind::Write, ops, bytes);
                }
                com_outcome(HRESULT_S_OK, None)
            }
            Err(hr) => com_outcome(hr, None),
        }
    }

    pub(crate) fn submit_update_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&update), Some(&async_ptr)) = (args.first(), args.get(1)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        if let Err(hr) = tables.validate_update(update) {
            return ComInvokeOutcome::Completed(com_outcome(hr, None));
        }
        let hr = match tables.commit_update(update) {
            Ok((ops, bytes)) => {
                if ops > 0
                    && let Some(sink) = self.telemetry.get()
                    && sink.metrics_enabled()
                {
                    sink.record_io(IoMetricKind::Write, ops, bytes);
                }
                HRESULT_S_OK
            }
            Err(err_hr) => err_hr,
        };
        drop(tables);
        completion_to_outcome(xasync.enqueue_async_completion(async_ptr, hr, 0, Vec::new()))
    }
}

fn blobs_byte_len(blobs: &[BlobSnapshot]) -> u64 {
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
unsafe fn read_blob_name_list(names_ptr: u64, count: u32) -> Result<Option<Vec<String>>, u64> {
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
unsafe fn pack_blobs_into_guest(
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
