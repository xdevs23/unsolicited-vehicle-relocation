// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use uvr_guest_mem::read_aligned;
use uvr_runtime_core::DecompressionCodec;

use super::{RejectionLog, resolve_file_source};
use crate::abi::{
    DSTORAGE_SOURCE_FILE, DSTORAGE_SOURCE_MEMORY, DStorageRequestX, decode_console_x_options,
};
use crate::com::OpenedFile;
use crate::error::{HRESULT_E_INVALIDARG, PageTableSide};
use crate::queue::{StagedRequest, read_memory_source};
use crate::staged_transfer::{GuestPageTable, StagedDestination, StagedSource};
use crate::uring_actor::JobSource;

fn stage_page_table(
    side: PageTableSide,
    pfn_array_ptr: u64,
    first_page_offset: usize,
    len: usize,
    log: &mut RejectionLog<'_>,
) -> Result<GuestPageTable, u64> {
    GuestPageTable::covering(side, pfn_array_ptr, first_page_offset, len).map_err(|err| {
        log.log_xcrd(&err);
        err.to_hresult()
    })
}

fn resolve_console_x_destination(
    req: &DStorageRequestX,
    effective_len: usize,
    log: &mut RejectionLog<'_>,
) -> Result<StagedDestination, u64> {
    if !req.destination_is_physical_pages() {
        return Ok(StagedDestination::VirtualAddress(req.destination));
    }
    stage_page_table(
        PageTableSide::Destination,
        req.destination,
        req.destination_page_offset(),
        effective_len,
        log,
    )
    .map(StagedDestination::PhysicalPages)
}

fn resolve_console_x_source(
    req: &DStorageRequestX,
    src_type: u8,
    files: &HashMap<u64, Option<OpenedFile>>,
    log: &mut RejectionLog<'_>,
) -> Result<StagedSource, u64> {
    match src_type {
        DSTORAGE_SOURCE_FILE => resolve_file_source(
            req.source_file_or_ptr,
            req.source_offset,
            req.source_size,
            files,
            log,
        )
        .map(StagedSource::Ready),
        DSTORAGE_SOURCE_MEMORY => {
            let Ok(len) = usize::try_from(req.source_size) else {
                log.log(format_args!(
                    "EnqueueRequest rejected: console memory source_size {} exceeds addressable length",
                    req.source_size
                ));
                return Err(HRESULT_E_INVALIDARG);
            };
            if req.source_is_physical_pages() {
                return stage_page_table(
                    PageTableSide::Source,
                    req.source_file_or_ptr,
                    req.source_page_offset(),
                    len,
                    log,
                )
                .map(|table| StagedSource::PhysicalPages { table, len });
            }
            let bytes = read_memory_source(req.source_file_or_ptr, len).map_err(|err| {
                    log.log(format_args!(
                        "EnqueueRequest rejected: console memory source read failed ptr=0x{:x} len={len}: {err}",
                        req.source_file_or_ptr
                    ));
                    err.to_hresult()
                })?;
            Ok(StagedSource::Ready(JobSource::Memory { bytes }))
        }
        other => {
            log.log(format_args!(
                "EnqueueRequest rejected: unsupported console source_type={other}"
            ));
            Err(HRESULT_E_INVALIDARG)
        }
    }
}

pub(super) fn build_console_x_staged_request(
    expected_source_type: u64,
    next_seq: u64,
    req_ptr: u64,
    files: &HashMap<u64, Option<OpenedFile>>,
    log: &mut RejectionLog<'_>,
) -> Result<StagedRequest, u64> {
    // SAFETY: Caller passes a `const DSTORAGE_REQUEST *` (console ABI) pointer valid for the duration of `EnqueueRequest`.
    let req = unsafe { read_aligned::<DStorageRequestX>(req_ptr) }.map_err(|err| {
        log.log(format_args!(
            "EnqueueRequest rejected: invalid console request pointer 0x{req_ptr:x}: {err}"
        ));
        HRESULT_E_INVALIDARG
    })?;
    let src_type = req.source_type();
    if u64::from(src_type) != expected_source_type {
        log.log(format_args!(
            "console request source_type mismatch req={src_type} queue={expected_source_type} options=0x{:x}",
            req.options
        ));
        return Err(HRESULT_E_INVALIDARG);
    }
    let Some(codec) = decode_console_x_options(req.options, req.intermediate_size) else {
        log.log(format_args!(
            "console request unsupported codec bcpack_mode={} zlib={} swizzle=0x{:x} options=0x{:x} src_off=0x{:x} src_len=0x{:x} inter_len=0x{:x} dst_len=0x{:x}",
            req.bcpack_mode(),
            req.zlib_decompress(),
            req.swizzle_mode(),
            req.options,
            req.source_offset,
            req.source_size,
            req.intermediate_size,
            req.destination_size
        ));
        return Err(HRESULT_E_INVALIDARG);
    };
    if req.destination_size == 0 || req.destination == 0 {
        log.log(format_args!(
            "EnqueueRequest rejected: invalid console destination dst=0x{:x} dst_size={}",
            req.destination, req.destination_size
        ));
        return Err(HRESULT_E_INVALIDARG);
    }
    let Ok(destination_len) = usize::try_from(req.destination_size) else {
        log.log(format_args!(
            "EnqueueRequest rejected: console destination_size {} exceeds addressable length",
            req.destination_size
        ));
        return Err(HRESULT_E_INVALIDARG);
    };
    let effective_len = match codec {
        DecompressionCodec::None => {
            if req.destination_size < req.source_size {
                log.log(format_args!(
                    "EnqueueRequest rejected: console destination_size={} smaller than source_size={}",
                    req.destination_size, req.source_size
                ));
                return Err(HRESULT_E_INVALIDARG);
            }
            let Ok(len) = usize::try_from(req.source_size) else {
                log.log(format_args!(
                    "EnqueueRequest rejected: console source_size {} exceeds addressable length",
                    req.source_size
                ));
                return Err(HRESULT_E_INVALIDARG);
            };
            len
        }
        DecompressionCodec::Zlib
        | DecompressionCodec::BlockCompressed
        | DecompressionCodec::BcPack(_)
        | DecompressionCodec::ZlibThenBcPack { .. } => destination_len,
    };
    let destination = resolve_console_x_destination(&req, effective_len, log)?;
    let source = resolve_console_x_source(&req, src_type, files, log)?;
    Ok(StagedRequest {
        seq: next_seq,
        source,
        uncompressed_len: effective_len,
        codec,
        destination,
        cancellation_tag: req.cancellation_tag,
        cancelled: Arc::new(AtomicBool::new(false)),
    })
}
