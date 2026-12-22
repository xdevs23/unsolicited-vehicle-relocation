// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use uvr_guest_mem::{GuestMemError, read_aligned, read_u64_slice};
use uvr_runtime_core::{DecompressionCodec, PhysicalPageStore};

use super::{RejectionLog, resolve_file_source};
use crate::abi::{
    DSTORAGE_SOURCE_FILE, DSTORAGE_SOURCE_MEMORY, DStorageRequestX, decode_console_x_options,
};
use crate::com::OpenedFile;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, XcrdError};
use crate::queue::{StagedRequest, read_memory_source};
use crate::status::LateSlot;
use crate::uring_actor::{JobDestination, JobSource};

const PHYSICAL_PAGE_BYTES: usize = 65_536;

fn snapshot_pfn_array(
    addr: u64,
    page_count: usize,
    log: &mut RejectionLog<'_>,
) -> Result<Box<[u64]>, u64> {
    // SAFETY: Caller passes an aligned `const UINT64 *` PFN array of `page_count` entries valid for the duration of `EnqueueRequest`.
    let pfns = unsafe { read_u64_slice(addr, page_count) }.map_err(|err| {
        log.log(format_args!(
            "EnqueueRequest rejected: PFN array snapshot failed addr=0x{addr:x} pages={page_count}: {err}"
        ));
        match err {
            GuestMemError::AllocationFailed => HRESULT_E_OUTOFMEMORY,
            _ => HRESULT_E_INVALIDARG,
        }
    })?;
    Ok(pfns.into_boxed_slice())
}

fn read_physical_memory_source(
    pfn_array_ptr: u64,
    first_page_offset: usize,
    len: usize,
    page_store: &LateSlot<dyn PhysicalPageStore>,
    log: &mut RejectionLog<'_>,
) -> Result<Box<[u8]>, u64> {
    if first_page_offset >= PHYSICAL_PAGE_BYTES {
        log.log(format_args!(
            "EnqueueRequest rejected: physical source first_page_offset={first_page_offset} out of range"
        ));
        return Err(HRESULT_E_INVALIDARG);
    }
    if len == 0 {
        return Ok(Box::new([]));
    }
    let Some(total_span) = first_page_offset.checked_add(len) else {
        log.log(format_args!(
            "EnqueueRequest rejected: physical source span overflow offset={first_page_offset} len={len}"
        ));
        return Err(HRESULT_E_INVALIDARG);
    };
    let page_count = total_span.div_ceil(PHYSICAL_PAGE_BYTES);
    let pfns = snapshot_pfn_array(pfn_array_ptr, page_count, log)?;
    let Some(store) = page_store.get() else {
        let err = XcrdError::PhysicalPageStoreUnavailable;
        log.log_xcrd(&err);
        return Err(err.to_hresult());
    };
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        log.log(format_args!(
            "EnqueueRequest rejected: physical source buffer allocation failed len={len}"
        ));
        return Err(HRESULT_E_OUTOFMEMORY);
    }
    out.resize(len, 0);
    if let Err(source) = store.read_pages(&pfns, first_page_offset, &mut out) {
        let err = XcrdError::PhysicalPageIo {
            operation: "physical page source read",
            source,
        };
        log.log_xcrd(&err);
        return Err(err.to_hresult());
    }
    Ok(out.into_boxed_slice())
}

fn resolve_console_x_destination(
    req: &DStorageRequestX,
    effective_len: usize,
    log: &mut RejectionLog<'_>,
) -> Result<JobDestination, u64> {
    if !req.destination_is_physical_pages() {
        return Ok(JobDestination::VirtualAddress(req.destination));
    }
    let first_page_offset = req.destination_page_offset();
    if first_page_offset >= PHYSICAL_PAGE_BYTES {
        log.log(format_args!(
            "EnqueueRequest rejected: physical destination first_page_offset={first_page_offset} out of range"
        ));
        return Err(HRESULT_E_INVALIDARG);
    }
    let Some(total_span) = first_page_offset.checked_add(effective_len) else {
        log.log(format_args!(
            "EnqueueRequest rejected: physical destination span overflow offset={first_page_offset} len={effective_len}"
        ));
        return Err(HRESULT_E_INVALIDARG);
    };
    let page_count = if effective_len == 0 {
        0
    } else {
        total_span.div_ceil(PHYSICAL_PAGE_BYTES)
    };
    let pfns = snapshot_pfn_array(req.destination, page_count, log)?;
    Ok(JobDestination::PhysicalPages {
        pfns,
        first_page_offset,
    })
}

fn resolve_console_x_source(
    req: &DStorageRequestX,
    src_type: u8,
    files: &HashMap<u64, Option<OpenedFile>>,
    page_store: &LateSlot<dyn PhysicalPageStore>,
    log: &mut RejectionLog<'_>,
) -> Result<JobSource, u64> {
    match src_type {
        DSTORAGE_SOURCE_FILE => resolve_file_source(
            req.source_file_or_ptr,
            req.source_offset,
            req.source_size,
            files,
            log,
        ),
        DSTORAGE_SOURCE_MEMORY => {
            let Ok(len) = usize::try_from(req.source_size) else {
                log.log(format_args!(
                    "EnqueueRequest rejected: console memory source_size {} exceeds addressable length",
                    req.source_size
                ));
                return Err(HRESULT_E_INVALIDARG);
            };
            let bytes = if req.source_is_physical_pages() {
                read_physical_memory_source(
                    req.source_file_or_ptr,
                    req.source_page_offset(),
                    len,
                    page_store,
                    log,
                )?
            } else {
                read_memory_source(req.source_file_or_ptr, len).map_err(|err| {
                    log.log(format_args!(
                        "EnqueueRequest rejected: console memory source read failed ptr=0x{:x} len={len}: {err}",
                        req.source_file_or_ptr
                    ));
                    err.to_hresult()
                })?
            };
            Ok(JobSource::Memory { bytes })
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
    page_store: &LateSlot<dyn PhysicalPageStore>,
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
    let source = resolve_console_x_source(&req, src_type, files, page_store, log)?;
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
