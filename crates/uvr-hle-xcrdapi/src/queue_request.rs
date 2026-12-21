// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{GuestMemError, read_aligned, read_u64_slice};
use uvr_runtime_core::{DecompressionCodec, PhysicalPageStore};

use crate::abi::{
    DSTORAGE_COMMAND_TYPE_REQUEST, DSTORAGE_DEST_MEMORY, DSTORAGE_SOURCE_FILE,
    DSTORAGE_SOURCE_MEMORY, DStorageRequest, DStorageRequestX, decode_compression_format,
    decode_console_x_options,
};
use crate::com::OpenedFile;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, XcrdError};
use crate::factory::log_xcrd_error;
use crate::queue::{QueueState, StagedRequest, read_memory_source, resolve_com_proxy_handle};
use crate::uring_actor::{JobDestination, JobSource};

const PHYSICAL_PAGE_BYTES: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueAbiKind {
    Pc,
    ConsoleX,
}

fn resolve_file_source(
    file_proxy_ptr: u64,
    offset: u64,
    size_u32: u32,
    files: &HashMap<u64, Option<OpenedFile>>,
) -> Result<JobSource, u64> {
    let file_handle = resolve_com_proxy_handle(file_proxy_ptr, ComInterfaceId::DStorageFile)
        .ok_or(HRESULT_E_INVALIDARG)?;
    let (file, path) = match files.get(&file_handle) {
        Some(Some(opened)) => (Arc::clone(&opened.file), Arc::clone(&opened.path)),
        _ => return Err(HRESULT_E_INVALIDARG),
    };
    let len = usize::try_from(size_u32).map_err(|_| HRESULT_E_INVALIDARG)?;
    Ok(JobSource::File {
        file,
        path,
        offset,
        len,
    })
}

fn resolve_pc_source(
    req: &DStorageRequest,
    files: &HashMap<u64, Option<OpenedFile>>,
) -> Result<(JobSource, u32), u64> {
    match req.source_type() {
        DSTORAGE_SOURCE_FILE => Ok((
            resolve_file_source(
                req.source_file_or_ptr,
                req.source_offset_or_size,
                req.source_size,
                files,
            )?,
            req.source_size,
        )),
        DSTORAGE_SOURCE_MEMORY => {
            let source_len = req.memory_source_size();
            let len = usize::try_from(source_len).map_err(|_| HRESULT_E_INVALIDARG)?;
            let bytes =
                read_memory_source(req.source_file_or_ptr, len).map_err(|err| err.to_hresult())?;
            Ok((JobSource::Memory { bytes }, source_len))
        }
        _ => Err(HRESULT_E_INVALIDARG),
    }
}

fn build_pc_staged_request(
    queue: &QueueState,
    req_ptr: u64,
    files: &HashMap<u64, Option<OpenedFile>>,
) -> Result<StagedRequest, u64> {
    // SAFETY: Caller passes a `const DSTORAGE_REQUEST *` pointer valid for the duration of `EnqueueRequest`.
    let req =
        unsafe { read_aligned::<DStorageRequest>(req_ptr) }.map_err(|_| HRESULT_E_INVALIDARG)?;
    if u64::from(req.source_type()) != queue.desc.source_type {
        return Err(HRESULT_E_INVALIDARG);
    }
    let codec = decode_compression_format(req.compression_format()).ok_or(HRESULT_E_INVALIDARG)?;
    let (source, source_len_u32) = resolve_pc_source(&req, files)?;
    let uncompressed_u32 = if matches!(codec, DecompressionCodec::None) {
        if req.uncompressed_size != 0 && req.uncompressed_size != source_len_u32 {
            return Err(HRESULT_E_INVALIDARG);
        }
        source_len_u32
    } else if req.uncompressed_size != 0 {
        req.uncompressed_size
    } else {
        req.dest_size
    };
    let uncompressed_len = usize::try_from(uncompressed_u32).map_err(|_| HRESULT_E_INVALIDARG)?;
    if req.destination_type() != DSTORAGE_DEST_MEMORY
        || req.dest_size < uncompressed_u32
        || (uncompressed_len > 0 && req.dest_buffer == 0)
    {
        return Err(HRESULT_E_INVALIDARG);
    }
    Ok(StagedRequest {
        seq: queue.enqueued_seq.saturating_add(1),
        source,
        uncompressed_len,
        codec,
        destination: JobDestination::VirtualAddress(req.dest_buffer),
        cancellation_tag: req.cancellation_tag,
        cancelled: Arc::new(AtomicBool::new(false)),
    })
}

fn snapshot_pfn_array(addr: u64, page_count: usize) -> Result<Box<[u64]>, u64> {
    // SAFETY: Caller passes an aligned `const UINT64 *` PFN array of `page_count` entries valid for the duration of `EnqueueRequest`.
    let pfns = unsafe { read_u64_slice(addr, page_count) }.map_err(|err| match err {
        GuestMemError::AllocationFailed => HRESULT_E_OUTOFMEMORY,
        _ => HRESULT_E_INVALIDARG,
    })?;
    Ok(pfns.into_boxed_slice())
}

fn read_physical_memory_source(
    pfn_array_ptr: u64,
    first_page_offset: usize,
    len: usize,
    page_store: &OnceLock<Arc<dyn PhysicalPageStore>>,
) -> Result<Box<[u8]>, u64> {
    if first_page_offset >= PHYSICAL_PAGE_BYTES {
        return Err(HRESULT_E_INVALIDARG);
    }
    if len == 0 {
        return Ok(Box::new([]));
    }
    let total_span = first_page_offset
        .checked_add(len)
        .ok_or(HRESULT_E_INVALIDARG)?;
    let page_count = total_span.div_ceil(PHYSICAL_PAGE_BYTES);
    let pfns = snapshot_pfn_array(pfn_array_ptr, page_count)?;
    let Some(store) = page_store.get() else {
        let err = XcrdError::PhysicalPageStoreUnavailable;
        log_xcrd_error(&err);
        return Err(err.to_hresult());
    };
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| HRESULT_E_OUTOFMEMORY)?;
    out.resize(len, 0);
    if let Err(source) = store.read_pages(&pfns, first_page_offset, &mut out) {
        let err = XcrdError::PhysicalPageIo {
            operation: "physical page source read",
            source,
        };
        log_xcrd_error(&err);
        return Err(err.to_hresult());
    }
    Ok(out.into_boxed_slice())
}

fn build_console_x_staged_request(
    queue: &QueueState,
    req_ptr: u64,
    files: &HashMap<u64, Option<OpenedFile>>,
    page_store: &OnceLock<Arc<dyn PhysicalPageStore>>,
) -> Result<StagedRequest, u64> {
    // SAFETY: Caller passes a `const DSTORAGE_REQUEST *` (console ABI) pointer valid for the duration of `EnqueueRequest`.
    let req =
        unsafe { read_aligned::<DStorageRequestX>(req_ptr) }.map_err(|_| HRESULT_E_INVALIDARG)?;
    let src_type = req.source_type();
    if u64::from(src_type) != queue.desc.source_type {
        eprintln!(
            "uvr-hle-xcrdapi: console request source_type mismatch req={src_type} queue={} options=0x{:x}",
            queue.desc.source_type, req.options
        );
        return Err(HRESULT_E_INVALIDARG);
    }
    let Some(codec) = decode_console_x_options(req.options, req.intermediate_size) else {
        eprintln!(
            "uvr-hle-xcrdapi: console request unsupported codec bcpack_mode={} zlib={} swizzle=0x{:x} options=0x{:x} src_off=0x{:x} src_len=0x{:x} inter_len=0x{:x} dst_len=0x{:x}",
            req.bcpack_mode(),
            req.zlib_decompress(),
            req.swizzle_mode(),
            req.options,
            req.source_offset,
            req.source_size,
            req.intermediate_size,
            req.destination_size
        );
        return Err(HRESULT_E_INVALIDARG);
    };
    if req.destination_size == 0 || req.destination == 0 {
        return Err(HRESULT_E_INVALIDARG);
    }
    let destination_len =
        usize::try_from(req.destination_size).map_err(|_| HRESULT_E_INVALIDARG)?;
    let effective_len = match codec {
        DecompressionCodec::None => {
            if req.destination_size < req.source_size {
                return Err(HRESULT_E_INVALIDARG);
            }
            usize::try_from(req.source_size).map_err(|_| HRESULT_E_INVALIDARG)?
        }
        DecompressionCodec::Zlib
        | DecompressionCodec::BlockCompressed
        | DecompressionCodec::BcPack(_)
        | DecompressionCodec::ZlibThenBcPack { .. } => destination_len,
    };
    let destination = if req.destination_is_physical_pages() {
        let first_page_offset = req.destination_page_offset();
        if first_page_offset >= PHYSICAL_PAGE_BYTES {
            return Err(HRESULT_E_INVALIDARG);
        }
        let total_span = first_page_offset
            .checked_add(effective_len)
            .ok_or(HRESULT_E_INVALIDARG)?;
        let page_count = if effective_len == 0 {
            0
        } else {
            total_span.div_ceil(PHYSICAL_PAGE_BYTES)
        };
        let pfns = snapshot_pfn_array(req.destination, page_count)?;
        JobDestination::PhysicalPages {
            pfns,
            first_page_offset,
        }
    } else {
        JobDestination::VirtualAddress(req.destination)
    };
    let source = match src_type {
        DSTORAGE_SOURCE_FILE => resolve_file_source(
            req.source_file_or_ptr,
            req.source_offset,
            req.source_size,
            files,
        )?,
        DSTORAGE_SOURCE_MEMORY => {
            let len = usize::try_from(req.source_size).map_err(|_| HRESULT_E_INVALIDARG)?;
            let bytes = if req.source_is_physical_pages() {
                read_physical_memory_source(
                    req.source_file_or_ptr,
                    req.source_page_offset(),
                    len,
                    page_store,
                )?
            } else {
                read_memory_source(req.source_file_or_ptr, len).map_err(|err| err.to_hresult())?
            };
            JobSource::Memory { bytes }
        }
        _ => return Err(HRESULT_E_INVALIDARG),
    };
    Ok(StagedRequest {
        seq: queue.enqueued_seq.saturating_add(1),
        source,
        uncompressed_len: effective_len,
        codec,
        destination,
        cancellation_tag: req.cancellation_tag,
        cancelled: Arc::new(AtomicBool::new(false)),
    })
}

fn build_staged_request(
    queue: &QueueState,
    req_ptr: u64,
    files: &HashMap<u64, Option<OpenedFile>>,
    page_store: &OnceLock<Arc<dyn PhysicalPageStore>>,
) -> Result<StagedRequest, u64> {
    if queue.closed {
        return Err(HRESULT_E_INVALIDARG);
    }
    match queue.abi {
        QueueAbiKind::Pc => build_pc_staged_request(queue, req_ptr, files),
        QueueAbiKind::ConsoleX => build_console_x_staged_request(queue, req_ptr, files, page_store),
    }
}

pub fn stage_request(
    queue: &mut QueueState,
    req_ptr: u64,
    files: &HashMap<u64, Option<OpenedFile>>,
    page_store: &OnceLock<Arc<dyn PhysicalPageStore>>,
) -> bool {
    let staged = match build_staged_request(queue, req_ptr, files, page_store) {
        Ok(req) => req,
        Err(hr) => {
            queue
                .errors
                .record_failure(hr, DSTORAGE_COMMAND_TYPE_REQUEST);
            return false;
        }
    };
    if queue.staged.try_reserve(1).is_err() {
        queue
            .errors
            .record_failure(HRESULT_E_OUTOFMEMORY, DSTORAGE_COMMAND_TYPE_REQUEST);
        return false;
    }
    queue.enqueued_seq = staged.seq;
    queue.staged.push(staged);
    queue.auto_submit || queue.staged.len() >= usize::from(queue.desc.capacity)
}
