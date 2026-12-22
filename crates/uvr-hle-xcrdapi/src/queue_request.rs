// SPDX-License-Identifier: MIT

#[path = "queue_request_console_x.rs"]
mod console_x;

use std::collections::HashMap;
use std::fmt::Arguments;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::read_aligned;
use uvr_runtime_core::{DecompressionCodec, PhysicalPageStore};

use crate::abi::{
    DSTORAGE_COMMAND_TYPE_REQUEST, DSTORAGE_DEST_MEMORY, DSTORAGE_SOURCE_FILE,
    DSTORAGE_SOURCE_MEMORY, DStorageRequest, decode_compression_format,
};
use crate::com::OpenedFile;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, XcrdError};
use crate::factory::log_xcrd_error;
use crate::queue::{
    QueueState, StagedFailure, StagedRequest, read_memory_source, resolve_com_proxy_handle,
};
use crate::status::LateSlot;
use crate::uring_actor::{JobDestination, JobSource};

const MAX_LOGGED_REJECTIONS_PER_QUEUE: u32 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueAbiKind {
    Pc,
    ConsoleX,
}

struct RejectionLog<'a> {
    logged: &'a mut u32,
}

impl<'a> RejectionLog<'a> {
    fn new(logged: &'a mut u32) -> Self {
        Self { logged }
    }

    fn record_slot(&mut self, emit: impl FnOnce()) {
        if *self.logged < MAX_LOGGED_REJECTIONS_PER_QUEUE {
            emit();
            *self.logged += 1;
            if *self.logged == MAX_LOGGED_REJECTIONS_PER_QUEUE {
                eprintln!(
                    "uvr-hle-xcrdapi: suppressing further EnqueueRequest rejection logs on this queue"
                );
            }
        }
    }

    fn log(&mut self, detail: Arguments<'_>) {
        self.record_slot(|| eprintln!("uvr-hle-xcrdapi: {detail}"));
    }

    fn log_xcrd(&mut self, err: &XcrdError) {
        self.record_slot(|| log_xcrd_error(err));
    }
}

fn resolve_file_source(
    file_proxy_ptr: u64,
    offset: u64,
    size_u32: u32,
    files: &HashMap<u64, Option<OpenedFile>>,
    log: &mut RejectionLog<'_>,
) -> Result<JobSource, u64> {
    let Some(file_handle) = resolve_com_proxy_handle(file_proxy_ptr, ComInterfaceId::DStorageFile)
    else {
        log.log(format_args!(
            "EnqueueRequest rejected: invalid file proxy 0x{file_proxy_ptr:x}"
        ));
        return Err(HRESULT_E_INVALIDARG);
    };
    let Some(Some(opened)) = files.get(&file_handle) else {
        log.log(format_args!(
            "EnqueueRequest rejected: unknown or closed file handle 0x{file_handle:x}"
        ));
        return Err(HRESULT_E_INVALIDARG);
    };
    let (file, path, rel_path) = (
        Arc::clone(&opened.file),
        Arc::clone(&opened.path),
        opened.rel_path.clone(),
    );
    let Ok(len) = usize::try_from(size_u32) else {
        log.log(format_args!(
            "EnqueueRequest rejected: file source size {size_u32} exceeds addressable length"
        ));
        return Err(HRESULT_E_INVALIDARG);
    };
    Ok(JobSource::File {
        file,
        path,
        rel_path,
        offset,
        len,
    })
}

fn resolve_pc_source(
    req: &DStorageRequest,
    files: &HashMap<u64, Option<OpenedFile>>,
    log: &mut RejectionLog<'_>,
) -> Result<(JobSource, u32), u64> {
    match req.source_type() {
        DSTORAGE_SOURCE_FILE => Ok((
            resolve_file_source(
                req.source_file_or_ptr,
                req.source_offset_or_size,
                req.source_size,
                files,
                log,
            )?,
            req.source_size,
        )),
        DSTORAGE_SOURCE_MEMORY => {
            let source_len = req.memory_source_size();
            let Ok(len) = usize::try_from(source_len) else {
                log.log(format_args!(
                    "EnqueueRequest rejected: memory source size {source_len} exceeds addressable length"
                ));
                return Err(HRESULT_E_INVALIDARG);
            };
            let bytes = read_memory_source(req.source_file_or_ptr, len).map_err(|err| {
                log.log(format_args!(
                    "EnqueueRequest rejected: pc memory source read failed ptr=0x{:x} len={len}: {err}",
                    req.source_file_or_ptr
                ));
                err.to_hresult()
            })?;
            Ok((JobSource::Memory { bytes }, source_len))
        }
        other => {
            log.log(format_args!(
                "EnqueueRequest rejected: unsupported pc source_type={other}"
            ));
            Err(HRESULT_E_INVALIDARG)
        }
    }
}

fn build_pc_staged_request(
    expected_source_type: u64,
    next_seq: u64,
    req_ptr: u64,
    files: &HashMap<u64, Option<OpenedFile>>,
    log: &mut RejectionLog<'_>,
) -> Result<StagedRequest, u64> {
    // SAFETY: Caller passes a `const DSTORAGE_REQUEST *` pointer valid for the duration of `EnqueueRequest`.
    let req = unsafe { read_aligned::<DStorageRequest>(req_ptr) }.map_err(|err| {
        log.log(format_args!(
            "EnqueueRequest rejected: invalid pc request pointer 0x{req_ptr:x}: {err}"
        ));
        HRESULT_E_INVALIDARG
    })?;
    if u64::from(req.source_type()) != expected_source_type {
        log.log(format_args!(
            "EnqueueRequest rejected: pc source_type mismatch req={} queue={expected_source_type}",
            req.source_type()
        ));
        return Err(HRESULT_E_INVALIDARG);
    }
    let Some(codec) = decode_compression_format(req.compression_format()) else {
        log.log(format_args!(
            "EnqueueRequest rejected: unsupported pc compression_format={}",
            req.compression_format()
        ));
        return Err(HRESULT_E_INVALIDARG);
    };
    let (source, source_len_u32) = resolve_pc_source(&req, files, log)?;
    let uncompressed_u32 = if matches!(codec, DecompressionCodec::None) {
        if req.uncompressed_size != 0 && req.uncompressed_size != source_len_u32 {
            log.log(format_args!(
                "EnqueueRequest rejected: pc uncompressed_size={} mismatches source_size={source_len_u32}",
                req.uncompressed_size
            ));
            return Err(HRESULT_E_INVALIDARG);
        }
        source_len_u32
    } else if req.uncompressed_size != 0 {
        req.uncompressed_size
    } else {
        req.dest_size
    };
    let Ok(uncompressed_len) = usize::try_from(uncompressed_u32) else {
        log.log(format_args!(
            "EnqueueRequest rejected: pc uncompressed_size {uncompressed_u32} exceeds addressable length"
        ));
        return Err(HRESULT_E_INVALIDARG);
    };
    if req.destination_type() != DSTORAGE_DEST_MEMORY
        || req.dest_size < uncompressed_u32
        || (uncompressed_len > 0 && req.dest_buffer == 0)
    {
        log.log(format_args!(
            "EnqueueRequest rejected: invalid pc destination type={} dst=0x{:x} dst_size={} required={uncompressed_u32}",
            req.destination_type(),
            req.dest_buffer,
            req.dest_size
        ));
        return Err(HRESULT_E_INVALIDARG);
    }
    Ok(StagedRequest {
        seq: next_seq,
        source,
        uncompressed_len,
        codec,
        destination: JobDestination::VirtualAddress(req.dest_buffer),
        cancellation_tag: req.cancellation_tag,
        cancelled: Arc::new(AtomicBool::new(false)),
    })
}

fn build_staged_request(
    queue: &mut QueueState,
    req_ptr: u64,
    files: &HashMap<u64, Option<OpenedFile>>,
    page_store: &LateSlot<dyn PhysicalPageStore>,
) -> Result<StagedRequest, u64> {
    let expected_source_type = queue.desc.source_type;
    let next_seq = queue.enqueued_seq.saturating_add(1);
    let mut log = RejectionLog::new(&mut queue.logged_rejections);
    match queue.abi {
        QueueAbiKind::Pc => {
            build_pc_staged_request(expected_source_type, next_seq, req_ptr, files, &mut log)
        }
        QueueAbiKind::ConsoleX => console_x::build_console_x_staged_request(
            expected_source_type,
            next_seq,
            req_ptr,
            files,
            page_store,
            &mut log,
        ),
    }
}

fn record_staged_failure(queue: &mut QueueState, hr: u64) -> bool {
    if queue.closed {
        queue
            .errors
            .record_failure(hr, DSTORAGE_COMMAND_TYPE_REQUEST);
        return false;
    }
    if queue.staged_failures.try_reserve(1).is_err() {
        RejectionLog::new(&mut queue.logged_rejections).log(format_args!(
            "EnqueueRequest rejected: staged failure reservation failed hr=0x{hr:x}"
        ));
        queue
            .errors
            .record_failure(HRESULT_E_OUTOFMEMORY, DSTORAGE_COMMAND_TYPE_REQUEST);
        return false;
    }
    let seq = queue.enqueued_seq.saturating_add(1);
    queue.enqueued_seq = seq;
    queue
        .errors
        .record_failure(hr, DSTORAGE_COMMAND_TYPE_REQUEST);
    queue
        .staged_failures
        .push(StagedFailure { seq, hresult: hr });
    queue.auto_submit
        || queue
            .staged
            .len()
            .saturating_add(queue.staged_failures.len())
            >= usize::from(queue.desc.capacity)
}

pub fn stage_request(
    queue: &mut QueueState,
    req_ptr: u64,
    files: &HashMap<u64, Option<OpenedFile>>,
    page_store: &LateSlot<dyn PhysicalPageStore>,
) -> bool {
    if queue.closed {
        RejectionLog::new(&mut queue.logged_rejections)
            .log(format_args!("EnqueueRequest rejected on closed queue"));
        queue
            .errors
            .record_failure(HRESULT_E_INVALIDARG, DSTORAGE_COMMAND_TYPE_REQUEST);
        return false;
    }
    let staged = match build_staged_request(queue, req_ptr, files, page_store) {
        Ok(req) => req,
        Err(hr) => return record_staged_failure(queue, hr),
    };
    if queue.staged.try_reserve(1).is_err() {
        RejectionLog::new(&mut queue.logged_rejections).log(format_args!(
            "EnqueueRequest rejected: staged request allocation failed"
        ));
        return record_staged_failure(queue, HRESULT_E_OUTOFMEMORY);
    }
    queue.enqueued_seq = staged.seq;
    queue.staged.push(staged);
    queue.auto_submit
        || queue
            .staged
            .len()
            .saturating_add(queue.staged_failures.len())
            >= usize::from(queue.desc.capacity)
}
