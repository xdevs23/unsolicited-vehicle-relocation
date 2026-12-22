// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::mem::{offset_of, size_of};
use std::sync::Arc;

use uvr_actor::{AskError, ReplyReceiver};
use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::{arg_u32_at, read_unaligned};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, DxMetricKind, PageMappingBatch, PageMappingRange, PhysicalPageStore,
    RuntimeError,
};

use crate::abi::D3D12_RESOURCE_DIMENSION_BUFFER;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::state::{D3D12XInner, ObjectTables};

const PAGE_64K_BYTES: u64 = 65_536;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct D3D12PageMappingBatchRaw {
    pub destination: u64,
    pub range_count: u32,
    pub pad0: u32,
    pub ranges_ptr: u64,
}

const _: () = {
    assert!(size_of::<D3D12PageMappingBatchRaw>() == 24);
    assert!(offset_of!(D3D12PageMappingBatchRaw, destination) == 0);
    assert!(offset_of!(D3D12PageMappingBatchRaw, range_count) == 8);
    assert!(offset_of!(D3D12PageMappingBatchRaw, pad0) == 12);
    assert!(offset_of!(D3D12PageMappingBatchRaw, ranges_ptr) == 16);
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct D3D12PageMappingRangeRaw {
    pub range_type: u32,
    pub pool_page_start: u32,
    pub page_count: u32,
}

const _: () = {
    assert!(size_of::<D3D12PageMappingRangeRaw>() == 12);
    assert!(offset_of!(D3D12PageMappingRangeRaw, range_type) == 0);
    assert!(offset_of!(D3D12PageMappingRangeRaw, pool_page_start) == 4);
    assert!(offset_of!(D3D12PageMappingRangeRaw, page_count) == 8);
};

struct ParsedBatch {
    destination_va: u64,
    ranges: Vec<PageMappingRange>,
    span_end: u64,
}

fn decode_range(raw: D3D12PageMappingRangeRaw) -> Option<PageMappingRange> {
    match raw.range_type {
        0 => Some(PageMappingRange::CopyFromPool {
            pool_page_start: raw.pool_page_start,
            page_count: raw.page_count,
        }),
        1 => Some(PageMappingRange::RepeatPoolPage {
            pool_page: raw.pool_page_start,
            page_count: raw.page_count,
        }),
        2 => Some(PageMappingRange::Unmap {
            page_count: raw.page_count,
        }),
        3 => Some(PageMappingRange::LeaveUnchanged {
            page_count: raw.page_count,
        }),
        _ => None,
    }
}

fn read_batch_ranges(
    ranges_ptr: u64,
    range_count: u32,
    destination_va: u64,
) -> Result<(Vec<PageMappingRange>, u64), D3D12XError> {
    if range_count == 0 {
        return Ok((Vec::new(), destination_va));
    }
    if ranges_ptr == 0 {
        return Err(D3D12XError::InvalidArgument);
    }
    let count_usize = usize::try_from(range_count).map_err(|_| D3D12XError::OutOfMemory)?;
    let range_size = u64::try_from(size_of::<D3D12PageMappingRangeRaw>())
        .map_err(|_| D3D12XError::InvalidArgument)?;
    let mut ranges = Vec::new();
    ranges
        .try_reserve_exact(count_usize)
        .map_err(|_| D3D12XError::OutOfMemory)?;
    let mut total_pages: u64 = 0;
    for idx in 0..range_count {
        let addr = u64::from(idx)
            .checked_mul(range_size)
            .and_then(|off| ranges_ptr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: Caller passed `pRanges` containing `range_count` `D3D12PageMappingRangeRaw` entries.
        let raw_range = unsafe { read_unaligned::<D3D12PageMappingRangeRaw>(addr) }
            .map_err(|_| D3D12XError::InvalidArgument)?;
        let decoded = decode_range(raw_range).ok_or(D3D12XError::InvalidArgument)?;
        total_pages = total_pages
            .checked_add(u64::from(raw_range.page_count))
            .ok_or(D3D12XError::InvalidArgument)?;
        ranges.push(decoded);
    }
    let span_bytes = total_pages
        .checked_mul(PAGE_64K_BYTES)
        .ok_or(D3D12XError::InvalidArgument)?;
    let span_end = destination_va
        .checked_add(span_bytes)
        .ok_or(D3D12XError::InvalidArgument)?;
    Ok((ranges, span_end))
}

fn read_batches(num_batches: u32, batches_ptr: u64) -> Result<Vec<ParsedBatch>, D3D12XError> {
    let count_usize = usize::try_from(num_batches).map_err(|_| D3D12XError::OutOfMemory)?;
    let batch_size = u64::try_from(size_of::<D3D12PageMappingBatchRaw>())
        .map_err(|_| D3D12XError::InvalidArgument)?;
    let mut parsed = Vec::new();
    parsed
        .try_reserve_exact(count_usize)
        .map_err(|_| D3D12XError::OutOfMemory)?;
    for idx in 0..num_batches {
        let addr = u64::from(idx)
            .checked_mul(batch_size)
            .and_then(|off| batches_ptr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: Caller passed `pBatches` containing `num_batches` `D3D12PageMappingBatchRaw` entries.
        let raw_batch = unsafe { read_unaligned::<D3D12PageMappingBatchRaw>(addr) }
            .map_err(|_| D3D12XError::InvalidArgument)?;
        let (ranges, span_end) = read_batch_ranges(
            raw_batch.ranges_ptr,
            raw_batch.range_count,
            raw_batch.destination,
        )?;
        parsed.push(ParsedBatch {
            destination_va: raw_batch.destination,
            ranges,
            span_end,
        });
    }
    Ok(parsed)
}

fn range_overlaps_spans(base_va: u64, byte_size: u64, spans: &[(u64, u64)]) -> bool {
    if base_va == 0 || byte_size == 0 {
        return false;
    }
    let range_end = base_va.saturating_add(byte_size);
    spans
        .iter()
        .any(|&(start, end)| start < end && base_va < end && start < range_end)
}

pub(crate) fn invalidate_remapped_uma_resources_on_tables(
    tables: &mut ObjectTables,
    dev_handle: u64,
    spans: &[(u64, u64)],
) {
    let ObjectTables {
        devices, resources, ..
    } = tables;
    let Some(dev) = devices.get_mut(&dev_handle) else {
        return;
    };
    let mut invalidated_buffers: HashSet<BufferHandle> = HashSet::new();
    for res in resources.values_mut() {
        if res.device_handle != dev_handle
            || !range_overlaps_spans(res.gpu_va, res.byte_size, spans)
        {
            continue;
        }
        if res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            if let Some(gpu_buffer) = res.gpu_buffer {
                invalidated_buffers.extend([gpu_buffer]);
            }
        } else if let Some(gpu_image) = res.gpu_image {
            let sync = dev.image_sync.entry(gpu_image).or_default();
            sync.cpu_image_dirty = true;
            sync.heap_unreadable_checked = false;
            sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
            sync.last_uma_image_digest = None;
        } else {
            res.backing_flags.set_pending_cpu_image_dirty();
        }
    }
    for (entry, _) in dev.va_map.all_entries() {
        if let Some(gpu_buffer) = entry.buffer
            && range_overlaps_spans(entry.base_va, entry.size, spans)
        {
            invalidated_buffers.extend([gpu_buffer]);
        }
    }
    for span in dev.raw_uma_heap_buffers.spans() {
        if range_overlaps_spans(span.base_va, span.byte_size, spans) {
            invalidated_buffers.extend([span.buffer]);
        }
    }
    for gpu_buffer in invalidated_buffers {
        let sync = dev.buffer_sync.entry(gpu_buffer).or_default();
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
        if !sync.armed_runs.is_empty() {
            sync.armed_runs = Arc::default();
        }
        if !sync.page_digests.is_empty() {
            sync.page_digests = Arc::default();
        }
    }
}

struct PreparedPageMappingCopy {
    handle: u64,
    dev_handle: u64,
    num_batches: u32,
    pool_va: u64,
    pool_pages: u32,
    parsed: Vec<ParsedBatch>,
    spans: Vec<(u64, u64)>,
    store: Arc<dyn PhysicalPageStore>,
    write_seq: u64,
    write_wait: Option<ReplyReceiver<()>>,
}

impl PreparedPageMappingCopy {
    fn finish(self, inner: &D3D12XInner) -> ComCallOutcome {
        if let Some(notify) = self.write_wait
            && let Err(err) = notify.recv()
            && !matches!(err, AskError::ActorStopped)
        {
            eprintln!(
                "uvr-hle-d3d12x: failed waiting for WriteValue seq {}: {err}",
                self.write_seq
            );
        }
        let mut typed_batches = Vec::new();
        if typed_batches.try_reserve_exact(self.parsed.len()).is_err() {
            return com_err(&D3D12XError::OutOfMemory);
        }
        for batch in &self.parsed {
            typed_batches.push(PageMappingBatch {
                destination_va: batch.destination_va,
                ranges: &batch.ranges,
            });
        }

        let copy_res = self
            .store
            .copy_page_mappings(self.pool_va, self.pool_pages, &typed_batches);
        let invalidate_res = inner
            .tables
            .invalidate_remapped_uma_resources(self.dev_handle, self.spans);
        if let Err(err) = copy_res {
            eprintln!("uvr-hle-d3d12x: CopyPageMappingsBatchX failed: {err}");
            if let Err(inv_err) = invalidate_res {
                eprintln!(
                    "uvr-hle-d3d12x: failed invalidating UMA resources after remap error: {inv_err}"
                );
            }
            if matches!(
                err,
                RuntimeError::Api {
                    status: ApiStatus::Fault,
                    ..
                }
            ) {
                return com_err(&D3D12XError::RuntimeFault);
            }
            return com_ok(HRESULT_E_INVALIDARG);
        }
        if let Err(err) = invalidate_res {
            return com_err(&err);
        }
        inner.record_dx_metric(DxMetricKind::PageMappingBatch, u64::from(self.num_batches));
        inner.record_dx_trace(
            "CopyPageMappingsBatchX",
            self.handle,
            u64::from(self.num_batches),
            self.pool_va,
            u64::from(self.pool_pages),
        );
        com_ok(HRESULT_S_OK)
    }
}

fn begin_copy_page_mappings_batch_x(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
) -> Result<PreparedPageMappingCopy, ComCallOutcome> {
    let dev_handle = inner
        .tables
        .lookup_queue_device(handle)
        .map_err(|err| com_err(&err))?;

    let num_batches = arg_u32_at(args, 0).unwrap_or(0);
    let batches_ptr = args.get(1).copied().unwrap_or(0);
    let pool_va = args.get(2).copied().unwrap_or(0);
    let pool_pages = arg_u32_at(args, 3).unwrap_or(0);

    if num_batches == 0 {
        return Err(com_ok(HRESULT_S_OK));
    }
    if batches_ptr == 0 {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }

    let parsed = match read_batches(num_batches, batches_ptr) {
        Ok(batches) => batches,
        Err(D3D12XError::InvalidArgument) => return Err(com_ok(HRESULT_E_INVALIDARG)),
        Err(err) => return Err(com_err(&err)),
    };

    let Some(store) = inner.physical_page_store() else {
        return Err(com_err(&D3D12XError::NotImplemented));
    };
    let mut spans = Vec::new();
    if spans.try_reserve_exact(parsed.len()).is_err() {
        return Err(com_err(&D3D12XError::OutOfMemory));
    }
    for batch in &parsed {
        spans.push((batch.destination_va, batch.span_end));
    }
    let write_seq = inner
        .tables
        .get_queue_write_seq(handle)
        .map_err(|err| com_err(&err))?;
    let write_wait = inner.register_write_seq_wait(write_seq);
    Ok(PreparedPageMappingCopy {
        handle,
        dev_handle,
        num_batches,
        pool_va,
        pool_pages,
        parsed,
        spans,
        store,
        write_seq,
        write_wait,
    })
}

pub(crate) fn queue_copy_page_mappings_batch_x(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    match begin_copy_page_mappings_batch_x(inner, handle, args) {
        Ok(prepared) => prepared.finish(inner),
        Err(outcome) => outcome,
    }
}

#[cfg(test)]
#[path = "tests_page_mapping_invalidation.rs"]
mod invalidation_tests;
#[cfg(test)]
#[path = "tests_page_mapping_ordering.rs"]
mod ordering_tests;
