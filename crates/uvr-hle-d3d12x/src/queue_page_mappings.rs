// SPDX-License-Identifier: MIT

#[path = "queue_page_mappings_invalidate.rs"]
mod invalidate;

use std::mem::{offset_of, size_of};
use std::sync::Arc;

use uvr_actor::{AskError, ReplyReceiver};
use uvr_guest_mem::{arg_u32_at, read_unaligned};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, DxMetricKind, PageMappingBatch, PageMappingRange, PhysicalPageStore,
    RuntimeError,
};

pub(crate) use self::invalidate::{
    EvictedRawUmaBuffers, PageMappingEvent, RemappedVaSpans,
    invalidate_remapped_uma_resources_on_tables,
};
use crate::buffer_dirty_track::UmaDirtyTracker;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::queue_op::{QueueOp, submit_queue_op};
use crate::raw_uma_heap_buffers::destroy_raw_uma_heap_buffer;
use crate::state::D3D12XInner;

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
    events: Vec<PageMappingEvent>,
}

fn push_adjacent_event(events: &mut Vec<PageMappingEvent>, next: PageMappingEvent) {
    match (events.last_mut(), next) {
        (Some(PageMappingEvent::Mapped(_, prev_end)), PageMappingEvent::Mapped(start, end))
        | (Some(PageMappingEvent::Unmapped(_, prev_end)), PageMappingEvent::Unmapped(start, end))
            if *prev_end == start =>
        {
            *prev_end = end;
        }
        _ => events.push(next),
    }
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
) -> Result<ParsedBatch, D3D12XError> {
    if range_count == 0 {
        return Ok(ParsedBatch {
            destination_va,
            ranges: Vec::new(),
            events: Vec::new(),
        });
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
    let mut events: Vec<PageMappingEvent> = Vec::new();
    let mut cursor_va = destination_va;
    for idx in 0..range_count {
        let addr = u64::from(idx)
            .checked_mul(range_size)
            .and_then(|off| ranges_ptr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: Caller passed `pRanges` containing `range_count` `D3D12PageMappingRangeRaw` entries.
        let raw_range = unsafe { read_unaligned::<D3D12PageMappingRangeRaw>(addr) }
            .map_err(|_| D3D12XError::InvalidArgument)?;
        let decoded = decode_range(raw_range).ok_or(D3D12XError::InvalidArgument)?;
        let range_bytes = u64::from(raw_range.page_count)
            .checked_mul(PAGE_64K_BYTES)
            .ok_or(D3D12XError::InvalidArgument)?;
        let next_va = cursor_va
            .checked_add(range_bytes)
            .ok_or(D3D12XError::InvalidArgument)?;
        if raw_range.page_count > 0 {
            match decoded {
                PageMappingRange::CopyFromPool { .. } | PageMappingRange::RepeatPoolPage { .. } => {
                    push_adjacent_event(&mut events, PageMappingEvent::Mapped(cursor_va, next_va));
                }
                PageMappingRange::Unmap { .. } => {
                    push_adjacent_event(
                        &mut events,
                        PageMappingEvent::Unmapped(cursor_va, next_va),
                    );
                }
                PageMappingRange::LeaveUnchanged { .. } => {}
            }
        }
        cursor_va = next_va;
        ranges.push(decoded);
    }
    Ok(ParsedBatch {
        destination_va,
        ranges,
        events,
    })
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
        parsed.push(read_batch_ranges(
            raw_batch.ranges_ptr,
            raw_batch.range_count,
            raw_batch.destination,
        )?);
    }
    Ok(parsed)
}

pub(crate) struct PageMappingCopy {
    handle: u64,
    dev_handle: u64,
    dirty_tracker: Option<Arc<UmaDirtyTracker>>,
    num_batches: u32,
    pool_va: u64,
    pool_pages: u32,
    parsed: Vec<ParsedBatch>,
    spans: RemappedVaSpans,
    store: Arc<dyn PhysicalPageStore>,
}

struct QueueWriteWait {
    seq: u64,
    landed: Option<ReplyReceiver<()>>,
}

impl QueueWriteWait {
    fn register(inner: &D3D12XInner, queue: u64) -> Result<Self, D3D12XError> {
        let seq = inner.tables.get_queue_write_seq(queue)?;
        Ok(Self {
            seq,
            landed: inner.register_write_seq_wait(seq),
        })
    }

    fn wait(self) {
        if let Some(landed) = self.landed
            && let Err(err) = landed.recv()
            && !matches!(err, AskError::ActorStopped)
        {
            eprintln!(
                "uvr-hle-d3d12x: failed waiting for WriteValue seq {}: {err}",
                self.seq
            );
        }
    }
}

impl PageMappingCopy {
    pub(crate) fn run(self, inner: &D3D12XInner) -> ComCallOutcome {
        match QueueWriteWait::register(inner, self.handle) {
            Ok(writes) => self.finish(inner, writes),
            Err(err) => com_err(&err),
        }
    }

    fn finish(self, inner: &D3D12XInner, writes: QueueWriteWait) -> ComCallOutcome {
        writes.wait();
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
        let spans = match &copy_res {
            Ok(remapped) => self.spans.overlapping(remapped),
            Err(_) => self.spans,
        };
        let invalidate_res = if spans.is_empty() {
            Ok(None)
        } else {
            if let Some(dirty_tracker) = &self.dirty_tracker {
                let all_spans = spans.combined_coalesced();
                dirty_tracker.record_and_rearm_remapped_va_ranges(&all_spans);
            }
            inner
                .tables
                .invalidate_remapped_uma_resources(self.dev_handle, spans)
        };
        if let Ok(Some((gpu_dev, evicted))) = &invalidate_res {
            for &buf in evicted {
                destroy_raw_uma_heap_buffer(gpu_dev.as_ref(), buf);
            }
        }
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

fn parse_copy_page_mappings_batch_x(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
) -> Result<PageMappingCopy, ComCallOutcome> {
    let (dev_handle, dirty_tracker) = inner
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
    let event_cap: usize = parsed.iter().map(|b| b.events.len()).sum();
    let mut events = Vec::new();
    if events.try_reserve_exact(event_cap).is_err() {
        return Err(com_err(&D3D12XError::OutOfMemory));
    }
    for batch in &parsed {
        for &event in &batch.events {
            push_adjacent_event(&mut events, event);
        }
    }
    let spans = RemappedVaSpans { events };
    Ok(PageMappingCopy {
        handle,
        dev_handle,
        dirty_tracker,
        num_batches,
        pool_va,
        pool_pages,
        parsed,
        spans,
        store,
    })
}

pub(crate) fn queue_copy_page_mappings_batch_x(
    inner: &Arc<D3D12XInner>,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    match parse_copy_page_mappings_batch_x(inner, handle, args) {
        Ok(copy) => submit_queue_op(inner, handle, QueueOp::CopyPageMappings(Box::new(copy))),
        Err(outcome) => outcome,
    }
}

#[cfg(test)]
#[path = "tests_page_mapping_invalidation.rs"]
mod invalidation_tests;
#[cfg(test)]
#[path = "tests_page_mapping_ordering.rs"]
mod ordering_tests;
