// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GfxError, GpuCapabilities, GpuFeatureFlags,
    GraphicsDevice, MemoryRole,
};

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel, worker_count};
use crate::resource_heap_sync::collect_resource_heap_handles;
use crate::state::{CbvSrvUavDescriptor, D3D12XInner, ObjectTables, RecordedCmdOp};
use crate::uma_image_chunks::uma_image_chunk_budget_bytes;
use crate::uma_read::{LiveUmaReadabilityMap, probe_live_uma_range};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawUmaHeapSpan {
    pub base_va: u64,
    pub byte_size: u64,
    pub buffer: BufferHandle,
}

#[derive(Default)]
pub(crate) struct RawUmaHeapBufferPool {
    spans: BTreeMap<u64, RawUmaHeapSpan>,
    extra_spans: Vec<RawUmaHeapSpan>,
}

impl RawUmaHeapBufferPool {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.spans.is_empty() && self.extra_spans.is_empty()
    }

    #[must_use]
    pub(crate) fn resolve(&self, gpu_va: u64, size: u64) -> Option<(BufferHandle, u64)> {
        if gpu_va == 0 || size == 0 {
            return None;
        }
        let end = gpu_va.checked_add(size)?;
        if let Some((_, span)) = self.spans.range(..=gpu_va).next_back()
            && let Some(span_end) = span.base_va.checked_add(span.byte_size)
            && gpu_va >= span.base_va
            && end <= span_end
        {
            return Some((span.buffer, gpu_va - span.base_va));
        }
        for span in &self.extra_spans {
            if gpu_va >= span.base_va
                && span
                    .base_va
                    .checked_add(span.byte_size)
                    .is_some_and(|span_end| end <= span_end)
            {
                return Some((span.buffer, gpu_va - span.base_va));
            }
        }
        None
    }

    #[must_use]
    pub(crate) fn overlaps_any(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        self.spans
            .range(..end)
            .next_back()
            .is_some_and(|(_, span)| span.base_va.saturating_add(span.byte_size) > start)
    }

    pub(crate) fn try_insert(&mut self, span: RawUmaHeapSpan) -> bool {
        if span.base_va == 0
            || !span.base_va.is_multiple_of(BUFFER_SYNC_PAGE_SIZE)
            || span.byte_size == 0
        {
            return false;
        }
        let Some(end) = span.base_va.checked_add(span.byte_size) else {
            return false;
        };
        if !self.overlaps_any(span.base_va, end) {
            self.spans.extend([(span.base_va, span)]);
            return true;
        }
        if self.resolve(span.base_va, span.byte_size).is_some() {
            return false;
        }
        self.extra_spans.push(span);
        true
    }

    pub(crate) fn spans(&self) -> impl Iterator<Item = &RawUmaHeapSpan> {
        self.spans.values().chain(self.extra_spans.iter())
    }

    #[must_use]
    pub(crate) fn existing_intervals(&self) -> Vec<(u64, u64)> {
        self.spans
            .values()
            .map(|s| (s.base_va, s.base_va.saturating_add(s.byte_size)))
            .collect()
    }

    pub(crate) fn take_all_buffers(&mut self) -> Vec<BufferHandle> {
        std::mem::take(&mut self.spans)
            .into_values()
            .chain(std::mem::take(&mut self.extra_spans))
            .map(|span| span.buffer)
            .collect()
    }
}

#[must_use]
pub(crate) fn intervals_overlap_any(existing: &[(u64, u64)], start: u64, end: u64) -> bool {
    if start >= end {
        return false;
    }
    let idx = existing.partition_point(|&(base, _)| base < end);
    idx > 0 && existing[idx - 1].1 > start
}

#[must_use]
pub(crate) fn align_slice_to_pages(gpu_va: u64, size: u64) -> Option<(u64, u64)> {
    if gpu_va == 0 || size == 0 {
        return None;
    }
    let page_mask = BUFFER_SYNC_PAGE_SIZE - 1;
    let page_start = gpu_va & !page_mask;
    if page_start == 0 {
        return None;
    }
    let raw_end = gpu_va.checked_add(size)?;
    let page_end = raw_end.checked_next_multiple_of(BUFFER_SYNC_PAGE_SIZE)?;
    (page_end > page_start).then_some((page_start, page_end))
}

#[must_use]
pub(crate) fn raw_uma_span_limits(caps: &GpuCapabilities) -> (u64, u64) {
    let max_alloc = caps.limits.max_memory_allocation_size;
    let max_buf = caps
        .limits
        .max_buffer_size
        .unwrap_or(max_alloc)
        .min(max_alloc);
    let max_storage = u64::from(caps.limits.max_storage_buffer_range);
    let raw_budget = uma_image_chunk_budget_bytes(caps)
        .min(max_storage)
        .min(max_buf);
    let aligned_budget = (raw_budget & !(BUFFER_SYNC_PAGE_SIZE - 1)).max(BUFFER_SYNC_PAGE_SIZE);
    (aligned_budget.min(max_buf), max_buf)
}

#[must_use]
pub(crate) fn coalesce_page_spans(
    readable_page_ranges: &mut [(u64, u64)],
    existing: &[(u64, u64)],
    max_span_bytes: u64,
    max_buffer_size: u64,
) -> Vec<(u64, u64)> {
    if readable_page_ranges.is_empty() {
        return Vec::new();
    }
    readable_page_ranges.sort_unstable();
    let mut planned: Vec<(u64, u64)> = Vec::new();
    let mut cur: Option<(u64, u64)> = None;
    for &(page_start, page_end) in readable_page_ranges.iter() {
        if page_end <= page_start || intervals_overlap_any(existing, page_start, page_end) {
            continue;
        }
        match cur {
            None => {
                cur = Some((page_start, page_end));
            }
            Some((cur_start, cur_end)) => {
                if page_end <= cur_end {
                    continue;
                }
                if page_start <= cur_end {
                    let new_end = cur_end.max(page_end);
                    let limit = if page_start == cur_end {
                        max_span_bytes
                    } else {
                        max_buffer_size
                    };
                    if new_end - cur_start <= limit
                        && !intervals_overlap_any(existing, cur_start, new_end)
                    {
                        cur = Some((cur_start, new_end));
                    } else if page_start == cur_end {
                        planned.push((cur_start, cur_end - cur_start));
                        cur = Some((page_start, page_end));
                    }
                } else {
                    planned.push((cur_start, cur_end - cur_start));
                    cur = Some((page_start, page_end));
                }
            }
        }
    }
    if let Some((cur_start, cur_end)) = cur {
        planned.push((cur_start, cur_end - cur_start));
    }
    planned
}

pub(crate) fn collect_uncovered_resource_heap_raw_uma_slices(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    out: &mut BTreeSet<(u64, u64)>,
) {
    let raw_uma_pool = tables
        .devices
        .get(&dev_handle)
        .map(|dev| &dev.raw_uma_heap_buffers);
    for heap_h in collect_resource_heap_handles(tables, dev_handle, recorded_ops) {
        if let Some(heap) = tables.descriptor_heaps.get(&heap_h) {
            for &slot_idx in &heap.uncovered_raw_uma_slots {
                if let Some(&CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. }) =
                    heap.decoded_guest_slots.get(&slot_idx)
                    && gpu_va != 0
                    && size > 0
                    && raw_uma_pool.is_none_or(|pool| pool.resolve(gpu_va, size).is_none())
                {
                    out.extend([(gpu_va, size)]);
                }
            }
        }
    }
}

pub(crate) struct RawUmaHeapSpanPrep {
    pub(crate) gpu_device: Arc<dyn GraphicsDevice>,
    pub(crate) uncovered_slices: BTreeSet<(u64, u64)>,
    pub(crate) existing_intervals: Vec<(u64, u64)>,
}

pub(crate) fn prepare_raw_uma_heap_spans_on_tables(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
) -> Option<RawUmaHeapSpanPrep> {
    let dev = tables.devices.get(&dev_handle)?;
    let gpu_device = dev.gpu_device.as_ref().map(Arc::clone)?;
    let caps = gpu_device.capabilities();
    if !caps
        .features
        .contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING)
        || caps.max_resource_heap_descriptors() == 0
    {
        return None;
    }
    let mut uncovered_slices = BTreeSet::new();
    collect_uncovered_resource_heap_raw_uma_slices(
        tables,
        dev_handle,
        recorded_ops,
        &mut uncovered_slices,
    );
    if uncovered_slices.is_empty() {
        return None;
    }
    let existing_intervals = dev.raw_uma_heap_buffers.existing_intervals();
    Some(RawUmaHeapSpanPrep {
        gpu_device,
        uncovered_slices,
        existing_intervals,
    })
}

pub(crate) fn commit_raw_uma_heap_spans_on_tables(
    tables: &mut ObjectTables,
    dev_handle: u64,
    spans: Vec<RawUmaHeapSpan>,
) -> Vec<BufferHandle> {
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return spans.into_iter().map(|span| span.buffer).collect();
    };
    let mut redundant = Vec::new();
    let mut newly_inserted = RawUmaHeapBufferPool::default();
    for span in spans {
        if dev.raw_uma_heap_buffers.try_insert(span) {
            dev.buffer_refcounts.extend([(span.buffer, 1)]);
            let inserted = newly_inserted.try_insert(span);
            debug_assert!(inserted);
        } else {
            redundant.push(span.buffer);
        }
    }
    if !newly_inserted.is_empty() {
        for heap in tables.descriptor_heaps.values_mut() {
            let shader_visible = (heap.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0;
            if heap.device_handle != dev_handle
                || heap.desc.heap_type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
                || !shader_visible
            {
                continue;
            }
            let mut newly_covered = Vec::new();
            heap.uncovered_raw_uma_slots.retain(|&slot_idx| {
                let covered = matches!(
                    heap.decoded_guest_slots.get(&slot_idx),
                    Some(&CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. })
                        if newly_inserted.resolve(gpu_va, size).is_some()
                );
                if covered {
                    newly_covered.push(slot_idx);
                }
                !covered
            });
            heap.dirty_resource_slots.extend(newly_covered);
        }
    }
    redundant
}

pub(crate) fn destroy_raw_uma_heap_buffer(gpu_device: &dyn GraphicsDevice, buffer: BufferHandle) {
    if let Err(err) = gpu_device.destroy_buffer(buffer) {
        eprintln!("uvr-hle-d3d12x: destroy raw UMA heap buffer failed: {err}");
    }
}

fn filter_and_probe_page_ranges(
    uncovered_slices: &BTreeSet<(u64, u64)>,
    max_buffer_size: u64,
    page_store: Option<&dyn uvr_runtime_core::PhysicalPageStore>,
) -> Result<Vec<(u64, u64)>, D3D12XError> {
    let mut page_ranges: Vec<(u64, u64)> = Vec::with_capacity(uncovered_slices.len());
    for &(gpu_va, size) in uncovered_slices {
        if size > max_buffer_size {
            continue;
        }
        let Some((page_start, page_end)) = align_slice_to_pages(gpu_va, size) else {
            continue;
        };
        let span_bytes = page_end - page_start;
        if span_bytes > max_buffer_size || usize::try_from(span_bytes).is_err() {
            continue;
        }
        page_ranges.push((page_start, page_end));
    }
    if page_ranges.is_empty() {
        return Ok(Vec::new());
    }
    page_ranges.sort_unstable();
    page_ranges.dedup();
    let readability = LiveUmaReadabilityMap::snapshot(page_store)?;
    let chunk_size = page_ranges.len().div_ceil(worker_count().get()).max(1);
    let chunks: Vec<&[(u64, u64)]> = page_ranges.chunks(chunk_size).collect();
    let readable_chunks = run_indexed_parallel(&chunks, |chunk| {
        let mut flags = Vec::with_capacity(chunk.len());
        for &(page_start, page_end) in *chunk {
            let len = usize::try_from(page_end - page_start).unwrap_or(0);
            flags.push(probe_live_uma_range(
                page_start,
                len,
                page_store,
                &readability,
            )?);
        }
        Ok(flags)
    })?;
    let mut readable = Vec::with_capacity(page_ranges.len());
    for (chunk, flags) in chunks.into_iter().zip(readable_chunks) {
        for (&range, is_readable) in chunk.iter().zip(flags) {
            if is_readable {
                readable.push(range);
            }
        }
    }
    Ok(readable)
}

fn create_planned_span_buffers(
    gpu_dev: &dyn GraphicsDevice,
    planned: &[(u64, u64)],
) -> Result<Vec<RawUmaHeapSpan>, D3D12XError> {
    if planned.is_empty() {
        return Ok(Vec::new());
    }
    let mut usage =
        BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_SRC | BufferUsageFlags::TRANSFER_DST;
    if gpu_dev
        .capabilities()
        .features
        .contains(GpuFeatureFlags::BUFFER_DEVICE_ADDRESS)
    {
        usage |= BufferUsageFlags::DEVICE_ADDRESS;
    }
    let mut valid_planned = Vec::with_capacity(planned.len());
    let mut descs = Vec::with_capacity(planned.len());
    for &(base_va, byte_size) in planned {
        if let Some(size) = NonZeroU64::new(byte_size) {
            valid_planned.push((base_va, byte_size));
            descs.push(BufferDesc {
                size,
                usage,
                role: MemoryRole::Dynamic,
            });
        }
    }
    let results = if descs.is_empty() {
        return Ok(Vec::new());
    } else {
        match gpu_dev.create_buffers(&descs) {
            Ok(results) => results,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: raw UMA heap span batch creation failed ({err})");
                return Ok(Vec::new());
            }
        }
    };
    if results.len() != descs.len() {
        for bh in results.into_iter().flatten() {
            destroy_raw_uma_heap_buffer(gpu_dev, bh);
        }
        return Err(D3D12XError::from(GfxError::AllocatorStateCorrupted));
    }
    let mut created = Vec::with_capacity(results.len());
    for ((base_va, byte_size), res) in valid_planned.into_iter().zip(results) {
        match res {
            Ok(buffer) => created.push(RawUmaHeapSpan {
                base_va,
                byte_size,
                buffer,
            }),
            Err(err) => eprintln!(
                "uvr-hle-d3d12x: raw UMA heap span creation failed for va=0x{base_va:x} size={byte_size} ({err})"
            ),
        }
    }
    Ok(created)
}

pub(crate) fn materialize_resource_heap_raw_uma_spans(
    inner: &D3D12XInner,
    dev_handle: u64,
    recorded_ops: Arc<[RecordedCmdOp]>,
) -> Result<(), D3D12XError> {
    let Some(prep) = inner
        .tables
        .prepare_raw_uma_heap_spans(dev_handle, recorded_ops)?
    else {
        return Ok(());
    };
    let (max_span_bytes, max_buffer_size) = raw_uma_span_limits(prep.gpu_device.capabilities());
    let page_store = inner.physical_page_store();
    let readable = filter_and_probe_page_ranges(
        &prep.uncovered_slices,
        max_buffer_size,
        page_store.as_deref(),
    )?;
    if readable.is_empty() {
        return Ok(());
    }
    let (overlapping, non_overlapping): (Vec<_>, Vec<_>) = readable
        .into_iter()
        .partition(|&(s, e)| intervals_overlap_any(&prep.existing_intervals, s, e));
    let mut non_overlapping = non_overlapping;
    let mut overlapping = overlapping;
    let mut planned = coalesce_page_spans(
        &mut non_overlapping,
        &prep.existing_intervals,
        max_span_bytes,
        max_buffer_size,
    );
    planned.extend(coalesce_page_spans(
        &mut overlapping,
        &[],
        max_span_bytes,
        max_buffer_size,
    ));
    let created = create_planned_span_buffers(prep.gpu_device.as_ref(), &planned)?;
    if created.is_empty() {
        return Ok(());
    }
    let created_handles: Vec<BufferHandle> = created.iter().map(|span| span.buffer).collect();
    let redundant = match inner.tables.commit_raw_uma_heap_spans(dev_handle, created) {
        Ok(redundant) => redundant,
        Err(err) => {
            for buf in created_handles {
                destroy_raw_uma_heap_buffer(prep.gpu_device.as_ref(), buf);
            }
            return Err(err);
        }
    };
    for buf in redundant {
        destroy_raw_uma_heap_buffer(prep.gpu_device.as_ref(), buf);
    }
    Ok(())
}
