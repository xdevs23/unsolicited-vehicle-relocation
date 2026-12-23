// SPDX-License-Identifier: MIT

#[path = "raw_uma_heap_pool.rs"]
mod pool;

use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GfxError, GpuFeatureFlags, GraphicsDevice,
    MemoryRole,
};
use uvr_runtime_core::{SubmitStage, SubmitSubStage};

pub(crate) use pool::{
    BoundSpanCap, RawUmaHeapBufferPool, RawUmaHeapSpan, align_slice_to_pages,
    plan_raw_uma_heap_spans, raw_uma_span_limits,
};

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::error::D3D12XError;
use crate::raw_uma_bindings::plan_bound_slice_page_ranges;
use crate::resource_heap_sync::collect_resource_heap_handles;
use crate::state::{CbvSrvUavDescriptor, D3D12XInner, ObjectTables, RecordedCmdOp, evict_map_key};
use crate::uma_image_chunks::uma_image_chunk_budget_bytes;
use crate::uma_readability::{LiveUmaReadabilityMap, probe_live_uma_ranges};
use crate::uma_upload_pipeline::is_pressure_elevated;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UncoveredHeapStaging {
    Collect,
    Skip,
}

fn is_stageable_raw_uma_slice(gpu_va: u64, size: u64, max_buffer_size: u64) -> bool {
    gpu_va >= BUFFER_SYNC_PAGE_SIZE
        && size > 0
        && size <= max_buffer_size
        && gpu_va.checked_add(size).is_some()
        && usize::try_from(size).is_ok()
}

fn is_page_span_eligible_raw_uma_slice(gpu_va: u64, size: u64, max_buffer_size: u64) -> bool {
    align_slice_to_pages(gpu_va, size).is_some_and(|(page_start, page_end)| {
        let span_bytes = page_end - page_start;
        span_bytes <= max_buffer_size && usize::try_from(span_bytes).is_ok()
    })
}

pub(crate) fn collect_uncovered_resource_heap_raw_uma_slices(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    max_buffer_size: u64,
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
                    && is_stageable_raw_uma_slice(gpu_va, size, max_buffer_size)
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
    pub(crate) bound_slices: Vec<(u64, u64)>,
    pub(crate) existing_intervals: Vec<(u64, u64)>,
    pub(crate) bound_only_bytes: u64,
    pub(crate) has_staging_only_slices: bool,
}

pub(crate) struct RawUmaHeapSpanCommit {
    pub(crate) spans: Vec<(RawUmaHeapSpan, bool)>,
    pub(crate) evict_bound_cap: Option<BoundSpanCap>,
}

pub(crate) fn prepare_raw_uma_heap_spans_on_tables(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    mut bound_slices: Vec<(u64, u64)>,
) -> Option<RawUmaHeapSpanPrep> {
    let dev = tables.devices.get(&dev_handle)?;
    let gpu_device = dev.gpu_device.as_ref().map(Arc::clone)?;
    let caps = gpu_device.capabilities();
    let (_, max_buffer_size) = raw_uma_span_limits(caps);
    let mut stageable_slices = BTreeSet::new();
    if caps
        .features
        .contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING)
        && caps.max_resource_heap_descriptors() > 0
    {
        collect_uncovered_resource_heap_raw_uma_slices(
            tables,
            dev_handle,
            recorded_ops,
            max_buffer_size,
            &mut stageable_slices,
        );
    }
    bound_slices.retain(|&(gpu_va, size)| {
        is_page_span_eligible_raw_uma_slice(gpu_va, size, max_buffer_size)
            && dev.raw_uma_heap_buffers.resolve(gpu_va, size).is_none()
    });
    let mut uncovered_slices = BTreeSet::new();
    let mut has_staging_only_slices = false;
    for (gpu_va, size) in stageable_slices {
        if is_page_span_eligible_raw_uma_slice(gpu_va, size, max_buffer_size) {
            uncovered_slices.extend([(gpu_va, size)]);
        } else {
            has_staging_only_slices = true;
        }
    }
    if uncovered_slices.is_empty() && bound_slices.is_empty() {
        return None;
    }
    let existing_intervals = dev.raw_uma_heap_buffers.existing_intervals();
    let bound_only_bytes = dev.raw_uma_heap_buffers.bound_only_bytes();
    Some(RawUmaHeapSpanPrep {
        gpu_device,
        uncovered_slices,
        bound_slices,
        existing_intervals,
        bound_only_bytes,
        has_staging_only_slices,
    })
}

pub(crate) fn commit_raw_uma_heap_spans_on_tables(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commit: RawUmaHeapSpanCommit,
) -> Vec<BufferHandle> {
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return commit
            .spans
            .into_iter()
            .map(|(span, _)| span.buffer)
            .collect();
    };
    let mut redundant = Vec::new();
    let mut newly_inserted = RawUmaHeapBufferPool::default();
    for (span, in_resource_heap) in commit.spans {
        if dev
            .raw_uma_heap_buffers
            .try_insert_with_kind(span, in_resource_heap)
        {
            dev.buffer_refcounts.extend([(span.buffer, 1)]);
            let inserted = newly_inserted.try_insert_with_kind(span, in_resource_heap);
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
                let covered = match heap.decoded_guest_slots.get(&slot_idx) {
                    Some(&CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. })
                        if newly_inserted.resolve(gpu_va, size).is_some() =>
                    {
                        let upgraded = dev
                            .raw_uma_heap_buffers
                            .mark_in_resource_heap(gpu_va, size)
                            .is_some();
                        debug_assert!(upgraded);
                        true
                    }
                    _ => false,
                };
                if covered {
                    newly_covered.push(slot_idx);
                }
                !covered
            });
            heap.dirty_resource_slots.extend(newly_covered);
        }
    }
    if let Some(cap) = commit.evict_bound_cap {
        let evicted = dev.raw_uma_heap_buffers.evict_lru_bound_only(cap);
        for &buf in &evicted {
            evict_map_key(&mut dev.buffer_refcounts, &buf);
            evict_map_key(&mut dev.buffer_sync, &buf);
        }
        redundant.extend(evicted);
    }
    redundant
}

fn bound_span_cap(gpu_device: &dyn GraphicsDevice) -> BoundSpanCap {
    let snapshot = gpu_device.refresh_memory_budgets().ok();
    if snapshot.as_ref().is_some_and(is_pressure_elevated) {
        return BoundSpanCap::KeepCurrentSubmit;
    }
    let caps = gpu_device.capabilities();
    let live_budgets = snapshot.and_then(|snapshot| snapshot.budgets);
    let vram_bytes = caps
        .memory_heaps
        .iter()
        .filter(|heap| heap.device_local)
        .map(|heap| {
            live_budgets
                .iter()
                .flatten()
                .find(|budget| budget.heap_index == heap.heap_index)
                .map_or(heap.size_bytes, |budget| budget.budget_bytes)
        })
        .max()
        .unwrap_or(0);
    let soft_cap_bytes = uma_image_chunk_budget_bytes(caps);
    BoundSpanCap::KeepRecentFrames {
        soft_cap_bytes,
        vram_share_bytes: (vram_bytes / 2).max(soft_cap_bytes),
    }
}

pub(crate) fn destroy_raw_uma_heap_buffer(gpu_device: &dyn GraphicsDevice, buffer: BufferHandle) {
    if let Err(err) = gpu_device.destroy_buffer(buffer) {
        eprintln!("uvr-hle-d3d12x: destroy raw UMA heap buffer failed: {err}");
    }
}

fn filter_and_probe_page_ranges(
    uncovered_slices: &BTreeSet<(u64, u64)>,
    max_buffer_size: u64,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<Vec<(u64, u64)>, D3D12XError> {
    let mut page_ranges: Vec<(u64, u64)> = uncovered_slices
        .iter()
        .filter_map(|&(gpu_va, size)| {
            let (page_start, page_end) =
                (size <= max_buffer_size).then(|| align_slice_to_pages(gpu_va, size))??;
            let span_bytes = page_end - page_start;
            (span_bytes <= max_buffer_size && usize::try_from(span_bytes).is_ok())
                .then_some((page_start, page_end))
        })
        .collect();
    if page_ranges.is_empty() {
        return Ok(Vec::new());
    }
    page_ranges.sort_unstable();
    page_ranges.dedup();
    let flags = probe_live_uma_ranges(&page_ranges, readability, |&(page_start, page_end)| {
        (
            page_start,
            usize::try_from(page_end - page_start).unwrap_or(0),
        )
    })?;
    Ok(page_ranges
        .into_iter()
        .zip(flags)
        .filter_map(|(range, is_readable)| is_readable.then_some(range))
        .collect())
}

fn create_planned_span_buffers(
    gpu_dev: &dyn GraphicsDevice,
    planned: &[(u64, u64, bool)],
) -> Result<(Vec<(RawUmaHeapSpan, bool)>, bool), D3D12XError> {
    if planned.is_empty() {
        return Ok((Vec::new(), false));
    }
    let mut usage = BufferUsageFlags::STORAGE
        | BufferUsageFlags::UNIFORM
        | BufferUsageFlags::VERTEX
        | BufferUsageFlags::INDEX
        | BufferUsageFlags::TRANSFER_SRC
        | BufferUsageFlags::TRANSFER_DST;
    if gpu_dev
        .capabilities()
        .features
        .contains(GpuFeatureFlags::BUFFER_DEVICE_ADDRESS)
    {
        usage |= BufferUsageFlags::DEVICE_ADDRESS;
    }
    let mut valid_planned = Vec::with_capacity(planned.len());
    let mut descs = Vec::with_capacity(planned.len());
    let mut any_failed = false;
    for &(base_va, byte_size, in_resource_heap) in planned {
        if let Some(size) = NonZeroU64::new(byte_size) {
            valid_planned.push((base_va, byte_size, in_resource_heap));
            descs.push(BufferDesc {
                size,
                usage,
                role: MemoryRole::Dynamic,
            });
        } else {
            any_failed = true;
        }
    }
    if descs.is_empty() {
        return Ok((Vec::new(), any_failed));
    }
    let results = match gpu_dev.create_buffers(&descs) {
        Ok(results) => results,
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: raw UMA heap span batch creation failed ({err})");
            return Ok((Vec::new(), true));
        }
    };
    if results.len() != descs.len() {
        for bh in results.into_iter().flatten() {
            destroy_raw_uma_heap_buffer(gpu_dev, bh);
        }
        return Err(D3D12XError::from(GfxError::AllocatorStateCorrupted));
    }
    let mut created = Vec::with_capacity(results.len());
    for ((base_va, byte_size, in_resource_heap), res) in valid_planned.into_iter().zip(results) {
        match res {
            Ok(buffer) => created.push((
                RawUmaHeapSpan {
                    base_va,
                    byte_size,
                    buffer,
                },
                in_resource_heap,
            )),
            Err(err) => {
                any_failed = true;
                eprintln!(
                    "uvr-hle-d3d12x: raw UMA heap span creation failed for va=0x{base_va:x} size={byte_size} ({err})"
                );
            }
        }
    }
    Ok((created, any_failed))
}

pub(crate) fn materialize_resource_heap_raw_uma_spans(
    inner: &D3D12XInner,
    dev_handle: u64,
    recorded_ops: Arc<[RecordedCmdOp]>,
    bound_slices: Vec<(u64, u64)>,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<UncoveredHeapStaging, D3D12XError> {
    let profile = readability.profile();
    let planned = profile.time_sub_stage_excluding(
        SubmitSubStage::MaterializeProbePlan,
        &[SubmitStage::ReadabilitySnapshot, SubmitStage::Probe],
        || plan_raw_uma_spans(inner, dev_handle, recorded_ops, bound_slices, readability),
    )?;
    let Some(plan) = planned else {
        return Ok(UncoveredHeapStaging::Collect);
    };
    profile
        .detail()
        .time(SubmitSubStage::MaterializeAllocBuffers, || {
            allocate_planned_raw_uma_spans(inner, dev_handle, &plan)
        })
}

struct RawUmaSpanPlan {
    gpu_device: Arc<dyn GraphicsDevice>,
    planned: Vec<(u64, u64, bool)>,
    evict_bound_cap: Option<BoundSpanCap>,
    fallback_mode: UncoveredHeapStaging,
}

fn plan_raw_uma_spans(
    inner: &D3D12XInner,
    dev_handle: u64,
    recorded_ops: Arc<[RecordedCmdOp]>,
    bound_slices: Vec<(u64, u64)>,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<Option<RawUmaSpanPlan>, D3D12XError> {
    let Some(prep) =
        inner
            .tables
            .prepare_raw_uma_heap_spans(dev_handle, recorded_ops, bound_slices)?
    else {
        return Ok(None);
    };
    let fallback_mode = if prep.has_staging_only_slices || prep.uncovered_slices.is_empty() {
        UncoveredHeapStaging::Collect
    } else {
        UncoveredHeapStaging::Skip
    };
    let (max_span_bytes, max_buffer_size) = raw_uma_span_limits(prep.gpu_device.capabilities());
    let heap_readable =
        filter_and_probe_page_ranges(&prep.uncovered_slices, max_buffer_size, readability)?;
    let mut bound_readable = if prep.bound_slices.is_empty() {
        Vec::new()
    } else {
        plan_bound_slice_page_ranges(&prep.bound_slices, max_buffer_size, readability)?
    };
    let mut evict_bound_cap = None;
    if !bound_readable.is_empty() {
        let cap = bound_span_cap(prep.gpu_device.as_ref());
        if cap == BoundSpanCap::KeepCurrentSubmit {
            bound_readable.clear();
        }
        evict_bound_cap = (!bound_readable.is_empty() || prep.bound_only_bytes > 0).then_some(cap);
    }
    let heap_planned = plan_raw_uma_heap_spans(
        heap_readable,
        &prep.existing_intervals,
        max_span_bytes,
        max_buffer_size,
    );
    let mut combined_existing = prep.existing_intervals;
    combined_existing.extend(
        heap_planned
            .iter()
            .map(|&(base, size)| (base, base.saturating_add(size))),
    );
    crate::buffer_page_sync::coalesce_page_ranges(&mut combined_existing);
    bound_readable.retain(|&(start, end)| {
        !heap_planned
            .iter()
            .any(|&(h_base, h_size)| start >= h_base && end <= h_base.saturating_add(h_size))
    });
    let bound_planned = plan_raw_uma_heap_spans(
        bound_readable,
        &combined_existing,
        max_span_bytes,
        max_buffer_size,
    );
    let mut planned = Vec::with_capacity(heap_planned.len() + bound_planned.len());
    planned.extend(heap_planned.into_iter().map(|(b, s)| (b, s, true)));
    planned.extend(bound_planned.into_iter().map(|(b, s)| (b, s, false)));
    Ok(Some(RawUmaSpanPlan {
        gpu_device: prep.gpu_device,
        planned,
        evict_bound_cap,
        fallback_mode,
    }))
}

fn allocate_planned_raw_uma_spans(
    inner: &D3D12XInner,
    dev_handle: u64,
    plan: &RawUmaSpanPlan,
) -> Result<UncoveredHeapStaging, D3D12XError> {
    let gpu_device = plan.gpu_device.as_ref();
    let (created, any_failed) = create_planned_span_buffers(gpu_device, &plan.planned)?;
    let staging_mode = if any_failed {
        UncoveredHeapStaging::Collect
    } else {
        plan.fallback_mode
    };
    if created.is_empty() && plan.evict_bound_cap.is_none() {
        return Ok(staging_mode);
    }
    let created_handles: Vec<BufferHandle> = created.iter().map(|(span, _)| span.buffer).collect();
    let redundant = match inner.tables.commit_raw_uma_heap_spans(
        dev_handle,
        RawUmaHeapSpanCommit {
            spans: created,
            evict_bound_cap: plan.evict_bound_cap,
        },
    ) {
        Ok(redundant) => redundant,
        Err(err) => {
            for buf in created_handles {
                destroy_raw_uma_heap_buffer(gpu_device, buf);
            }
            return Err(err);
        }
    };
    for buf in redundant {
        destroy_raw_uma_heap_buffer(gpu_device, buf);
    }
    Ok(staging_mode)
}
