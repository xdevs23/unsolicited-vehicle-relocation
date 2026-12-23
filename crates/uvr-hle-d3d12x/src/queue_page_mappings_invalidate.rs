// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice, ImageHandle};

use crate::abi::D3D12_RESOURCE_DIMENSION_BUFFER;
use crate::buffer_dirty_track::{overlaps_sorted, punch_out_armed_spans, update_remapped_spans};
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, coalesce_page_ranges};
use crate::state::{BufferSyncState, ObjectTables, evict_map_key};
use crate::uma_image_sync::{GPU_WRITABLE_IMAGE_FLAGS, mark_remapped_image};

#[derive(Default)]
pub(crate) struct RemappedVaSpans {
    pub mapped: Vec<(u64, u64)>,
    pub unmapped: Vec<(u64, u64)>,
}

impl RemappedVaSpans {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.mapped.is_empty() && self.unmapped.is_empty()
    }

    #[must_use]
    pub(crate) fn combined_coalesced(&self) -> Vec<(u64, u64)> {
        if self.unmapped.is_empty() {
            return self.mapped.clone();
        }
        if self.mapped.is_empty() {
            return self.unmapped.clone();
        }
        let mut all = Vec::with_capacity(self.mapped.len().saturating_add(self.unmapped.len()));
        all.extend_from_slice(&self.mapped);
        all.extend_from_slice(&self.unmapped);
        coalesce_page_ranges(&mut all);
        all
    }
}

fn overlapping_sync_page_range(
    base_va: u64,
    byte_size: u64,
    span_start: u64,
    span_end: u64,
) -> Option<(u64, u64)> {
    if base_va == 0 || byte_size == 0 || span_end <= span_start {
        return None;
    }
    let buf_end = base_va.saturating_add(byte_size);
    let ov_start = span_start.max(base_va);
    let ov_end = span_end.min(buf_end);
    if ov_end <= ov_start {
        return None;
    }
    let first_page = (ov_start - base_va) / BUFFER_SYNC_PAGE_SIZE;
    let end_page = (ov_end - base_va).div_ceil(BUFFER_SYNC_PAGE_SIZE);
    (end_page > first_page).then_some((first_page, end_page))
}

fn invalidate_buffer_sync_pages(
    sync: &mut BufferSyncState,
    page_ranges: &[(u64, u64)],
    dirty_tracker_active: bool,
) {
    if page_ranges.is_empty() {
        return;
    }
    if !sync.page_digests.is_empty() {
        let digest_len = u64::try_from(sync.page_digests.len()).unwrap_or(u64::MAX);
        let total_pages: u64 = page_ranges
            .iter()
            .fold(0u64, |acc, &(s, e)| acc.saturating_add(e.saturating_sub(s)));
        let has_any = if total_pages <= digest_len {
            page_ranges
                .iter()
                .any(|&(s, e)| (s..e).any(|page| sync.page_digests.contains_key(&page)))
        } else {
            sync.page_digests
                .keys()
                .any(|&page| overlaps_sorted(page_ranges, page, page.saturating_add(1)))
        };
        if has_any {
            let digests = Arc::make_mut(&mut sync.page_digests);
            if total_pages <= digest_len {
                for &(s, e) in page_ranges {
                    for page in s..e {
                        evict_map_key(digests, &page);
                    }
                }
            } else {
                digests
                    .retain(|&page, _| !overlaps_sorted(page_ranges, page, page.saturating_add(1)));
            }
        }
    }
    if !dirty_tracker_active
        && !sync.armed_runs.is_empty()
        && sync
            .armed_runs
            .iter()
            .any(|armed| overlaps_sorted(page_ranges, armed.start_page, armed.end_page))
    {
        punch_out_armed_spans(Arc::make_mut(&mut sync.armed_runs), page_ranges);
    }
    if let Some(next_seq) = sync.remap_seq.checked_add(1) {
        sync.remap_seq = next_seq;
        update_remapped_spans(&mut sync.remapped_runs, page_ranges, next_seq);
    } else {
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
        sync.remap_seq = 0;
        sync.remapped_runs.clear();
    }
}

#[derive(Default)]
struct OverlappingRemapTargets {
    mapped_images: Vec<u64>,
    unmapped_images: Vec<u64>,
    buffer_page_ranges: HashMap<BufferHandle, Vec<(u64, u64)>>,
}

impl OverlappingRemapTargets {
    fn record_buffer(
        &mut self,
        gpu_buffer: BufferHandle,
        base_va: u64,
        byte_size: u64,
        span_start: u64,
        span_end: u64,
    ) {
        if let Some(pages) = overlapping_sync_page_range(base_va, byte_size, span_start, span_end) {
            self.buffer_page_ranges
                .entry(gpu_buffer)
                .or_default()
                .push(pages);
        }
    }

    fn collect_spans(
        &mut self,
        dev: &crate::state::DeviceState,
        resources: &HashMap<u64, crate::state::ResourceState>,
        dev_handle: u64,
        span_list: &[(u64, u64)],
        is_unmap: bool,
    ) {
        for &(span_start, span_end) in span_list {
            if span_end <= span_start {
                continue;
            }
            dev.va_map
                .for_each_overlapping(span_start, span_end, |entry| {
                    if let Some(res) = resources.get(&entry.resource_handle) {
                        if res.device_handle != dev_handle {
                            return;
                        }
                        if res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                            if let Some(gpu_buffer) = res.gpu_buffer.or(entry.buffer) {
                                self.record_buffer(
                                    gpu_buffer,
                                    entry.base_va,
                                    entry.size,
                                    span_start,
                                    span_end,
                                );
                            }
                        } else if is_unmap {
                            self.unmapped_images.push(entry.resource_handle);
                        } else {
                            self.mapped_images.push(entry.resource_handle);
                        }
                    } else if let Some(gpu_buffer) = entry.buffer {
                        self.record_buffer(
                            gpu_buffer,
                            entry.base_va,
                            entry.size,
                            span_start,
                            span_end,
                        );
                    }
                });
            dev.raw_uma_heap_buffers
                .for_each_overlapping(span_start, span_end, |raw_span| {
                    self.record_buffer(
                        raw_span.buffer,
                        raw_span.base_va,
                        raw_span.byte_size,
                        span_start,
                        span_end,
                    );
                });
        }
    }
}

fn process_remapped_images(
    dev: &mut crate::state::DeviceState,
    resources: &mut HashMap<u64, crate::state::ResourceState>,
    mut mapped_images: Vec<u64>,
    mut unmapped_images: Vec<u64>,
) -> HashSet<ImageHandle> {
    let mut dirty_images = HashSet::new();
    if !mapped_images.is_empty() {
        mapped_images.sort_unstable();
        mapped_images.dedup();
        for &res_handle in &mapped_images {
            let Some(res) = resources.get_mut(&res_handle) else {
                continue;
            };
            if let Some(gpu_image) = res.gpu_image {
                let is_gpu_writable = (res.desc.flags & GPU_WRITABLE_IMAGE_FLAGS) != 0;
                let gpu_written = dev
                    .image_sync
                    .get(&gpu_image)
                    .is_some_and(|s| s.gpu_written);
                if !is_gpu_writable || !gpu_written {
                    dirty_images.extend([gpu_image]);
                }
            } else {
                res.backing_flags.set_pending_cpu_image_dirty();
            }
        }
    }
    if !unmapped_images.is_empty() {
        unmapped_images.sort_unstable();
        unmapped_images.dedup();
        for res_handle in unmapped_images {
            if mapped_images.binary_search(&res_handle).is_ok() {
                continue;
            }
            let Some(res) = resources.get(&res_handle) else {
                continue;
            };
            if let Some(gpu_image) = res.gpu_image {
                let gpu_written = dev
                    .image_sync
                    .get(&gpu_image)
                    .is_some_and(|s| s.gpu_written);
                if !gpu_written {
                    let sync = dev.image_sync.entry(gpu_image).or_default();
                    sync.heap_unreadable_checked = false;
                    sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
                }
            }
        }
    }
    dirty_images
}

pub(crate) type EvictedRawUmaBuffers = (Arc<dyn GraphicsDevice>, Vec<BufferHandle>);

pub(crate) fn invalidate_remapped_uma_resources_on_tables(
    tables: &mut ObjectTables,
    dev_handle: u64,
    spans: &RemappedVaSpans,
) -> Option<EvictedRawUmaBuffers> {
    if spans.is_empty() {
        return None;
    }
    let (dirty_images, evicted) = {
        let ObjectTables {
            devices, resources, ..
        } = tables;
        let dev = devices.get_mut(&dev_handle)?;
        let evicted_bufs = dev
            .raw_uma_heap_buffers
            .remove_bound_only_overlapping(&spans.unmapped);
        for &buf in &evicted_bufs {
            evict_map_key(&mut dev.buffer_refcounts, &buf);
            evict_map_key(&mut dev.buffer_sync, &buf);
        }
        let evicted = dev
            .gpu_device
            .as_ref()
            .filter(|_| !evicted_bufs.is_empty())
            .map(|gpu| (Arc::clone(gpu), evicted_bufs));
        let dirty_tracker_active = dev.uma_dirty_tracker.is_available();
        let mut targets = OverlappingRemapTargets::default();
        targets.collect_spans(dev, resources, dev_handle, &spans.mapped, false);
        targets.collect_spans(dev, resources, dev_handle, &spans.unmapped, true);
        let dirty_images = process_remapped_images(
            dev,
            resources,
            targets.mapped_images,
            targets.unmapped_images,
        );
        for (gpu_buffer, mut page_ranges) in targets.buffer_page_ranges {
            coalesce_page_ranges(&mut page_ranges);
            let sync = dev.buffer_sync.entry(gpu_buffer).or_default();
            invalidate_buffer_sync_pages(sync, &page_ranges, dirty_tracker_active);
        }
        (dirty_images, evicted)
    };

    for gpu_image in dirty_images {
        mark_remapped_image(tables, dev_handle, gpu_image);
    }
    evicted
}
