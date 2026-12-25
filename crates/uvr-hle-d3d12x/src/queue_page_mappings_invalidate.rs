// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice, ImageHandle};

use crate::abi::D3D12_RESOURCE_DIMENSION_BUFFER;
use crate::buffer_dirty_track::intersect_sorted_ranges;
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, coalesce_page_ranges};
use crate::raw_uma_heap_buffers::release_evicted_raw_uma_buffers;
use crate::state::ObjectTables;
use crate::uma_image_sync::{GPU_WRITABLE_IMAGE_FLAGS, mark_remapped_image};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PageMappingEvent {
    Mapped(u64, u64),
    Unmapped(u64, u64),
}

impl PageMappingEvent {
    #[must_use]
    pub(crate) const fn range(self) -> (u64, u64) {
        match self {
            Self::Mapped(start, end) | Self::Unmapped(start, end) => (start, end),
        }
    }
}

#[derive(Default)]
pub(crate) struct RemappedVaSpans {
    pub events: Vec<PageMappingEvent>,
}

struct SplitRemappedSpans {
    mapped: Vec<(u64, u64)>,
    unmapped: Vec<(u64, u64)>,
}

impl RemappedVaSpans {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    #[must_use]
    pub(crate) fn overlapping(&self, remapped: &[(u64, u64)]) -> Self {
        let mut events = Vec::new();
        for &event in &self.events {
            let range = event.range();
            let clipped = intersect_sorted_ranges(&[range], remapped);
            for (start, end) in clipped {
                events.push(match event {
                    PageMappingEvent::Mapped(..) => PageMappingEvent::Mapped(start, end),
                    PageMappingEvent::Unmapped(..) => PageMappingEvent::Unmapped(start, end),
                });
            }
        }
        Self { events }
    }

    #[must_use]
    pub(crate) fn combined_coalesced(&self) -> Vec<(u64, u64)> {
        let mut all: Vec<(u64, u64)> = self.events.iter().map(|e| e.range()).collect();
        coalesce_page_ranges(&mut all);
        all
    }

    fn split_coalesced(&self) -> SplitRemappedSpans {
        let mut mapped = Vec::new();
        let mut unmapped = Vec::new();
        for &event in &self.events {
            match event {
                PageMappingEvent::Mapped(start, end) => mapped.push((start, end)),
                PageMappingEvent::Unmapped(start, end) => unmapped.push((start, end)),
            }
        }
        coalesce_page_ranges(&mut mapped);
        coalesce_page_ranges(&mut unmapped);
        SplitRemappedSpans { mapped, unmapped }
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

#[derive(Default)]
struct RemappedBufferPages {
    mapped: Vec<(u64, u64)>,
    unmapped: Vec<(u64, u64)>,
}

#[derive(Default)]
struct OverlappingRemapTargets {
    mapped_images: Vec<u64>,
    unmapped_images: Vec<u64>,
    buffer_pages: HashMap<BufferHandle, RemappedBufferPages>,
}

impl OverlappingRemapTargets {
    fn record_buffer(
        &mut self,
        gpu_buffer: BufferHandle,
        (base_va, byte_size): (u64, u64),
        (span_start, span_end): (u64, u64),
        is_unmap: bool,
    ) {
        if let Some(pages) = overlapping_sync_page_range(base_va, byte_size, span_start, span_end) {
            let remapped = self.buffer_pages.entry(gpu_buffer).or_default();
            if is_unmap {
                remapped.unmapped.push(pages);
            } else {
                remapped.mapped.push(pages);
            }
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
                                    (entry.base_va, entry.size),
                                    (span_start, span_end),
                                    is_unmap,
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
                            (entry.base_va, entry.size),
                            (span_start, span_end),
                            is_unmap,
                        );
                    }
                });
            dev.raw_uma_heap_buffers
                .for_each_overlapping(span_start, span_end, |raw_span| {
                    self.record_buffer(
                        raw_span.buffer,
                        (raw_span.base_va, raw_span.byte_size),
                        (span_start, span_end),
                        is_unmap,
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
        let evicted_bufs = dev.raw_uma_heap_buffers.note_remapped(&spans.events);
        let dirty_tracker_active = dev.uma_dirty_tracker.is_available();
        let SplitRemappedSpans { mapped, unmapped } = spans.split_coalesced();
        let mut targets = OverlappingRemapTargets::default();
        targets.collect_spans(dev, resources, dev_handle, &mapped, false);
        targets.collect_spans(dev, resources, dev_handle, &unmapped, true);
        let dirty_images = process_remapped_images(
            dev,
            resources,
            targets.mapped_images,
            targets.unmapped_images,
        );
        let global_va_write_epoch = dev.global_va_write_epoch;
        let mut diverged_cleared = false;
        for (gpu_buffer, mut pages) in targets.buffer_pages {
            coalesce_page_ranges(&mut pages.unmapped);
            let sync = dev.buffer_sync.entry(gpu_buffer).or_default();
            let was_diverged = !sync.gpu_diverged_pages.is_empty();
            sync.invalidate_remapped_pages(
                &pages.mapped,
                &pages.unmapped,
                dirty_tracker_active,
                global_va_write_epoch,
            );
            if was_diverged && sync.gpu_diverged_pages.is_empty() {
                diverged_cleared = true;
            }
        }
        if diverged_cleared {
            dev.raw_uma_heap_buffers.note_eviction_state_changed();
        }
        (dirty_images, evicted_bufs)
    };
    release_evicted_raw_uma_buffers(tables, dev_handle, &evicted);

    for gpu_image in dirty_images {
        mark_remapped_image(tables, dev_handle, gpu_image);
    }
    if evicted.is_empty() {
        return None;
    }
    let gpu_dev = tables.gpu_device_for(dev_handle)?;
    let destroy_now: Vec<BufferHandle> = if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        evicted
            .into_iter()
            .filter(|&buf| {
                !dev.global_va_table
                    .maybe_defer_destroy(gpu_dev.as_ref(), buf)
            })
            .collect()
    } else {
        evicted
    };
    (!destroy_now.is_empty()).then_some((gpu_dev, destroy_now))
}
