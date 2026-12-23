// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::{BufferHandle, ImageHandle, RecordedGpuOp};

use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, coalesce_page_ranges};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::queue_write_value::PendingValueWrite;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::state::{
    CbvSrvUavDescriptor, ObjectTables, RecordedDrawState, RootBindingView, RootViewKind,
    RootViewSource,
};

pub(crate) struct TranslatedOps {
    pub ops: Vec<RecordedGpuOp>,
    pub written_images: Vec<ImageHandle>,
    pub written_buffer_pages: Vec<(BufferHandle, Vec<(u64, u64)>)>,
    pub query_value_writes: Vec<(usize, PendingValueWrite)>,
    pub deferred_draws: u64,
}

#[derive(Default)]
pub(crate) struct WrittenResources {
    seen_images: HashSet<ImageHandle>,
    images: Vec<ImageHandle>,
    buffer_pages: HashMap<BufferHandle, Vec<(u64, u64)>>,
    query_value_writes: Vec<(usize, PendingValueWrite)>,
    used_resource_heaps: HashSet<u64>,
}

impl WrittenResources {
    pub(crate) fn push_image(&mut self, img: ImageHandle) {
        if self.seen_images.insert(img) {
            self.images.push(img);
        }
    }

    pub(crate) fn push_buffer_range(&mut self, buf: BufferHandle, offset: u64, size: u64) {
        if size == 0 {
            return;
        }
        let end_byte = offset.saturating_add(size);
        let start_page = offset / BUFFER_SYNC_PAGE_SIZE;
        let end_page = (end_byte - 1) / BUFFER_SYNC_PAGE_SIZE + 1;
        self.buffer_pages
            .entry(buf)
            .or_default()
            .push((start_page, end_page));
    }

    pub(crate) fn push_query_value_write(&mut self, op_index: usize, write: PendingValueWrite) {
        self.query_value_writes.push((op_index, write));
    }

    pub(crate) fn record_resource_heap(
        &mut self,
        tables: &ObjectTables,
        dev_handle: u64,
        bindings: RootBindingView<'_>,
    ) {
        if let Some(heap_h) = bindings.bound_resource_heap
            && !self.used_resource_heaps.contains(&heap_h)
            && tables.devices.get(&dev_handle).is_some_and(|dev| {
                dev.uses_resource_heap_pipeline(bindings.pipeline_digest, bindings.variant)
            })
        {
            self.used_resource_heaps.extend([heap_h]);
        }
    }

    pub(crate) fn flush_resource_heap_uav_writes(
        &mut self,
        tables: &ObjectTables,
        dev_handle: u64,
    ) {
        for heap_h in std::mem::take(&mut self.used_resource_heaps) {
            if let Some(heap) = tables.descriptor_heaps.get(&heap_h)
                && heap.device_handle == dev_handle
            {
                for &res_handle in heap.uav_image_slots.values() {
                    if let Some(img) = tables.resources.get(&res_handle).and_then(|r| r.gpu_image) {
                        self.push_image(img);
                    }
                }
            }
        }
    }

    pub(crate) fn into_translated(
        self,
        ops: Vec<RecordedGpuOp>,
        deferred_draws: u64,
    ) -> TranslatedOps {
        let written_buffer_pages = self
            .buffer_pages
            .into_iter()
            .map(|(buf, mut ranges)| {
                coalesce_page_ranges(&mut ranges);
                (buf, ranges)
            })
            .collect();
        TranslatedOps {
            ops,
            written_images: self.images,
            written_buffer_pages,
            query_value_writes: self.query_value_writes,
            deferred_draws,
        }
    }
}

pub(crate) fn collect_uav_writes(
    tables: &ObjectTables,
    dev_handle: u64,
    desc_cache: &mut DescriptorTableCache,
    pooled_raw_uma: &PooledRawUmaBindings,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
    written: &mut WrittenResources,
) {
    for view in bindings.root_views {
        if view.kind == RootViewKind::Uav
            && let RootViewSource::RawUma { gpu_va } = view.source
            && let Some((buf, offset, range)) = pooled_raw_uma.resolve_root_view(gpu_va)
        {
            written.push_buffer_range(buf, offset, range);
        }
    }
    desc_cache.visit_resource_tables(tables, bindings, live_guest_mem, |desc| match desc {
        CbvSrvUavDescriptor::Image {
            resource_handle,
            is_uav: true,
            ..
        } => {
            if let Some(img) = tables
                .resources
                .get(&resource_handle)
                .and_then(|r| r.gpu_image)
            {
                written.push_image(img);
            }
        }
        CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va,
            size,
            is_uav: true,
            ..
        } => {
            if let Some((buf, offset)) = pooled_raw_uma.resolve_descriptor(gpu_va, size) {
                written.push_buffer_range(buf, offset, size);
            }
        }
        _ => {}
    });
    written.record_resource_heap(tables, dev_handle, bindings);
}

pub(crate) fn collect_draw_written_resources(
    tables: &ObjectTables,
    dev_handle: u64,
    desc_cache: &mut DescriptorTableCache,
    pooled_raw_uma: &PooledRawUmaBindings,
    state: &RecordedDrawState,
    live_guest_mem: bool,
    written: &mut WrittenResources,
) {
    for res_h in state
        .rtv_resources
        .iter()
        .flatten()
        .copied()
        .chain(state.dsv_resource)
    {
        if let Some(img) = tables.resources.get(&res_h).and_then(|r| r.gpu_image) {
            written.push_image(img);
        }
    }
    collect_uav_writes(
        tables,
        dev_handle,
        desc_cache,
        pooled_raw_uma,
        state.root_bindings(),
        live_guest_mem,
        written,
    );
}
