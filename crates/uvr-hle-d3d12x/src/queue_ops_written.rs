// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::{BufferHandle, ImageHandle, RecordedGpuOp};

use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, coalesce_page_ranges};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::image_binding_resolve::ImageWriteOverlay;
use crate::queue_write_value::PendingValueWrite;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::state::{
    CbvSrvUavDescriptor, ImageDescriptorAccess, ObjectTables, RecordedDrawState, RootBindingView,
    RootViewKind, RootViewSource,
};
use crate::storage_companion::storage_image_resource;

pub(crate) struct TranslatedOps {
    pub ops: Vec<RecordedGpuOp>,
    pub written_images: Vec<ImageHandle>,
    pub definite_written_images: Vec<ImageHandle>,
    pub written_buffer_pages: Vec<(BufferHandle, Vec<(u64, u64)>)>,
    pub possibly_written_buffer_pages: Vec<(BufferHandle, Vec<(u64, u64)>)>,
    pub used_global_va_table: bool,
    pub query_value_writes: Vec<(usize, PendingValueWrite)>,
    pub deferred_draws: u64,
}

#[derive(Default)]
struct BufferPageSet(Vec<(BufferHandle, Vec<(u64, u64)>)>);

impl BufferPageSet {
    fn push_bytes(&mut self, buf: BufferHandle, offset: u64, size: u64) {
        if size == 0 {
            return;
        }
        let start_page = offset / BUFFER_SYNC_PAGE_SIZE;
        let end_page = offset.saturating_add(size).div_ceil(BUFFER_SYNC_PAGE_SIZE);
        if let Some((last_buf, ranges)) = self.0.last_mut()
            && *last_buf == buf
        {
            ranges.push((start_page, end_page));
        } else {
            self.0.push((buf, vec![(start_page, end_page)]));
        }
    }

    fn into_coalesced(mut self) -> Vec<(BufferHandle, Vec<(u64, u64)>)> {
        for (_, ranges) in &mut self.0 {
            coalesce_page_ranges(ranges);
        }
        self.0
    }
}

#[derive(Default)]
pub(crate) struct WrittenResources {
    seen_images: HashSet<ImageHandle>,
    images: Vec<ImageHandle>,
    definite_image_order: HashMap<ImageHandle, u64>,
    next_definite_seq: u64,
    buffer_pages: BufferPageSet,
    possible_buffer_pages: BufferPageSet,
    query_value_writes: Vec<(usize, PendingValueWrite)>,
    used_resource_heaps: HashSet<u64>,
    write_overlay: ImageWriteOverlay,
}

impl WrittenResources {
    pub(crate) fn with_overlay(
        tables: &ObjectTables,
        dev_handle: u64,
        uploaded_images: &[ImageHandle],
    ) -> Self {
        let mut write_overlay = ImageWriteOverlay::from_device(tables, dev_handle);
        for &img in uploaded_images {
            write_overlay.record_cpu_upload(img);
        }
        Self {
            write_overlay,
            ..Self::default()
        }
    }

    #[must_use]
    pub(crate) const fn write_overlay(&self) -> &ImageWriteOverlay {
        &self.write_overlay
    }

    pub(crate) fn push_image(&mut self, img: ImageHandle) {
        self.write_overlay.record_gpu_write(img);
        if self.seen_images.insert(img) {
            self.images.push(img);
        }
    }

    pub(crate) fn push_definite_image(&mut self, img: ImageHandle) {
        self.push_image(img);
        let seq = self.next_definite_seq;
        self.next_definite_seq = seq.saturating_add(1);
        self.definite_image_order.extend([(img, seq)]);
    }

    pub(crate) fn push_buffer_range(&mut self, buf: BufferHandle, offset: u64, size: u64) {
        self.buffer_pages.push_bytes(buf, offset, size);
    }

    pub(crate) fn push_possible_buffer_range(&mut self, buf: BufferHandle, offset: u64, size: u64) {
        self.possible_buffer_pages.push_bytes(buf, offset, size);
    }

    fn push_possible_resource_write(
        &mut self,
        tables: &ObjectTables,
        resource_handle: u64,
        offset: u64,
        size: u64,
    ) {
        if let Some(res) = tables.resources.get(&resource_handle)
            && let Some(buf) = res.gpu_buffer
        {
            let remaining = res.byte_size.saturating_sub(offset);
            let written = if size == 0 {
                remaining
            } else {
                size.min(remaining)
            };
            self.possible_buffer_pages.push_bytes(buf, offset, written);
        }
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
        let Some(heap_h) = bindings.bound_resource_heap else {
            return;
        };
        let Some(dev) = tables.devices.get(&dev_handle) else {
            return;
        };
        if !dev.uses_resource_heap_pipeline(bindings.pipeline_digest, bindings.variant) {
            return;
        }
        self.used_resource_heaps.extend([heap_h]);
        let writes_storage = dev
            .resolved_pipelines
            .get(&(bindings.pipeline_digest, bindings.variant.clone()))
            .and_then(|pipe| {
                dev.pipeline_uses_resource_heap_storage_images
                    .get(pipe)
                    .copied()
            })
            .unwrap_or(false);
        if writes_storage
            && let Some(heap) = tables.descriptor_heaps.get(&heap_h)
            && heap.device_handle == dev_handle
        {
            let mut seen_res = HashSet::new();
            for (res_handle, view_format) in heap.uav_image_targets() {
                let target = storage_image_resource(tables, res_handle, view_format);
                if !seen_res.insert(target) {
                    continue;
                }
                if let Some(img) = tables.resources.get(&target).and_then(|r| r.gpu_image) {
                    self.push_definite_image(img);
                }
            }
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
                for slot_idx in &heap.uav_buffer_slots {
                    match heap.decoded_guest_slots.get(slot_idx) {
                        Some(&CbvSrvUavDescriptor::Buffer {
                            resource_handle,
                            offset,
                            size,
                            ..
                        }) => {
                            self.push_possible_resource_write(
                                tables,
                                resource_handle,
                                offset,
                                size,
                            );
                        }
                        Some(&CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. }) => {
                            if let Some((buf, offset)) = tables
                                .devices
                                .get(&dev_handle)
                                .and_then(|dev| dev.raw_uma_heap_buffers.resolve(gpu_va, size))
                            {
                                self.possible_buffer_pages.push_bytes(buf, offset, size);
                            }
                        }
                        Some(CbvSrvUavDescriptor::Image { .. }) | None => {}
                    }
                }
            }
        }
    }

    pub(crate) fn into_translated(
        self,
        ops: Vec<RecordedGpuOp>,
        deferred_draws: u64,
        used_global_va_table: bool,
    ) -> TranslatedOps {
        let mut ordered_definite: Vec<(u64, ImageHandle)> = self
            .definite_image_order
            .into_iter()
            .map(|(img, seq)| (seq, img))
            .collect();
        ordered_definite.sort_unstable_by_key(|&(seq, _)| seq);
        let definite_written_images: Vec<ImageHandle> =
            ordered_definite.into_iter().map(|(_, img)| img).collect();
        TranslatedOps {
            ops,
            written_images: self.images,
            definite_written_images,
            written_buffer_pages: self.buffer_pages.into_coalesced(),
            possibly_written_buffer_pages: self.possible_buffer_pages.into_coalesced(),
            used_global_va_table,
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
        if view.kind != RootViewKind::Uav {
            continue;
        }
        match view.source {
            RootViewSource::RawUma { gpu_va } => {
                if let Some((buf, offset, range)) = pooled_raw_uma.resolve_root_view(gpu_va) {
                    written.push_buffer_range(buf, offset, range);
                }
            }
            RootViewSource::Resource { handle, offset } => {
                written.push_possible_resource_write(tables, handle, offset, 0);
            }
        }
    }
    desc_cache.visit_resource_tables(tables, bindings, live_guest_mem, |desc| match desc {
        CbvSrvUavDescriptor::Image {
            resource_handle,
            access: ImageDescriptorAccess::Uav,
            view,
        } => {
            let target =
                storage_image_resource(tables, resource_handle, view.map(|spec| spec.format));
            if let Some(img) = tables.resources.get(&target).and_then(|r| r.gpu_image) {
                written.push_definite_image(img);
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
        CbvSrvUavDescriptor::Buffer {
            resource_handle,
            offset,
            size,
            is_uav: true,
            ..
        } => written.push_possible_resource_write(tables, resource_handle, offset, size),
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
    for res_h in state.rtv_resources.iter().flatten() {
        if let Some(img) = tables.resources.get(res_h).and_then(|r| r.gpu_image) {
            written.push_definite_image(img);
        }
    }
    if let Some(dsv_h) = state.dsv_resource
        && let Some(img) = tables.resources.get(&dsv_h).and_then(|r| r.gpu_image)
    {
        let writes_depth = tables.devices.get(&dev_handle).is_none_or(|dev| {
            dev.resolved_pipelines
                .get(&(state.pipeline_digest, state.variant.clone()))
                .and_then(|pipe| dev.pipeline_writes_depth.get(pipe).copied())
                .unwrap_or(true)
        });
        if writes_depth {
            written.push_definite_image(img);
        } else {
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
