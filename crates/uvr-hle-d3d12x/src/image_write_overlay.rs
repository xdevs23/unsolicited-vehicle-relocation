// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_gfx_core::{ImageHandle, PixelFormat};

use super::packed_float_siblings_of;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::pso_enums::decode_dxgi_format;
use crate::resource_heap_sync::mark_slots_for_reresolve;
use crate::state::{
    CbvSrvUavDescriptor, DeviceState, ImageDescriptorAccess, ObjectTables, RecordedCmdOp,
    RecordedIndirectTarget, RootBindingView,
};

#[derive(Default)]
pub(crate) struct ImageWriteOverlay {
    next_seq: u64,
    overrides: HashMap<ImageHandle, (u64, u64)>,
}

impl ImageWriteOverlay {
    #[must_use]
    pub(crate) fn from_device(tables: &ObjectTables, dev_handle: u64) -> Self {
        let next_seq = tables
            .devices
            .get(&dev_handle)
            .map_or(0, |dev| dev.image_tracking.next_write_seq());
        Self {
            next_seq,
            overrides: HashMap::new(),
        }
    }

    pub(crate) fn record_cpu_upload(&mut self, img: ImageHandle) {
        self.next_seq = self.next_seq.saturating_add(1);
        let seq = self.next_seq;
        let entry = self.overrides.entry(img).or_insert((0, 0));
        entry.0 = seq;
    }

    pub(crate) fn record_gpu_write(&mut self, img: ImageHandle) {
        self.next_seq = self.next_seq.saturating_add(1);
        let seq = self.next_seq;
        self.overrides.extend([(img, (seq, seq))]);
    }

    #[must_use]
    pub(crate) fn last_write_seq(&self, dev: &DeviceState, img: ImageHandle) -> u64 {
        let base = dev.image_sync.get(&img).map_or(0, |s| s.last_write_seq);
        self.overrides
            .get(&img)
            .map_or(base, |&(write_seq, _)| write_seq.max(base))
    }

    #[must_use]
    pub(crate) fn last_gpu_write_seq(&self, dev: &DeviceState, img: ImageHandle) -> u64 {
        let base = dev.image_sync.get(&img).map_or(0, |s| s.last_gpu_write_seq);
        self.overrides
            .get(&img)
            .map_or(base, |&(_, gpu_seq)| gpu_seq.max(base))
    }
}

fn note_packed_float_write(
    tables: &ObjectTables,
    dev_handle: u64,
    resource_handle: u64,
    overlay: &mut ImageWriteOverlay,
    affected: &mut Vec<u64>,
) {
    let Some(res) = tables.resources.get(&resource_handle) else {
        return;
    };
    let Some(img) = res.gpu_image else {
        return;
    };
    match decode_dxgi_format(res.desc.format) {
        PixelFormat::R32Uint => {
            overlay.record_gpu_write(img);
            if let Some(dev) = tables.devices.get(&dev_handle) {
                affected.extend(packed_float_siblings_of(tables, dev, res));
            }
        }
        PixelFormat::Rgb9E5Ufloat => {
            overlay.record_gpu_write(img);
            affected.push(resource_handle);
        }
        _ => {}
    }
}

fn collect_bindings_packed_float_writes(
    tables: &ObjectTables,
    dev_handle: u64,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    overlay: &mut ImageWriteOverlay,
    affected: &mut Vec<u64>,
) {
    desc_cache.visit_resource_tables(tables, bindings, live_guest_mem, |desc| {
        if let CbvSrvUavDescriptor::Image {
            resource_handle,
            access: ImageDescriptorAccess::Uav,
            ..
        } = desc
        {
            note_packed_float_write(tables, dev_handle, resource_handle, overlay, affected);
        }
    });
    if let Some(heap_h) = bindings.bound_resource_heap
        && let Some(dev) = tables.devices.get(&dev_handle)
        && dev.uses_resource_heap_pipeline(bindings.pipeline_digest, bindings.variant)
        && dev
            .resolved_pipelines
            .get(&(bindings.pipeline_digest, bindings.variant.clone()))
            .and_then(|pipe| {
                dev.pipeline_uses_resource_heap_storage_images
                    .get(pipe)
                    .copied()
            })
            .unwrap_or(false)
        && let Some(heap) = tables.descriptor_heaps.get(&heap_h)
    {
        for (res_h, _) in heap.uav_image_targets() {
            note_packed_float_write(tables, dev_handle, res_h, overlay, affected);
        }
    }
}

fn collect_op_packed_float_writes(
    tables: &ObjectTables,
    dev_handle: u64,
    op: &RecordedCmdOp,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    overlay: &mut ImageWriteOverlay,
    affected: &mut Vec<u64>,
) {
    match op {
        RecordedCmdOp::Draw { state, .. }
        | RecordedCmdOp::DrawIndexed { state, .. }
        | RecordedCmdOp::DispatchMesh { state, .. } => {
            for &res_h in state.rtv_resources.iter().flatten() {
                note_packed_float_write(tables, dev_handle, res_h, overlay, affected);
            }
            collect_bindings_packed_float_writes(
                tables,
                dev_handle,
                state.root_bindings(),
                live_guest_mem,
                desc_cache,
                overlay,
                affected,
            );
        }
        RecordedCmdOp::Dispatch(state) => {
            collect_bindings_packed_float_writes(
                tables,
                dev_handle,
                state.root_bindings(),
                live_guest_mem,
                desc_cache,
                overlay,
                affected,
            );
        }
        RecordedCmdOp::ExecuteIndirect(indirect) => match &indirect.target {
            RecordedIndirectTarget::Graphics(state) => {
                for &res_h in state.rtv_resources.iter().flatten() {
                    note_packed_float_write(tables, dev_handle, res_h, overlay, affected);
                }
                collect_bindings_packed_float_writes(
                    tables,
                    dev_handle,
                    state.root_bindings(),
                    live_guest_mem,
                    desc_cache,
                    overlay,
                    affected,
                );
            }
            RecordedIndirectTarget::Compute(state) => {
                collect_bindings_packed_float_writes(
                    tables,
                    dev_handle,
                    state.root_bindings(),
                    live_guest_mem,
                    desc_cache,
                    overlay,
                    affected,
                );
            }
        },
        RecordedCmdOp::CopyImage { dst_image, .. } => {
            note_packed_float_write(tables, dev_handle, *dst_image, overlay, affected);
        }
        RecordedCmdOp::CopyResource { dst_resource, .. }
        | RecordedCmdOp::ResolveSubresource { dst_resource, .. } => {
            note_packed_float_write(tables, dev_handle, *dst_resource, overlay, affected);
        }
        RecordedCmdOp::CopyBufferToImage(copy) => {
            note_packed_float_write(tables, dev_handle, copy.image_resource, overlay, affected);
        }
        RecordedCmdOp::ClearColor { resource, .. } => {
            note_packed_float_write(tables, dev_handle, *resource, overlay, affected);
        }
        _ => {}
    }
}

pub(crate) fn collect_submit_packed_float_overlay(
    tables: &mut ObjectTables,
    dev_handle: u64,
    uploaded_images: &[ImageHandle],
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
) -> (ImageWriteOverlay, Vec<u64>) {
    let mut overlay = ImageWriteOverlay::from_device(tables, dev_handle);
    let mut affected = Vec::new();
    if let Some(dev) = tables.devices.get(&dev_handle) {
        for &img in uploaded_images {
            overlay.record_cpu_upload(img);
            for res_h in dev.image_tracking.resources_for(img) {
                if tables
                    .resources
                    .get(&res_h)
                    .is_some_and(|r| decode_dxgi_format(r.desc.format) == PixelFormat::Rgb9E5Ufloat)
                {
                    affected.push(res_h);
                }
            }
        }
    }
    for op in recorded_ops {
        collect_op_packed_float_writes(
            tables,
            dev_handle,
            op,
            live_guest_mem,
            desc_cache,
            &mut overlay,
            &mut affected,
        );
    }
    if !affected.is_empty() {
        affected.sort_unstable();
        affected.dedup();
        mark_slots_for_reresolve(tables, dev_handle, &affected);
    }
    (overlay, affected)
}
