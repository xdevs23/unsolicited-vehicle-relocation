// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use uvr_gfx_core::{
    ClearColorOp, ClearColorSubresourceOp, ClearDepthStencilOp, ClearDepthStencilSubresourceOp,
    DescriptorResourceRef, FillBufferOp, ImageHandle, ImageSubresourceRange, MemoryBarrierOp,
    PixelFormat, RecordedGpuOp, ScissorOp,
};

use crate::clear_color::uint_to_clear_color;
use crate::queue_alias_sync::WHOLE_IMAGE;
use crate::queue_ops::WrittenResources;
use crate::state::{ObjectTables, RecordedCmdOp};
use crate::storage_companion::{
    CompanionPlane, companion_resource, needs_storage_companion, storage_image_resource,
    viewed_plane,
};

fn fill_cpu_mirror(tables: &ObjectTables, resource: u64, offset: u64, size: u64, value: u32) {
    let (Ok(off), Ok(len)) = (usize::try_from(offset), usize::try_from(size)) else {
        return;
    };
    if len == 0 || !len.is_multiple_of(4) {
        return;
    }
    let Some(buf) = tables
        .resources
        .get(&resource)
        .and_then(|res| res.cpu_backing.as_ref())
    else {
        return;
    };
    let word = value.to_le_bytes();
    let mut pattern = Vec::new();
    if pattern.try_reserve_exact(len).is_err() {
        return;
    }
    for _ in 0..(len / 4) {
        pattern.extend_from_slice(&word);
    }
    if !buf.write_at(off, &pattern) {
        eprintln!(
            "uvr-hle-d3d12x: CPU mirror fill out of bounds dst=0x{resource:x} off={off} len={len}"
        );
    }
}

fn clear_stencil_companion(
    tables: &ObjectTables,
    resource: u64,
    stencil: u8,
    rects: &[ScissorOp],
    subresource: Option<ImageSubresourceRange>,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
) {
    let Some(image) = companion_resource(tables, resource, CompanionPlane::Stencil)
        .and_then(|companion| tables.resources.get(&companion)?.gpu_image)
    else {
        return;
    };
    written.push_definite_image(image);
    let clear = stencil_clear_color(image, stencil, rects.to_vec());
    gpu_ops.push(match subresource {
        Some(subresource) => {
            RecordedGpuOp::ClearColorSubresource(ClearColorSubresourceOp { clear, subresource })
        }
        None => RecordedGpuOp::ClearColorImage(clear),
    });
}

fn stencil_clear_color(image: ImageHandle, stencil: u8, rects: Vec<ScissorOp>) -> ClearColorOp {
    ClearColorOp {
        image,
        view_format: PixelFormat::R8Uint,
        color: uint_to_clear_color(PixelFormat::R8Uint, [u32::from(stencil); 4]),
        rects,
    }
}

fn collect_referenced_images(
    tables: &ObjectTables,
    dev_handle: u64,
    ops: &[RecordedGpuOp],
) -> HashSet<ImageHandle> {
    let mut images = HashSet::new();
    let mut seen_heaps = HashSet::new();
    let dev = tables.devices.get(&dev_handle);
    for op in ops {
        match op {
            RecordedGpuOp::BindDescriptors(bind) => {
                for write in &bind.writes {
                    if let DescriptorResourceRef::Image { image, .. } = write.resource {
                        images.extend([image]);
                    }
                }
                if let Some(set) = bind.resource_heap
                    && let Some(dev) = dev
                {
                    let uses_images = dev
                        .pipeline_uses_resource_heap_sampled_images
                        .get(&bind.pipeline)
                        .copied()
                        .unwrap_or(false)
                        || dev
                            .pipeline_uses_resource_heap_storage_images
                            .get(&bind.pipeline)
                            .copied()
                            .unwrap_or(false);
                    if uses_images
                        && seen_heaps.insert(set)
                        && let Some(heap) = tables.descriptor_heaps.values().find(|h| {
                            h.device_handle == dev_handle && h.gpu_resource_heap_set == Some(set)
                        })
                    {
                        for slot in heap.synced_resources.values() {
                            if let Some(img) = slot.sampled_image() {
                                images.extend([img]);
                            }
                            if let Some(img) = slot.storage_image() {
                                images.extend([img]);
                            }
                        }
                    }
                }
            }
            RecordedGpuOp::ClearColorImage(clear) => {
                images.extend([clear.image]);
            }
            RecordedGpuOp::ClearColorSubresource(op) => {
                images.extend([op.clear.image]);
            }
            RecordedGpuOp::CopyImage(copy) => {
                images.extend([copy.src, copy.dst]);
            }
            RecordedGpuOp::CopyBufferToImage(copy) | RecordedGpuOp::CopyImageToBuffer(copy) => {
                images.extend([copy.image]);
            }
            RecordedGpuOp::ResolveImage(resolve) => {
                images.extend([resolve.src_image, resolve.dst_image]);
            }
            _ => {}
        }
    }
    images
}

pub(crate) fn clear_new_stencil_companions(
    tables: &mut ObjectTables,
    dev_handle: u64,
    ops: &[RecordedGpuOp],
) -> (Vec<RecordedGpuOp>, Vec<ImageHandle>) {
    let has_uncleared = tables
        .devices
        .get(&dev_handle)
        .is_some_and(|dev| dev.storage_companions.has_uncleared_stencil());
    if !has_uncleared {
        return (Vec::new(), Vec::new());
    }
    let referenced = collect_referenced_images(tables, dev_handle, ops);
    if referenced.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return (Vec::new(), Vec::new());
    };
    let claimed = dev.storage_companions.claim_uncleared_stencil(&referenced);
    let mut clear_ops = Vec::new();
    for &image in &claimed {
        let owner_has_stencil = dev
            .image_tracking
            .stencil_aliases
            .dsv_for(image)
            .is_some_and(|dsv| {
                dev.image_tracking
                    .stencil_aliases
                    .dsv_has_stencil_contents(dsv)
            });
        if !owner_has_stencil {
            clear_ops.push(RecordedGpuOp::ClearColorSubresource(
                ClearColorSubresourceOp {
                    clear: stencil_clear_color(image, 0, Vec::new()),
                    subresource: WHOLE_IMAGE,
                },
            ));
        }
    }
    (clear_ops, claimed)
}

pub(crate) fn translate_clear_or_barrier_op(
    tables: &ObjectTables,
    op: &RecordedCmdOp,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
) {
    match op {
        RecordedCmdOp::ClearColor {
            resource,
            view_format,
            color,
            rects,
            subresource,
        } => {
            let target = storage_image_resource(tables, *resource, Some(*view_format));
            let plane = viewed_plane(tables, *resource, Some(*view_format));
            if target == *resource && needs_storage_companion(tables, *resource, plane) {
                return;
            }
            if let Some(image) = tables.resources.get(&target).and_then(|r| r.gpu_image) {
                written.push_definite_image(image);
                let clear = ClearColorOp {
                    image,
                    view_format: *view_format,
                    color: *color,
                    rects: rects.clone(),
                };
                gpu_ops.push(match subresource {
                    Some(sub) => RecordedGpuOp::ClearColorSubresource(ClearColorSubresourceOp {
                        clear,
                        subresource: *sub,
                    }),
                    None => RecordedGpuOp::ClearColorImage(clear),
                });
            }
        }
        RecordedCmdOp::FillBuffer {
            resource,
            offset,
            size,
            value,
        } => {
            fill_cpu_mirror(tables, *resource, *offset, *size, *value);
            if let Some(buffer) = tables.resources.get(resource).and_then(|r| r.gpu_buffer) {
                written.push_possible_buffer_range(buffer, *offset, *size);
                gpu_ops.push(RecordedGpuOp::FillBuffer(FillBufferOp {
                    buffer,
                    offset: *offset,
                    size: *size,
                    value: *value,
                }));
            }
        }
        RecordedCmdOp::ClearDepthStencil {
            resource,
            depth,
            stencil,
            rects,
            subresource,
        } => {
            if let Some(image) = tables.resources.get(resource).and_then(|r| r.gpu_image) {
                if depth.is_some() {
                    written.push_definite_image(image);
                } else {
                    written.push_image(image);
                }
                let clear = ClearDepthStencilOp {
                    image,
                    depth: *depth,
                    stencil: *stencil,
                    rects: rects.clone(),
                };
                gpu_ops.push(match subresource {
                    Some(sub) => RecordedGpuOp::ClearDepthStencilSubresource(
                        ClearDepthStencilSubresourceOp {
                            clear,
                            subresource: *sub,
                        },
                    ),
                    None => RecordedGpuOp::ClearDepthStencilImage(clear),
                });
                if let Some(stencil) = *stencil {
                    clear_stencil_companion(
                        tables,
                        *resource,
                        stencil,
                        rects,
                        *subresource,
                        gpu_ops,
                        written,
                    );
                }
            }
        }
        RecordedCmdOp::MemoryBarrier {
            src_stage,
            dst_stage,
        } => {
            gpu_ops.push(RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
                src_stage: *src_stage,
                dst_stage: *dst_stage,
            }));
        }
        _ => {}
    }
}
