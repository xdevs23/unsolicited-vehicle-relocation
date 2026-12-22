// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashSet;

use ash::vk;
use uvr_gfx_core::{
    BindDescriptorsOp, DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec,
    DescriptorBindingWrite, DescriptorResourceRef, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GfxError,
    ImageHandle, PipelineErrorKind, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET,
    RESOURCE_HEAP_STRIDE_BINDING, RecordedGpuOp, ResourceHeapSetHandle,
    SAMPLER_HEAP_DESCRIPTOR_SET,
};

use crate::command_barrier::{ImageTransition, transition_image_layouts};
use crate::command_descriptor_bind::make_buffer_descriptor_info;
use crate::command_record::RecordState;
use crate::descriptor_arena::{DESCRIPTOR_TYPE_COUNT, descriptor_kind_slot};
use crate::error::VulkanError;
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_set::ResourceHeapVulkanSets;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VariableSetRoute {
    SamplerHeap,
    ResourceHeapBuffers,
    ResourceHeapSampledImages,
    ResourceHeapStorageImages,
}

#[must_use]
pub(crate) const fn route_variable_descriptor_set(
    set_idx: u32,
    kind: DescriptorBindingKind,
) -> Option<VariableSetRoute> {
    match (set_idx, kind) {
        (SAMPLER_HEAP_DESCRIPTOR_SET, DescriptorBindingKind::Sampler) => {
            Some(VariableSetRoute::SamplerHeap)
        }
        (RESOURCE_HEAP_STORAGE_BUFFER_SET, DescriptorBindingKind::StorageBuffer) => {
            Some(VariableSetRoute::ResourceHeapBuffers)
        }
        (RESOURCE_HEAP_SAMPLED_IMAGE_SET, DescriptorBindingKind::SampledTexture) => {
            Some(VariableSetRoute::ResourceHeapSampledImages)
        }
        (RESOURCE_HEAP_STORAGE_IMAGE_SET, DescriptorBindingKind::StorageTexture) => {
            Some(VariableSetRoute::ResourceHeapStorageImages)
        }
        _ => None,
    }
}

pub(crate) fn classify_descriptor_sets(
    bindings: &[DescriptorBindingSpec],
    set_count: usize,
) -> Result<(Vec<Option<VariableSetRoute>>, [u32; DESCRIPTOR_TYPE_COUNT]), VulkanError> {
    let mut variable_routes: Vec<Option<VariableSetRoute>> = vec![None; set_count];
    let mut type_counts = [0u32; DESCRIPTOR_TYPE_COUNT];
    for spec in bindings {
        if let Ok(set_idx) = usize::try_from(spec.set)
            && set_idx < set_count
        {
            match spec.shape {
                DescriptorBindingShape::VariableUpdateAfterBind { max_count } => {
                    let Some(route) = route_variable_descriptor_set(spec.set, spec.kind) else {
                        return Err(VulkanError::from(GfxError::PipelineFailed {
                            reason: PipelineErrorKind::InvalidVariableDescriptorBinding {
                                set: spec.set,
                                binding: spec.binding,
                                max_count,
                            },
                        }));
                    };
                    variable_routes[set_idx] = Some(route);
                }
                DescriptorBindingShape::Fixed => {
                    let slot = descriptor_kind_slot(spec.kind);
                    type_counts[slot] = type_counts[slot].saturating_add(spec.count.max(1));
                }
            }
        }
    }
    Ok((variable_routes, type_counts))
}

#[must_use]
pub(crate) fn needs_auto_resource_heap_stride_binding(
    bindings: &[DescriptorBindingSpec],
    writes: &[DescriptorBindingWrite],
) -> bool {
    let layout_declares_stride = bindings.iter().any(|spec| {
        spec.set == GLOBAL_VA_TABLE_DESCRIPTOR_SET
            && spec.binding == RESOURCE_HEAP_STRIDE_BINDING
            && spec.shape == DescriptorBindingShape::Fixed
            && spec.kind == DescriptorBindingKind::StorageBuffer
    });
    if !layout_declares_stride {
        return false;
    }
    !writes.iter().any(|write| {
        write.set == GLOBAL_VA_TABLE_DESCRIPTOR_SET
            && write.binding == RESOURCE_HEAP_STRIDE_BINDING
            && matches!(write.resource, DescriptorResourceRef::Buffer { .. })
    })
}

#[must_use]
pub(crate) fn collect_pass_resource_heaps(
    upcoming: &[RecordedGpuOp],
) -> Vec<ResourceHeapSetHandle> {
    let mut heaps = Vec::new();
    for op in upcoming {
        match op {
            RecordedGpuOp::EndRendering
            | RecordedGpuOp::BeginRendering(_)
            | RecordedGpuOp::BeginRenderingSubresource(_)
            | RecordedGpuOp::CopyBuffer(_)
            | RecordedGpuOp::FillBuffer(_)
            | RecordedGpuOp::CopyBufferToImage(_)
            | RecordedGpuOp::CopyImageToBuffer(_)
            | RecordedGpuOp::CopyImage(_)
            | RecordedGpuOp::ResolveImage(_)
            | RecordedGpuOp::ClearColorImage(_)
            | RecordedGpuOp::ClearColorSubresource(_)
            | RecordedGpuOp::ClearDepthStencilImage(_)
            | RecordedGpuOp::ClearDepthStencilSubresource(_)
            | RecordedGpuOp::BindComputePipeline(_)
            | RecordedGpuOp::Dispatch(_)
            | RecordedGpuOp::DispatchIndirect(_)
            | RecordedGpuOp::MemoryBarrier(_) => break,
            RecordedGpuOp::BindDescriptors(bind) if bind.is_compute => break,
            RecordedGpuOp::BindDescriptors(bind) => {
                if let Some(heap) = bind.resource_heap
                    && !heaps.contains(&heap)
                {
                    heaps.push(heap);
                }
            }
            _ => {}
        }
    }
    heaps
}

pub(crate) fn flush_resource_heap_image_layouts(
    rec: &mut RecordState<'_>,
    heap_handle: ResourceHeapSetHandle,
    skip_attachments: &[ImageHandle],
) -> Result<(), VulkanError> {
    let pending_list: Vec<ImageHandle> = rec
        .resource_heaps
        .pending_layout_images(heap_handle)?
        .iter()
        .copied()
        .collect();
    let mut candidates: Vec<ImageHandle> =
        Vec::with_capacity(pending_list.len() + rec.dirty_heap_images.len());
    let mut seen: HashSet<ImageHandle> = HashSet::new();
    for img in pending_list.iter().copied() {
        if seen.insert(img) {
            candidates.push(img);
        }
    }
    for img in rec.dirty_heap_images.iter().copied() {
        if seen.insert(img) {
            candidates.push(img);
        }
    }

    let mut barriers: Vec<ImageTransition> = Vec::new();
    let mut updated_layouts: Vec<(ImageHandle, vk::ImageLayout)> = Vec::new();
    let mut flushed_pending: Vec<ImageHandle> = Vec::new();
    let mut cleared_dirty: HashSet<ImageHandle> = HashSet::new();

    for handle in candidates {
        if skip_attachments.contains(&handle) {
            rec.dirty_heap_images.extend([handle]);
            continue;
        }
        let Ok(img) = rec.images.get(handle) else {
            cleared_dirty.extend([handle]);
            flushed_pending.push(handle);
            continue;
        };
        if !img.is_in_resource_heap() {
            cleared_dirty.extend([handle]);
            flushed_pending.push(handle);
            continue;
        }
        let target = img.heap_target_layout();
        let cur = rec.current_layout(handle, img.current_layout);
        if cur != target {
            let vk_img = img.image;
            let aspect = img.aspect;
            let tickets = img.tickets;
            rec.note_tickets(tickets)?;
            rec.touched_images.push(handle);
            barriers.push(ImageTransition {
                image: vk_img,
                aspect,
                old_layout: cur,
                new_layout: target,
            });
            updated_layouts.push((handle, target));
        }
        cleared_dirty.extend([handle]);
        flushed_pending.push(handle);
    }
    if !cleared_dirty.is_empty() {
        rec.dirty_heap_images
            .retain(|handle| !cleared_dirty.contains(handle));
    }

    if !barriers.is_empty() {
        transition_image_layouts(
            rec.device,
            rec.cmd_buf,
            rec.use_sync2,
            rec.transfer_only,
            &barriers,
        );
        for (handle, layout) in updated_layouts {
            rec.layouts.extend([(handle, layout)]);
        }
    }
    if !flushed_pending.is_empty() {
        rec.flushed_pending_heap_images
            .entry(heap_handle)
            .or_default()
            .extend(flushed_pending);
    }
    Ok(())
}

#[must_use]
pub(crate) fn combine_resource_heap_wait_tickets(
    heap_tickets: QueueTicketSet,
    heap_buffer_upload_tickets: QueueTicketSet,
) -> QueueTicketSet {
    let mut combined = heap_tickets;
    combined.merge(heap_buffer_upload_tickets);
    combined
}

fn resolve_resource_heap_sets(
    rec: &mut RecordState<'_>,
    bind: &BindDescriptorsOp,
    cached: &mut Option<ResourceHeapVulkanSets>,
) -> Result<ResourceHeapVulkanSets, VulkanError> {
    if let Some(sets) = *cached {
        return Ok(sets);
    }
    let sets = if let Some(heap_handle) = bind.resource_heap {
        let (resolved, tickets) = rec.resource_heaps.get_sets_and_tickets(heap_handle)?;
        rec.note_tickets(combine_resource_heap_wait_tickets(
            tickets,
            rec.buffers.heap_buffer_upload_tickets(),
        ))?;
        rec.touched_resource_heaps.push(heap_handle);
        resolved
    } else {
        rec.resource_heaps.get_or_create_fallback(
            rec.alloc_ctx,
            rec.allocator,
            rec.null_descriptor,
        )?
    };
    *cached = Some(sets);
    Ok(sets)
}

pub(crate) fn resolve_variable_descriptor_set(
    rec: &mut RecordState<'_>,
    bind: &BindDescriptorsOp,
    route: VariableSetRoute,
    cached_resource_sets: &mut Option<ResourceHeapVulkanSets>,
) -> Result<vk::DescriptorSet, VulkanError> {
    match route {
        VariableSetRoute::SamplerHeap => {
            if let Some(heap_handle) = bind.sampler_heap {
                let set = rec.sampler_heaps.get_set(heap_handle)?;
                rec.touched_sampler_heaps.push(heap_handle);
                Ok(set)
            } else {
                rec.sampler_heaps.get_or_create_fallback(
                    rec.device,
                    rec.capabilities,
                    rec.default_sampler,
                )
            }
        }
        VariableSetRoute::ResourceHeapBuffers => {
            Ok(resolve_resource_heap_sets(rec, bind, cached_resource_sets)?.buffers_set)
        }
        VariableSetRoute::ResourceHeapSampledImages => {
            Ok(resolve_resource_heap_sets(rec, bind, cached_resource_sets)?.sampled_images_set)
        }
        VariableSetRoute::ResourceHeapStorageImages => {
            Ok(resolve_resource_heap_sets(rec, bind, cached_resource_sets)?.storage_images_set)
        }
    }
}

pub(crate) fn resolve_auto_stride_descriptor(
    rec: &mut RecordState<'_>,
    bind: &BindDescriptorsOp,
    cached_resource_sets: &mut Option<ResourceHeapVulkanSets>,
) -> Result<vk::DescriptorBufferInfo, VulkanError> {
    let (vk_buf, buf_size) = if let Some(sets) = *cached_resource_sets {
        (sets.stride_buffer, sets.stride_buffer_size)
    } else if bind.resource_heap.is_some() {
        let sets = resolve_resource_heap_sets(rec, bind, cached_resource_sets)?;
        (sets.stride_buffer, sets.stride_buffer_size)
    } else {
        rec.resource_heaps
            .get_or_create_fallback_stride(rec.alloc_ctx, rec.allocator)?
    };
    Ok(make_buffer_descriptor_info(
        vk_buf,
        buf_size,
        0,
        0,
        rec.buffer_descriptor_limits.min_storage_offset_alignment,
        rec.buffer_descriptor_limits.max_storage_buffer_range,
        rec.null_descriptor,
    ))
}

#[cfg(test)]
#[path = "command_resource_heap_tests.rs"]
mod tests;
