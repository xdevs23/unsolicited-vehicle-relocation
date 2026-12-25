// SPDX-License-Identifier: MIT

#[path = "compare_mirror_plan.rs"]
mod plan;

use std::borrow::Cow;
use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroU64};

use ash::vk;
use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, DescriptorResourceRef, ExportImageOp, ImageDesc,
    ImageDimension, ImageHandle, ImageUsageFlags, MemoryRole, PixelFormat, RecordedGpuOp,
};

pub(crate) use self::plan::{CompareMirrorCommit, CompareMirrorState};
use self::plan::{ComparedBind, MirrorRefresh, plan_mirror_work};
use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::device_memory::MemorySubsystem;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::image_export::{compare_mirror_pixel_format, required_compare_mirror_bytes};
use crate::pipeline_table::PipelineTable;

fn ensure_mirror(
    ctx: &AllocatorContext<'_>,
    images: &mut ImageTable,
    allocator: &mut VulkanAllocator,
    source: ImageHandle,
) -> Result<ImageHandle, VulkanError> {
    let record = images.get(source)?;
    if let Some(mirror) = record.compare_mirror_handle() {
        return Ok(mirror);
    }
    let Some(format) = compare_mirror_pixel_format(record.vk_format) else {
        return Err(VulkanError::driver(
            uvr_gfx_core::GfxOperation::CreateImage,
            vk::Result::ERROR_FORMAT_NOT_SUPPORTED,
        ));
    };
    let extent = |value: u32| NonZeroU32::new(value).unwrap_or(NonZeroU32::MIN);
    let desc = ImageDesc {
        dimension: ImageDimension::Tex2D,
        width: extent(record.extent.width),
        height: extent(record.extent.height),
        depth_or_layers: extent(record.array_layers),
        mip_levels: extent(record.mip_levels),
        format,
        sample_count: NonZeroU32::MIN,
        usage: ImageUsageFlags::SAMPLED | ImageUsageFlags::TRANSFER_DST,
    };
    let mirror = images.create(ctx, allocator, &desc)?;
    images.set_compare_mirror(source, mirror)?;
    Ok(mirror)
}

fn ensure_compare_mirror_scratch(
    ctx: &AllocatorContext<'_>,
    subsystem: &mut MemorySubsystem,
    required_bytes: NonZeroU64,
) -> Result<BufferHandle, VulkanError> {
    if let Some((handle, capacity)) = subsystem.compare_mirror_scratch {
        if capacity >= required_bytes.get() {
            return Ok(handle);
        }
        let heap_tickets = subsystem.resource_heaps.active_tickets();
        subsystem
            .buffers
            .destroy(ctx, &mut subsystem.allocator, handle, heap_tickets)?;
        subsystem.compare_mirror_scratch = None;
    }
    let desc = BufferDesc {
        size: required_bytes,
        usage: BufferUsageFlags::STORAGE
            | BufferUsageFlags::TRANSFER_SRC
            | BufferUsageFlags::TRANSFER_DST,
        role: MemoryRole::GpuOnly,
    };
    let handle = subsystem
        .buffers
        .create(ctx, &mut subsystem.allocator, &desc)?;
    subsystem.compare_mirror_scratch = Some((handle, required_bytes.get()));
    Ok(handle)
}

fn rebind_to_mirrors(
    ops: &mut [RecordedGpuOp],
    binds: &[ComparedBind],
    mirrors: &HashMap<ImageHandle, ImageHandle>,
) {
    for bind in binds {
        let Some(RecordedGpuOp::BindDescriptors(op)) = ops.get_mut(bind.op_index) else {
            continue;
        };
        for compared in &bind.views {
            if let Some(write) = op.writes.get_mut(compared.write_index)
                && let DescriptorResourceRef::Image { image, view } = &mut write.resource
                && let Some(&mirror) = mirrors.get(image)
            {
                *image = mirror;
                if let Some(spec) = view {
                    spec.format = PixelFormat::Unknown;
                }
            }
        }
    }
}

fn splice_refreshes(
    ops: Vec<RecordedGpuOp>,
    refreshes: &[MirrorRefresh],
    mirrors: &HashMap<ImageHandle, ImageHandle>,
) -> Vec<RecordedGpuOp> {
    let mut spliced = Vec::with_capacity(ops.len() + refreshes.len());
    let mut pending = refreshes.iter().peekable();
    for (op_index, op) in ops.into_iter().enumerate() {
        while let Some(refresh) = pending.next_if(|refresh| refresh.before_op == op_index) {
            if let Some(&dst) = mirrors.get(&refresh.image) {
                spliced.push(RecordedGpuOp::ExportImage(ExportImageOp {
                    src: refresh.image,
                    dst,
                    subresource: refresh.range,
                }));
            }
        }
        spliced.push(op);
    }
    spliced
}

pub(crate) fn stage_compare_mirrors<'a>(
    ctx: &AllocatorContext<'_>,
    subsystem: &mut MemorySubsystem,
    pipelines: &PipelineTable,
    ops: Cow<'a, [RecordedGpuOp]>,
) -> Result<(Cow<'a, [RecordedGpuOp]>, CompareMirrorCommit), VulkanError> {
    let plan = plan_mirror_work(&subsystem.images, pipelines, &ops);
    if plan.binds.is_empty() && plan.refreshes.is_empty() {
        return Ok((ops, plan.commit));
    }
    let mut mirrors = HashMap::with_capacity(plan.mirrored_targets.len());
    for source in plan.mirrored_targets {
        let mirror = ensure_mirror(ctx, &mut subsystem.images, &mut subsystem.allocator, source)?;
        mirrors.extend([(source, mirror)]);
    }
    let mut max_scratch_bytes = 0u64;
    for refresh in &plan.refreshes {
        if let Some(&dst) = mirrors.get(&refresh.image) {
            let export = ExportImageOp {
                src: refresh.image,
                dst,
                subresource: refresh.range,
            };
            if let Some(bytes) = required_compare_mirror_bytes(&subsystem.images, export) {
                max_scratch_bytes = max_scratch_bytes.max(bytes);
            }
        }
    }
    if let Some(required) = NonZeroU64::new(max_scratch_bytes) {
        ensure_compare_mirror_scratch(ctx, subsystem, required).map(drop)?;
    }
    let mut owned = ops.into_owned();
    rebind_to_mirrors(&mut owned, &plan.binds, &mirrors);
    if !plan.refreshes.is_empty() {
        owned = splice_refreshes(owned, &plan.refreshes, &mirrors);
    }
    Ok((Cow::Owned(owned), plan.commit))
}
