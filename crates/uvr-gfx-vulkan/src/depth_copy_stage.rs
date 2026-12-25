// SPDX-License-Identifier: MIT

use std::borrow::Cow;
use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{
    BarrierStage, BufferDesc, BufferHandle, BufferImageCopyOp, BufferUsageFlags, ImageCopyOp,
    MemoryBarrierOp, MemoryRole, RecordedGpuOp,
};

use crate::allocator::AllocatorContext;
use crate::device::MemorySubsystem;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::image_export::required_stencil_export_bytes;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepthBitClass {
    Float32,
    Unorm16,
}

const fn classify_depth_bit_class(format: vk::Format) -> Option<(DepthBitClass, bool)> {
    match format {
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => {
            Some((DepthBitClass::Float32, true))
        }
        vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT => {
            Some((DepthBitClass::Float32, false))
        }
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => {
            Some((DepthBitClass::Unorm16, true))
        }
        vk::Format::R16_UNORM | vk::Format::R16_UINT | vk::Format::R16_SINT => {
            Some((DepthBitClass::Unorm16, false))
        }
        _ => None,
    }
}

#[must_use]
pub(crate) const fn cross_format_depth_texel_bytes(
    src_vk: vk::Format,
    dst_vk: vk::Format,
) -> Option<u64> {
    if src_vk.as_raw() == dst_vk.as_raw() {
        return None;
    }
    let (Some((src_cls, src_depth)), Some((dst_cls, dst_depth))) = (
        classify_depth_bit_class(src_vk),
        classify_depth_bit_class(dst_vk),
    ) else {
        return None;
    };
    if !src_depth && !dst_depth {
        return None;
    }
    match (src_cls, dst_cls) {
        (DepthBitClass::Float32, DepthBitClass::Float32) => Some(4),
        (DepthBitClass::Unorm16, DepthBitClass::Unorm16) => Some(2),
        _ => None,
    }
}

fn fits_mip_bounds(
    base_extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    mip: u32,
    layer: u32,
    offset: [u32; 3],
    extent: [u32; 3],
) -> bool {
    if mip >= mip_levels || layer >= array_layers {
        return false;
    }
    let shift = mip.min(31);
    let mip_dims = [
        (base_extent.width >> shift).max(1),
        (base_extent.height >> shift).max(1),
        (base_extent.depth >> shift).max(1),
    ];
    offset
        .into_iter()
        .zip(extent)
        .zip(mip_dims)
        .all(|((off, ext), dim)| off.checked_add(ext).is_some_and(|end| end <= dim))
}

fn staged_copy_candidate(images: &ImageTable, op: &RecordedGpuOp) -> Option<(ImageCopyOp, u64)> {
    let copy = match *op {
        RecordedGpuOp::CopyImage(copy) => copy,
        RecordedGpuOp::ResolveImage(resolve) => {
            let src = images.get(resolve.src_image).ok()?;
            let dst = images.get(resolve.dst_image).ok()?;
            if src.samples != vk::SampleCountFlags::TYPE_1
                || dst.samples != vk::SampleCountFlags::TYPE_1
            {
                return None;
            }
            ImageCopyOp {
                src: resolve.src_image,
                src_mip: resolve.src_mip_level,
                src_layer: resolve.src_array_layer,
                src_offset: [0, 0, 0],
                dst: resolve.dst_image,
                dst_mip: resolve.dst_mip_level,
                dst_layer: resolve.dst_array_layer,
                dst_offset: [0, 0, 0],
                extent: [resolve.width, resolve.height, 1],
            }
        }
        _ => return None,
    };
    if copy.extent[0] == 0 || copy.extent[1] == 0 || copy.extent[2] == 0 {
        return None;
    }
    let src = images.get(copy.src).ok()?;
    let dst = images.get(copy.dst).ok()?;
    let bytes_per_texel = cross_format_depth_texel_bytes(src.vk_format, dst.vk_format)?;
    if !fits_mip_bounds(
        src.extent,
        src.mip_levels,
        src.array_layers,
        copy.src_mip,
        copy.src_layer,
        copy.src_offset,
        copy.extent,
    ) || !fits_mip_bounds(
        dst.extent,
        dst.mip_levels,
        dst.array_layers,
        copy.dst_mip,
        copy.dst_layer,
        copy.dst_offset,
        copy.extent,
    ) {
        return None;
    }
    let bytes = u64::from(copy.extent[0])
        .checked_mul(u64::from(copy.extent[1]))?
        .checked_mul(u64::from(copy.extent[2]))?
        .checked_mul(bytes_per_texel)?;
    Some((copy, bytes))
}

fn expand_staged_depth_copies(
    ops: &[RecordedGpuOp],
    scratch: BufferHandle,
    mut match_copy: impl FnMut(&RecordedGpuOp) -> Option<ImageCopyOp>,
) -> Vec<RecordedGpuOp> {
    let mut out = Vec::with_capacity(ops.len());
    let mut used_scratch = false;
    let copy_barrier = RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
        src_stage: BarrierStage::Copy,
        dst_stage: BarrierStage::Copy,
    });
    for op in ops {
        if let Some(copy) = match_copy(op) {
            if used_scratch {
                out.push(copy_barrier.clone());
            }
            out.push(RecordedGpuOp::CopyImageToBuffer(BufferImageCopyOp {
                buffer: scratch,
                buffer_offset: 0,
                row_length_texels: 0,
                image_height_texels: 0,
                image: copy.src,
                mip_level: copy.src_mip,
                array_layer: copy.src_layer,
                image_offset: copy.src_offset,
                image_extent: copy.extent,
            }));
            out.push(copy_barrier.clone());
            out.push(RecordedGpuOp::CopyBufferToImage(BufferImageCopyOp {
                buffer: scratch,
                buffer_offset: 0,
                row_length_texels: 0,
                image_height_texels: 0,
                image: copy.dst,
                mip_level: copy.dst_mip,
                array_layer: copy.dst_layer,
                image_offset: copy.dst_offset,
                image_extent: copy.extent,
            }));
            used_scratch = true;
        } else {
            out.push(op.clone());
        }
    }
    out
}

fn ensure_depth_copy_scratch(
    ctx: &AllocatorContext<'_>,
    subsystem: &mut MemorySubsystem,
    required_bytes: NonZeroU64,
) -> Result<BufferHandle, VulkanError> {
    if let Some((handle, capacity)) = subsystem.depth_copy_scratch {
        if capacity >= required_bytes.get() {
            return Ok(handle);
        }
        let heap_tickets = subsystem.resource_heaps.active_tickets();
        subsystem
            .buffers
            .destroy(ctx, &mut subsystem.allocator, handle, heap_tickets)?;
        subsystem.depth_copy_scratch = None;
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
    subsystem.depth_copy_scratch = Some((handle, required_bytes.get()));
    Ok(handle)
}

pub(crate) fn stage_cross_format_depth_copies<'a>(
    ctx: &AllocatorContext<'_>,
    subsystem: &mut MemorySubsystem,
    ops: &'a [RecordedGpuOp],
) -> Result<Cow<'a, [RecordedGpuOp]>, VulkanError> {
    let mut max_depth_bytes = 0u64;
    let mut max_stencil_bytes = 0u64;
    for op in ops {
        if let Some((_, bytes)) = staged_copy_candidate(&subsystem.images, op) {
            max_depth_bytes = max_depth_bytes.max(bytes);
        } else if let RecordedGpuOp::ExportImage(export) = *op
            && let Some(bytes) = required_stencil_export_bytes(&subsystem.images, export)
        {
            max_stencil_bytes = max_stencil_bytes.max(bytes);
        }
    }
    let Some(required_bytes) = NonZeroU64::new(max_depth_bytes.max(max_stencil_bytes)) else {
        return Ok(Cow::Borrowed(ops));
    };
    let scratch = ensure_depth_copy_scratch(ctx, subsystem, required_bytes)?;
    if max_depth_bytes == 0 {
        return Ok(Cow::Borrowed(ops));
    }
    let expanded = expand_staged_depth_copies(ops, scratch, |op| {
        staged_copy_candidate(&subsystem.images, op).map(|(copy, _)| copy)
    });
    Ok(Cow::Owned(expanded))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use ash::vk;
    use uvr_gfx_core::{
        BarrierStage, BufferHandle, BufferImageCopyOp, ImageCopyOp, ImageHandle, MemoryBarrierOp,
        RecordedGpuOp,
    };

    use super::{cross_format_depth_texel_bytes, expand_staged_depth_copies};

    fn img(id: u64) -> ImageHandle {
        let Some(nz) = NonZeroU64::new(id) else {
            panic!("test id must be non-zero");
        };
        ImageHandle::new(nz)
    }

    #[test]
    fn classifies_only_bit_compatible_cross_format_depth_pairs() {
        assert_eq!(
            cross_format_depth_texel_bytes(vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D32_SFLOAT),
            Some(4)
        );
        assert_eq!(
            cross_format_depth_texel_bytes(vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT),
            Some(4)
        );
        assert_eq!(
            cross_format_depth_texel_bytes(vk::Format::D32_SFLOAT_S8_UINT, vk::Format::R32_SFLOAT),
            Some(4)
        );
        assert_eq!(
            cross_format_depth_texel_bytes(vk::Format::D16_UNORM_S8_UINT, vk::Format::D16_UNORM),
            Some(2)
        );
        assert_eq!(
            cross_format_depth_texel_bytes(vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT),
            None
        );
        assert_eq!(
            cross_format_depth_texel_bytes(vk::Format::R32_SFLOAT, vk::Format::R32_UINT),
            None
        );
        assert_eq!(
            cross_format_depth_texel_bytes(vk::Format::D24_UNORM_S8_UINT, vk::Format::D32_SFLOAT),
            None
        );
        assert_eq!(
            cross_format_depth_texel_bytes(vk::Format::D32_SFLOAT, vk::Format::D16_UNORM),
            None
        );
    }

    #[test]
    fn expands_multiple_copies_with_intervening_copy_barrier_for_scratch_reuse() {
        let scratch = BufferHandle::new(NonZeroU64::MIN);
        let first = ImageCopyOp {
            src: img(1),
            src_mip: 0,
            src_layer: 0,
            src_offset: [0, 0, 0],
            dst: img(2),
            dst_mip: 1,
            dst_layer: 0,
            dst_offset: [4, 8, 0],
            extent: [128, 64, 1],
        };
        let second = ImageCopyOp {
            src: img(3),
            src_mip: 0,
            src_layer: 1,
            src_offset: [0, 0, 0],
            dst: img(4),
            dst_mip: 0,
            dst_layer: 0,
            dst_offset: [0, 0, 0],
            extent: [64, 64, 1],
        };
        let barrier = RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
            src_stage: BarrierStage::Copy,
            dst_stage: BarrierStage::Copy,
        });
        let ops = [
            RecordedGpuOp::CopyImage(first),
            RecordedGpuOp::CopyImage(second),
        ];
        let expanded = expand_staged_depth_copies(&ops, scratch, |op| match *op {
            RecordedGpuOp::CopyImage(copy) => Some(copy),
            _ => None,
        });
        assert_eq!(
            expanded,
            vec![
                RecordedGpuOp::CopyImageToBuffer(BufferImageCopyOp {
                    buffer: scratch,
                    buffer_offset: 0,
                    row_length_texels: 0,
                    image_height_texels: 0,
                    image: first.src,
                    mip_level: first.src_mip,
                    array_layer: first.src_layer,
                    image_offset: first.src_offset,
                    image_extent: first.extent,
                }),
                barrier.clone(),
                RecordedGpuOp::CopyBufferToImage(BufferImageCopyOp {
                    buffer: scratch,
                    buffer_offset: 0,
                    row_length_texels: 0,
                    image_height_texels: 0,
                    image: first.dst,
                    mip_level: first.dst_mip,
                    array_layer: first.dst_layer,
                    image_offset: first.dst_offset,
                    image_extent: first.extent,
                }),
                barrier.clone(),
                RecordedGpuOp::CopyImageToBuffer(BufferImageCopyOp {
                    buffer: scratch,
                    buffer_offset: 0,
                    row_length_texels: 0,
                    image_height_texels: 0,
                    image: second.src,
                    mip_level: second.src_mip,
                    array_layer: second.src_layer,
                    image_offset: second.src_offset,
                    image_extent: second.extent,
                }),
                barrier,
                RecordedGpuOp::CopyBufferToImage(BufferImageCopyOp {
                    buffer: scratch,
                    buffer_offset: 0,
                    row_length_texels: 0,
                    image_height_texels: 0,
                    image: second.dst,
                    mip_level: second.dst_mip,
                    array_layer: second.dst_layer,
                    image_offset: second.dst_offset,
                    image_extent: second.extent,
                }),
            ]
        );
    }
}
