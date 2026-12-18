// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BufferCopyOp, BufferImageCopyOp, ImageCopyOp, ImageHandle, RecordedGpuOp};
use uvr_guest_mem::GuestBuffer;

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12ResourceDesc, effective_mip_levels,
    format_block_extent,
};
use crate::queue_ops::WrittenImages;
use crate::resource_subresource::mip_dimensions;
use crate::state::{ObjectTables, RecordedBufferImageCopy, RecordedCmdOp};

fn copy_cpu_mirror(
    tables: &mut ObjectTables,
    dst_handle: u64,
    dst_offset: u64,
    src_handle: u64,
    src_offset: u64,
    num_bytes: u64,
) {
    let (Ok(len), Ok(src_off), Ok(dst_off)) = (
        usize::try_from(num_bytes),
        usize::try_from(src_offset),
        usize::try_from(dst_offset),
    ) else {
        return;
    };
    if len == 0 {
        return;
    }
    let Some(bytes) = tables.resources.get(&src_handle).and_then(|src| {
        src.cpu_backing
            .as_ref()
            .map_or_else(|| Some(vec![0u8; len]), |buf| buf.read_at(src_off, len))
    }) else {
        return;
    };
    if let Some(dst) = tables.resources.get_mut(&dst_handle) {
        if dst.cpu_backing.is_none()
            && let Ok(dst_len) = usize::try_from(dst.byte_size)
            && let Ok(buf) = GuestBuffer::new_zeroed(dst_len)
        {
            dst.cpu_backing = Some(buf);
        }
        if let Some(buf) = dst.cpu_backing.as_ref()
            && !buf.write_at(dst_off, &bytes)
        {
            eprintln!(
                "uvr-hle-d3d12x: CPU mirror copy out of bounds dst=0x{dst_handle:x} off={dst_off} len={len}"
            );
        }
    }
}

fn resource_array_layers(desc: &D3D12ResourceDesc) -> u32 {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.depth_or_array_size.max(1))
    }
}

fn collect_copy_resource_image_ops(
    src_img: ImageHandle,
    src_desc: &D3D12ResourceDesc,
    dst_img: ImageHandle,
    dst_desc: &D3D12ResourceDesc,
) -> Vec<ImageCopyOp> {
    let mip_count = effective_mip_levels(src_desc)
        .max(1)
        .min(effective_mip_levels(dst_desc).max(1));
    let layer_count = resource_array_layers(src_desc).min(resource_array_layers(dst_desc));
    let same_block = format_block_extent(src_desc.format) == format_block_extent(dst_desc.format);
    let mut ops =
        Vec::with_capacity(usize::try_from(mip_count.saturating_mul(layer_count)).unwrap_or(1));
    for layer in 0..layer_count {
        for mip in 0..mip_count {
            let Some((sw, sh, sd)) = mip_dimensions(src_desc, mip) else {
                continue;
            };
            let extent = if same_block {
                mip_dimensions(dst_desc, mip).map_or([sw, sh, sd], |(dw, dh, dd)| {
                    [sw.min(dw), sh.min(dh), sd.min(dd)]
                })
            } else {
                [sw, sh, sd]
            };
            ops.push(ImageCopyOp {
                src: src_img,
                src_mip: mip,
                src_layer: layer,
                src_offset: [0, 0, 0],
                dst: dst_img,
                dst_mip: mip,
                dst_layer: layer,
                dst_offset: [0, 0, 0],
                extent,
            });
        }
    }
    ops
}

fn translate_copy_resource(
    tables: &mut ObjectTables,
    dst_resource: u64,
    src_resource: u64,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    gpu_written_images: &mut WrittenImages,
) {
    let image_pair = match (
        tables.resources.get(&src_resource),
        tables.resources.get(&dst_resource),
    ) {
        (Some(src), Some(dst)) => match (src.gpu_image, dst.gpu_image) {
            (Some(src_img), Some(dst_img)) => Some((src_img, src.desc, dst_img, dst.desc)),
            _ => None,
        },
        _ => None,
    };
    if let Some((src_img, src_desc, dst_img, dst_desc)) = image_pair {
        let copies = collect_copy_resource_image_ops(src_img, &src_desc, dst_img, &dst_desc);
        if !copies.is_empty() {
            gpu_written_images.push(dst_img);
            for copy_op in copies {
                gpu_ops.push(RecordedGpuOp::CopyImage(copy_op));
            }
        }
        return;
    }
    let size = match (
        tables.resources.get(&src_resource),
        tables.resources.get(&dst_resource),
    ) {
        (Some(src), Some(dst)) => src.byte_size.min(dst.byte_size),
        _ => 0,
    };
    copy_cpu_mirror(tables, dst_resource, 0, src_resource, 0, size);
    if size > 0
        && let (Some(src_buf), Some(dst_buf)) = (
            tables
                .resources
                .get(&src_resource)
                .and_then(|r| r.gpu_buffer),
            tables
                .resources
                .get(&dst_resource)
                .and_then(|r| r.gpu_buffer),
        )
    {
        gpu_ops.push(RecordedGpuOp::CopyBuffer(BufferCopyOp {
            src: src_buf,
            src_offset: 0,
            dst: dst_buf,
            dst_offset: 0,
            size,
        }));
    }
}

fn translate_buffer_image_copy(
    tables: &ObjectTables,
    copy: RecordedBufferImageCopy,
) -> Option<BufferImageCopyOp> {
    let buffer = tables.resources.get(&copy.buffer_resource)?.gpu_buffer?;
    let image = tables.resources.get(&copy.image_resource)?.gpu_image?;
    Some(BufferImageCopyOp {
        buffer,
        buffer_offset: copy.buffer_offset,
        row_length_texels: copy.row_length_texels,
        image_height_texels: copy.image_height_texels,
        image,
        mip_level: copy.mip_level,
        array_layer: copy.array_layer,
        image_offset: copy.image_offset,
        image_extent: copy.image_extent,
    })
}

pub(crate) fn translate_copy_op(
    tables: &mut ObjectTables,
    op: &RecordedCmdOp,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    gpu_written_images: &mut WrittenImages,
) {
    match op {
        RecordedCmdOp::CopyBufferRegion {
            dst_resource,
            dst_offset,
            src_resource,
            src_offset,
            num_bytes,
        } => {
            copy_cpu_mirror(
                tables,
                *dst_resource,
                *dst_offset,
                *src_resource,
                *src_offset,
                *num_bytes,
            );
            if let (Some(src), Some(dst)) = (
                tables
                    .resources
                    .get(src_resource)
                    .and_then(|r| r.gpu_buffer),
                tables
                    .resources
                    .get(dst_resource)
                    .and_then(|r| r.gpu_buffer),
            ) {
                gpu_ops.push(RecordedGpuOp::CopyBuffer(BufferCopyOp {
                    src,
                    src_offset: *src_offset,
                    dst,
                    dst_offset: *dst_offset,
                    size: *num_bytes,
                }));
            }
        }
        RecordedCmdOp::CopyResource {
            dst_resource,
            src_resource,
        } => translate_copy_resource(
            tables,
            *dst_resource,
            *src_resource,
            gpu_ops,
            gpu_written_images,
        ),
        RecordedCmdOp::CopyBufferToImage(copy) => {
            if let Some(op) = translate_buffer_image_copy(tables, *copy) {
                gpu_written_images.push(op.image);
                gpu_ops.push(RecordedGpuOp::CopyBufferToImage(op));
            }
        }
        RecordedCmdOp::CopyImageToBuffer(copy) => {
            if let Some(op) = translate_buffer_image_copy(tables, *copy) {
                gpu_ops.push(RecordedGpuOp::CopyImageToBuffer(op));
            }
        }
        RecordedCmdOp::CopyImage {
            src_image,
            src_mip,
            src_layer,
            src_offset,
            dst_image,
            dst_mip,
            dst_layer,
            dst_offset,
            extent,
        } => {
            if let (Some(src), Some(dst)) = (
                tables.resources.get(src_image).and_then(|r| r.gpu_image),
                tables.resources.get(dst_image).and_then(|r| r.gpu_image),
            ) {
                gpu_written_images.push(dst);
                gpu_ops.push(RecordedGpuOp::CopyImage(ImageCopyOp {
                    src,
                    src_mip: *src_mip,
                    src_layer: *src_layer,
                    src_offset: *src_offset,
                    dst,
                    dst_mip: *dst_mip,
                    dst_layer: *dst_layer,
                    dst_offset: *dst_offset,
                    extent: *extent,
                }));
            }
        }
        _ => {}
    }
}
