// SPDX-License-Identifier: MIT

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12ResourceDesc, effective_mip_levels,
    format_block_extent,
};
use crate::queue_flush::buffer_image_copy_bytes;
use crate::queue_ops::{TranslateOpsCtx, WrittenResources};
use crate::queue_ops_query::{CpuMirrorCopy, copy_cpu_mirror, translate_va_copy_or_query_op};
use crate::resource_subresource::mip_dimensions;
use crate::state::{ObjectTables, RecordedBufferImageCopy, RecordedCmdOp};
use crate::storage_companion::{needs_storage_companion, storage_image_resource};
use uvr_gfx_core::{
    BufferCopyOp, BufferImageCopyOp, ClearColorOp, ClearColorSubresourceOp, ClearDepthStencilOp,
    ClearDepthStencilSubresourceOp, FillBufferOp, ImageCopyOp, ImageHandle, MemoryBarrierOp,
    RecordedGpuOp, ResolveImageOp,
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
    tctx: TranslateOpsCtx<'_>,
    dst_resource: u64,
    src_resource: u64,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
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
            written.push_definite_image(dst_img);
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
    copy_cpu_mirror(
        tables,
        tctx.live_guest_mem,
        tctx.page_store,
        CpuMirrorCopy {
            dst_handle: dst_resource,
            dst_offset: 0,
            src_handle: src_resource,
            src_offset: 0,
            num_bytes: size,
        },
    );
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
        written.push_possible_buffer_range(dst_buf, 0, size);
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

#[derive(Clone, Copy)]
struct ResolveSubresourceTarget {
    resource: u64,
    mip_level: u32,
    array_layer: u32,
}

fn translate_resolve_subresource(
    tables: &ObjectTables,
    dst: ResolveSubresourceTarget,
    src: ResolveSubresourceTarget,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
) {
    let Some(src_res) = tables.resources.get(&src.resource) else {
        return;
    };
    let Some(dst_res) = tables.resources.get(&dst.resource) else {
        return;
    };
    let (Some(src_image), Some(dst_image)) = (src_res.gpu_image, dst_res.gpu_image) else {
        return;
    };
    let Some((src_w, src_h, _)) = mip_dimensions(&src_res.desc, src.mip_level) else {
        return;
    };
    let Some((dst_w, dst_h, _)) = mip_dimensions(&dst_res.desc, dst.mip_level) else {
        return;
    };
    if (src_w, src_h) != (dst_w, dst_h) {
        return;
    }
    written.push_definite_image(dst_image);
    gpu_ops.push(RecordedGpuOp::ResolveImage(ResolveImageOp {
        src_image,
        src_mip_level: src.mip_level,
        src_array_layer: src.array_layer,
        dst_image,
        dst_mip_level: dst.mip_level,
        dst_array_layer: dst.array_layer,
        width: src_w,
        height: src_h,
    }));
}

fn translate_copy_buffer_region(
    tables: &mut ObjectTables,
    tctx: TranslateOpsCtx<'_>,
    copy: CpuMirrorCopy,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
) {
    let (dst_resource, dst_offset, src_resource, src_offset, num_bytes) = (
        copy.dst_handle,
        copy.dst_offset,
        copy.src_handle,
        copy.src_offset,
        copy.num_bytes,
    );
    copy_cpu_mirror(tables, tctx.live_guest_mem, tctx.page_store, copy);
    if let (Some(src), Some(dst)) = (
        tables
            .resources
            .get(&src_resource)
            .and_then(|r| r.gpu_buffer),
        tables
            .resources
            .get(&dst_resource)
            .and_then(|r| r.gpu_buffer),
    ) {
        written.push_possible_buffer_range(dst, dst_offset, num_bytes);
        gpu_ops.push(RecordedGpuOp::CopyBuffer(BufferCopyOp {
            src,
            src_offset,
            dst,
            dst_offset,
            size: num_bytes,
        }));
    }
}

pub(crate) fn translate_copy_op(
    tables: &mut ObjectTables,
    tctx: TranslateOpsCtx<'_>,
    op_index: usize,
    op: &RecordedCmdOp,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    written: &mut WrittenResources,
) {
    match op {
        RecordedCmdOp::CopyBufferRegion {
            dst_resource,
            dst_offset,
            src_resource,
            src_offset,
            num_bytes,
        } => translate_copy_buffer_region(
            tables,
            tctx,
            CpuMirrorCopy {
                dst_handle: *dst_resource,
                dst_offset: *dst_offset,
                src_handle: *src_resource,
                src_offset: *src_offset,
                num_bytes: *num_bytes,
            },
            gpu_ops,
            written,
        ),
        RecordedCmdOp::CopyResource {
            dst_resource,
            src_resource,
        } => translate_copy_resource(tables, tctx, *dst_resource, *src_resource, gpu_ops, written),
        RecordedCmdOp::CopyBufferToImage(copy) => {
            if let Some(op) = translate_buffer_image_copy(tables, *copy) {
                written.push_definite_image(op.image);
                gpu_ops.push(RecordedGpuOp::CopyBufferToImage(op));
            }
        }
        RecordedCmdOp::CopyImageToBuffer(copy) => {
            if let Some(op) = translate_buffer_image_copy(tables, *copy) {
                let remaining = tables
                    .resources
                    .get(&copy.buffer_resource)
                    .map_or(0, |r| r.byte_size.saturating_sub(copy.buffer_offset));
                let size =
                    buffer_image_copy_bytes(tables, copy).map_or(remaining, |n| n.min(remaining));
                written.push_possible_buffer_range(op.buffer, op.buffer_offset, size);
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
                written.push_definite_image(dst);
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
        RecordedCmdOp::ResolveSubresource {
            dst_resource,
            dst_mip_level,
            dst_array_layer,
            src_resource,
            src_mip_level,
            src_array_layer,
        } => translate_resolve_subresource(
            tables,
            ResolveSubresourceTarget {
                resource: *dst_resource,
                mip_level: *dst_mip_level,
                array_layer: *dst_array_layer,
            },
            ResolveSubresourceTarget {
                resource: *src_resource,
                mip_level: *src_mip_level,
                array_layer: *src_array_layer,
            },
            gpu_ops,
            written,
        ),
        _ => translate_va_copy_or_query_op(tables, tctx, op_index, op, gpu_ops, written),
    }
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
            let target = storage_image_resource(tables, *resource);
            if target == *resource && needs_storage_companion(tables, *resource) {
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

#[cfg(test)]
#[path = "tests_gpu_buffer_write_remap.rs"]
mod gpu_write_remap_tests;
