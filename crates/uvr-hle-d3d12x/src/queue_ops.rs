// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use uvr_gfx_core::{
    BufferCopyOp, BufferImageCopyOp, ClearColorOp, ClearDepthStencilOp, DrawIndexedOp, DrawOp,
    ImageCopyOp, ImageHandle, MemoryBarrierOp, RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;

use crate::abi::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
use crate::queue_ops_descriptors::collect_table_descriptors;
use crate::queue_ops_draw::{DrawTranslateCtx, emit_dispatch_ops, emit_draw_ops};
use crate::state::{
    CbvSrvUavDescriptor, ObjectTables, RecordedBufferImageCopy, RecordedCmdOp, RecordedDrawState,
};
use crate::uma_mirror::UmaStagingView;

pub(crate) struct TranslatedOps {
    pub gpu_ops: Vec<RecordedGpuOp>,
    pub gpu_written_images: Vec<ImageHandle>,
}

#[derive(Default)]
struct WrittenImages {
    seen: HashSet<ImageHandle>,
    list: Vec<ImageHandle>,
}

impl WrittenImages {
    fn push(&mut self, img: ImageHandle) {
        if self.seen.insert(img) {
            self.list.push(img);
        }
    }
}

fn push_written_resource_image(tables: &ObjectTables, res_handle: u64, out: &mut WrittenImages) {
    if let Some(img) = tables.resources.get(&res_handle).and_then(|r| r.gpu_image) {
        out.push(img);
    }
}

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

fn translate_copy_resource(
    tables: &mut ObjectTables,
    dst_resource: u64,
    src_resource: u64,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    gpu_written_images: &mut WrittenImages,
) {
    let image_copy = match (
        tables.resources.get(&src_resource),
        tables.resources.get(&dst_resource),
    ) {
        (Some(src), Some(dst)) => match (src.gpu_image, dst.gpu_image) {
            (Some(src_img), Some(dst_img)) => {
                let w = u32::try_from(src.desc.width.min(dst.desc.width))
                    .unwrap_or(1)
                    .max(1);
                let h = src.desc.height.min(dst.desc.height).max(1);
                let d = if src.desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                    u32::from(
                        src.desc
                            .depth_or_array_size
                            .min(dst.desc.depth_or_array_size),
                    )
                    .max(1)
                } else {
                    1
                };
                Some(ImageCopyOp {
                    src: src_img,
                    src_mip: 0,
                    src_layer: 0,
                    src_offset: [0, 0, 0],
                    dst: dst_img,
                    dst_mip: 0,
                    dst_layer: 0,
                    dst_offset: [0, 0, 0],
                    extent: [w, h, d],
                })
            }
            _ => None,
        },
        _ => None,
    };
    if let Some(copy_op) = image_copy {
        gpu_written_images.push(copy_op.dst);
        gpu_ops.push(RecordedGpuOp::CopyImage(copy_op));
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

fn translate_copy_op(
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

fn translate_clear_or_barrier_op(
    tables: &ObjectTables,
    op: &RecordedCmdOp,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    gpu_written_images: &mut WrittenImages,
) {
    match op {
        RecordedCmdOp::ClearColor {
            resource,
            view_format,
            color,
            rects,
        } => {
            if let Some(image) = tables.resources.get(resource).and_then(|r| r.gpu_image) {
                gpu_written_images.push(image);
                gpu_ops.push(RecordedGpuOp::ClearColorImage(ClearColorOp {
                    image,
                    view_format: *view_format,
                    color: *color,
                    rects: rects.clone(),
                }));
            }
        }
        RecordedCmdOp::ClearDepthStencil {
            resource,
            depth,
            stencil,
            rects,
        } => {
            if let Some(image) = tables.resources.get(resource).and_then(|r| r.gpu_image) {
                gpu_written_images.push(image);
                gpu_ops.push(RecordedGpuOp::ClearDepthStencilImage(ClearDepthStencilOp {
                    image,
                    depth: *depth,
                    stencil: *stencil,
                    rects: rects.clone(),
                }));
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

fn collect_uav_table_writes(
    tables: &ObjectTables,
    dev_handle: u64,
    root_tables: &[(u32, u64)],
    live_guest_mem: bool,
    slot_limit: Option<u32>,
    gpu_written_images: &mut WrittenImages,
) {
    for &(_, base_gpu_handle) in root_tables {
        for (_, desc) in collect_table_descriptors(
            tables,
            dev_handle,
            base_gpu_handle,
            live_guest_mem,
            slot_limit,
        ) {
            if let CbvSrvUavDescriptor::Image {
                resource_handle,
                is_uav: true,
                ..
            } = desc
            {
                push_written_resource_image(tables, resource_handle, gpu_written_images);
            }
        }
    }
}

fn collect_draw_written_images(
    tables: &ObjectTables,
    dev_handle: u64,
    state: &RecordedDrawState,
    live_guest_mem: bool,
    gpu_written_images: &mut WrittenImages,
) {
    for res_h in state.rtv_resources.iter().flatten() {
        push_written_resource_image(tables, *res_h, gpu_written_images);
    }
    if let Some(dsv_h) = state.dsv_resource {
        push_written_resource_image(tables, dsv_h, gpu_written_images);
    }
    let slot_limit =
        tables.resolved_pipeline_slot_limit(dev_handle, state.pipeline_digest, &state.variant);
    collect_uav_table_writes(
        tables,
        dev_handle,
        &state.root_tables,
        live_guest_mem,
        slot_limit,
        gpu_written_images,
    );
}

pub(crate) fn translate_recorded_ops(
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    uma_staging: Option<UmaStagingView<'_>>,
    live_guest_mem: bool,
) -> TranslatedOps {
    let mut gpu_ops = Vec::with_capacity(recorded_ops.len());
    let mut gpu_written_images = WrittenImages::default();
    for (op_index, op) in recorded_ops.iter().enumerate() {
        match op {
            RecordedCmdOp::Draw {
                state,
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                if emit_draw_ops(
                    DrawTranslateCtx::new(tables, dev_handle, uma_staging, live_guest_mem),
                    op_index,
                    state,
                    RecordedGpuOp::Draw(DrawOp {
                        vertex_count: *vertex_count,
                        instance_count: *instance_count,
                        first_vertex: *first_vertex,
                        first_instance: *first_instance,
                    }),
                    &mut gpu_ops,
                ) {
                    collect_draw_written_images(
                        tables,
                        dev_handle,
                        state,
                        live_guest_mem,
                        &mut gpu_written_images,
                    );
                }
            }
            RecordedCmdOp::DrawIndexed {
                state,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                if emit_draw_ops(
                    DrawTranslateCtx::new(tables, dev_handle, uma_staging, live_guest_mem),
                    op_index,
                    state,
                    RecordedGpuOp::DrawIndexed(DrawIndexedOp {
                        index_count: *index_count,
                        instance_count: *instance_count,
                        first_index: *first_index,
                        vertex_offset: *vertex_offset,
                        first_instance: *first_instance,
                    }),
                    &mut gpu_ops,
                ) {
                    collect_draw_written_images(
                        tables,
                        dev_handle,
                        state,
                        live_guest_mem,
                        &mut gpu_written_images,
                    );
                }
            }
            RecordedCmdOp::Dispatch(state) => {
                if emit_dispatch_ops(
                    DrawTranslateCtx::new(tables, dev_handle, uma_staging, live_guest_mem),
                    state,
                    &mut gpu_ops,
                ) {
                    let slot_limit = tables.resolved_pipeline_slot_limit(
                        dev_handle,
                        state.pipeline_digest,
                        &state.variant,
                    );
                    collect_uav_table_writes(
                        tables,
                        dev_handle,
                        &state.root_tables,
                        live_guest_mem,
                        slot_limit,
                        &mut gpu_written_images,
                    );
                }
            }
            RecordedCmdOp::ClearColor { .. }
            | RecordedCmdOp::ClearDepthStencil { .. }
            | RecordedCmdOp::MemoryBarrier { .. } => {
                translate_clear_or_barrier_op(tables, op, &mut gpu_ops, &mut gpu_written_images);
            }
            _ => translate_copy_op(tables, op, &mut gpu_ops, &mut gpu_written_images),
        }
    }
    TranslatedOps {
        gpu_ops,
        gpu_written_images: gpu_written_images.list,
    }
}
