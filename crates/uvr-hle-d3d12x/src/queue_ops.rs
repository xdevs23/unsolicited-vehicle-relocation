// SPDX-License-Identifier: MIT

#[path = "queue_ops_indirect.rs"]
pub(crate) mod indirect;

use std::collections::HashSet;

use uvr_gfx_core::{
    BufferHandle, ClearColorOp, ClearColorSubresourceOp, ClearDepthStencilOp,
    ClearDepthStencilSubresourceOp, DescriptorBindingWrite, DescriptorResourceRef, DrawIndexedOp,
    DrawMeshTasksOp, DrawOp, FillBufferOp, ImageHandle, ImageSubresourceRange, MemoryBarrierOp,
    PixelFormat, RecordedGpuOp, RenderingAttachment, RenderingPassOp, RenderingPassSubresourceOp,
};

use self::indirect::{IndirectEmitOut, IndirectTranslateTarget, translate_execute_indirect};
use crate::buffer_stride_table::BufferStrideBatch;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::queue_ops_copy::{fill_cpu_mirror, translate_copy_op};
use crate::queue_ops_draw::{DrawEmitOut, DrawTranslateCtx, emit_dispatch_ops, emit_draw_ops};
use crate::state::{
    CbvSrvUavDescriptor, ObjectTables, RecordedCmdOp, RecordedDrawState, RootBindingView,
};
use crate::uma_mirror::UmaStagingView;

pub(crate) struct TranslatedOps {
    pub ops: Vec<RecordedGpuOp>,
    pub written_images: Vec<ImageHandle>,
}

#[derive(Default)]
pub(crate) struct WrittenResources {
    seen_images: HashSet<ImageHandle>,
    images: Vec<ImageHandle>,
}

impl WrittenResources {
    pub(crate) fn push_image(&mut self, img: ImageHandle) {
        if self.seen_images.insert(img) {
            self.images.push(img);
        }
    }
}

fn push_written_resource_image(
    tables: &ObjectTables,
    res_handle: u64,
    written: &mut WrittenResources,
) {
    if let Some(img) = tables.resources.get(&res_handle).and_then(|r| r.gpu_image) {
        written.push_image(img);
    }
}

const DEFAULT_ATTACHMENT_SUBRESOURCE: ImageSubresourceRange = ImageSubresourceRange {
    base_mip: 0,
    mip_count: 1,
    base_layer: 0,
    layer_count: 0,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ActiveRenderPass {
    Whole(RenderingPassOp),
    Subresource(RenderingPassSubresourceOp),
}

impl ActiveRenderPass {
    pub(crate) const fn extent(&self) -> (u32, u32) {
        match self {
            Self::Whole(pass) => (pass.width, pass.height),
            Self::Subresource(pass) => (pass.width, pass.height),
        }
    }

    pub(crate) fn overlaps_descriptors(&self, writes: &[DescriptorBindingWrite]) -> bool {
        writes.iter().any(|write| {
            let DescriptorResourceRef::Image { image, .. } = write.resource else {
                return false;
            };
            match self {
                Self::Whole(pass) => {
                    pass.color_attachments.contains(&image) || pass.depth_stencil == Some(image)
                }
                Self::Subresource(pass) => {
                    pass.color_attachments.iter().any(|att| att.image == image)
                        || pass.depth_stencil.is_some_and(|att| att.image == image)
                }
            }
        })
    }

    pub(crate) fn into_begin_op(self) -> RecordedGpuOp {
        match self {
            Self::Whole(pass) => RecordedGpuOp::BeginRendering(pass),
            Self::Subresource(pass) => RecordedGpuOp::BeginRenderingSubresource(pass),
        }
    }
}

fn mip_scaled_extent(width: u64, height: u32, base_mip: u32) -> (u32, u32) {
    let w = width
        .max(1)
        .checked_shr(base_mip)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(1)
        .max(1);
    let h = height.max(1).checked_shr(base_mip).unwrap_or(1).max(1);
    (w, h)
}

pub(crate) fn build_rendering_pass(
    tables: &ObjectTables,
    state: &RecordedDrawState,
) -> Option<ActiveRenderPass> {
    let mut color_attachments = Vec::with_capacity(state.rtv_resources.len());
    let mut color_attachment_formats = Vec::with_capacity(state.rtv_resources.len());
    let mut color_subresources = Vec::with_capacity(state.rtv_resources.len());
    let mut extent: Option<(u32, u32)> = None;
    let mut has_subresource = false;
    for (idx, res_h) in state.rtv_resources.iter().enumerate() {
        if let Some(res_h) = res_h
            && let Some(res) = tables.resources.get(res_h)
            && let Some(img) = res.gpu_image
        {
            let fmt = state
                .pso_descriptor
                .color_formats
                .get(idx)
                .copied()
                .filter(|&f| f != PixelFormat::Unknown)
                .or_else(|| state.variant.bound_rtv_formats.get(idx).copied())
                .unwrap_or(PixelFormat::Unknown);
            let sub = state.rtv_subresources.get(idx).copied().flatten();
            has_subresource |= sub.is_some();
            let base_mip = sub.map_or(0, |s| s.base_mip);
            let att_extent = mip_scaled_extent(res.desc.width, res.desc.height, base_mip);
            extent = Some(extent.map_or(att_extent, |(ew, eh)| {
                (ew.min(att_extent.0), eh.min(att_extent.1))
            }));
            color_attachments.push(img);
            color_attachment_formats.push(fmt);
            color_subresources.push(sub.unwrap_or(DEFAULT_ATTACHMENT_SUBRESOURCE));
        }
    }
    let depth_stencil = state
        .dsv_resource
        .and_then(|res_h| tables.resources.get(&res_h))
        .and_then(|res| {
            let img = res.gpu_image?;
            let sub = state.dsv_subresource;
            has_subresource |= sub.is_some();
            let base_mip = sub.map_or(0, |s| s.base_mip);
            let att_extent = mip_scaled_extent(res.desc.width, res.desc.height, base_mip);
            extent = Some(extent.map_or(att_extent, |(ew, eh)| {
                (ew.min(att_extent.0), eh.min(att_extent.1))
            }));
            Some((img, sub.unwrap_or(DEFAULT_ATTACHMENT_SUBRESOURCE)))
        });
    if color_attachments.is_empty() && depth_stencil.is_none() {
        return None;
    }
    let (width, height) = extent.unwrap_or((1, 1));
    if has_subresource {
        let color_atts = color_attachments
            .into_iter()
            .zip(color_attachment_formats)
            .zip(color_subresources)
            .map(|((image, format), subresource)| RenderingAttachment {
                image,
                format,
                subresource,
            })
            .collect();
        let ds_att = depth_stencil.map(|(image, subresource)| RenderingAttachment {
            image,
            format: state.variant.bound_dsv_format,
            subresource,
        });
        Some(ActiveRenderPass::Subresource(RenderingPassSubresourceOp {
            color_attachments: color_atts,
            depth_stencil: ds_att,
            width,
            height,
        }))
    } else {
        Some(ActiveRenderPass::Whole(RenderingPassOp {
            color_attachments,
            color_attachment_formats,
            depth_stencil: depth_stencil.map(|(image, _)| image),
            width,
            height,
        }))
    }
}

fn translate_clear_or_barrier_op(
    tables: &mut ObjectTables,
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
            if let Some(image) = tables.resources.get(resource).and_then(|r| r.gpu_image) {
                written.push_image(image);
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
                written.push_image(image);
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

pub(crate) fn collect_uav_image_writes(
    tables: &ObjectTables,
    desc_cache: &mut DescriptorTableCache,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
    written: &mut WrittenResources,
) {
    desc_cache.visit_resource_tables(tables, bindings, live_guest_mem, |desc| {
        if let CbvSrvUavDescriptor::Image {
            resource_handle,
            is_uav: true,
            ..
        } = desc
        {
            push_written_resource_image(tables, resource_handle, written);
        }
    });
}

pub(crate) fn collect_draw_written_resources(
    tables: &ObjectTables,
    desc_cache: &mut DescriptorTableCache,
    state: &RecordedDrawState,
    live_guest_mem: bool,
    written: &mut WrittenResources,
) {
    for res_h in state.rtv_resources.iter().flatten() {
        push_written_resource_image(tables, *res_h, written);
    }
    if let Some(dsv_h) = state.dsv_resource {
        push_written_resource_image(tables, dsv_h, written);
    }
    collect_uav_image_writes(
        tables,
        desc_cache,
        state.root_bindings(),
        live_guest_mem,
        written,
    );
}

pub(crate) fn close_active_pass(
    active_pass: &mut Option<ActiveRenderPass>,
    gpu_ops: &mut Vec<RecordedGpuOp>,
) {
    if active_pass.take().is_some() {
        gpu_ops.push(RecordedGpuOp::EndRendering);
    }
}

fn extract_draw_cmd(op: &RecordedCmdOp) -> Option<(&RecordedDrawState, RecordedGpuOp)> {
    match op {
        RecordedCmdOp::Draw {
            state,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => Some((
            state,
            RecordedGpuOp::Draw(DrawOp {
                vertex_count: *vertex_count,
                instance_count: *instance_count,
                first_vertex: *first_vertex,
                first_instance: *first_instance,
            }),
        )),
        RecordedCmdOp::DrawIndexed {
            state,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        } => Some((
            state,
            RecordedGpuOp::DrawIndexed(DrawIndexedOp {
                index_count: *index_count,
                instance_count: *instance_count,
                first_index: *first_index,
                vertex_offset: *vertex_offset,
                first_instance: *first_instance,
            }),
        )),
        RecordedCmdOp::DispatchMesh {
            state,
            group_x,
            group_y,
            group_z,
        } => Some((
            state,
            RecordedGpuOp::DrawMeshTasks(DrawMeshTasksOp {
                group_x: *group_x,
                group_y: *group_y,
                group_z: *group_z,
            }),
        )),
        _ => None,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TranslateOpsCtx<'a> {
    pub dev_handle: u64,
    pub uma_staging: Option<UmaStagingView<'a>>,
    pub global_va_table: Option<(BufferHandle, u64)>,
    pub live_guest_mem: bool,
}

pub(crate) fn translate_recorded_ops(
    tables: &mut ObjectTables,
    tctx: TranslateOpsCtx<'_>,
    recorded_ops: &[RecordedCmdOp],
    desc_cache: &mut DescriptorTableCache,
    stride_batch: &mut BufferStrideBatch,
) -> TranslatedOps {
    let mut gpu_ops = Vec::with_capacity(recorded_ops.len());
    let mut written = WrittenResources::default();
    let mut active_pass: Option<ActiveRenderPass> = None;
    for (op_index, op) in recorded_ops.iter().enumerate() {
        if matches!(op, RecordedCmdOp::WriteValue { .. }) {
            continue;
        }
        if let Some((state, draw_cmd)) = extract_draw_cmd(op) {
            let ctx = DrawTranslateCtx {
                tables,
                dev_handle: tctx.dev_handle,
                uma_staging: tctx.uma_staging,
                global_va_table: tctx.global_va_table,
                live_guest_mem: tctx.live_guest_mem,
            };
            let mut draw_out = DrawEmitOut {
                desc_cache,
                active_pass: &mut active_pass,
                stride_batch,
                gpu_ops: &mut gpu_ops,
            };
            if emit_draw_ops(ctx, op_index, state, draw_cmd, &mut draw_out) {
                collect_draw_written_resources(
                    tables,
                    desc_cache,
                    state,
                    tctx.live_guest_mem,
                    &mut written,
                );
            }
            continue;
        }
        if let RecordedCmdOp::ExecuteIndirect(indirect) = op {
            let mut ind_out = IndirectEmitOut {
                desc_cache,
                active_pass: &mut active_pass,
                stride_batch,
                gpu_ops: &mut gpu_ops,
                written: &mut written,
            };
            translate_execute_indirect(
                tables,
                IndirectTranslateTarget {
                    dev_handle: tctx.dev_handle,
                    op_index,
                    uma_staging: tctx.uma_staging,
                    global_va_table: tctx.global_va_table,
                    live_guest_mem: tctx.live_guest_mem,
                },
                indirect,
                &mut ind_out,
            );
            continue;
        }
        close_active_pass(&mut active_pass, &mut gpu_ops);
        match op {
            RecordedCmdOp::Dispatch(state) => {
                let ctx = DrawTranslateCtx {
                    tables,
                    dev_handle: tctx.dev_handle,
                    uma_staging: tctx.uma_staging,
                    global_va_table: tctx.global_va_table,
                    live_guest_mem: tctx.live_guest_mem,
                };
                if emit_dispatch_ops(ctx, desc_cache, state, stride_batch, &mut gpu_ops) {
                    collect_uav_image_writes(
                        tables,
                        desc_cache,
                        state.root_bindings(),
                        tctx.live_guest_mem,
                        &mut written,
                    );
                }
            }
            RecordedCmdOp::ClearColor { .. }
            | RecordedCmdOp::FillBuffer { .. }
            | RecordedCmdOp::ClearDepthStencil { .. }
            | RecordedCmdOp::MemoryBarrier { .. } => {
                translate_clear_or_barrier_op(tables, op, &mut gpu_ops, &mut written);
            }
            _ => translate_copy_op(tables, op, &mut gpu_ops, &mut written),
        }
    }
    close_active_pass(&mut active_pass, &mut gpu_ops);
    TranslatedOps {
        ops: gpu_ops,
        written_images: written.images,
    }
}
