// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, DescriptorBindingKind, GfxOperation, GpuCapabilities, GpuFeatureFlags,
    ImageHandle, IndexBufferBind, PipelineHandle, RecordedGpuOp, SamplerHeapSetHandle,
    SubmissionTicket,
};

use crate::buffer::BufferTable;
use crate::command_barrier::{
    ImageTransition, inter_submission_barrier, record_memory_barrier, transition_image_layout,
};
use crate::command_clear::{
    record_clear_color, record_clear_color_subresource, record_clear_depth_stencil,
    record_clear_depth_stencil_subresource,
};
use crate::command_descriptor_bind::record_bind_descriptors;
use crate::command_indirect::{
    record_dispatch_indirect, record_draw_indexed_indirect, record_draw_indirect,
    record_draw_mesh_tasks, record_draw_mesh_tasks_indirect,
};
use crate::command_render::{
    record_begin_rendering, record_begin_rendering_subresource, record_bind_vertex_buffers,
    record_push_constants,
};
use crate::command_transfer::{
    record_buffer_image_copy, record_copy_buffer, record_fill_buffer, record_image_copy,
    record_resolve_image,
};
use crate::command_viewport::{record_scissors, record_viewports};
use crate::descriptor_arena::DescriptorPoolArena;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::pipeline_table::PipelineTable;
use crate::queue_tickets::QueueTicketSet;
use crate::sampler::{SamplerCache, SamplerDeviceCaps};
use crate::sampler_heap_set::SamplerHeapSetPool;
use crate::sync::CompletionEngine;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullDescriptorSupport {
    Disabled,
    Enabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewportCountMode {
    FixedSingle,
    DynamicWithCount,
}

impl ViewportCountMode {
    #[must_use]
    pub const fn is_dynamic(self) -> bool {
        matches!(self, Self::DynamicWithCount)
    }
}

impl NullDescriptorSupport {
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDescriptorLimits {
    pub min_uniform_offset_alignment: u64,
    pub min_storage_offset_alignment: u64,
    pub max_uniform_buffer_range: u64,
    pub max_storage_buffer_range: u64,
}

impl BufferDescriptorLimits {
    #[must_use]
    pub const fn for_kind(self, kind: DescriptorBindingKind) -> Option<(u64, u64)> {
        match kind {
            DescriptorBindingKind::UniformBuffer => Some((
                self.min_uniform_offset_alignment,
                self.max_uniform_buffer_range,
            )),
            DescriptorBindingKind::StorageBuffer => Some((
                self.min_storage_offset_alignment,
                self.max_storage_buffer_range,
            )),
            DescriptorBindingKind::SampledTexture
            | DescriptorBindingKind::StorageTexture
            | DescriptorBindingKind::Sampler => None,
        }
    }
}

pub struct RecordCommandArgs<'a> {
    pub device: &'a ash::Device,
    pub mesh_shader: Option<&'a ash::ext::mesh_shader::Device>,
    pub capabilities: &'a GpuCapabilities,
    pub completion: &'a CompletionEngine,
    pub cmd_buf: vk::CommandBuffer,
    pub use_sync2: bool,
    pub viewport_mode: ViewportCountMode,
    pub null_descriptor: NullDescriptorSupport,
    pub buffer_descriptor_limits: BufferDescriptorLimits,
    pub transfer_only: bool,
    pub default_sampler: vk::Sampler,
    pub samplers: &'a mut SamplerCache,
    pub sampler_caps: SamplerDeviceCaps,
    pub sampler_heaps: &'a mut SamplerHeapSetPool,
    pub descriptor_arena: &'a mut DescriptorPoolArena,
    pub buffers: &'a BufferTable,
    pub images: &'a mut ImageTable,
    pub pipelines: &'a PipelineTable,
    pub ops: &'a [RecordedGpuOp],
    pub wait_tickets: &'a [SubmissionTicket],
}

pub struct RecordedBatchOutcome {
    pub all_waits: QueueTicketSet,
    pub touched_buffers: Vec<BufferHandle>,
    pub touched_images: Vec<ImageHandle>,
    pub touched_pipelines: Vec<PipelineHandle>,
    pub touched_sampler_heaps: Vec<SamplerHeapSetHandle>,
    pub final_layouts: HashMap<ImageHandle, vk::ImageLayout>,
}

pub struct RecordState<'a> {
    pub device: &'a ash::Device,
    pub mesh_shader: Option<&'a ash::ext::mesh_shader::Device>,
    pub capabilities: &'a GpuCapabilities,
    pub completion: &'a CompletionEngine,
    pub cmd_buf: vk::CommandBuffer,
    pub use_sync2: bool,
    pub viewport_mode: ViewportCountMode,
    pub null_descriptor: NullDescriptorSupport,
    pub buffer_descriptor_limits: BufferDescriptorLimits,
    pub transfer_only: bool,
    pub default_sampler: vk::Sampler,
    pub samplers: &'a mut SamplerCache,
    pub sampler_caps: SamplerDeviceCaps,
    pub sampler_heaps: &'a mut SamplerHeapSetPool,
    pub descriptor_arena: &'a mut DescriptorPoolArena,
    pub buffers: &'a BufferTable,
    pub images: &'a mut ImageTable,
    pub pipelines: &'a PipelineTable,
    pub in_render_pass: bool,
    pub all_waits: QueueTicketSet,
    pub touched_buffers: Vec<BufferHandle>,
    pub touched_images: Vec<ImageHandle>,
    pub touched_pipelines: Vec<PipelineHandle>,
    pub touched_sampler_heaps: Vec<SamplerHeapSetHandle>,
    pub layouts: HashMap<ImageHandle, vk::ImageLayout>,
}

impl RecordState<'_> {
    pub fn close_render_pass(&mut self) {
        if self.in_render_pass {
            // SAFETY: `self.cmd_buf` is recording inside an active dynamic rendering pass.
            unsafe { self.device.cmd_end_rendering(self.cmd_buf) };
            self.in_render_pass = false;
        }
    }

    pub fn note_tickets(&mut self, tickets: QueueTicketSet) -> Result<(), VulkanError> {
        self.all_waits
            .merge(tickets.pending_tickets(self.completion)?);
        Ok(())
    }

    pub fn current_layout(&self, handle: ImageHandle, stored: vk::ImageLayout) -> vk::ImageLayout {
        self.layouts.get(&handle).copied().unwrap_or(stored)
    }

    pub fn transition_image(
        &mut self,
        handle: ImageHandle,
        new_layout: vk::ImageLayout,
    ) -> Result<(), VulkanError> {
        let img = self.images.get(handle)?;
        let old_layout = self.current_layout(handle, img.current_layout);
        transition_image_layout(
            self.device,
            self.cmd_buf,
            self.use_sync2,
            self.transfer_only,
            ImageTransition {
                image: img.image,
                aspect: img.aspect,
                old_layout,
                new_layout,
            },
        );
        self.layouts.extend([(handle, new_layout)]);
        Ok(())
    }
}

pub(crate) const fn reject_if_transfer_only(transfer_only: bool) -> Result<(), VulkanError> {
    if transfer_only {
        Err(VulkanError::driver(
            GfxOperation::RecordCommands,
            vk::Result::ERROR_FEATURE_NOT_PRESENT,
        ))
    } else {
        Ok(())
    }
}

fn record_bind_pipeline(
    rec: &mut RecordState<'_>,
    bind_point: vk::PipelineBindPoint,
    handle: PipelineHandle,
) -> Result<(), VulkanError> {
    reject_if_transfer_only(rec.transfer_only)?;
    let bundle = rec.pipelines.lookup_pipeline_bundle(handle)?;
    rec.touched_pipelines.push(handle);
    // SAFETY: `rec.cmd_buf` is recording and `bundle.pipeline` is a live pipeline matching `bind_point`.
    unsafe {
        rec.device
            .cmd_bind_pipeline(rec.cmd_buf, bind_point, bundle.pipeline);
    }
    Ok(())
}

fn record_bind_index_buffer(
    rec: &mut RecordState<'_>,
    bind: IndexBufferBind,
) -> Result<(), VulkanError> {
    let record = rec.buffers.get(bind.buffer)?;
    let vk_buf = record.buffer;
    let tickets = record.tickets;
    rec.note_tickets(tickets)?;
    rec.touched_buffers.push(bind.buffer);
    let index_type = if bind.index_32bit {
        vk::IndexType::UINT32
    } else {
        vk::IndexType::UINT16
    };
    // SAFETY: `rec.cmd_buf` is recording and `vk_buf` is a live buffer handle.
    unsafe {
        rec.device
            .cmd_bind_index_buffer(rec.cmd_buf, vk_buf, bind.offset, index_type);
    }
    Ok(())
}

fn clamp_depth_bound(val: f32) -> f32 {
    if val.is_nan() || val <= 0.0 {
        0.0
    } else {
        val.min(1.0)
    }
}

fn sanitize_depth_bounds(min: f32, max: f32) -> (f32, f32) {
    (clamp_depth_bound(min), clamp_depth_bound(max))
}

fn record_draw_or_dispatch(rec: &mut RecordState<'_>, op: &RecordedGpuOp) {
    match op {
        RecordedGpuOp::Draw(draw) => {
            // SAFETY: `rec.cmd_buf` is recording with draw parameters supplied by the caller.
            unsafe {
                rec.device.cmd_draw(
                    rec.cmd_buf,
                    draw.vertex_count,
                    draw.instance_count,
                    draw.first_vertex,
                    draw.first_instance,
                );
            }
        }
        RecordedGpuOp::DrawIndexed(draw) => {
            // SAFETY: `rec.cmd_buf` is recording with indexed draw parameters supplied by the caller.
            unsafe {
                rec.device.cmd_draw_indexed(
                    rec.cmd_buf,
                    draw.index_count,
                    draw.instance_count,
                    draw.first_index,
                    draw.vertex_offset,
                    draw.first_instance,
                );
            }
        }
        RecordedGpuOp::Dispatch(dispatch) => {
            rec.close_render_pass();
            // SAFETY: `rec.cmd_buf` is recording outside any render pass.
            unsafe {
                rec.device.cmd_dispatch(
                    rec.cmd_buf,
                    dispatch.group_x,
                    dispatch.group_y,
                    dispatch.group_z,
                );
            }
        }
        _ => {}
    }
}

fn record_dynamic_state_op(rec: &RecordState<'_>, op: &RecordedGpuOp) -> Result<(), VulkanError> {
    match op {
        RecordedGpuOp::SetViewport(vp) => record_viewports(rec, std::slice::from_ref(vp)),
        RecordedGpuOp::SetViewports(vps) => record_viewports(rec, vps),
        RecordedGpuOp::SetScissor(sc) => record_scissors(rec, std::slice::from_ref(sc)),
        RecordedGpuOp::SetScissors(scissors) => record_scissors(rec, scissors),
        RecordedGpuOp::SetStencilReference(reference) => {
            reject_if_transfer_only(rec.transfer_only)?;
            // SAFETY: `rec.cmd_buf` is recording and graphics pipelines declare `STENCIL_REFERENCE` dynamic.
            unsafe {
                rec.device.cmd_set_stencil_reference(
                    rec.cmd_buf,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    *reference,
                );
            }
            Ok(())
        }
        RecordedGpuOp::SetBlendConstants(constants) => {
            reject_if_transfer_only(rec.transfer_only)?;
            // SAFETY: `rec.cmd_buf` is recording and graphics pipelines declare `BLEND_CONSTANTS` dynamic.
            unsafe { rec.device.cmd_set_blend_constants(rec.cmd_buf, constants) };
            Ok(())
        }
        RecordedGpuOp::SetDepthBounds { min, max } => {
            reject_if_transfer_only(rec.transfer_only)?;
            if rec
                .capabilities
                .features
                .contains(GpuFeatureFlags::DEPTH_BOUNDS)
            {
                let (min_bound, max_bound) = sanitize_depth_bounds(*min, *max);
                // SAFETY: `rec.cmd_buf` is recording, `DEPTH_BOUNDS` is enabled with dynamic state, and both bounds are clamped to `[0.0, 1.0]`.
                unsafe {
                    rec.device
                        .cmd_set_depth_bounds(rec.cmd_buf, min_bound, max_bound);
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn record_single_op(
    rec: &mut RecordState<'_>,
    op: &RecordedGpuOp,
    upcoming: &[RecordedGpuOp],
) -> Result<(), VulkanError> {
    match op {
        RecordedGpuOp::CopyBuffer(copy) => record_copy_buffer(rec, *copy),
        RecordedGpuOp::FillBuffer(fill) => record_fill_buffer(rec, *fill),
        RecordedGpuOp::CopyBufferToImage(copy) => record_buffer_image_copy(rec, *copy, true),
        RecordedGpuOp::CopyImageToBuffer(copy) => record_buffer_image_copy(rec, *copy, false),
        RecordedGpuOp::CopyImage(copy) => record_image_copy(rec, *copy),
        RecordedGpuOp::ResolveImage(resolve) => {
            reject_if_transfer_only(rec.transfer_only)?;
            record_resolve_image(rec, *resolve)
        }
        RecordedGpuOp::ClearColorImage(clear) => record_clear_color(rec, clear),
        RecordedGpuOp::ClearColorSubresource(clear) => {
            record_clear_color_subresource(rec, &clear.clear, clear.subresource)
        }
        RecordedGpuOp::ClearDepthStencilImage(clear) => record_clear_depth_stencil(rec, clear),
        RecordedGpuOp::ClearDepthStencilSubresource(clear) => {
            record_clear_depth_stencil_subresource(rec, &clear.clear, clear.subresource)
        }
        RecordedGpuOp::BeginRendering(pass) => {
            reject_if_transfer_only(rec.transfer_only)?;
            record_begin_rendering(rec, pass, upcoming)
        }
        RecordedGpuOp::BeginRenderingSubresource(pass) => {
            reject_if_transfer_only(rec.transfer_only)?;
            record_begin_rendering_subresource(rec, pass, upcoming)
        }
        RecordedGpuOp::EndRendering => {
            reject_if_transfer_only(rec.transfer_only)?;
            rec.close_render_pass();
            Ok(())
        }
        RecordedGpuOp::SetViewport(_)
        | RecordedGpuOp::SetViewports(_)
        | RecordedGpuOp::SetScissor(_)
        | RecordedGpuOp::SetScissors(_)
        | RecordedGpuOp::SetStencilReference(_)
        | RecordedGpuOp::SetBlendConstants(_)
        | RecordedGpuOp::SetDepthBounds { .. } => record_dynamic_state_op(rec, op),
        RecordedGpuOp::BindGraphicsPipeline(handle) => {
            record_bind_pipeline(rec, vk::PipelineBindPoint::GRAPHICS, *handle)
        }
        RecordedGpuOp::BindComputePipeline(handle) => {
            record_bind_pipeline(rec, vk::PipelineBindPoint::COMPUTE, *handle)
        }
        RecordedGpuOp::BindVertexBuffers {
            first_binding,
            buffers,
        } => {
            reject_if_transfer_only(rec.transfer_only)?;
            record_bind_vertex_buffers(rec, *first_binding, buffers)
        }
        RecordedGpuOp::BindIndexBuffer(bind) => {
            reject_if_transfer_only(rec.transfer_only)?;
            record_bind_index_buffer(rec, *bind)
        }
        RecordedGpuOp::PushConstants(push) => {
            reject_if_transfer_only(rec.transfer_only)?;
            record_push_constants(rec, push)
        }
        RecordedGpuOp::BindDescriptors(bind) => {
            reject_if_transfer_only(rec.transfer_only)?;
            record_bind_descriptors(rec, bind)
        }
        RecordedGpuOp::Draw(_) | RecordedGpuOp::DrawIndexed(_) | RecordedGpuOp::Dispatch(_) => {
            reject_if_transfer_only(rec.transfer_only)?;
            record_draw_or_dispatch(rec, op);
            Ok(())
        }
        RecordedGpuOp::DrawIndirect(op) => record_draw_indirect(rec, *op),
        RecordedGpuOp::DrawIndexedIndirect(op) => record_draw_indexed_indirect(rec, *op),
        RecordedGpuOp::DispatchIndirect(op) => record_dispatch_indirect(rec, *op),
        RecordedGpuOp::DrawMeshTasks(op) => record_draw_mesh_tasks(rec, *op),
        RecordedGpuOp::DrawMeshTasksIndirect(op) => record_draw_mesh_tasks_indirect(rec, *op),
        RecordedGpuOp::MemoryBarrier(barrier) => {
            rec.close_render_pass();
            record_memory_barrier(
                rec.device,
                rec.cmd_buf,
                rec.use_sync2,
                rec.transfer_only,
                *barrier,
            );
            Ok(())
        }
    }
}

pub fn record_command_ops(
    args: &mut RecordCommandArgs<'_>,
) -> Result<RecordedBatchOutcome, VulkanError> {
    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `args.cmd_buf` was reset or freshly allocated and belongs to `args.device`.
    unsafe { args.device.begin_command_buffer(args.cmd_buf, &begin_info) }
        .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;

    let mut rec = RecordState {
        device: args.device,
        mesh_shader: args.mesh_shader,
        capabilities: args.capabilities,
        completion: args.completion,
        cmd_buf: args.cmd_buf,
        use_sync2: args.use_sync2,
        viewport_mode: args.viewport_mode,
        null_descriptor: args.null_descriptor,
        buffer_descriptor_limits: args.buffer_descriptor_limits,
        transfer_only: args.transfer_only,
        default_sampler: args.default_sampler,
        samplers: args.samplers,
        sampler_caps: args.sampler_caps,
        sampler_heaps: args.sampler_heaps,
        descriptor_arena: args.descriptor_arena,
        buffers: args.buffers,
        images: args.images,
        pipelines: args.pipelines,
        in_render_pass: false,
        all_waits: QueueTicketSet::from_slice(args.wait_tickets),
        touched_buffers: Vec::new(),
        touched_images: Vec::new(),
        touched_pipelines: Vec::new(),
        touched_sampler_heaps: Vec::new(),
        layouts: HashMap::new(),
    };

    if let Some(barrier) = inter_submission_barrier(args.ops) {
        record_memory_barrier(
            rec.device,
            rec.cmd_buf,
            rec.use_sync2,
            rec.transfer_only,
            barrier,
        );
    }

    for (idx, op) in args.ops.iter().enumerate() {
        let upcoming = args.ops.get(idx + 1..).unwrap_or(&[]);
        record_single_op(&mut rec, op, upcoming)?;
    }

    rec.close_render_pass();

    // SAFETY: `args.cmd_buf` is recording and any active render pass was closed above.
    unsafe { args.device.end_command_buffer(args.cmd_buf) }
        .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;

    Ok(RecordedBatchOutcome {
        all_waits: rec.all_waits,
        touched_buffers: rec.touched_buffers,
        touched_images: rec.touched_images,
        touched_pipelines: rec.touched_pipelines,
        touched_sampler_heaps: rec.touched_sampler_heaps,
        final_layouts: rec.layouts,
    })
}

#[cfg(test)]
#[path = "command_record_tests.rs"]
mod tests;
