// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, DescriptorBindingKind, GfxOperation, ImageHandle, IndexBufferBind,
    PipelineHandle, RecordedGpuOp, ScissorOp, SubmissionTicket, ViewportOp,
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
use crate::command_render::{
    record_begin_rendering, record_begin_rendering_subresource, record_bind_vertex_buffers,
    record_push_constants,
};
use crate::command_transfer::{record_buffer_image_copy, record_copy_buffer, record_image_copy};
use crate::descriptor_arena::DescriptorPoolArena;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::pipeline_table::PipelineTable;
use crate::queue_tickets::QueueTicketSet;
use crate::sampler::{SamplerCache, SamplerDeviceCaps};
use crate::sync::CompletionEngine;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullDescriptorSupport {
    Disabled,
    Enabled,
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
    pub completion: &'a CompletionEngine,
    pub cmd_buf: vk::CommandBuffer,
    pub use_sync2: bool,
    pub null_descriptor: NullDescriptorSupport,
    pub buffer_descriptor_limits: BufferDescriptorLimits,
    pub transfer_only: bool,
    pub default_sampler: vk::Sampler,
    pub samplers: &'a mut SamplerCache,
    pub sampler_caps: SamplerDeviceCaps,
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
    pub final_layouts: HashMap<ImageHandle, vk::ImageLayout>,
}

pub struct RecordState<'a> {
    pub device: &'a ash::Device,
    pub completion: &'a CompletionEngine,
    pub cmd_buf: vk::CommandBuffer,
    pub use_sync2: bool,
    pub null_descriptor: NullDescriptorSupport,
    pub buffer_descriptor_limits: BufferDescriptorLimits,
    pub transfer_only: bool,
    pub default_sampler: vk::Sampler,
    pub samplers: &'a mut SamplerCache,
    pub sampler_caps: SamplerDeviceCaps,
    pub descriptor_arena: &'a mut DescriptorPoolArena,
    pub buffers: &'a BufferTable,
    pub images: &'a mut ImageTable,
    pub pipelines: &'a PipelineTable,
    pub in_render_pass: bool,
    pub all_waits: QueueTicketSet,
    pub touched_buffers: Vec<BufferHandle>,
    pub touched_images: Vec<ImageHandle>,
    pub touched_pipelines: Vec<PipelineHandle>,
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

const fn reject_if_transfer_only(transfer_only: bool) -> Result<(), VulkanError> {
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

fn to_vk_viewport(vp: ViewportOp) -> vk::Viewport {
    let height = vp.height.max(1.0);
    vk::Viewport {
        x: vp.x,
        y: vp.y + height,
        width: vp.width.max(1.0),
        height: -height,
        min_depth: vp.min_depth,
        max_depth: vp.max_depth,
    }
}

fn to_vk_scissor(sc: ScissorOp) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: sc.x.max(0),
            y: sc.y.max(0),
        },
        extent: vk::Extent2D {
            width: sc.width,
            height: sc.height,
        },
    }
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

fn record_single_op(
    rec: &mut RecordState<'_>,
    op: &RecordedGpuOp,
    upcoming: &[RecordedGpuOp],
) -> Result<(), VulkanError> {
    match op {
        RecordedGpuOp::CopyBuffer(copy) => record_copy_buffer(rec, *copy),
        RecordedGpuOp::CopyBufferToImage(copy) => record_buffer_image_copy(rec, *copy, true),
        RecordedGpuOp::CopyImageToBuffer(copy) => record_buffer_image_copy(rec, *copy, false),
        RecordedGpuOp::CopyImage(copy) => record_image_copy(rec, *copy),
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
        RecordedGpuOp::SetViewport(vp) => {
            reject_if_transfer_only(rec.transfer_only)?;
            let viewport = to_vk_viewport(*vp);
            // SAFETY: `rec.cmd_buf` is recording and `viewport` uses Vulkan 1.1+ negative height with positive width and shifted `y + height`.
            unsafe { rec.device.cmd_set_viewport(rec.cmd_buf, 0, &[viewport]) };
            Ok(())
        }
        RecordedGpuOp::SetScissor(sc) => {
            reject_if_transfer_only(rec.transfer_only)?;
            let rect = to_vk_scissor(*sc);
            // SAFETY: `rec.cmd_buf` is recording and `rect.offset` is non-negative.
            unsafe { rec.device.cmd_set_scissor(rec.cmd_buf, 0, &[rect]) };
            Ok(())
        }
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
        completion: args.completion,
        cmd_buf: args.cmd_buf,
        use_sync2: args.use_sync2,
        null_descriptor: args.null_descriptor,
        buffer_descriptor_limits: args.buffer_descriptor_limits,
        transfer_only: args.transfer_only,
        default_sampler: args.default_sampler,
        samplers: args.samplers,
        sampler_caps: args.sampler_caps,
        descriptor_arena: args.descriptor_arena,
        buffers: args.buffers,
        images: args.images,
        pipelines: args.pipelines,
        in_render_pass: false,
        all_waits: QueueTicketSet::from_slice(args.wait_tickets),
        touched_buffers: Vec::new(),
        touched_images: Vec::new(),
        touched_pipelines: Vec::new(),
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
        final_layouts: rec.layouts,
    })
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use uvr_gfx_core::{GfxOperation, ViewportOp};

    use crate::command_record::{reject_if_transfer_only, to_vk_viewport};
    use crate::error::VulkanError;

    #[test]
    fn transfer_only_rejects_pipeline_operations() {
        assert!(reject_if_transfer_only(false).is_ok());
        assert!(matches!(
            reject_if_transfer_only(true),
            Err(VulkanError::Driver {
                operation: GfxOperation::RecordCommands,
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            })
        ));
    }

    #[test]
    fn viewport_flips_y_with_negative_height() {
        let vp = to_vk_viewport(ViewportOp {
            x: 10.0,
            y: 20.0,
            width: 1920.0,
            height: 1080.0,
            min_depth: 0.0,
            max_depth: 1.0,
        });
        assert_eq!(vp.x.to_bits(), 10.0f32.to_bits());
        assert_eq!(vp.y.to_bits(), 1100.0f32.to_bits());
        assert_eq!(vp.width.to_bits(), 1920.0f32.to_bits());
        assert_eq!(vp.height.to_bits(), (-1080.0f32).to_bits());
        assert_eq!(vp.min_depth.to_bits(), 0.0f32.to_bits());
        assert_eq!(vp.max_depth.to_bits(), 1.0f32.to_bits());
    }
}
