// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use ash::vk;
use uvr_gfx_core::{GfxOperation, IndexBufferBind, PipelineHandle, RecordedGpuOp};

use crate::command_barrier::{inter_submission_barrier, record_memory_barrier};
use crate::command_clear::{
    record_clear_color, record_clear_color_subresource, record_clear_depth_stencil,
    record_clear_depth_stencil_subresource,
};
use crate::command_descriptor_bind::record_bind_descriptors;
use crate::command_indirect::{
    record_dispatch_indirect, record_draw_indexed_indirect, record_draw_indirect,
    record_draw_mesh_tasks, record_draw_mesh_tasks_indirect,
};
pub use crate::command_record_state::{
    BufferDescriptorLimits, NullDescriptorSupport, RecordCommandArgs, RecordState,
    RecordedBatchOutcome, ViewportCountMode,
};
use crate::command_render::{
    record_begin_rendering, record_begin_rendering_subresource, record_bind_vertex_buffers,
    record_push_constants,
};
use crate::command_timestamps::SlotTimestamps;
use crate::command_transfer::{
    record_buffer_image_copy, record_copy_buffer, record_fill_buffer, record_image_copy,
    record_resolve_image,
};
use crate::command_viewport::record_dynamic_state_op;
use crate::error::VulkanError;
use crate::image_export::record_export_image;
use crate::queue_tickets::QueueTicketSet;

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
    if bind_point == vk::PipelineBindPoint::GRAPHICS {
        rec.bound_graphics_pipeline = Some(handle);
    } else if bind_point == vk::PipelineBindPoint::COMPUTE {
        rec.bound_compute_pipeline = Some(handle);
    }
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
        RecordedGpuOp::FillBuffer(fill) => record_fill_buffer(rec, *fill),
        RecordedGpuOp::CopyBufferToImage(copy) => record_buffer_image_copy(rec, *copy, true),
        RecordedGpuOp::CopyImageToBuffer(copy) => record_buffer_image_copy(rec, *copy, false),
        RecordedGpuOp::CopyImage(copy) => record_image_copy(rec, *copy),
        RecordedGpuOp::ResolveImage(resolve) => {
            reject_if_transfer_only(rec.transfer_only)?;
            record_resolve_image(rec, *resolve)
        }
        RecordedGpuOp::ExportImage(export) => {
            reject_if_transfer_only(rec.transfer_only)?;
            record_export_image(rec, *export)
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

pub(crate) fn finish_or_reset_timestamps<T>(
    timestamps: &mut SlotTimestamps,
    res: Result<T, VulkanError>,
) -> Result<T, VulkanError> {
    if res.is_err() {
        timestamps.reset_recorded();
    }
    res
}

pub fn record_command_ops(
    args: &mut RecordCommandArgs<'_>,
) -> Result<RecordedBatchOutcome, VulkanError> {
    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `args.cmd_buf` was reset or freshly allocated and belongs to `args.device`.
    unsafe { args.device.begin_command_buffer(args.cmd_buf, &begin_info) }
        .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;
    args.busy_queries.record_start(args.device, args.cmd_buf);

    let dirty_heap_images = args.resource_heaps.dirty_heap_images_snapshot();
    let mut rec = RecordState {
        alloc_ctx: args.alloc_ctx,
        allocator: args.allocator,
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
        resource_heaps: args.resource_heaps,
        descriptor_arena: args.descriptor_arena,
        image_exports: args.image_exports,
        stencil_export_scratch: args.stencil_export_scratch,
        compare_mirror_scratch: args.compare_mirror_scratch,
        buffers: args.buffers,
        images: args.images,
        pipelines: args.pipelines,
        in_render_pass: false,
        bound_graphics_pipeline: None,
        bound_compute_pipeline: None,
        all_waits: QueueTicketSet::from_slice(args.wait_tickets),
        touched_buffers: Vec::new(),
        touched_images: Vec::new(),
        touched_pipelines: Vec::new(),
        touched_sampler_heaps: Vec::new(),
        touched_resource_heaps: Vec::new(),
        layouts: HashMap::new(),
        dirty_heap_images,
        flushed_pending_heap_images: HashMap::new(),
    };

    let mut ts_recorder = args.timestamps.prepare_for_batch(
        args.device,
        args.cmd_buf,
        args.timestamp_config,
        args.record_timestamps,
        args.transfer_only,
        args.ops,
    )?;

    if let Some(barrier) = inter_submission_barrier(args.ops) {
        record_memory_barrier(
            rec.device,
            rec.cmd_buf,
            rec.use_sync2,
            rec.transfer_only,
            barrier,
        );
    }

    let mut record_res = Ok(());
    for (idx, op) in args.ops.iter().enumerate() {
        let upcoming = args.ops.get(idx + 1..).unwrap_or(&[]);
        ts_recorder.before_op(rec.device, rec.cmd_buf, op);
        if let Err(err) = record_single_op(&mut rec, op, upcoming) {
            record_res = Err(err);
            break;
        }
    }
    if record_res.is_ok() {
        ts_recorder.finish(rec.device, rec.cmd_buf);
    }
    finish_or_reset_timestamps(args.timestamps, record_res)?;
    rec.close_render_pass();
    args.busy_queries.record_end(args.device, args.cmd_buf);

    // SAFETY: Unavoidable Vulkan FFI (`vkEndCommandBuffer`) via `ash::Device` with no safe wrapper. `args.cmd_buf` is recording and any active render pass was closed above.
    let end_res = unsafe { args.device.end_command_buffer(args.cmd_buf) }
        .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err));
    finish_or_reset_timestamps(args.timestamps, end_res)?;

    Ok(RecordedBatchOutcome {
        all_waits: rec.all_waits,
        touched_buffers: rec.touched_buffers,
        touched_images: rec.touched_images,
        touched_pipelines: rec.touched_pipelines,
        touched_sampler_heaps: rec.touched_sampler_heaps,
        touched_resource_heaps: rec.touched_resource_heaps,
        final_layouts: rec.layouts,
        dirty_heap_images: rec.dirty_heap_images,
        flushed_pending_heap_images: rec.flushed_pending_heap_images,
    })
}

#[cfg(test)]
#[path = "command_record_tests.rs"]
mod tests;
