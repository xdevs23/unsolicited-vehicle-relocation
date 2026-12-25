// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    BufferDesc, BufferHandle, GfxActorRole, GfxError, ImageDesc, ImageHandle, MemoryPoolStats,
    PipelineTimestampSample, PressureCause, QueueRole, ReclaimOutcome, RecordedGpuOp,
    ResourceHeapSetHandle, ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate,
    SubmissionTicket,
};

pub(super) use super::backend_trait::MemoryBackend;
use super::batch_create::create_images_batch;
use super::{
    MemoryActorContext, MemoryOpOutcome, MemorySubsystem, PresentBlitCommand, SubmitStepOutcome,
    UploadStepOutcome,
};
use crate::allocator::AllocatorContext;
use crate::command_pool::SubmitResources;
use crate::compare_mirror_stage::stage_compare_mirrors;
use crate::depth_copy_stage::stage_cross_format_depth_copies;
use crate::error::VulkanError;
use crate::pipeline_table::PipelineTable;
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_set::ResourceHeapUpdateContext;
use crate::staging_batch::{UploadBatchState, UploadBatchStepOutcome};
use crate::staging_upload::{UploadRequest, execute_upload_batch_step, execute_upload_step};
use crate::swapchain_present::execute_present_blit_on_memory;
use crate::sync::QueueStep;

pub(super) struct VulkanMemoryBackend {
    context: MemoryActorContext,
    subsystem: Option<MemorySubsystem>,
}

impl VulkanMemoryBackend {
    pub(super) fn new(context: MemoryActorContext, subsystem: MemorySubsystem) -> Self {
        Self {
            context,
            subsystem: Some(subsystem),
        }
    }

    fn stopped_outcome<T>() -> MemoryOpOutcome<T> {
        MemoryOpOutcome {
            result: Err(VulkanError::actor_stopped(GfxActorRole::Memory)),
            pressure_events: Vec::new(),
            own_allocated: Vec::new(),
        }
    }

    fn run_with_pressure<T, F>(&mut self, op: F) -> MemoryOpOutcome<T>
    where
        F: FnOnce(&AllocatorContext<'_>, &mut MemorySubsystem) -> Result<T, VulkanError>,
    {
        let Some(subsystem) = self.subsystem.as_mut() else {
            return Self::stopped_outcome();
        };
        let ctx = self.context.as_allocator_context();
        let result = op(&ctx, subsystem);
        let (pressure_events, own_allocated) = subsystem.allocator.take_pressure_events();
        MemoryOpOutcome {
            result,
            pressure_events,
            own_allocated,
        }
    }
}

impl MemoryBackend for VulkanMemoryBackend {
    fn own_allocated_by_heap(&mut self) -> Result<Vec<u64>, VulkanError> {
        let Some(subsystem) = self.subsystem.as_ref() else {
            return Err(VulkanError::actor_stopped(GfxActorRole::Memory));
        };
        Ok(subsystem.allocator.own_allocated_by_heap().to_vec())
    }

    fn memory_stats(&mut self) -> MemoryOpOutcome<MemoryPoolStats> {
        self.run_with_pressure(|ctx, subsystem| {
            let drained = subsystem
                .allocator
                .drain_retired(ctx.device, ctx.completion)?;
            let (staging_cap, staging_in_flight) =
                subsystem.staging.capacity_and_in_flight(ctx.completion)?;
            let stats = subsystem.allocator.stats(staging_cap, staging_in_flight);
            if drained > 0 {
                subsystem.allocator.queue_pressure_event(
                    PressureCause::AllocationEvent,
                    None,
                    false,
                );
            }
            Ok(stats)
        })
    }

    fn create_buffer(&mut self, desc: BufferDesc) -> MemoryOpOutcome<BufferHandle> {
        self.run_with_pressure(|ctx, subsystem| {
            subsystem
                .buffers
                .create(ctx, &mut subsystem.allocator, &desc)
        })
    }

    fn create_buffers(
        &mut self,
        descs: Box<[BufferDesc]>,
    ) -> MemoryOpOutcome<Vec<Result<BufferHandle, GfxError>>> {
        self.run_with_pressure(|ctx, subsystem| {
            let mut results = Vec::with_capacity(descs.len());
            for desc in &descs {
                let res = subsystem
                    .buffers
                    .create(ctx, &mut subsystem.allocator, desc)
                    .map_err(GfxError::from);
                results.push(res);
            }
            Ok(results)
        })
    }

    fn destroy_buffer(&mut self, handle: BufferHandle) -> MemoryOpOutcome<()> {
        self.run_with_pressure(|ctx, subsystem| {
            let heap_tickets = subsystem.resource_heaps.active_tickets();
            subsystem
                .buffers
                .destroy(ctx, &mut subsystem.allocator, handle, heap_tickets)?;
            subsystem.resource_heaps.on_buffer_destroyed(handle);
            Ok(())
        })
    }

    fn buffer_device_address(&mut self, handle: BufferHandle) -> Result<u64, VulkanError> {
        let Some(subsystem) = self.subsystem.as_ref() else {
            return Err(VulkanError::actor_stopped(GfxActorRole::Memory));
        };
        subsystem
            .buffers
            .device_address(&self.context.device, handle)
    }

    fn create_image(&mut self, desc: ImageDesc) -> MemoryOpOutcome<ImageHandle> {
        self.run_with_pressure(|ctx, subsystem| {
            subsystem
                .images
                .create(ctx, &mut subsystem.allocator, &desc)
        })
    }

    fn create_images(
        &mut self,
        descs: Box<[ImageDesc]>,
    ) -> MemoryOpOutcome<Vec<Result<ImageHandle, GfxError>>> {
        self.run_with_pressure(|ctx, subsystem| {
            create_images_batch(ctx, &mut subsystem.allocator, &mut subsystem.images, &descs)
        })
    }

    fn destroy_image(&mut self, handle: ImageHandle) -> MemoryOpOutcome<()> {
        self.run_with_pressure(|ctx, subsystem| {
            let mut heap_tickets = QueueTicketSet::default();
            subsystem
                .resource_heaps
                .merge_tickets_for_image(handle, &mut heap_tickets);
            subsystem.images.record_tickets(handle, heap_tickets);
            subsystem
                .images
                .destroy(ctx, &mut subsystem.allocator, handle)?;
            subsystem.resource_heaps.on_image_destroyed(handle);
            Ok(())
        })
    }

    fn create_sampler_heap_set(
        &mut self,
        descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, VulkanError> {
        let Some(subsystem) = self.subsystem.as_mut() else {
            return Err(VulkanError::actor_stopped(GfxActorRole::Memory));
        };
        subsystem.sampler_heaps.create(
            &self.context.device,
            &self.context.capabilities,
            subsystem.commands.default_sampler(),
            descriptor_count,
        )
    }

    fn update_sampler_heap_set(
        &mut self,
        handle: SamplerHeapSetHandle,
        updates: &[SamplerHeapUpdate],
    ) -> Result<(), VulkanError> {
        let Some(subsystem) = self.subsystem.as_mut() else {
            return Err(VulkanError::actor_stopped(GfxActorRole::Memory));
        };
        let (samplers, sampler_caps) = subsystem.commands.samplers_and_caps();
        subsystem.sampler_heaps.update(
            &self.context.device,
            samplers,
            sampler_caps,
            handle,
            updates,
        )
    }

    fn destroy_sampler_heap_set(
        &mut self,
        handle: SamplerHeapSetHandle,
    ) -> Result<(), VulkanError> {
        let Some(subsystem) = self.subsystem.as_mut() else {
            return Err(VulkanError::actor_stopped(GfxActorRole::Memory));
        };
        subsystem
            .sampler_heaps
            .destroy(&self.context.device, &self.context.completion, handle)
    }

    fn create_resource_heap_set(
        &mut self,
        descriptor_count: u32,
    ) -> MemoryOpOutcome<ResourceHeapSetHandle> {
        self.run_with_pressure(|ctx, subsystem| {
            let null_descriptor = subsystem.commands.null_descriptor();
            subsystem.resource_heaps.create(
                ctx,
                &mut subsystem.allocator,
                null_descriptor,
                descriptor_count,
            )
        })
    }

    fn update_resource_heap_set(
        &mut self,
        handle: ResourceHeapSetHandle,
        updates: &[ResourceHeapUpdate],
    ) -> Result<(), VulkanError> {
        let Some(subsystem) = self.subsystem.as_mut() else {
            return Err(VulkanError::actor_stopped(GfxActorRole::Memory));
        };
        let mut update_ctx = ResourceHeapUpdateContext {
            device: &self.context.device,
            completion: &self.context.completion,
            buffers: &mut subsystem.buffers,
            images: &mut subsystem.images,
            buffer_limits: subsystem.commands.buffer_descriptor_limits(),
            null_descriptor: subsystem.commands.null_descriptor(),
            atom_size: self
                .context
                .capabilities
                .limits
                .non_coherent_atom_size
                .get(),
        };
        subsystem
            .resource_heaps
            .update(&mut update_ctx, handle, updates)
    }

    fn destroy_resource_heap_set(&mut self, handle: ResourceHeapSetHandle) -> MemoryOpOutcome<()> {
        self.run_with_pressure(|ctx, subsystem| {
            subsystem.resource_heaps.destroy(
                ctx.device,
                ctx.completion,
                &mut subsystem.buffers,
                &mut subsystem.images,
                &mut subsystem.allocator,
                handle,
            )
        })
    }

    fn upload_buffer_step(
        &mut self,
        dst: BufferHandle,
        dst_offset: u64,
        data: Box<[u8]>,
        len_u64: u64,
        atom_size: u64,
    ) -> MemoryOpOutcome<UploadStepOutcome> {
        self.run_with_pressure(|ctx, subsystem| {
            let req = UploadRequest {
                dst,
                dst_offset,
                data: &data,
                len_u64,
                atom_size,
            };
            let heap_tickets = subsystem.resource_heaps.active_tickets();
            match execute_upload_step(
                ctx,
                &mut subsystem.allocator,
                &mut subsystem.buffers,
                &mut subsystem.staging,
                heap_tickets,
                &req,
            )? {
                QueueStep::Done(result) => Ok(UploadStepOutcome::Done(result)),
                QueueStep::Wait(ticket) => Ok(UploadStepOutcome::Wait { ticket, data }),
            }
        })
    }

    fn upload_buffers_step(
        &mut self,
        state: UploadBatchState,
        atom_size: u64,
    ) -> MemoryOpOutcome<UploadBatchStepOutcome> {
        self.run_with_pressure(|ctx, subsystem| {
            let heap_tickets = subsystem.resource_heaps.active_tickets();
            execute_upload_batch_step(
                ctx,
                &mut subsystem.allocator,
                &mut subsystem.buffers,
                &mut subsystem.staging,
                heap_tickets,
                state,
                atom_size,
            )
        })
    }

    fn submit_ops_step(
        &mut self,
        role: QueueRole,
        ops: Box<[RecordedGpuOp]>,
        wait_tickets: Box<[SubmissionTicket]>,
        pipelines: &PipelineTable,
        mesh_shader: Option<&ash::ext::mesh_shader::Device>,
    ) -> MemoryOpOutcome<SubmitStepOutcome> {
        self.run_with_pressure(|ctx, subsystem| {
            let staged_ops = stage_cross_format_depth_copies(ctx, subsystem, &ops)?;
            let (staged_ops, compare_commit) =
                stage_compare_mirrors(ctx, subsystem, pipelines, staged_ops)?;
            let mut resources = SubmitResources {
                allocator: &mut subsystem.allocator,
                buffers: &mut subsystem.buffers,
                images: &mut subsystem.images,
                pipelines,
                sampler_heaps: &mut subsystem.sampler_heaps,
                resource_heaps: &mut subsystem.resource_heaps,
                mesh_shader,
                stencil_export_scratch: subsystem.depth_copy_scratch.map(|(handle, _)| handle),
                compare_mirror_scratch: subsystem.compare_mirror_scratch.map(|(handle, _)| handle),
            };
            match subsystem.commands.submit_ops(
                ctx,
                &mut resources,
                role,
                staged_ops.as_ref(),
                &wait_tickets,
            )? {
                QueueStep::Done(ticket) => {
                    compare_commit.apply(&mut subsystem.images);
                    Ok(SubmitStepOutcome::Done(ticket))
                }
                QueueStep::Wait(ticket) => Ok(SubmitStepOutcome::Wait {
                    ticket,
                    ops,
                    wait_tickets,
                }),
            }
        })
    }

    fn reclaim_memory(&mut self, target_bytes: u64) -> MemoryOpOutcome<(ReclaimOutcome, Vec<u64>)> {
        self.run_with_pressure(|ctx, subsystem| {
            let staging_shrunk_bytes = subsystem.staging.shrink_on_reclaim(
                ctx.device,
                ctx.completion,
                &mut subsystem.allocator,
            )?;
            let (released_bytes, slabs_freed) = subsystem.allocator.reclaim_empty_slabs(
                ctx.device,
                ctx.completion,
                target_bytes,
            )?;
            Ok((
                ReclaimOutcome {
                    released_bytes,
                    slabs_freed,
                    staging_shrunk_bytes,
                },
                subsystem.allocator.own_allocated_by_heap().to_vec(),
            ))
        })
    }

    fn validate_image(&mut self, image: ImageHandle) -> Result<(), VulkanError> {
        let Some(subsystem) = self.subsystem.as_ref() else {
            return Err(VulkanError::actor_stopped(GfxActorRole::Memory));
        };
        subsystem.images.get(image).map(|_| ())
    }

    fn submit_present_blit(
        &mut self,
        command: PresentBlitCommand,
    ) -> MemoryOpOutcome<SubmissionTicket> {
        self.run_with_pressure(|ctx, subsystem| {
            execute_present_blit_on_memory(ctx, subsystem, &command)
        })
    }

    fn set_pipeline_timestamps_enabled(&mut self, enabled: bool) -> Result<(), VulkanError> {
        let Some(subsystem) = self.subsystem.as_mut() else {
            return Err(VulkanError::actor_stopped(GfxActorRole::Memory));
        };
        subsystem.commands.set_pipeline_timestamps_enabled(enabled);
        Ok(())
    }

    fn drain_pipeline_timestamps(&mut self) -> Result<Vec<PipelineTimestampSample>, VulkanError> {
        let Some(subsystem) = self.subsystem.as_mut() else {
            return Err(VulkanError::actor_stopped(GfxActorRole::Memory));
        };
        subsystem
            .commands
            .drain_pipeline_timestamps(&self.context.device, &self.context.completion)
    }

    fn destroy_subsystem(&mut self, wait_idle_first: bool) {
        if let Some(mut subsystem) = self.subsystem.take() {
            if wait_idle_first {
                // SAFETY: Abrupt teardown or panic unwind must wait for device idle before destroying GPU resources.
                if let Err(err) = unsafe { self.context.device.device_wait_idle() } {
                    eprintln!(
                        "uvr-gfx-vulkan: device_wait_idle failed during memory actor teardown: {err}"
                    );
                }
            }
            subsystem.depth_copy_scratch = None;
            subsystem.compare_mirror_scratch = None;
            subsystem.sampler_heaps.destroy_all(&self.context.device);
            subsystem.resource_heaps.destroy_all(
                &self.context.device,
                &mut subsystem.buffers,
                &mut subsystem.images,
                &mut subsystem.allocator,
            );
            subsystem.commands.destroy(&self.context.device);
            subsystem
                .images
                .destroy_all(&self.context.device, &mut subsystem.allocator);
            subsystem
                .buffers
                .destroy_all(&self.context.device, &mut subsystem.allocator);
            subsystem
                .staging
                .destroy(&self.context.device, &mut subsystem.allocator);
            subsystem.allocator.destroy_all(&self.context.device);
        }
    }
}

#[cfg(test)]
#[path = "compare_rollback_hardware_tests.rs"]
mod compare_rollback_hardware_tests;
