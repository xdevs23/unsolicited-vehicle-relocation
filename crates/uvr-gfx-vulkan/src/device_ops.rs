// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, CompiledShaderStage, CreatedPipeline, CreatedPipelineLibrary,
    DrawVariantKey, GfxError, GpuCapabilities, GpuPressureObserver, GraphicsDevice, ImageDesc,
    ImageHandle, MemoryBudgetSnapshot, MemoryPoolStats, ObserverId, PipelineHandle,
    PipelineLayoutDesc, PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart,
    PipelineLinkMode, PipelineStateDescriptor, PressureCause, QueueRole, ReclaimOutcome,
    RecordedGpuOp, SamplerHeapSetHandle, SamplerHeapUpdate, StagingUploadResult, SubmissionTicket,
    Swapchain, SwapchainConfig,
};

use crate::allocator::AllocatorContext;
use crate::command_pool::SubmitResources;
use crate::depth_copy_stage::stage_cross_format_depth_copies;
use crate::device::{MemorySubsystem, VulkanDevice};
use crate::error::VulkanError;
use crate::mapping::DeviceExtensionSet;
use crate::pressure::derive_memory_pressure;
use crate::probe::query_memory_budgets;
use crate::staging::{UploadRequest, execute_upload_step};
use crate::swapchain::VulkanSwapchain;
use crate::sync::QueueStep;

impl VulkanDevice {
    fn run_queue_step<T>(
        &self,
        mut attempt: impl FnMut(
            &AllocatorContext<'_>,
            &mut MemorySubsystem,
        ) -> Result<QueueStep<T>, VulkanError>,
    ) -> Result<T, GfxError> {
        loop {
            match self.inner.with_memory_state(&mut attempt)? {
                QueueStep::Done(value) => return Ok(value),
                QueueStep::Wait(ticket) => {
                    self.inner
                        .completion()
                        .wait_ticket(ticket)
                        .map_err(GfxError::from)?;
                }
            }
        }
    }
}

impl GraphicsDevice for VulkanDevice {
    fn capabilities(&self) -> &GpuCapabilities {
        self.inner.capabilities()
    }

    fn refresh_memory_budgets(&self) -> Result<MemoryBudgetSnapshot, GfxError> {
        let has_budget = self
            .inner
            .enabled_extensions()
            .contains(DeviceExtensionSet::MEMORY_BUDGET);
        let budgets = query_memory_budgets(
            self.inner.instance(),
            self.inner.physical_device(),
            self.inner.capabilities().memory_heaps.len(),
            has_budget,
        );
        let pressure =
            derive_memory_pressure(&self.inner.capabilities().memory_heaps, budgets.as_deref());
        Ok(MemoryBudgetSnapshot { budgets, pressure })
    }

    fn create_swapchain(&self, config: &SwapchainConfig) -> Result<Box<dyn Swapchain>, GfxError> {
        let swapchain = VulkanSwapchain::new(Arc::clone(&self.inner), config)?;
        Ok(Box::new(swapchain))
    }

    fn memory_stats(&self) -> Result<MemoryPoolStats, GfxError> {
        self.inner.with_memory_state(|ctx, subsystem| {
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

    fn create_buffer(&self, desc: &BufferDesc) -> Result<BufferHandle, GfxError> {
        self.inner.with_memory_state(|ctx, subsystem| {
            subsystem
                .buffers
                .create(ctx, &mut subsystem.allocator, desc)
        })
    }

    fn destroy_buffer(&self, handle: BufferHandle) -> Result<(), GfxError> {
        self.inner.with_memory_state(|ctx, subsystem| {
            subsystem
                .buffers
                .destroy(ctx, &mut subsystem.allocator, handle)
        })
    }

    fn buffer_device_address(&self, handle: BufferHandle) -> Result<u64, GfxError> {
        self.inner.with_memory_state(|ctx, subsystem| {
            subsystem.buffers.device_address(ctx.device, handle)
        })
    }

    fn create_image(&self, desc: &ImageDesc) -> Result<ImageHandle, GfxError> {
        self.inner.with_memory_state(|ctx, subsystem| {
            subsystem.images.create(ctx, &mut subsystem.allocator, desc)
        })
    }

    fn destroy_image(&self, handle: ImageHandle) -> Result<(), GfxError> {
        self.inner.with_memory_state(|ctx, subsystem| {
            subsystem
                .images
                .destroy(ctx, &mut subsystem.allocator, handle)
        })
    }

    fn create_sampler_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, GfxError> {
        self.inner.with_memory_state(|ctx, subsystem| {
            subsystem.sampler_heaps.create(
                ctx.device,
                ctx.capabilities,
                subsystem.commands.default_sampler(),
                descriptor_count,
            )
        })
    }

    fn update_sampler_heap_set(
        &self,
        handle: SamplerHeapSetHandle,
        updates: &[SamplerHeapUpdate],
    ) -> Result<(), GfxError> {
        self.inner.with_memory_state(|ctx, subsystem| {
            let (samplers, sampler_caps) = subsystem.commands.samplers_and_caps();
            subsystem
                .sampler_heaps
                .update(ctx.device, samplers, sampler_caps, handle, updates)
        })
    }

    fn destroy_sampler_heap_set(&self, handle: SamplerHeapSetHandle) -> Result<(), GfxError> {
        self.inner.with_memory_state(|ctx, subsystem| {
            subsystem
                .sampler_heaps
                .destroy(ctx.device, ctx.completion, handle)
        })
    }

    fn upload_buffer(
        &self,
        dst: BufferHandle,
        dst_offset: u64,
        data: &[u8],
    ) -> Result<StagingUploadResult, GfxError> {
        let len_u64 = u64::try_from(data.len()).map_err(|_| GfxError::UploadOutOfBounds {
            offset: dst_offset,
            len: u64::MAX,
            buffer_size: 0,
        })?;
        let atom_size = self
            .inner
            .capabilities()
            .limits
            .non_coherent_atom_size
            .get();

        let req = UploadRequest {
            dst,
            dst_offset,
            data,
            len_u64,
            atom_size,
        };

        self.run_queue_step(|ctx, subsystem| {
            execute_upload_step(
                ctx,
                &mut subsystem.allocator,
                &mut subsystem.buffers,
                &mut subsystem.staging,
                &req,
            )
        })
    }

    fn submit_ops(
        &self,
        role: QueueRole,
        ops: &[RecordedGpuOp],
        wait_tickets: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError> {
        let pipelines = self.inner.pipelines();
        let mesh_shader = self.inner.mesh_shader();
        self.run_queue_step(|ctx, subsystem| {
            let staged_ops = stage_cross_format_depth_copies(ctx, subsystem, ops)?;
            let mut resources = SubmitResources {
                buffers: &mut subsystem.buffers,
                images: &mut subsystem.images,
                pipelines,
                sampler_heaps: &mut subsystem.sampler_heaps,
                mesh_shader,
            };
            subsystem.commands.submit_ops(
                ctx,
                &mut resources,
                role,
                staged_ops.as_ref(),
                wait_tickets,
            )
        })
    }

    fn is_ticket_completed(&self, ticket: SubmissionTicket) -> Result<bool, GfxError> {
        self.inner
            .completion()
            .is_completed(ticket)
            .map_err(GfxError::from)
    }

    fn wait_ticket(&self, ticket: SubmissionTicket) -> Result<(), GfxError> {
        self.inner
            .completion()
            .wait_ticket(ticket)
            .map_err(GfxError::from)
    }

    fn wait_idle(&self) -> Result<(), GfxError> {
        self.inner.wait_idle().map_err(GfxError::from)
    }

    fn reclaim_memory(&self, target_bytes: u64) -> Result<ReclaimOutcome, GfxError> {
        let (outcome, own_alloc) = self.inner.with_memory_state(|ctx, subsystem| {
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
        })?;
        self.inner
            .dispatch_pressure(PressureCause::ExternalReclaim, &own_alloc, None, false)?;
        Ok(outcome)
    }

    fn register_pressure_observer(
        &self,
        observer: Arc<dyn GpuPressureObserver>,
    ) -> Result<ObserverId, GfxError> {
        let id = self.inner.pressure().register_observer(observer)?;
        let own_alloc = self.inner.own_allocated_by_heap()?;
        self.inner
            .dispatch_pressure(PressureCause::Initial, &own_alloc, None, false)?;
        Ok(id)
    }

    fn unregister_pressure_observer(&self, id: ObserverId) -> Result<(), GfxError> {
        self.inner.pressure().unregister_observer(id)
    }

    fn create_pipeline_layout(
        &self,
        desc: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, GfxError> {
        self.inner
            .pipelines()
            .create_pipeline_layout(self.inner.raw(), self.inner.capabilities(), desc)
            .map_err(GfxError::from)
    }

    fn destroy_pipeline_layout(&self, handle: PipelineLayoutHandle) -> Result<(), GfxError> {
        let ready = self.inner.with_memory_state(|ctx, _| {
            self.inner
                .pipelines()
                .retire_pipeline_layout(ctx.completion, handle)
        })?;
        ready.destroy_all(self.inner.raw());
        Ok(())
    }

    fn create_graphics_pipeline_library(
        &self,
        part: &PipelineLibraryPart,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, GfxError> {
        self.inner
            .pipelines()
            .create_graphics_pipeline_library(
                self.inner.raw(),
                self.inner.capabilities(),
                part,
                layout,
            )
            .map_err(GfxError::from)
    }

    fn destroy_pipeline_library(&self, handle: PipelineLibraryHandle) -> Result<(), GfxError> {
        self.inner
            .pipelines()
            .destroy_pipeline_library(self.inner.raw(), handle)
            .map_err(GfxError::from)
    }

    fn link_graphics_pipeline(
        &self,
        libraries: &[PipelineLibraryHandle],
        layout: PipelineLayoutHandle,
        mode: PipelineLinkMode,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner
            .pipelines()
            .link_graphics_pipeline(
                self.inner.raw(),
                self.inner.capabilities(),
                libraries,
                layout,
                mode,
            )
            .map_err(GfxError::from)
    }

    fn create_monolithic_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[CompiledShaderStage],
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner
            .pipelines()
            .create_monolithic_graphics_pipeline(
                self.inner.raw(),
                self.inner.capabilities(),
                desc,
                variant,
                stages,
                layout,
            )
            .map_err(GfxError::from)
    }

    fn create_compute_pipeline(
        &self,
        stage: &CompiledShaderStage,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner
            .pipelines()
            .create_compute_pipeline(self.inner.raw(), self.inner.capabilities(), stage, layout)
            .map_err(GfxError::from)
    }

    fn destroy_pipeline(&self, handle: PipelineHandle) -> Result<(), GfxError> {
        let ready = self.inner.with_memory_state(|ctx, _| {
            self.inner
                .pipelines()
                .retire_pipeline(ctx.completion, handle)
        })?;
        ready.destroy_all(self.inner.raw());
        Ok(())
    }

    fn export_pipeline_cache(&self) -> Result<Vec<u8>, GfxError> {
        self.inner
            .pipelines()
            .export_pipeline_cache(self.inner.raw())
            .map_err(GfxError::from)
    }

    fn import_pipeline_cache(&self, data: &[u8]) -> Result<(), GfxError> {
        self.inner
            .pipelines()
            .import_pipeline_cache(self.inner.raw(), data)
            .map_err(GfxError::from)
    }
}
