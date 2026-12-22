// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUploadSlice, CompiledShaderStage, CreatedPipeline,
    CreatedPipelineLibrary, DrawVariantKey, GfxError, GpuCapabilities, GpuPressureObserver,
    GraphicsDevice, ImageDesc, ImageHandle, MemoryBudgetSnapshot, MemoryPoolStats, ObserverId,
    OwnedBufferUploadSlice, PipelineHandle, PipelineLayoutDesc, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode, PipelineStateDescriptor,
    PipelineTimestampSample, PressureCause, QueueRole, ReclaimOutcome, RecordedGpuOp,
    ResourceHeapSetHandle, ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate,
    StagingUploadResult, SubmissionTicket, Swapchain, SwapchainConfig,
};

use crate::device::VulkanDevice;
use crate::device_memory::{SubmitStepOutcome, UploadStepOutcome};
use crate::mapping::DeviceExtensionSet;
use crate::pressure::derive_memory_pressure;
use crate::probe::query_memory_budgets;
use crate::staging_batch::{OwnedBufferUpload, UploadBatchState, UploadBatchStepOutcome};
use crate::swapchain::VulkanSwapchain;

impl VulkanDevice {
    fn run_upload_batch(
        &self,
        owned: Vec<OwnedBufferUpload>,
    ) -> Result<Vec<Result<StagingUploadResult, GfxError>>, GfxError> {
        let atom_size = self
            .inner
            .capabilities()
            .limits
            .non_coherent_atom_size
            .get();
        let mut state = UploadBatchState::new(owned);

        loop {
            let outcome = self
                .inner
                .memory_actor()
                .upload_buffers_step(state, atom_size)?;
            match self.inner.finish_memory_op(outcome)? {
                UploadBatchStepOutcome::Done(results) => return Ok(results),
                UploadBatchStepOutcome::Wait {
                    ticket,
                    state: mut pending,
                } => {
                    if let Err(err) = self
                        .inner
                        .completion()
                        .wait_ticket(ticket)
                        .map_err(GfxError::from)
                    {
                        if pending.completed_results().is_empty() {
                            return Err(err);
                        }
                        pending.fail_remaining(&err);
                        return Ok(pending.into_results());
                    }
                    state = pending;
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
        let outcome = self.inner.memory_actor().memory_stats()?;
        self.inner.finish_memory_op(outcome)
    }

    fn create_buffer(&self, desc: &BufferDesc) -> Result<BufferHandle, GfxError> {
        let outcome = self.inner.memory_actor().create_buffer(*desc)?;
        self.inner.finish_memory_op(outcome)
    }

    fn create_buffers(
        &self,
        descs: &[BufferDesc],
    ) -> Result<Vec<Result<BufferHandle, GfxError>>, GfxError> {
        if descs.is_empty() {
            return Ok(Vec::new());
        }
        let outcome = self.inner.memory_actor().create_buffers(Box::from(descs))?;
        self.inner.finish_memory_op(outcome)
    }

    fn destroy_buffer(&self, handle: BufferHandle) -> Result<(), GfxError> {
        let outcome = self.inner.memory_actor().destroy_buffer(handle)?;
        self.inner.finish_memory_op(outcome)
    }

    fn buffer_device_address(&self, handle: BufferHandle) -> Result<u64, GfxError> {
        self.inner.memory_actor().buffer_device_address(handle)
    }

    fn create_image(&self, desc: &ImageDesc) -> Result<ImageHandle, GfxError> {
        let outcome = self.inner.memory_actor().create_image(*desc)?;
        self.inner.finish_memory_op(outcome)
    }

    fn create_images(
        &self,
        descs: &[ImageDesc],
    ) -> Result<Vec<Result<ImageHandle, GfxError>>, GfxError> {
        if descs.is_empty() {
            return Ok(Vec::new());
        }
        let outcome = self.inner.memory_actor().create_images(Box::from(descs))?;
        self.inner.finish_memory_op(outcome)
    }

    fn destroy_image(&self, handle: ImageHandle) -> Result<(), GfxError> {
        let outcome = self.inner.memory_actor().destroy_image(handle)?;
        self.inner.finish_memory_op(outcome)
    }

    fn create_sampler_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, GfxError> {
        self.inner
            .memory_actor()
            .create_sampler_heap_set(descriptor_count)
    }

    fn update_sampler_heap_set(
        &self,
        handle: SamplerHeapSetHandle,
        updates: &[SamplerHeapUpdate],
    ) -> Result<(), GfxError> {
        self.inner
            .memory_actor()
            .update_sampler_heap_set(handle, Box::from(updates))
    }

    fn destroy_sampler_heap_set(&self, handle: SamplerHeapSetHandle) -> Result<(), GfxError> {
        self.inner.memory_actor().destroy_sampler_heap_set(handle)
    }

    fn create_resource_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<ResourceHeapSetHandle, GfxError> {
        let outcome = self
            .inner
            .memory_actor()
            .create_resource_heap_set(descriptor_count)?;
        self.inner.finish_memory_op(outcome)
    }

    fn update_resource_heap_set(
        &self,
        handle: ResourceHeapSetHandle,
        updates: &[ResourceHeapUpdate],
    ) -> Result<(), GfxError> {
        self.inner
            .memory_actor()
            .update_resource_heap_set(handle, Box::from(updates))
    }

    fn destroy_resource_heap_set(&self, handle: ResourceHeapSetHandle) -> Result<(), GfxError> {
        let outcome = self
            .inner
            .memory_actor()
            .destroy_resource_heap_set(handle)?;
        self.inner.finish_memory_op(outcome)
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
        let mut owned_data: Box<[u8]> = Box::from(data);

        loop {
            let outcome = self
                .inner
                .memory_actor()
                .upload_buffer_step(dst, dst_offset, owned_data, len_u64, atom_size)?;
            match self.inner.finish_memory_op(outcome)? {
                UploadStepOutcome::Done(result) => return Ok(result),
                UploadStepOutcome::Wait { ticket, data } => {
                    self.inner
                        .completion()
                        .wait_ticket(ticket)
                        .map_err(GfxError::from)?;
                    owned_data = data;
                }
            }
        }
    }

    fn upload_buffers(
        &self,
        uploads: &[BufferUploadSlice<'_>],
    ) -> Result<Vec<Result<StagingUploadResult, GfxError>>, GfxError> {
        if uploads.is_empty() {
            return Ok(Vec::new());
        }
        let mut owned = Vec::with_capacity(uploads.len());
        for upload in uploads {
            let len_u64 =
                u64::try_from(upload.data.len()).map_err(|_| GfxError::UploadOutOfBounds {
                    offset: upload.dst_offset,
                    len: u64::MAX,
                    buffer_size: 0,
                })?;
            owned.push(OwnedBufferUpload {
                dst: upload.dst,
                dst_offset: upload.dst_offset,
                data: upload.data.to_vec(),
                len_u64,
            });
        }
        self.run_upload_batch(owned)
    }

    fn upload_buffers_owned(
        &self,
        uploads: Vec<OwnedBufferUploadSlice>,
    ) -> Result<Vec<Result<StagingUploadResult, GfxError>>, GfxError> {
        if uploads.is_empty() {
            return Ok(Vec::new());
        }
        let mut owned = Vec::with_capacity(uploads.len());
        for upload in uploads {
            let len_u64 =
                u64::try_from(upload.data.len()).map_err(|_| GfxError::UploadOutOfBounds {
                    offset: upload.dst_offset,
                    len: u64::MAX,
                    buffer_size: 0,
                })?;
            owned.push(OwnedBufferUpload {
                dst: upload.dst,
                dst_offset: upload.dst_offset,
                data: upload.data,
                len_u64,
            });
        }
        self.run_upload_batch(owned)
    }

    fn submit_ops(
        &self,
        role: QueueRole,
        ops: &[RecordedGpuOp],
        wait_tickets: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError> {
        let pipelines = self.inner.pipelines_arc();
        let mesh_shader = self.inner.mesh_shader();
        let mut owned_ops: Box<[RecordedGpuOp]> = Box::from(ops);
        let mut owned_waits: Box<[SubmissionTicket]> = Box::from(wait_tickets);

        loop {
            let outcome = self.inner.memory_actor().submit_ops_step(
                role,
                owned_ops,
                owned_waits,
                Arc::clone(&pipelines),
                mesh_shader.clone(),
            )?;
            match self.inner.finish_memory_op(outcome)? {
                SubmitStepOutcome::Done(ticket) => return Ok(ticket),
                SubmitStepOutcome::Wait {
                    ticket,
                    ops,
                    wait_tickets,
                } => {
                    self.inner
                        .completion()
                        .wait_ticket(ticket)
                        .map_err(GfxError::from)?;
                    owned_ops = ops;
                    owned_waits = wait_tickets;
                }
            }
        }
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
        let op_outcome = self.inner.memory_actor().reclaim_memory(target_bytes)?;
        let (outcome, own_alloc) = self.inner.finish_memory_op(op_outcome)?;
        self.inner
            .dispatch_pressure(PressureCause::ExternalReclaim, &own_alloc, None, false);
        Ok(outcome)
    }

    fn register_pressure_observer(
        &self,
        observer: Arc<dyn GpuPressureObserver>,
    ) -> Result<ObserverId, GfxError> {
        let id = self.inner.pressure().register_observer(observer)?;
        let own_alloc = self.inner.own_allocated_by_heap()?;
        self.inner
            .dispatch_pressure(PressureCause::Initial, &own_alloc, None, false);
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
        let ready = self
            .inner
            .pipelines()
            .retire_pipeline_layout(self.inner.completion(), handle)
            .map_err(GfxError::from)?;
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
        let ready = self
            .inner
            .pipelines()
            .retire_pipeline(self.inner.completion(), handle)
            .map_err(GfxError::from)?;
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

    fn set_pipeline_timestamps_enabled(&self, enabled: bool) -> Result<(), GfxError> {
        self.inner
            .memory_actor()
            .set_pipeline_timestamps_enabled(enabled)
    }

    fn drain_pipeline_timestamps(&self) -> Result<Vec<PipelineTimestampSample>, GfxError> {
        self.inner.memory_actor().drain_pipeline_timestamps()
    }
}
