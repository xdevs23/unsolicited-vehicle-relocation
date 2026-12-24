// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUploadSlice, CompiledShaderStage, CreatedPipeline,
    CreatedPipelineLibrary, DeviceOpenRequest, DrawVariantKey, FrameOptimizationReport,
    FramePaceSample, GfxError, GpuCapabilities, GpuPressureObserver, GraphicsBackend,
    GraphicsDevice, ImageDesc, ImageHandle, InlineSamplerBinding, MemoryBudgetSnapshot,
    MemoryPoolStats, ObserverId, PipelineCacheStats, PipelineHandle, PipelineLayoutDesc,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode,
    PipelineResolver, PipelineResolverConfig, PipelineResolverFactory, PipelineStateDescriptor,
    PipelineTimestampSample, QueueRole, ReclaimOutcome, RecordedGpuOp, ResolvedPipeline,
    ResourceHeapSetHandle, ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate,
    StageBytecodeRef, StagingUploadResult, SubmissionTicket, Swapchain, SwapchainConfig,
};

use super::{SubmitCoordHandle, WorkExitGuard};
use crate::tests_resource_heap_sync::DualResourceHeapResolverFactory;

pub(super) struct CoordinatedBackend {
    pub(super) inner: Arc<dyn GraphicsBackend>,
    pub(super) coord: SubmitCoordHandle,
}

impl GraphicsBackend for CoordinatedBackend {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn is_available(&self) -> bool {
        self.inner.is_available()
    }
    fn probe_capabilities(&self) -> Result<GpuCapabilities, GfxError> {
        self.inner.probe_capabilities()
    }
    fn open_device(
        &self,
        request: &DeviceOpenRequest,
    ) -> Result<Arc<dyn GraphicsDevice>, GfxError> {
        Ok(Arc::new(CoordinatedDevice {
            inner: self.inner.open_device(request)?,
            coord: self.coord.clone(),
        }))
    }
}

struct CoordinatedDevice {
    inner: Arc<dyn GraphicsDevice>,
    coord: SubmitCoordHandle,
}

impl GraphicsDevice for CoordinatedDevice {
    fn capabilities(&self) -> &GpuCapabilities {
        self.inner.capabilities()
    }
    fn refresh_memory_budgets(&self) -> Result<MemoryBudgetSnapshot, GfxError> {
        self.inner.refresh_memory_budgets()
    }
    fn create_swapchain(&self, config: &SwapchainConfig) -> Result<Box<dyn Swapchain>, GfxError> {
        self.inner.create_swapchain(config)
    }
    fn memory_stats(&self) -> Result<MemoryPoolStats, GfxError> {
        self.inner.memory_stats()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> Result<BufferHandle, GfxError> {
        self.inner.create_buffer(desc)
    }
    fn create_buffers(
        &self,
        descs: &[BufferDesc],
    ) -> Result<Vec<Result<BufferHandle, GfxError>>, GfxError> {
        self.coord.enter_create();
        let guard = WorkExitGuard::new(&self.coord, true);
        let res = self.inner.create_buffers(descs);
        drop(guard);
        res
    }
    fn destroy_buffer(&self, handle: BufferHandle) -> Result<(), GfxError> {
        self.inner.destroy_buffer(handle)
    }
    fn buffer_device_address(&self, handle: BufferHandle) -> Result<u64, GfxError> {
        self.inner.buffer_device_address(handle)
    }
    fn create_image(&self, desc: &ImageDesc) -> Result<ImageHandle, GfxError> {
        self.inner.create_image(desc)
    }
    fn destroy_image(&self, handle: ImageHandle) -> Result<(), GfxError> {
        self.inner.destroy_image(handle)
    }
    fn create_sampler_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, GfxError> {
        self.inner.create_sampler_heap_set(descriptor_count)
    }
    fn update_sampler_heap_set(
        &self,
        handle: SamplerHeapSetHandle,
        updates: &[SamplerHeapUpdate],
    ) -> Result<(), GfxError> {
        self.inner.update_sampler_heap_set(handle, updates)
    }
    fn destroy_sampler_heap_set(&self, handle: SamplerHeapSetHandle) -> Result<(), GfxError> {
        self.inner.destroy_sampler_heap_set(handle)
    }
    fn create_resource_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<ResourceHeapSetHandle, GfxError> {
        self.inner.create_resource_heap_set(descriptor_count)
    }
    fn update_resource_heap_set(
        &self,
        handle: ResourceHeapSetHandle,
        updates: &[ResourceHeapUpdate],
    ) -> Result<(), GfxError> {
        self.inner.update_resource_heap_set(handle, updates)
    }
    fn destroy_resource_heap_set(&self, handle: ResourceHeapSetHandle) -> Result<(), GfxError> {
        self.inner.destroy_resource_heap_set(handle)
    }
    fn upload_buffer(
        &self,
        dst: BufferHandle,
        dst_offset: u64,
        data: &[u8],
    ) -> Result<StagingUploadResult, GfxError> {
        self.inner.upload_buffer(dst, dst_offset, data)
    }
    fn upload_buffers(
        &self,
        uploads: &[BufferUploadSlice<'_>],
    ) -> Result<Vec<Result<StagingUploadResult, GfxError>>, GfxError> {
        self.coord.enter_upload();
        let guard = WorkExitGuard::new(&self.coord, false);
        let res = self.inner.upload_buffers(uploads);
        drop(guard);
        res
    }
    fn submit_ops(
        &self,
        role: QueueRole,
        ops: &[RecordedGpuOp],
        wait_tickets: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError> {
        self.inner.submit_ops(role, ops, wait_tickets)
    }
    fn is_ticket_completed(&self, ticket: SubmissionTicket) -> Result<bool, GfxError> {
        self.inner.is_ticket_completed(ticket)
    }
    fn wait_ticket(&self, ticket: SubmissionTicket) -> Result<(), GfxError> {
        self.inner.wait_ticket(ticket)
    }
    fn wait_idle(&self) -> Result<(), GfxError> {
        self.inner.wait_idle()
    }
    fn reclaim_memory(&self, target_bytes: u64) -> Result<ReclaimOutcome, GfxError> {
        self.inner.reclaim_memory(target_bytes)
    }
    fn register_pressure_observer(
        &self,
        observer: Arc<dyn GpuPressureObserver>,
    ) -> Result<ObserverId, GfxError> {
        self.inner.register_pressure_observer(observer)
    }
    fn unregister_pressure_observer(&self, id: ObserverId) -> Result<(), GfxError> {
        self.inner.unregister_pressure_observer(id)
    }
    fn create_pipeline_layout(
        &self,
        desc: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, GfxError> {
        self.inner.create_pipeline_layout(desc)
    }
    fn destroy_pipeline_layout(&self, handle: PipelineLayoutHandle) -> Result<(), GfxError> {
        self.inner.destroy_pipeline_layout(handle)
    }
    fn create_graphics_pipeline_library(
        &self,
        part: &PipelineLibraryPart,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, GfxError> {
        self.inner.create_graphics_pipeline_library(part, layout)
    }
    fn destroy_pipeline_library(&self, handle: PipelineLibraryHandle) -> Result<(), GfxError> {
        self.inner.destroy_pipeline_library(handle)
    }
    fn link_graphics_pipeline(
        &self,
        libraries: &[PipelineLibraryHandle],
        layout: PipelineLayoutHandle,
        mode: PipelineLinkMode,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner.link_graphics_pipeline(libraries, layout, mode)
    }
    fn create_monolithic_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[CompiledShaderStage],
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner
            .create_monolithic_graphics_pipeline(desc, variant, stages, layout)
    }
    fn create_compute_pipeline(
        &self,
        stage: &CompiledShaderStage,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.inner.create_compute_pipeline(stage, layout)
    }
    fn destroy_pipeline(&self, handle: PipelineHandle) -> Result<(), GfxError> {
        self.inner.destroy_pipeline(handle)
    }
    fn export_pipeline_cache(&self) -> Result<Vec<u8>, GfxError> {
        self.inner.export_pipeline_cache()
    }
    fn import_pipeline_cache(&self, data: &[u8]) -> Result<(), GfxError> {
        self.inner.import_pipeline_cache(data)
    }
    fn set_pipeline_timestamps_enabled(&self, enabled: bool) -> Result<(), GfxError> {
        self.inner.set_pipeline_timestamps_enabled(enabled)
    }
    fn drain_pipeline_timestamps(&self) -> Result<Vec<PipelineTimestampSample>, GfxError> {
        self.inner.drain_pipeline_timestamps()
    }
}

pub(super) struct CoordinatedResolverFactory {
    pub(super) coord: SubmitCoordHandle,
}

impl PipelineResolverFactory for CoordinatedResolverFactory {
    fn create_resolver(
        &self,
        dev: Arc<dyn GraphicsDevice>,
        cfg: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        let inner = DualResourceHeapResolverFactory.create_resolver(dev, cfg)?;
        Ok(Arc::new(CoordinatedResolver {
            inner,
            coord: self.coord.clone(),
        }))
    }
}

struct CoordinatedResolver {
    inner: Arc<dyn PipelineResolver>,
    coord: SubmitCoordHandle,
}

impl PipelineResolver for CoordinatedResolver {
    fn resolve_graphics(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        self.inner.resolve_graphics(desc, variant, stages)
    }
    fn resolve_compute(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        let res = self.inner.resolve_compute(desc, stage);
        if stage.bytes.windows(6).any(|w| w == b"peer_q") {
            self.coord.note_peer_resolved();
        }
        res
    }
    fn on_frame_boundary(&self, s: FramePaceSample) -> Result<FrameOptimizationReport, GfxError> {
        self.inner.on_frame_boundary(s)
    }
    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        self.inner.flush_and_persist_cache()
    }
    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        self.inner.persist_cache_snapshot()
    }
    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        self.inner.schedule_cache_snapshot()
    }
    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        self.inner.persist_cache_on_shutdown()
    }
    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        self.inner.stats()
    }
    fn pipeline_descriptor_slot_count(&self, h: PipelineHandle) -> Option<u32> {
        self.inner.pipeline_descriptor_slot_count(h)
    }
    fn pipeline_fixed_sampled_image_bindings(&self, h: PipelineHandle) -> Vec<u32> {
        self.inner.pipeline_fixed_sampled_image_bindings(h)
    }
    fn pipeline_fixed_storage_image_bindings(&self, h: PipelineHandle) -> Vec<u32> {
        self.inner.pipeline_fixed_storage_image_bindings(h)
    }
    fn pipeline_sampler_slot_count(&self, h: PipelineHandle) -> Option<u32> {
        self.inner.pipeline_sampler_slot_count(h)
    }
    fn pipeline_table_slot_limits(&self, h: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        self.inner.pipeline_table_slot_limits(h)
    }
    fn pipeline_sampler_table_slot_limits(&self, h: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        self.inner.pipeline_sampler_table_slot_limits(h)
    }
    fn pipeline_inline_samplers(&self, h: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        self.inner.pipeline_inline_samplers(h)
    }
    fn pipeline_uses_sampler_heap(&self, h: PipelineHandle) -> bool {
        self.inner.pipeline_uses_sampler_heap(h)
    }
    fn pipeline_uses_resource_heap(&self, h: PipelineHandle) -> bool {
        self.inner.pipeline_uses_resource_heap(h)
    }
    fn pipeline_uses_resource_heap_sampled_images(&self, h: PipelineHandle) -> bool {
        self.inner.pipeline_uses_resource_heap_sampled_images(h)
    }
    fn pipeline_uses_resource_heap_storage_images(&self, h: PipelineHandle) -> bool {
        self.inner.pipeline_uses_resource_heap_storage_images(h)
    }
    fn pipeline_uses_global_va_table(&self, h: PipelineHandle) -> bool {
        self.inner.pipeline_uses_global_va_table(h)
    }
    fn compute_workgroup_size(&self, h: PipelineHandle) -> Option<[u32; 3]> {
        self.inner.compute_workgroup_size(h)
    }
}
