// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use uvr_actor::{DrainQueue, DrainReceiver, DrainSender};
use uvr_gfx_core::{
    BufferDesc, BufferHandle, CompiledShaderStage, CreatedPipeline, CreatedPipelineLibrary,
    DeviceOpenRequest, DrawVariantKey, GfxError, GpuCapabilities, GpuPressureObserver,
    GraphicsBackend, GraphicsDevice, ImageDesc, ImageHandle, MemoryBudgetSnapshot, MemoryPoolStats,
    MemoryPressure, ObserverId, PipelineHandle, PipelineLayoutDesc, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode, PipelineStateDescriptor,
    PipelineTimestampSample, QueueCapabilityFlags, QueueFamilyInfo, QueueRole, ReclaimOutcome,
    RecordedGpuOp, ResourceHeapSetHandle, ResourceHeapUpdate, SamplerHeapSetHandle,
    SamplerHeapUpdate, StagingUploadResult, SubmissionTicket, Swapchain, SwapchainConfig,
};

pub(super) const PRESSURE_NONE: u8 = 0;
pub(super) const PRESSURE_ELEVATED: u8 = 2;
pub(crate) type RecordedSubmit = (QueueRole, Vec<RecordedGpuOp>);

pub(crate) struct CapsOverrideBackend {
    inner: Arc<dyn GraphicsBackend>,
    budget_bytes: u32,
    max_buffer_size: Option<u64>,
    pressure_code: Arc<AtomicU8>,
    submit_tx: DrainSender<RecordedSubmit>,
}

impl CapsOverrideBackend {
    pub(crate) fn new(
        inner: Arc<dyn GraphicsBackend>,
        budget_bytes: u32,
    ) -> (Self, Arc<AtomicU8>, DrainReceiver<RecordedSubmit>) {
        let pressure_code = Arc::new(AtomicU8::new(PRESSURE_NONE));
        let Some(cap) = NonZeroUsize::new(64) else {
            panic!("64 is non-zero");
        };
        let (submit_tx, submit_rx) = DrainQueue::channel(cap);
        (
            Self {
                inner,
                budget_bytes,
                max_buffer_size: None,
                pressure_code: Arc::clone(&pressure_code),
                submit_tx,
            },
            pressure_code,
            submit_rx,
        )
    }

    pub(crate) const fn with_max_buffer_size(mut self, max_buffer_size: u64) -> Self {
        self.max_buffer_size = Some(max_buffer_size);
        self
    }
}

impl GraphicsBackend for CapsOverrideBackend {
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
        let dev = self.inner.open_device(request)?;
        Ok(Arc::new(CapsOverrideDevice::new(
            dev,
            self.budget_bytes,
            self.max_buffer_size,
            Arc::clone(&self.pressure_code),
            self.submit_tx.clone(),
        )))
    }
}

pub(super) struct CapsOverrideDevice {
    inner: Arc<dyn GraphicsDevice>,
    caps: GpuCapabilities,
    pressure_code: Arc<AtomicU8>,
    submit_tx: DrainSender<RecordedSubmit>,
}

impl CapsOverrideDevice {
    pub(super) fn new(
        inner: Arc<dyn GraphicsDevice>,
        budget_bytes: u32,
        max_buffer_size: Option<u64>,
        pressure_code: Arc<AtomicU8>,
        submit_tx: DrainSender<RecordedSubmit>,
    ) -> Self {
        let mut caps = inner.capabilities().clone();
        caps.limits.max_storage_buffer_range = budget_bytes;
        if let Some(limit) = max_buffer_size {
            caps.limits.max_buffer_size = Some(limit);
            caps.limits.max_memory_allocation_size =
                caps.limits.max_memory_allocation_size.min(limit);
        }
        caps.queue_families = vec![
            QueueFamilyInfo {
                family_index: 0,
                capabilities: QueueCapabilityFlags::GRAPHICS
                    | QueueCapabilityFlags::COMPUTE
                    | QueueCapabilityFlags::TRANSFER,
                queue_count: 1,
                timestamp_valid_bits: 36,
                min_image_transfer_granularity: [1, 1, 1],
            },
            QueueFamilyInfo {
                family_index: 1,
                capabilities: QueueCapabilityFlags::TRANSFER,
                queue_count: 1,
                timestamp_valid_bits: 36,
                min_image_transfer_granularity: [1, 1, 1],
            },
        ];
        Self {
            inner,
            caps,
            pressure_code,
            submit_tx,
        }
    }
}

impl GraphicsDevice for CapsOverrideDevice {
    fn capabilities(&self) -> &GpuCapabilities {
        &self.caps
    }
    fn refresh_memory_budgets(&self) -> Result<MemoryBudgetSnapshot, GfxError> {
        let mut snap = self.inner.refresh_memory_budgets()?;
        snap.pressure = match self.pressure_code.load(Ordering::Acquire) {
            1 => Some(MemoryPressure::Nominal),
            PRESSURE_ELEVATED => Some(MemoryPressure::Elevated),
            3 => Some(MemoryPressure::Critical),
            _ => None,
        };
        Ok(snap)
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
    fn upload_buffer_owned(
        &self,
        dst: BufferHandle,
        dst_offset: u64,
        data: Vec<u8>,
    ) -> Result<StagingUploadResult, GfxError> {
        self.inner.upload_buffer_owned(dst, dst_offset, data)
    }
    fn submit_ops(
        &self,
        role: QueueRole,
        ops: &[RecordedGpuOp],
        wait_tickets: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError> {
        assert!(self.submit_tx.push((role, ops.to_vec())).is_ok());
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
