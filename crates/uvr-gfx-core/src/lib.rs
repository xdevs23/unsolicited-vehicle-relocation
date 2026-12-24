// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

pub mod buffer_format;
pub mod buffer_stride_table;
pub mod capabilities;
mod capabilities_features;
pub mod command;
pub mod error;
mod error_kinds;
pub mod global_va_table;
pub mod gpl;
mod gpl_handles;
mod heap;
pub mod hud;
pub mod image;
pub mod input;
pub mod memory;
pub mod pipeline;
pub mod pipeline_enums;
pub mod pixel_format;
pub mod presentation;
pub mod root_layout;
pub mod sampler;
pub mod submission_timing;
pub mod sync;
#[cfg(test)]
mod tests;
pub mod timestamp;

pub use buffer_format::{
    BUFFER_ELEMENT_FORMAT_BITS, BUFFER_ELEMENT_STRIDE_BITS, BUFFER_FORMAT_NUMERIC_BITS,
    BufferComponentField, BufferElement, BufferFormat, BufferFormatLayout, BufferNumericFormat,
};
pub use buffer_stride_table::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
    BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD, BUFFER_STRIDE_TABLE_GUEST_ADDRESS_DWORDS,
    BUFFER_STRIDE_TABLE_HEADER_BYTES, BUFFER_STRIDE_TABLE_HEADER_DWORDS,
    BUFFER_STRIDE_TABLE_LANE_BASE_DWORD, BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD,
    BUFFER_STRIDE_TABLE_LANE_DWORDS, BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD,
    BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD, BUFFER_STRIDE_TABLE_ZERO_DWORD,
    BufferStrideTableEntry, pack_buffer_stride_table,
};
pub use capabilities::{
    Alignment, ApiVersion, DeviceKind, DeviceLimits, DriverIdentity, GpuCapabilities,
    GpuFeatureFlags, MemoryBudget, MemoryBudgetSnapshot, MemoryHeapInfo, MemoryPressure,
    MemoryPropertyFlags, MemoryTypeInfo, PipelineCacheIdentity, PipelineCacheProbe,
    QueueCapabilityFlags, QueueFamilyInfo, QueueRole, SubgroupCapabilities, SubgroupControlFlags,
    SubgroupOperationFlags, select_primary_graphics_queue_family,
};
pub use command::{
    BarrierStage, BindDescriptorsOp, BufferCopyOp, BufferImageCopyOp, ClearColorOp,
    ClearColorSubresourceOp, ClearDepthStencilOp, ClearDepthStencilSubresourceOp,
    DescriptorBindingWrite, DescriptorResourceRef, DispatchIndirectOp, DispatchOp,
    DrawIndexedIndirectOp, DrawIndexedOp, DrawIndirectOp, DrawMeshTasksIndirectOp, DrawMeshTasksOp,
    DrawOp, ExportImageOp, FillBufferOp, ImageCopyOp, IndexBufferBind, MemoryBarrierOp,
    PushConstantsOp, RecordedGpuOp, RenderingAttachment, RenderingPassOp,
    RenderingPassSubresourceOp, ResolveImageOp, ScissorOp, VertexBufferBind, ViewportOp,
};
pub use error::{
    DriverStatus, GfxActorRole, GfxError, GfxOperation, PipelineErrorKind, PresentationFailureKind,
    ProbeFailureKind,
};
pub use global_va_table::{
    GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GLOBAL_VA_TABLE_ENTRY_BYTES,
    GLOBAL_VA_TABLE_ENTRY_DWORDS, GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD,
    GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD, GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD,
    GLOBAL_VA_TABLE_HEADER_BYTES, GLOBAL_VA_TABLE_HEADER_DWORDS,
    GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD, GLOBAL_VA_TABLE_HEADER_HEAP_SLOT_COUNT_DWORD,
    GlobalVaTableEntry, GlobalVaTableHeader, HEAP_SLOT_KEY_BASE, HEAP_SLOT_KEY_STRIDE,
};
pub use gpl::{
    CompileActivityObserver, CompiledShaderStage, CreatedPipeline, CreatedPipelineLibrary,
    DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec, FrameOptimizationReport,
    FramePaceSample, GraphicsResolveOutcome, ImageComponentType, ImageViewKind,
    InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineLayoutDesc,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode,
    PipelineResolver, PipelineResolverConfig, PipelineResolverFactory,
    PipelineResolverFactoryConsumer, PipelineResolverFactoryConsumerSlot, PipelineTier,
    PipelineTimestampSample, ResolvedPipeline, ResourceHeapSetHandle, ResourceHeapSlot,
    ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate, StageBytecodeOwned,
    StageBytecodeRef,
};
pub use hud::{
    HudActivityState, HudMissingApiEntry, HudOverlayConsumer, HudOverlayConsumerSlot,
    HudOverlayProvider, HudOverlaySnapshot, HudShaderCompileProgress,
};
pub use image::{
    ComponentSwizzle, ImageDesc, ImageDimension, ImageHandle, ImageSubresourceRange,
    ImageUsageFlags, ImageViewSpec,
};
pub use input::{WindowKeySink, WindowKeySinkConsumer, WindowKeySinkConsumerSlot};
pub use memory::{
    BufferDesc, BufferHandle, BufferUploadSlice, BufferUsageFlags, GpuPressureObserver,
    GpuPressureObserverSlot, HeapPressure, HostPressureSample, MemoryPoolStats, MemoryRole,
    ObserverId, OwnedBufferUploadSlice, PressureCause, PressureReport, ReclaimOutcome,
    StagingUploadResult, UploadRoute,
};
pub use pipeline::{
    ContentDigest, DepthStencilFlags, DrawSequence, DrawVariantKey, IndexStripCut,
    InputElementSummary, PipelineBlendSummary, PipelineDepthStencilSummary, PipelineKind,
    PipelineRasterizerSummary, PipelineStageMask, PipelineStateDescriptor,
    PipelineStreamOutputSummary, PipelineTopologyClass, PipelineViewInstancingSummary,
    RasterizerFlags, RenderTargetBlendSummary, ShaderContainerSummary, ShaderStage,
    ShaderTelemetryConsumer, ShaderTelemetryConsumerSlot, ShaderTelemetrySource,
    ShaderTelemetrySourceSlot, ShaderTouchEvent, StencilOpSummary, StreamOutputEntrySummary,
    ViewInstanceLocationSummary,
};
pub use pipeline_enums::{
    BlendFactor, BlendOp, CompareOp, CullMode, FillMode, LogicOp, PrimitiveTopology, StencilOp,
};
pub use pixel_format::PixelFormat;
pub use presentation::{
    ColorSpacePreference, DeviceOpenRequest, DisplayHandle, PresentModeKind, PresentPolicy,
    PresentSurfaceProvider, PresentSurfaceProviderConsumer, PresentSurfaceProviderConsumerSlot,
    PresentSurfaceProviderSlot, PresentTarget, SurfaceExtent, SurfaceFormatKind,
    SurfaceHandleOwner, SwapchainConfig, SwapchainInfo, WindowHandle,
};
pub use root_layout::{
    D3D12_MAX_ROOT_COST, D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
    DESCRIPTOR_BINDING_PARAM_STRIDE, RESOURCE_HEAP_BINDING, RESOURCE_HEAP_META_STRIDE_BYTES,
    RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_BUFFER_SET,
    RESOURCE_HEAP_STORAGE_IMAGE_SET, RESOURCE_HEAP_STRIDE_BINDING, RootArgumentKind,
    RootArgumentLayout, SAMPLED_IMAGE_SET, SAMPLER_HEAP_BINDING, SAMPLER_HEAP_DESCRIPTOR_SET,
    STORAGE_IMAGE_SET, decode_resource_binding, sampler_heap_stage_mask,
};
pub use sampler::{SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter};
pub use submission_timing::SubmissionTiming;
pub use sync::{SubmissionTicket, TimelinePoint};
pub use timestamp::{ceil_timestamp_period_ns, scale_timestamp_ticks_ns};
use uvr_registry_core::Capability;

pub trait GraphicsBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn is_available(&self) -> bool;
    fn probe_capabilities(&self) -> Result<GpuCapabilities, GfxError>;
    fn open_device(&self, request: &DeviceOpenRequest)
    -> Result<Arc<dyn GraphicsDevice>, GfxError>;
}

pub trait GraphicsDevice: Send + Sync {
    fn capabilities(&self) -> &GpuCapabilities;
    fn refresh_memory_budgets(&self) -> Result<MemoryBudgetSnapshot, GfxError>;
    fn create_swapchain(&self, config: &SwapchainConfig) -> Result<Box<dyn Swapchain>, GfxError>;
    fn memory_stats(&self) -> Result<MemoryPoolStats, GfxError>;
    fn create_buffer(&self, desc: &BufferDesc) -> Result<BufferHandle, GfxError>;
    fn create_buffers(
        &self,
        descs: &[BufferDesc],
    ) -> Result<Vec<Result<BufferHandle, GfxError>>, GfxError> {
        let mut results = Vec::with_capacity(descs.len());
        for desc in descs {
            results.push(self.create_buffer(desc));
        }
        Ok(results)
    }
    fn destroy_buffer(&self, handle: BufferHandle) -> Result<(), GfxError>;
    fn buffer_device_address(&self, handle: BufferHandle) -> Result<u64, GfxError>;
    fn create_image(&self, desc: &ImageDesc) -> Result<ImageHandle, GfxError>;
    fn create_images(
        &self,
        descs: &[ImageDesc],
    ) -> Result<Vec<Result<ImageHandle, GfxError>>, GfxError> {
        let mut results = Vec::with_capacity(descs.len());
        for desc in descs {
            results.push(self.create_image(desc));
        }
        Ok(results)
    }
    fn destroy_image(&self, handle: ImageHandle) -> Result<(), GfxError>;
    fn create_sampler_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, GfxError>;
    fn update_sampler_heap_set(
        &self,
        handle: SamplerHeapSetHandle,
        updates: &[SamplerHeapUpdate],
    ) -> Result<(), GfxError>;
    fn destroy_sampler_heap_set(&self, handle: SamplerHeapSetHandle) -> Result<(), GfxError>;
    fn create_resource_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<ResourceHeapSetHandle, GfxError>;
    fn update_resource_heap_set(
        &self,
        handle: ResourceHeapSetHandle,
        updates: &[ResourceHeapUpdate],
    ) -> Result<(), GfxError>;
    fn destroy_resource_heap_set(&self, handle: ResourceHeapSetHandle) -> Result<(), GfxError>;
    fn upload_buffer(
        &self,
        dst: BufferHandle,
        dst_offset: u64,
        data: &[u8],
    ) -> Result<StagingUploadResult, GfxError>;
    fn upload_buffer_owned(
        &self,
        dst: BufferHandle,
        dst_offset: u64,
        data: Vec<u8>,
    ) -> Result<StagingUploadResult, GfxError> {
        self.upload_buffer(dst, dst_offset, &data)
    }
    fn upload_buffers(
        &self,
        uploads: &[BufferUploadSlice<'_>],
    ) -> Result<Vec<Result<StagingUploadResult, GfxError>>, GfxError> {
        let mut results = Vec::with_capacity(uploads.len());
        for upload in uploads {
            results.push(self.upload_buffer(upload.dst, upload.dst_offset, upload.data));
        }
        Ok(results)
    }
    fn upload_buffers_owned(
        &self,
        uploads: Vec<OwnedBufferUploadSlice>,
    ) -> Result<Vec<Result<StagingUploadResult, GfxError>>, GfxError> {
        let slices: Vec<BufferUploadSlice<'_>> = uploads
            .iter()
            .map(|u| BufferUploadSlice {
                dst: u.dst,
                dst_offset: u.dst_offset,
                data: u.data.as_slice(),
            })
            .collect();
        self.upload_buffers(&slices)
    }
    fn submit_ops(
        &self,
        role: QueueRole,
        ops: &[RecordedGpuOp],
        wait_tickets: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError>;
    fn is_ticket_completed(&self, ticket: SubmissionTicket) -> Result<bool, GfxError>;
    fn wait_ticket(&self, ticket: SubmissionTicket) -> Result<(), GfxError>;
    fn wait_idle(&self) -> Result<(), GfxError>;
    fn reclaim_memory(&self, target_bytes: u64) -> Result<ReclaimOutcome, GfxError>;
    fn register_pressure_observer(
        &self,
        observer: Arc<dyn GpuPressureObserver>,
    ) -> Result<ObserverId, GfxError>;
    fn unregister_pressure_observer(&self, id: ObserverId) -> Result<(), GfxError>;
    fn create_pipeline_layout(
        &self,
        desc: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, GfxError>;
    fn destroy_pipeline_layout(&self, handle: PipelineLayoutHandle) -> Result<(), GfxError>;
    fn create_graphics_pipeline_library(
        &self,
        part: &PipelineLibraryPart,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, GfxError>;
    fn destroy_pipeline_library(&self, handle: PipelineLibraryHandle) -> Result<(), GfxError>;
    fn link_graphics_pipeline(
        &self,
        libraries: &[PipelineLibraryHandle],
        layout: PipelineLayoutHandle,
        mode: PipelineLinkMode,
    ) -> Result<CreatedPipeline, GfxError>;
    fn create_monolithic_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[CompiledShaderStage],
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError>;
    fn create_compute_pipeline(
        &self,
        stage: &CompiledShaderStage,
        layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError>;
    fn destroy_pipeline(&self, handle: PipelineHandle) -> Result<(), GfxError>;
    fn export_pipeline_cache(&self) -> Result<Vec<u8>, GfxError>;
    fn export_pipeline_cache_delta(&self) -> Result<Option<Vec<u8>>, GfxError> {
        Ok(None)
    }
    fn import_pipeline_cache(&self, data: &[u8]) -> Result<(), GfxError>;
    fn import_pipeline_cache_batch(&self, blobs: &[&[u8]]) -> Result<(), GfxError> {
        for blob in blobs {
            if !blob.is_empty() {
                self.import_pipeline_cache(blob)?;
            }
        }
        Ok(())
    }
    fn merge_pipeline_cache_blobs(&self, _blobs: &[&[u8]]) -> Result<Option<Vec<u8>>, GfxError> {
        Ok(None)
    }
    fn set_pipeline_timestamps_enabled(&self, enabled: bool) -> Result<(), GfxError>;
    fn drain_pipeline_timestamps(&self) -> Result<Vec<PipelineTimestampSample>, GfxError>;
    fn take_submission_timing(&self) -> SubmissionTiming {
        SubmissionTiming::default()
    }
}

pub trait Swapchain: Send {
    fn info(&self) -> SwapchainInfo;
    fn recreate(&mut self, extent: SurfaceExtent) -> Result<SwapchainInfo, GfxError>;
    fn present_image(
        &mut self,
        image: ImageHandle,
        wait_tickets: &[SubmissionTicket],
    ) -> Result<(), GfxError>;
    fn present_clear(&mut self) -> Result<(), GfxError>;
}

pub struct GraphicsBackendSlot;

impl Capability for GraphicsBackendSlot {
    type Object = Arc<dyn GraphicsBackend>;
}

pub trait GraphicsBackendConsumer: Send + Sync {
    fn attach_graphics_backend(&self, backend: Arc<dyn GraphicsBackend>);
}

pub struct GraphicsBackendConsumerSlot;

impl Capability for GraphicsBackendConsumerSlot {
    type Object = Box<dyn GraphicsBackendConsumer>;
}
