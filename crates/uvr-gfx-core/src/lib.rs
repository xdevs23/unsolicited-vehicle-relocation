// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

pub mod capabilities;
pub mod command;
pub mod error;
mod error_kinds;
pub mod gpl;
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
pub mod sync;

pub use capabilities::{
    Alignment, ApiVersion, DeviceKind, DeviceLimits, DriverIdentity, GpuCapabilities,
    GpuFeatureFlags, MemoryBudget, MemoryBudgetSnapshot, MemoryHeapInfo, MemoryPressure,
    MemoryPropertyFlags, MemoryTypeInfo, PipelineCacheIdentity, PipelineCacheProbe,
    QueueCapabilityFlags, QueueFamilyInfo, QueueRole, SubgroupCapabilities, SubgroupControlFlags,
    SubgroupOperationFlags,
};
pub use command::{
    BarrierStage, BindDescriptorsOp, BufferCopyOp, BufferImageCopyOp, ClearColorOp,
    ClearColorSubresourceOp, ClearDepthStencilOp, ClearDepthStencilSubresourceOp,
    DescriptorBindingWrite, DescriptorResourceRef, DispatchOp, DrawIndexedOp, DrawOp, ImageCopyOp,
    IndexBufferBind, MemoryBarrierOp, PushConstantsOp, RecordedGpuOp, RenderingAttachment,
    RenderingPassOp, RenderingPassSubresourceOp, ScissorOp, VertexBufferBind, ViewportOp,
};
pub use error::{
    DriverStatus, GfxError, GfxOperation, PipelineErrorKind, PresentationFailureKind,
    ProbeFailureKind,
};
pub use gpl::{
    CompiledShaderStage, CreatedPipeline, CreatedPipelineLibrary, DescriptorBindingKind,
    DescriptorBindingSpec, FrameOptimizationReport, FramePaceSample, ImageComponentType,
    ImageViewKind, InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineLayoutDesc,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode,
    PipelineResolver, PipelineResolverConfig, PipelineResolverFactory,
    PipelineResolverFactoryConsumer, PipelineResolverFactoryConsumerSlot, PipelineTier,
    ResolvedPipeline, StageBytecodeRef,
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
    BufferDesc, BufferHandle, BufferUsageFlags, GpuPressureObserver, GpuPressureObserverSlot,
    HeapPressure, HostPressureSample, MemoryPoolStats, MemoryRole, ObserverId, PressureCause,
    PressureReport, ReclaimOutcome, StagingUploadResult, UploadRoute,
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
    RootArgumentKind, RootArgumentLayout, SAMPLER_HEAP_BINDING, SAMPLER_HEAP_DESCRIPTOR_SET,
};
pub use sampler::{SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter};
pub use sync::{SubmissionTicket, TimelinePoint};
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
    fn destroy_buffer(&self, handle: BufferHandle) -> Result<(), GfxError>;
    fn create_image(&self, desc: &ImageDesc) -> Result<ImageHandle, GfxError>;
    fn destroy_image(&self, handle: ImageHandle) -> Result<(), GfxError>;
    fn upload_buffer(
        &self,
        dst: BufferHandle,
        dst_offset: u64,
        data: &[u8],
    ) -> Result<StagingUploadResult, GfxError>;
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
    fn import_pipeline_cache(&self, data: &[u8]) -> Result<(), GfxError>;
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

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use uvr_registry_core::LayerStore;

    use crate::{
        Alignment, BufferHandle, BufferUsageFlags, ContentDigest, DeviceKind, GfxError,
        GpuFeatureFlags, GpuPressureObserver, GpuPressureObserverSlot, GraphicsBackend,
        GraphicsBackendSlot, GraphicsDevice, HudOverlayConsumer, HudOverlayConsumerSlot,
        HudOverlayProvider, ImageHandle, ImageUsageFlags, MemoryPressure, MemoryPropertyFlags,
        PipelineErrorKind, PipelineHandle, PipelineLayoutHandle, PipelineLibraryHandle,
        PipelineResolver, PipelineResolverConfig, PipelineResolverFactory,
        PipelineResolverFactoryConsumer, PipelineResolverFactoryConsumerSlot, PipelineStageMask,
        PipelineTier, PixelFormat, PresentSurfaceProvider, PresentSurfaceProviderConsumer,
        PresentSurfaceProviderConsumerSlot, PresentSurfaceProviderSlot, PresentationFailureKind,
        ProbeFailureKind, ShaderStage, ShaderTelemetryConsumer, ShaderTelemetryConsumerSlot,
        ShaderTelemetrySource, ShaderTelemetrySourceSlot, SubgroupControlFlags,
        SubgroupOperationFlags, SurfaceExtent, Swapchain, TimelinePoint, WindowKeySink,
        WindowKeySinkConsumer, WindowKeySinkConsumerSlot,
    };

    #[test]
    fn bitflag_operations_compose_and_truncate_cleanly() {
        let stages = PipelineStageMask::VERTEX
            .union(PipelineStageMask::TASK)
            .union(PipelineStageMask::MESH)
            .union(PipelineStageMask::FRAGMENT);
        assert!(stages.contains(PipelineStageMask::VERTEX));
        assert!(stages.contains(PipelineStageMask::TASK));
        assert!(stages.contains(PipelineStageMask::MESH));
        assert!(stages.contains(PipelineStageMask::FRAGMENT));
        assert!(!stages.contains(PipelineStageMask::COMPUTE));
        assert_eq!(
            PipelineStageMask::from_bits_truncate(u32::MAX).bits(),
            0b1111_1111
        );

        let subgroup_ops = SubgroupOperationFlags::ARITHMETIC.union(SubgroupOperationFlags::BALLOT);
        assert!(subgroup_ops.contains(SubgroupOperationFlags::ARITHMETIC));
        assert!(!subgroup_ops.contains(SubgroupOperationFlags::QUAD));

        let subgroup_ctrl = SubgroupControlFlags::SIZE_CONTROL;
        assert!(subgroup_ctrl.contains(SubgroupControlFlags::SIZE_CONTROL));
        assert!(!subgroup_ctrl.contains(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS));

        let mem = MemoryPropertyFlags::DEVICE_LOCAL.union(MemoryPropertyFlags::HOST_VISIBLE);
        assert!(mem.contains(MemoryPropertyFlags::DEVICE_LOCAL));
        assert!(!mem.contains(MemoryPropertyFlags::PROTECTED));

        let gpu = GpuFeatureFlags::DESCRIPTOR_INDEXING.union(GpuFeatureFlags::MESH_SHADERS);
        assert!(gpu.contains(GpuFeatureFlags::MESH_SHADERS));
        assert!(!gpu.contains(GpuFeatureFlags::RAY_TRACING));
    }

    #[test]
    fn rankings_alignments_and_extents_validate_invariants() {
        assert!(DeviceKind::Discrete.rank() > DeviceKind::Integrated.rank());
        assert!(DeviceKind::Integrated.rank() > DeviceKind::Virtual.rank());
        assert!(DeviceKind::Virtual.rank() > DeviceKind::Cpu.rank());
        assert!(DeviceKind::Cpu.rank() > DeviceKind::Other.rank());

        assert!(MemoryPressure::Critical.rank() > MemoryPressure::Elevated.rank());
        assert!(MemoryPressure::Elevated.rank() > MemoryPressure::Nominal.rank());

        assert_eq!(Alignment::new(256).map(Alignment::get), Ok(256));
        assert_eq!(
            Alignment::new(0),
            Err(GfxError::InvalidAlignment { value: 0 })
        );
        assert_eq!(
            Alignment::new(24),
            Err(GfxError::InvalidAlignment { value: 24 })
        );

        assert!(SurfaceExtent::new(1280, 720).is_ok());
        assert_eq!(
            SurfaceExtent::new(0, 720),
            Err(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::InvalidExtent,
            })
        );
        assert_eq!(
            SurfaceExtent::new(1280, 0),
            Err(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::InvalidExtent,
            })
        );
    }

    #[test]
    fn gfx_error_display_and_trait_object_safety_hold() {
        fn assert_send_sync_object_safe<T: ?Sized + Send + Sync>() {}

        assert_send_sync_object_safe::<dyn GraphicsBackend>();
        assert_send_sync_object_safe::<dyn GraphicsDevice>();
        assert_send_sync_object_safe::<dyn GpuPressureObserver>();
        assert_send_sync_object_safe::<dyn ShaderTelemetryConsumer>();
        assert_send_sync_object_safe::<dyn ShaderTelemetrySource>();
        assert_send_sync_object_safe::<dyn PipelineResolver>();
        assert_send_sync_object_safe::<dyn PipelineResolverFactory>();
        assert_send_sync_object_safe::<dyn PipelineResolverFactoryConsumer>();

        let store = LayerStore::new();
        assert_eq!(store.all::<GraphicsBackendSlot>().map(|v| v.len()), Ok(0));
        assert_eq!(
            store.all::<GpuPressureObserverSlot>().map(|v| v.len()),
            Ok(0)
        );
        assert_eq!(
            store.all::<ShaderTelemetryConsumerSlot>().map(|v| v.len()),
            Ok(0)
        );
        assert_eq!(
            store.all::<ShaderTelemetrySourceSlot>().map(|v| v.len()),
            Ok(0)
        );
        assert_eq!(
            store
                .all::<PipelineResolverFactoryConsumerSlot>()
                .map(|v| v.len()),
            Ok(0)
        );

        let digest = ContentDigest::from_bytes([0xAB; 32]);
        assert_eq!(digest.as_bytes(), &[0xAB; 32]);
        assert_eq!(digest.to_string(), "ab".repeat(32));
        assert_eq!(ShaderStage::Task.to_stage_mask(), PipelineStageMask::TASK);
        assert_eq!(ShaderStage::Mesh.to_stage_mask(), PipelineStageMask::MESH);
        assert_eq!(ShaderStage::Compute.short_label(), "cs");
        assert_eq!(ShaderStage::Fragment.short_label(), "fs");
        assert_eq!(ShaderStage::Vertex.to_string(), "vertex");
        assert_eq!(
            ShaderStage::TessellationControl.to_string(),
            "tessellation control"
        );
        assert_eq!(
            ShaderStage::TessellationEvaluation.to_string(),
            "tessellation evaluation"
        );
        assert_eq!(ShaderStage::Geometry.to_string(), "geometry");
        assert_eq!(ShaderStage::Task.to_string(), "task");
        assert_eq!(ShaderStage::Mesh.to_string(), "mesh");
        assert_eq!(ShaderStage::Fragment.to_string(), "fragment");
        assert_eq!(ShaderStage::Compute.to_string(), "compute");
        assert!(ShaderStage::Vertex.rank() < ShaderStage::TessellationControl.rank());
        assert!(
            ShaderStage::TessellationControl.rank() < ShaderStage::TessellationEvaluation.rank()
        );
        assert!(ShaderStage::TessellationEvaluation.rank() < ShaderStage::Geometry.rank());
        assert!(ShaderStage::Geometry.rank() < ShaderStage::Task.rank());
        assert!(ShaderStage::Task.rank() < ShaderStage::Mesh.rank());
        assert!(ShaderStage::Mesh.rank() < ShaderStage::Fragment.rank());
        assert!(ShaderStage::Fragment.rank() < ShaderStage::Compute.rank());

        let usage = BufferUsageFlags::TRANSFER_DST | BufferUsageFlags::STORAGE;
        assert!(usage.contains(BufferUsageFlags::TRANSFER_DST));
        assert!(!usage.contains(BufferUsageFlags::DEVICE_ADDRESS));
        let Some(two) = NonZeroU64::new(2) else {
            panic!("2 is non-zero");
        };
        let Some(nine) = NonZeroU64::new(9) else {
            panic!("9 is non-zero");
        };
        assert!(TimelinePoint::new(two) > TimelinePoint::new(NonZeroU64::MIN));

        let bad_handle = GfxError::InvalidBufferHandle {
            handle: BufferHandle::new(nine),
        };
        assert!(bad_handle.to_string().contains("buffer#9"));

        let probe_err = GfxError::CapabilityProbeFailed {
            detail: ProbeFailureKind::NoPhysicalDevice,
        };
        assert!(probe_err.to_string().contains("physical"));

        let pipe_err = GfxError::InvalidPipelineState {
            reason: PipelineErrorKind::InvalidSampleCount { sample_count: 3 },
        };
        assert!(pipe_err.to_string().contains('3'));

        let layout_handle = PipelineLayoutHandle::new(two);
        let lib_handle = PipelineLibraryHandle::new(nine);
        let pipe_handle = PipelineHandle::new(NonZeroU64::MIN);
        assert_eq!(layout_handle.to_string(), "pipeline_layout#2");
        assert_eq!(lib_handle.to_string(), "pipeline_library#9");
        assert_eq!(pipe_handle.to_string(), "pipeline#1");
        let gpl_err = GfxError::PipelineFailed {
            reason: PipelineErrorKind::GraphicsPipelineLibraryUnavailable,
        };
        assert!(gpl_err.to_string().contains("pipeline library"));

        let feat_err = GfxError::UnsupportedFeature {
            missing: GpuFeatureFlags::DESCRIPTOR_INDEXING | GpuFeatureFlags::MESH_SHADERS,
        };
        assert_eq!(
            feat_err.to_string(),
            "unsupported graphics features: descriptor_indexing, mesh_shaders"
        );
    }

    #[test]
    fn pipeline_tier_display_and_cache_error_formatting_hold() {
        assert_eq!(
            PipelineTier::Tier1FastLinked.to_string(),
            "tier1_fast_linked"
        );
        assert_eq!(
            PipelineTier::Tier1Monolithic.to_string(),
            "tier1_monolithic"
        );
        assert_eq!(PipelineTier::Tier2Optimized.to_string(), "tier2_optimized");
        let cfg = PipelineResolverConfig {
            enable_tier2: true,
            cache_dir: None,
        };
        assert!(cfg.enable_tier2);
        assert!(cfg.cache_dir.is_none());
        let cache_err = GfxError::PipelineFailed {
            reason: PipelineErrorKind::CacheSerializationFailed,
        };
        assert!(cache_err.to_string().contains("serialization"));
    }

    #[test]
    fn image_handles_usage_flags_and_presentation_slots_hold() {
        fn assert_send_sync_object_safe<T: ?Sized + Send + Sync>() {}
        fn assert_send_object_safe<T: ?Sized + Send>() {}

        assert_send_sync_object_safe::<dyn PresentSurfaceProvider>();
        assert_send_sync_object_safe::<dyn PresentSurfaceProviderConsumer>();
        assert_send_sync_object_safe::<dyn HudOverlayProvider>();
        assert_send_sync_object_safe::<dyn HudOverlayConsumer>();
        assert_send_sync_object_safe::<dyn WindowKeySink>();
        assert_send_sync_object_safe::<dyn WindowKeySinkConsumer>();
        assert_send_object_safe::<dyn Swapchain>();

        let store = LayerStore::new();
        assert_eq!(
            store.all::<PresentSurfaceProviderSlot>().map(|v| v.len()),
            Ok(0)
        );
        assert_eq!(
            store
                .all::<PresentSurfaceProviderConsumerSlot>()
                .map(|v| v.len()),
            Ok(0)
        );
        assert_eq!(
            store.all::<HudOverlayConsumerSlot>().map(|v| v.len()),
            Ok(0)
        );
        assert_eq!(
            store.all::<WindowKeySinkConsumerSlot>().map(|v| v.len()),
            Ok(0)
        );

        let Some(seven) = NonZeroU64::new(7) else {
            panic!("7 is non-zero");
        };
        let handle = ImageHandle::new(seven);
        assert_eq!(handle.to_string(), "image#7");

        let usage = ImageUsageFlags::TRANSFER_DST
            | ImageUsageFlags::SAMPLED
            | ImageUsageFlags::COLOR_ATTACHMENT;
        assert!(usage.contains(ImageUsageFlags::TRANSFER_DST));
        assert!(usage.contains(ImageUsageFlags::SAMPLED));
        assert!(usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(!usage.contains(ImageUsageFlags::STORAGE));
        assert!(!usage.contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT));
        assert_eq!(
            ImageUsageFlags::from_bits_truncate(u32::MAX).bits(),
            0b11_1111
        );

        let handle_err = GfxError::InvalidImageHandle { handle };
        assert_eq!(handle_err.to_string(), "invalid image handle image#7");

        let fmt_err = GfxError::UnsupportedImageFormat {
            format: PixelFormat::Unknown,
        };
        assert!(fmt_err.to_string().contains("unsupported image format"));
    }
}
