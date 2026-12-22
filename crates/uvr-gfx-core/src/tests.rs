// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_registry_core::LayerStore;

use crate::{
    Alignment, BlendFactor, BlendOp, BufferHandle, BufferUsageFlags, CompareOp, ContentDigest,
    CullMode, DepthStencilFlags, DeviceKind, DrawVariantKey, FillMode, GfxError, GpuFeatureFlags,
    GpuPressureObserver, GpuPressureObserverSlot, GraphicsBackend, GraphicsBackendSlot,
    GraphicsDevice, HudOverlayConsumer, HudOverlayConsumerSlot, HudOverlayProvider, ImageHandle,
    ImageUsageFlags, IndexStripCut, LogicOp, MemoryPressure, MemoryPropertyFlags,
    PipelineBlendSummary, PipelineDepthStencilSummary, PipelineErrorKind, PipelineHandle,
    PipelineKind, PipelineLayoutHandle, PipelineLibraryHandle, PipelineRasterizerSummary,
    PipelineResolver, PipelineResolverConfig, PipelineResolverFactory,
    PipelineResolverFactoryConsumer, PipelineResolverFactoryConsumerSlot, PipelineStageMask,
    PipelineStateDescriptor, PipelineStreamOutputSummary, PipelineTier, PipelineTopologyClass,
    PipelineViewInstancingSummary, PixelFormat, PresentSurfaceProvider,
    PresentSurfaceProviderConsumer, PresentSurfaceProviderConsumerSlot, PresentSurfaceProviderSlot,
    PresentationFailureKind, PrimitiveTopology, ProbeFailureKind, RasterizerFlags,
    RenderTargetBlendSummary, SamplerHeapSetHandle, ShaderStage, ShaderTelemetryConsumer,
    ShaderTelemetryConsumerSlot, ShaderTelemetrySource, ShaderTelemetrySourceSlot, StencilOp,
    StencilOpSummary, SubgroupControlFlags, SubgroupOperationFlags, SurfaceExtent, Swapchain,
    TimelinePoint, WindowKeySink, WindowKeySinkConsumer, WindowKeySinkConsumerSlot,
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
    assert!(ShaderStage::TessellationControl.rank() < ShaderStage::TessellationEvaluation.rank());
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
    let heap_handle = SamplerHeapSetHandle::new(nine);
    assert_eq!(layout_handle.to_string(), "pipeline_layout#2");
    assert_eq!(lib_handle.to_string(), "pipeline_library#9");
    assert_eq!(pipe_handle.to_string(), "pipeline#1");
    assert_eq!(heap_handle.to_string(), "sampler_heap_set#9");
    assert_eq!(heap_handle.get(), 9);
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
        async_graphics_compile: false,
    };
    assert!(cfg.enable_tier2);
    assert!(cfg.cache_dir.is_none());
    assert!(!cfg.async_graphics_compile);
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

fn sample_descriptor(cull_mode: CullMode) -> PipelineStateDescriptor {
    let rt_blend = RenderTargetBlendSummary {
        blend_enable: false,
        logic_op_enable: false,
        src_blend: BlendFactor::One,
        dst_blend: BlendFactor::Zero,
        blend_op: BlendOp::Add,
        src_blend_alpha: BlendFactor::One,
        dst_blend_alpha: BlendFactor::Zero,
        blend_op_alpha: BlendOp::Add,
        logic_op: LogicOp::Noop,
        write_mask: 0x0F,
    };
    let stencil = StencilOpSummary {
        fail_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        func: CompareOp::Always,
    };
    PipelineStateDescriptor {
        pipeline_digest: ContentDigest::from_bytes([0x11; 32]),
        kind: PipelineKind::Graphics,
        stages: PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT,
        stage_digests: Vec::new(),
        root_signature_digest: None,
        root_argument_layout: None,
        color_formats: vec![PixelFormat::Rgba8Unorm],
        depth_format: PixelFormat::Unknown,
        sample_count: 1,
        sample_quality: 0,
        topology_class: PipelineTopologyClass::Triangle,
        strip_cut: IndexStripCut::Disabled,
        blend: PipelineBlendSummary {
            alpha_to_coverage_enable: false,
            independent_blend_enable: false,
            render_targets: [rt_blend; 8],
        },
        rasterizer: PipelineRasterizerSummary {
            fill_mode: FillMode::Solid,
            cull_mode,
            depth_bias: -2,
            depth_bias_clamp_bits: 0x3F80_0000,
            slope_scaled_depth_bias_bits: 0x3F00_0000,
            forced_sample_count: 0,
            conservative_raster: 0,
            flags: RasterizerFlags::FRONT_COUNTER_CLOCKWISE | RasterizerFlags::DEPTH_CLIP_ENABLE,
        },
        depth_stencil: PipelineDepthStencilSummary {
            depth_func: CompareOp::Less,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: stencil,
            back_face: stencil,
            flags: DepthStencilFlags::empty(),
        },
        input_elements: Vec::new(),
        stream_output: PipelineStreamOutputSummary::default(),
        view_instancing: PipelineViewInstancingSummary::default(),
        sample_mask: u32::MAX,
        flags: 0,
    }
}

#[test]
fn effective_rasterizer_disables_culling_only_for_rect_list() {
    let back_desc = sample_descriptor(CullMode::Back);
    let front_desc = sample_descriptor(CullMode::Front);
    let rect_variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::RectList,
        ..DrawVariantKey::default()
    };
    let tri_variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        ..DrawVariantKey::default()
    };

    let rect_back = back_desc.effective_rasterizer(&rect_variant);
    assert_eq!(rect_back.cull_mode, CullMode::None);
    assert_eq!(
        rect_back,
        PipelineRasterizerSummary {
            cull_mode: CullMode::None,
            ..back_desc.rasterizer
        }
    );

    let rect_front = front_desc.effective_rasterizer(&rect_variant);
    assert_eq!(rect_front.cull_mode, CullMode::None);

    assert_eq!(
        back_desc.effective_rasterizer(&tri_variant),
        back_desc.rasterizer
    );
    assert_eq!(
        front_desc.effective_rasterizer(&tri_variant),
        front_desc.rasterizer
    );
}

#[test]
fn multi_viewport_feature_flag_formats_display_name() {
    let err = GfxError::UnsupportedFeature {
        missing: GpuFeatureFlags::MULTI_VIEWPORT,
    };
    assert_eq!(
        err.to_string(),
        "unsupported graphics features: multi_viewport"
    );
}

#[test]
fn integer_pixel_format_classification_holds() {
    assert!(PixelFormat::R32Uint.is_uint());
    assert!(PixelFormat::Rgba8Uint.is_uint());
    assert!(PixelFormat::Rgb10A2Uint.is_uint());
    assert!(!PixelFormat::R32Uint.is_sint());
    assert!(PixelFormat::R32Sint.is_sint());
    assert!(PixelFormat::Rgba16Sint.is_sint());
    assert!(!PixelFormat::R32Sint.is_uint());
    assert!(!PixelFormat::Rgba8Unorm.is_uint());
    assert!(!PixelFormat::Rgba8Unorm.is_sint());
    assert!(!PixelFormat::R32Float.is_uint());
    assert!(!PixelFormat::D24UnormS8Uint.is_uint());
}

#[test]
fn indirect_feature_flags_format_display_names() {
    let flags = GpuFeatureFlags::MULTI_DRAW_INDIRECT | GpuFeatureFlags::DRAW_INDIRECT_COUNT;
    assert_eq!(
        flags.to_string(),
        "multi_draw_indirect, draw_indirect_count"
    );
    let stage_flags = GpuFeatureFlags::SHADER_DRAW_PARAMETERS
        | GpuFeatureFlags::GEOMETRY_SHADER
        | GpuFeatureFlags::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS;
    assert_eq!(
        stage_flags.to_string(),
        "shader_draw_parameters, geometry_shader, dynamic_rendering_unused_attachments"
    );
}
