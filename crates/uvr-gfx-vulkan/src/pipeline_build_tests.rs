// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    Alignment, ApiVersion, BlendFactor, BlendOp, CompareOp, CompiledShaderStage, ContentDigest,
    CullMode, DepthStencilFlags, DeviceKind, DeviceLimits, DrawVariantKey, DriverIdentity,
    FillMode, GfxError, GpuCapabilities, GpuFeatureFlags, IndexStripCut, LogicOp,
    PipelineBlendSummary, PipelineCacheIdentity, PipelineDepthStencilSummary, PipelineErrorKind,
    PipelineKind, PipelineRasterizerSummary, PipelineStageMask, PipelineStateDescriptor,
    PipelineStreamOutputSummary, PipelineTopologyClass, PipelineViewInstancingSummary, PixelFormat,
    RasterizerFlags, RenderTargetBlendSummary, ShaderStage, StencilOp, StencilOpSummary,
    SubgroupCapabilities, SubgroupControlFlags, SubgroupOperationFlags,
};

use super::gpl::validate_pre_raster_stages;
use super::{
    attach_geometry_input, resolve_effective_pipeline_formats, validate_monolithic_graphics_stages,
};
use crate::pipeline_state::monolithic_dynamic_states;

fn caps_with(features: GpuFeatureFlags) -> GpuCapabilities {
    let Ok(align_64) = Alignment::new(64) else {
        panic!("64 is a power of two");
    };
    GpuCapabilities {
        device_name: String::from("TestGpu"),
        device_kind: DeviceKind::Discrete,
        vendor_id: 0x1002,
        device_id: 0x744C,
        device_uuid: [0; 16],
        api_version: ApiVersion {
            major: 1,
            minor: 3,
            patch: 0,
        },
        driver: DriverIdentity {
            name: String::from("test"),
            info: String::from("1.0"),
            version: 1,
            driver_uuid: [0; 16],
        },
        pipeline_cache_id: PipelineCacheIdentity {
            vendor_id: 0x1002,
            device_id: 0x744C,
            cache_uuid: [0; 16],
            driver_version: 1,
        },
        pipeline_cache_probe: None,
        subgroup: SubgroupCapabilities {
            size: 32,
            min_size: Some(16),
            max_size: Some(32),
            max_compute_workgroup_subgroups: Some(32),
            supported_stages: PipelineStageMask::all(),
            required_size_stages: PipelineStageMask::empty(),
            quad_operations_in_all_stages: true,
            operations: SubgroupOperationFlags::BASIC,
            controls: SubgroupControlFlags::empty(),
        },
        limits: DeviceLimits {
            buffer_image_granularity: align_64,
            non_coherent_atom_size: align_64,
            min_memory_map_alignment: align_64,
            min_uniform_buffer_offset_alignment: align_64,
            min_storage_buffer_offset_alignment: align_64,
            min_texel_buffer_offset_alignment: align_64,
            optimal_buffer_copy_offset_alignment: align_64,
            optimal_buffer_copy_row_pitch_alignment: align_64,
            max_memory_allocation_count: 1024,
            max_memory_allocation_size: 1 << 30,
            max_buffer_size: Some(1 << 30),
            max_compute_shared_memory_size: 32_768,
            max_uniform_buffer_range: 65_536,
            max_storage_buffer_range: 134_217_728,
            max_bound_descriptor_sets: 4,
            max_push_constants_size: 128,
            max_descriptor_set_update_after_bind_samplers: 2048,
            max_per_stage_descriptor_update_after_bind_samplers: 2048,
            max_descriptor_set_update_after_bind_storage_buffers: 1_000_000,
            max_per_stage_descriptor_update_after_bind_storage_buffers: 1_000_000,
            max_descriptor_set_update_after_bind_sampled_images: 1_000_000,
            max_per_stage_descriptor_update_after_bind_sampled_images: 1_000_000,
            max_descriptor_set_update_after_bind_storage_images: 1_000_000,
            max_per_stage_descriptor_update_after_bind_storage_images: 1_000_000,
            max_per_stage_update_after_bind_resources: 4_000_000,
            max_update_after_bind_descriptors_in_all_pools: 4_000_000,
            max_viewports: 16,
            max_framebuffer_width: 16_384,
            max_framebuffer_height: 16_384,
            timestamp_period_ns_bits: 1.0f32.to_bits(),
        },
        queue_families: Vec::new(),
        memory_heaps: Vec::new(),
        memory_types: Vec::new(),
        memory_budgets: None,
        memory_pressure: None,
        features,
    }
}

fn stage(stage: ShaderStage) -> CompiledShaderStage {
    CompiledShaderStage {
        stage,
        spirv_words: vec![1],
        entry_point: String::from("main"),
        required_subgroup_size: None,
        require_full_subgroups: false,
    }
}

#[test]
fn monolithic_mesh_validation_gates_mesh_and_task_capabilities() {
    let none = caps_with(GpuFeatureFlags::empty());
    let mesh_only = caps_with(GpuFeatureFlags::MESH_SHADERS);
    let mesh_and_task = caps_with(GpuFeatureFlags::MESH_SHADERS | GpuFeatureFlags::TASK_SHADERS);

    let task_mesh_fs = [
        stage(ShaderStage::Task),
        stage(ShaderStage::Mesh),
        stage(ShaderStage::Fragment),
    ];
    let mesh_fs = [stage(ShaderStage::Mesh), stage(ShaderStage::Fragment)];

    assert_eq!(
        validate_monolithic_graphics_stages(&none, PipelineKind::Mesh, &mesh_fs)
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Mesh,
            },
        })
    );
    assert_eq!(
        validate_monolithic_graphics_stages(&mesh_only, PipelineKind::Mesh, &mesh_fs).ok(),
        Some(true)
    );
    assert_eq!(
        validate_monolithic_graphics_stages(&mesh_only, PipelineKind::Mesh, &task_mesh_fs)
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Task,
            },
        })
    );
    assert_eq!(
        validate_monolithic_graphics_stages(&mesh_and_task, PipelineKind::Mesh, &task_mesh_fs).ok(),
        Some(true)
    );
    assert_eq!(
        validate_monolithic_graphics_stages(
            &mesh_and_task,
            PipelineKind::Mesh,
            &[stage(ShaderStage::Task), stage(ShaderStage::Fragment)],
        )
        .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::MissingRequiredStage {
                stage: ShaderStage::Mesh,
            },
        })
    );
    assert_eq!(
        validate_monolithic_graphics_stages(
            &mesh_and_task,
            PipelineKind::Mesh,
            &[stage(ShaderStage::Vertex), stage(ShaderStage::Mesh)],
        )
        .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Vertex,
            },
        })
    );
    assert_eq!(
        validate_monolithic_graphics_stages(
            &mesh_and_task,
            PipelineKind::Graphics,
            &[stage(ShaderStage::Mesh)],
        )
        .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Mesh,
            },
        })
    );
    assert_eq!(
        validate_monolithic_graphics_stages(
            &mesh_and_task,
            PipelineKind::Graphics,
            &[stage(ShaderStage::Vertex), stage(ShaderStage::Fragment)],
        )
        .ok(),
        Some(false)
    );
}

#[test]
fn attach_geometry_input_omits_vertex_input_and_input_assembly_for_mesh() {
    let mesh_info = attach_geometry_input(vk::GraphicsPipelineCreateInfo::default(), None);
    assert!(mesh_info.p_vertex_input_state.is_null());
    assert!(mesh_info.p_input_assembly_state.is_null());

    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default();
    let gfx_info =
        attach_geometry_input(vk::GraphicsPipelineCreateInfo::default(), Some((&vi, &ia)));
    assert!(!gfx_info.p_vertex_input_state.is_null());
    assert!(!gfx_info.p_input_assembly_state.is_null());

    let dyn_states = monolithic_dynamic_states(&caps_with(GpuFeatureFlags::empty()), false);
    assert!(!dyn_states.contains(&vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE));
    assert!(!dyn_states.contains(&vk::DynamicState::PRIMITIVE_TOPOLOGY));
}

#[test]
fn monolithic_geometry_stage_validation_enforces_feature_and_pairing() {
    let none = caps_with(GpuFeatureFlags::empty());
    let gs_caps = caps_with(GpuFeatureFlags::GEOMETRY_SHADER);
    let all_caps = caps_with(
        GpuFeatureFlags::GEOMETRY_SHADER
            | GpuFeatureFlags::MESH_SHADERS
            | GpuFeatureFlags::TASK_SHADERS,
    );

    let vs_gs = [stage(ShaderStage::Vertex), stage(ShaderStage::Geometry)];
    let vs_gs_fs = [
        stage(ShaderStage::Vertex),
        stage(ShaderStage::Geometry),
        stage(ShaderStage::Fragment),
    ];

    assert_eq!(
        validate_monolithic_graphics_stages(&none, PipelineKind::Graphics, &vs_gs)
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Geometry,
            },
        })
    );
    assert_eq!(
        validate_monolithic_graphics_stages(&gs_caps, PipelineKind::Graphics, &vs_gs).ok(),
        Some(false)
    );
    assert_eq!(
        validate_monolithic_graphics_stages(&gs_caps, PipelineKind::Graphics, &vs_gs_fs).ok(),
        Some(false)
    );
    assert_eq!(
        validate_monolithic_graphics_stages(
            &gs_caps,
            PipelineKind::Graphics,
            &[stage(ShaderStage::Geometry), stage(ShaderStage::Fragment)],
        )
        .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::MissingRequiredStage {
                stage: ShaderStage::Vertex,
            },
        })
    );
    assert_eq!(
        validate_monolithic_graphics_stages(
            &gs_caps,
            PipelineKind::Graphics,
            &[
                stage(ShaderStage::Vertex),
                stage(ShaderStage::Geometry),
                stage(ShaderStage::Geometry),
            ],
        )
        .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Geometry,
            },
        })
    );
    assert_eq!(
        validate_monolithic_graphics_stages(
            &all_caps,
            PipelineKind::Mesh,
            &[stage(ShaderStage::Mesh), stage(ShaderStage::Geometry)],
        )
        .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Geometry,
            },
        })
    );
    assert_eq!(
        validate_monolithic_graphics_stages(&all_caps, PipelineKind::Compute, &vs_gs)
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Compute,
            },
        })
    );
}

#[test]
fn gpl_pre_raster_geometry_stage_validation_enforces_feature_and_pairing() {
    let none = caps_with(GpuFeatureFlags::empty());
    let gs_caps = caps_with(GpuFeatureFlags::GEOMETRY_SHADER);
    let vs = stage(ShaderStage::Vertex);
    let gs = stage(ShaderStage::Geometry);
    let fs = stage(ShaderStage::Fragment);
    assert!(validate_pre_raster_stages(&none, &vs, None).is_ok());
    assert_eq!(
        validate_pre_raster_stages(&none, &vs, Some(&gs)).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Geometry,
            },
        })
    );
    assert!(validate_pre_raster_stages(&gs_caps, &vs, Some(&gs)).is_ok());
    assert_eq!(
        validate_pre_raster_stages(&gs_caps, &gs, None).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Geometry,
            },
        })
    );
    assert_eq!(
        validate_pre_raster_stages(&gs_caps, &vs, Some(&fs)).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Fragment,
            },
        })
    );
}

fn sample_desc(
    color_formats: Vec<PixelFormat>,
    depth_format: PixelFormat,
) -> PipelineStateDescriptor {
    let rt = RenderTargetBlendSummary {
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
    let face = StencilOpSummary {
        fail_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        func: CompareOp::Always,
    };
    PipelineStateDescriptor {
        pipeline_digest: ContentDigest::default(),
        kind: PipelineKind::Graphics,
        stages: PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT,
        stage_digests: Vec::new(),
        root_signature_digest: None,
        root_argument_layout: None,
        color_formats,
        depth_format,
        sample_count: 1,
        sample_quality: 0,
        topology_class: PipelineTopologyClass::Triangle,
        strip_cut: IndexStripCut::Disabled,
        blend: PipelineBlendSummary {
            alpha_to_coverage_enable: false,
            independent_blend_enable: false,
            render_targets: [rt; 8],
        },
        rasterizer: PipelineRasterizerSummary {
            fill_mode: FillMode::Solid,
            cull_mode: CullMode::None,
            depth_bias: 0,
            depth_bias_clamp_bits: 0,
            slope_scaled_depth_bias_bits: 0,
            forced_sample_count: 0,
            conservative_raster: 0,
            flags: RasterizerFlags::DEPTH_CLIP_ENABLE,
        },
        depth_stencil: PipelineDepthStencilSummary {
            depth_func: CompareOp::Less,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: face,
            back_face: face,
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
fn effective_pipeline_formats_mask_unbound_attachments_only_without_unused_attachments_ext() {
    let desc = sample_desc(
        vec![PixelFormat::Rgba8Unorm, PixelFormat::Rgba16Float],
        PixelFormat::D32Float,
    );
    let variant = DrawVariantKey {
        bound_rtv_formats: vec![PixelFormat::Rgba8Unorm, PixelFormat::Unknown],
        bound_dsv_format: PixelFormat::Unknown,
        ..DrawVariantKey::default()
    };

    let without_ext = caps_with(GpuFeatureFlags::DYNAMIC_RENDERING);
    assert_eq!(
        resolve_effective_pipeline_formats(&without_ext, &desc, &variant),
        (
            vec![PixelFormat::Rgba8Unorm, PixelFormat::Unknown],
            PixelFormat::Unknown
        )
    );

    let with_ext = caps_with(
        GpuFeatureFlags::DYNAMIC_RENDERING | GpuFeatureFlags::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
    );
    assert_eq!(
        resolve_effective_pipeline_formats(&with_ext, &desc, &variant),
        (
            vec![PixelFormat::Rgba8Unorm, PixelFormat::Rgba16Float],
            PixelFormat::D32Float
        )
    );
}
