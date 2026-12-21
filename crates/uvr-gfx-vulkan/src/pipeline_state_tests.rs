// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    Alignment, ApiVersion, BlendFactor, BlendOp, CompareOp, CompiledShaderStage, CullMode,
    DepthStencilFlags, DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec,
    DeviceKind, DeviceLimits, DriverIdentity, FillMode, GfxError, GpuCapabilities, GpuFeatureFlags,
    IndexStripCut, InputElementSummary, LogicOp, PipelineBlendSummary, PipelineCacheIdentity,
    PipelineDepthStencilSummary, PipelineErrorKind, PipelineLayoutDesc, PipelineRasterizerSummary,
    PipelineStageMask, PipelineTopologyClass, PixelFormat, PrimitiveTopology, RasterizerFlags,
    RenderTargetBlendSummary, ShaderStage, StencilOp, StencilOpSummary, SubgroupCapabilities,
    SubgroupControlFlags, SubgroupOperationFlags,
};

use crate::pipeline_layout::validate_pipeline_layout_limits;
use crate::pipeline_state::{
    FRAGMENT_OUTPUT_DYNAMIC_STATES, FRAGMENT_SHADER_DYNAMIC_STATES, PRE_RASTER_DYNAMIC_STATES,
    build_color_blend_attachments, build_depth_stencil_state, build_multisample_state,
    build_rasterization_state, build_vertex_input_data, fragment_shader_dynamic_states,
    monolithic_dynamic_states, validate_shader_stage_subgroup,
};

fn test_caps(features: GpuFeatureFlags) -> GpuCapabilities {
    let Ok(align_64) = Alignment::new(64) else {
        panic!("64 is a power of two");
    };
    GpuCapabilities {
        device_name: String::from("TestGpu"),
        device_kind: DeviceKind::Discrete,
        vendor_id: 0x8086,
        device_id: 0xE20B,
        device_uuid: [0x11; 16],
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
            vendor_id: 0x8086,
            device_id: 0xE20B,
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
            required_size_stages: PipelineStageMask::COMPUTE,
            quad_operations_in_all_stages: true,
            operations: SubgroupOperationFlags::BASIC,
            controls: SubgroupControlFlags::SIZE_CONTROL
                | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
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
            max_viewports: 16,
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

fn default_rt_blend() -> RenderTargetBlendSummary {
    RenderTargetBlendSummary {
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
    }
}

#[test]
fn multisample_builder_and_dynamic_state_lists_match_gpl_contract() {
    let mask = [0x0Fu32];
    let frag_shader_ms = build_multisample_state(vk::SampleCountFlags::TYPE_4, true, &mask);
    let frag_output_ms = build_multisample_state(vk::SampleCountFlags::TYPE_4, true, &mask);
    assert_eq!(
        frag_shader_ms.rasterization_samples,
        frag_output_ms.rasterization_samples
    );
    assert_eq!(
        frag_shader_ms.alpha_to_coverage_enable,
        frag_output_ms.alpha_to_coverage_enable
    );
    assert_eq!(frag_shader_ms.p_sample_mask, frag_output_ms.p_sample_mask);
    assert!(!frag_shader_ms.p_sample_mask.is_null());

    let full_mask = [u32::MAX];
    let default_ms = build_multisample_state(vk::SampleCountFlags::TYPE_1, false, &full_mask);
    assert!(default_ms.p_sample_mask.is_null());

    assert_eq!(
        PRE_RASTER_DYNAMIC_STATES,
        [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]
    );
    assert_eq!(
        FRAGMENT_SHADER_DYNAMIC_STATES,
        [vk::DynamicState::STENCIL_REFERENCE]
    );
    assert_eq!(
        FRAGMENT_OUTPUT_DYNAMIC_STATES,
        [vk::DynamicState::BLEND_CONSTANTS]
    );
    let no_db = test_caps(GpuFeatureFlags::empty());
    let with_db = test_caps(GpuFeatureFlags::DEPTH_BOUNDS);
    assert_eq!(
        fragment_shader_dynamic_states(&no_db),
        &FRAGMENT_SHADER_DYNAMIC_STATES
    );
    assert_eq!(
        fragment_shader_dynamic_states(&with_db),
        &[
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::DEPTH_BOUNDS
        ]
    );
    assert_eq!(
        monolithic_dynamic_states(&no_db, false),
        vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::BLEND_CONSTANTS
        ]
    );
    assert_eq!(
        monolithic_dynamic_states(&with_db, true),
        vec![
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::DEPTH_BOUNDS,
            vk::DynamicState::BLEND_CONSTANTS
        ]
    );
}

#[test]
fn color_write_mask_zero_stays_empty_and_feature_gates_enforce_capabilities() {
    let caps_none = test_caps(GpuFeatureFlags::empty());
    let mut rt_zero = default_rt_blend();
    rt_zero.write_mask = 0;
    let blend_zero = PipelineBlendSummary {
        alpha_to_coverage_enable: false,
        independent_blend_enable: false,
        render_targets: [rt_zero; 8],
    };
    let built =
        match build_color_blend_attachments(&caps_none, &[PixelFormat::Rgba8Unorm], &blend_zero) {
            Ok(res) => res,
            Err(err) => panic!("write_mask=0 should succeed: {err}"),
        };
    assert_eq!(
        built.attachments[0].color_write_mask,
        vk::ColorComponentFlags::empty()
    );
    assert!(!built.logic_op_enable);

    let mut rt_dual = default_rt_blend();
    rt_dual.blend_enable = true;
    rt_dual.src_blend = BlendFactor::Src1Color;
    let blend_dual = PipelineBlendSummary {
        alpha_to_coverage_enable: false,
        independent_blend_enable: false,
        render_targets: [rt_dual; 8],
    };
    assert_eq!(
        build_color_blend_attachments(&caps_none, &[PixelFormat::Rgba8Unorm], &blend_dual)
            .map(|_| ())
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedFeature {
                feature: GpuFeatureFlags::DUAL_SRC_BLEND,
            },
        })
    );

    let mut rts_indep = [default_rt_blend(); 8];
    rts_indep[1].write_mask = 0x01;
    let blend_indep = PipelineBlendSummary {
        alpha_to_coverage_enable: false,
        independent_blend_enable: true,
        render_targets: rts_indep,
    };
    assert_eq!(
        build_color_blend_attachments(
            &caps_none,
            &[PixelFormat::Rgba8Unorm, PixelFormat::Rgba8Unorm],
            &blend_indep
        )
        .map(|_| ())
        .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedFeature {
                feature: GpuFeatureFlags::INDEPENDENT_BLEND,
            },
        })
    );

    let mut rt_logic = default_rt_blend();
    rt_logic.logic_op_enable = true;
    rt_logic.logic_op = LogicOp::Xor;
    let blend_logic = PipelineBlendSummary {
        alpha_to_coverage_enable: false,
        independent_blend_enable: false,
        render_targets: [rt_logic; 8],
    };
    assert_eq!(
        build_color_blend_attachments(&caps_none, &[PixelFormat::Rgba8Unorm], &blend_logic)
            .map(|_| ())
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedFeature {
                feature: GpuFeatureFlags::LOGIC_OP,
            },
        })
    );

    let caps_all = test_caps(GpuFeatureFlags::all());
    let logic_ok =
        match build_color_blend_attachments(&caps_all, &[PixelFormat::Rgba8Unorm], &blend_logic) {
            Ok(res) => res,
            Err(err) => panic!("logic op with feature enabled should succeed: {err}"),
        };
    assert!(logic_ok.logic_op_enable);
    assert_eq!(logic_ok.logic_op, vk::LogicOp::XOR);
}

#[test]
fn rasterizer_and_depth_stencil_enforce_device_features() {
    let caps_none = test_caps(GpuFeatureFlags::empty());
    let wire_rast = PipelineRasterizerSummary {
        fill_mode: FillMode::Wireframe,
        cull_mode: CullMode::Back,
        depth_bias: 0,
        depth_bias_clamp_bits: 0,
        slope_scaled_depth_bias_bits: 0,
        forced_sample_count: 0,
        conservative_raster: 0,
        flags: RasterizerFlags::DEPTH_CLIP_ENABLE,
    };
    assert_eq!(
        build_rasterization_state(&caps_none, &wire_rast)
            .map(|_| ())
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedFeature {
                feature: GpuFeatureFlags::FILL_MODE_NON_SOLID,
            },
        })
    );

    let clamp_rast = PipelineRasterizerSummary {
        fill_mode: FillMode::Solid,
        flags: RasterizerFlags::empty(),
        ..wire_rast
    };
    assert_eq!(
        build_rasterization_state(&caps_none, &clamp_rast)
            .map(|_| ())
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedFeature {
                feature: GpuFeatureFlags::DEPTH_CLAMP,
            },
        })
    );

    let stencil = StencilOpSummary {
        fail_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        func: CompareOp::Always,
    };
    let ds_bounds = PipelineDepthStencilSummary {
        depth_func: CompareOp::Less,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_face: stencil,
        back_face: stencil,
        flags: DepthStencilFlags::DEPTH_ENABLE | DepthStencilFlags::DEPTH_BOUNDS_TEST_ENABLE,
    };
    assert_eq!(
        build_depth_stencil_state(&caps_none, &ds_bounds, PixelFormat::D32Float)
            .map(|_| ())
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedFeature {
                feature: GpuFeatureFlags::DEPTH_BOUNDS,
            },
        })
    );
}

#[test]
fn subgroup_requirements_vertex_input_and_layout_limits_validate_strictly() {
    let caps = test_caps(GpuFeatureFlags::all());

    let ok_compute = CompiledShaderStage {
        stage: ShaderStage::Compute,
        spirv_words: vec![1],
        entry_point: String::from("main"),
        required_subgroup_size: Some(32),
        require_full_subgroups: true,
    };
    assert!(validate_shader_stage_subgroup(&caps, &ok_compute).is_ok());

    let bad_stage_req = CompiledShaderStage {
        stage: ShaderStage::Fragment,
        required_subgroup_size: Some(32),
        require_full_subgroups: false,
        ..ok_compute.clone()
    };
    assert_eq!(
        validate_shader_stage_subgroup(&caps, &bad_stage_req)
            .map(|_| ())
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedSubgroupRequirement,
        })
    );

    let out_of_range = CompiledShaderStage {
        required_subgroup_size: Some(64),
        ..ok_compute.clone()
    };
    assert_eq!(
        validate_shader_stage_subgroup(&caps, &out_of_range)
            .map(|_| ())
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedSubgroupRequirement,
        })
    );

    let full_on_vs = CompiledShaderStage {
        stage: ShaderStage::Vertex,
        required_subgroup_size: None,
        require_full_subgroups: true,
        ..ok_compute
    };
    assert_eq!(
        validate_shader_stage_subgroup(&caps, &full_on_vs)
            .map(|_| ())
            .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedSubgroupRequirement,
        })
    );
}

#[test]
fn vertex_input_and_layout_limits_validate_strictly() {
    let caps = test_caps(GpuFeatureFlags::all());
    let conflicting_rates = [
        InputElementSummary {
            semantic_name: String::from("POSITION"),
            semantic_index: 0,
            format: PixelFormat::Rgb32Float,
            input_slot: 0,
            aligned_byte_offset: None,
            per_instance: false,
            instance_step_rate: 0,
            shader_location: None,
        },
        InputElementSummary {
            semantic_name: String::from("INST"),
            semantic_index: 0,
            format: PixelFormat::Rgba32Float,
            input_slot: 0,
            aligned_byte_offset: None,
            per_instance: true,
            instance_step_rate: 1,
            shader_location: None,
        },
    ];
    assert_eq!(
        build_vertex_input_data(
            &conflicting_rates,
            &[],
            PipelineTopologyClass::Triangle,
            PrimitiveTopology::TriangleList,
            IndexStripCut::Disabled,
        )
        .map(|_| ())
        .map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedVertexInput,
        })
    );

    let zero_stride_vi = match build_vertex_input_data(
        &conflicting_rates[..1],
        &[0],
        PipelineTopologyClass::Triangle,
        PrimitiveTopology::TriangleList,
        IndexStripCut::Disabled,
    ) {
        Ok(vi) => vi,
        Err(err) => panic!("explicit zero stride should be preserved: {err}"),
    };
    assert_eq!(zero_stride_vi.bindings[0].stride, 0);

    let too_many_sets = PipelineLayoutDesc {
        bindings: vec![DescriptorBindingSpec {
            set: 4,
            binding: 0,
            kind: DescriptorBindingKind::UniformBuffer,
            count: 1,
            stages: PipelineStageMask::VERTEX,
            shape: DescriptorBindingShape::Fixed,
            image_component_type: None,
            image_view_kind: None,
        }],
        push_constant_bytes: 0,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&caps, &too_many_sets).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::TooManyDescriptorSets { set_index: 4 },
        })
    );

    let too_many_push = PipelineLayoutDesc {
        bindings: Vec::new(),
        push_constant_bytes: 132,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&caps, &too_many_push).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::PushConstantSizeOutOfRange { bytes: 132 },
        })
    );
}

#[test]
fn build_vertex_input_data_uses_shader_location_and_chains_append_aligned_offsets() {
    let elem = |name: &str, format: PixelFormat, loc: u32| InputElementSummary {
        semantic_name: String::from(name),
        semantic_index: 0,
        format,
        input_slot: 0,
        aligned_byte_offset: None,
        per_instance: false,
        instance_step_rate: 0,
        shader_location: Some(loc),
    };
    let reordered = [
        elem("POSITION", PixelFormat::Rgb32Float, 0),
        elem("COLOR", PixelFormat::Rgba8Unorm, 2),
        elem("TEXCOORD", PixelFormat::Rg32Float, 1),
    ];
    let vi = match build_vertex_input_data(
        &reordered,
        &[],
        PipelineTopologyClass::Triangle,
        PrimitiveTopology::TriangleList,
        IndexStripCut::Disabled,
    ) {
        Ok(vi) => vi,
        Err(err) => panic!("reordered vertex input build failed: {err}"),
    };
    let locs_and_offsets: Vec<(u32, u32)> = vi
        .attributes
        .iter()
        .map(|attr| (attr.location, attr.offset))
        .collect();
    assert_eq!(locs_and_offsets, vec![(0, 0), (2, 12), (1, 16)]);
    assert_eq!(vi.bindings[0].stride, 24);
}
