// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    Alignment, ApiVersion, D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE, DescriptorBindingKind,
    DescriptorBindingShape, DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef,
    DeviceKind, DeviceLimits, DriverIdentity, GfxError, GpuCapabilities, GpuFeatureFlags,
    PipelineCacheIdentity, PipelineErrorKind, PipelineLayoutDesc, PipelineStageMask,
    SAMPLER_HEAP_BINDING, SAMPLER_HEAP_DESCRIPTOR_SET, SamplerAddressMode, SamplerBorderColor,
    SamplerDesc, SamplerFilter, SubgroupCapabilities, SubgroupControlFlags, SubgroupOperationFlags,
};

use crate::command_descriptors::resolve_descriptor_bindings;
use crate::feature_flags::assemble_feature_flags;
use crate::features::{ResolvedDevicePlan, resolve_device_plan};
use crate::instance::InstanceExtensionSet;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask, VK_API_1_2};
use crate::pipeline_formats::map_stage_mask;
use crate::pipeline_layout::validate_pipeline_layout_limits;
use crate::probe_queries::ExtendedPropertyFlags;
use crate::sampler_heap_set::validate_sampler_heap_size;

fn make_limits(
    max_bound_descriptor_sets: u32,
    max_set_uab_samplers: u32,
    max_stage_uab_samplers: u32,
) -> DeviceLimits {
    let Ok(align_64) = Alignment::new(64) else {
        panic!("64 is a power of two");
    };
    DeviceLimits {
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
        max_bound_descriptor_sets,
        max_push_constants_size: 256,
        max_descriptor_set_update_after_bind_samplers: max_set_uab_samplers,
        max_per_stage_descriptor_update_after_bind_samplers: max_stage_uab_samplers,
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
    }
}

fn make_caps(features: GpuFeatureFlags, limits: DeviceLimits) -> GpuCapabilities {
    GpuCapabilities {
        device_name: String::from("SamplerHeapTestGpu"),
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
            controls: SubgroupControlFlags::SIZE_CONTROL,
        },
        limits,
        queue_families: Vec::new(),
        memory_heaps: Vec::new(),
        memory_types: Vec::new(),
        memory_budgets: None,
        memory_pressure: None,
        features,
    }
}

#[test]
fn sampler_heap_indexing_requires_all_eight_features_and_limits() {
    let required = [
        SupportedFeatureMask::DESCRIPTOR_INDEXING,
        SupportedFeatureMask::RUNTIME_DESCRIPTOR_ARRAY,
        SupportedFeatureMask::DESCRIPTOR_BINDING_PARTIALLY_BOUND,
        SupportedFeatureMask::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT,
        SupportedFeatureMask::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND,
        SupportedFeatureMask::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING,
        SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING,
        SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
    ];
    let all_required = required
        .into_iter()
        .fold(SupportedFeatureMask::empty(), |acc, f| acc | f);
    let good_limits = make_limits(
        SAMPLER_HEAP_DESCRIPTOR_SET + 1,
        D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
    );

    let full_plan = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::empty(),
        all_required,
        VK_API_1_2,
        false,
    );
    assert_eq!(
        full_plan
            .core_features
            .shader_sampled_image_array_dynamic_indexing,
        vk::TRUE
    );
    assert_eq!(
        full_plan
            .vk12
            .descriptor_binding_sampled_image_update_after_bind,
        vk::TRUE
    );
    assert_eq!(
        full_plan
            .vk12
            .descriptor_binding_update_unused_while_pending,
        vk::TRUE
    );
    let flags_for = |plan: &ResolvedDevicePlan, limits: &DeviceLimits| {
        assemble_feature_flags(
            InstanceExtensionSet::empty(),
            plan,
            ExtendedPropertyFlags::empty(),
            limits,
            false,
            &[],
            &[],
        )
    };
    assert!(flags_for(&full_plan, &good_limits).contains(GpuFeatureFlags::SAMPLER_HEAP_INDEXING));

    for dropped in required {
        let partial_plan = resolve_device_plan(
            InstanceExtensionSet::empty(),
            DeviceExtensionSet::empty(),
            all_required - dropped,
            VK_API_1_2,
            false,
        );
        assert!(
            !flags_for(&partial_plan, &good_limits)
                .contains(GpuFeatureFlags::SAMPLER_HEAP_INDEXING),
            "dropping {dropped:?} must disable SAMPLER_HEAP_INDEXING"
        );
    }

    let bad_limit_cases = [
        make_limits(
            SAMPLER_HEAP_DESCRIPTOR_SET,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        ),
        make_limits(
            SAMPLER_HEAP_DESCRIPTOR_SET + 1,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE - 1,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        ),
        make_limits(
            SAMPLER_HEAP_DESCRIPTOR_SET + 1,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE - 1,
        ),
    ];
    for limits in bad_limit_cases {
        assert!(!flags_for(&full_plan, &limits).contains(GpuFeatureFlags::SAMPLER_HEAP_INDEXING));
    }
}

#[test]
fn pipeline_layout_validation_enforces_variable_uab_invariants() {
    let limits = make_limits(
        SAMPLER_HEAP_DESCRIPTOR_SET + 1,
        D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
    );
    let capable = make_caps(GpuFeatureFlags::SAMPLER_HEAP_INDEXING, limits);
    let incapable = make_caps(GpuFeatureFlags::empty(), limits);

    let heap_binding = |binding: u32, max_count: u32| DescriptorBindingSpec {
        set: SAMPLER_HEAP_DESCRIPTOR_SET,
        binding,
        kind: DescriptorBindingKind::Sampler,
        count: max_count,
        stages: PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE,
        shape: DescriptorBindingShape::VariableUpdateAfterBind { max_count },
        image_component_type: None,
        image_view_kind: None,
    };

    let valid = PipelineLayoutDesc {
        bindings: vec![heap_binding(
            SAMPLER_HEAP_BINDING,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        )],
        push_constant_bytes: 0,
    };
    assert!(validate_pipeline_layout_limits(&capable, &valid).is_ok());

    assert_eq!(
        validate_pipeline_layout_limits(&incapable, &valid).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedFeature {
                feature: GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
            },
        })
    );

    let zero_count = PipelineLayoutDesc {
        bindings: vec![heap_binding(0, 0)],
        push_constant_bytes: 0,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&capable, &zero_count).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::InvalidVariableDescriptorBinding {
                set: SAMPLER_HEAP_DESCRIPTOR_SET,
                binding: 0,
                max_count: 0,
            },
        })
    );

    let over_limit = PipelineLayoutDesc {
        bindings: vec![heap_binding(
            0,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 1,
        )],
        push_constant_bytes: 0,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&capable, &over_limit).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::InvalidVariableDescriptorBinding {
                set: SAMPLER_HEAP_DESCRIPTOR_SET,
                binding: 0,
                max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 1,
            },
        })
    );

    let not_highest = PipelineLayoutDesc {
        bindings: vec![
            heap_binding(0, 64),
            DescriptorBindingSpec {
                set: SAMPLER_HEAP_DESCRIPTOR_SET,
                binding: 1,
                kind: DescriptorBindingKind::Sampler,
                count: 1,
                stages: PipelineStageMask::FRAGMENT,
                shape: DescriptorBindingShape::Fixed,
                image_component_type: None,
                image_view_kind: None,
            },
        ],
        push_constant_bytes: 0,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&capable, &not_highest).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::InvalidVariableDescriptorBinding {
                set: SAMPLER_HEAP_DESCRIPTOR_SET,
                binding: 0,
                max_count: 64,
            },
        })
    );
}

#[test]
fn sampler_heap_size_validation_enforces_feature_and_bounds() {
    let limits = make_limits(
        SAMPLER_HEAP_DESCRIPTOR_SET + 1,
        D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
    );
    let capable = make_caps(GpuFeatureFlags::SAMPLER_HEAP_INDEXING, limits);
    let incapable = make_caps(GpuFeatureFlags::empty(), limits);

    assert!(validate_sampler_heap_size(&capable, 1).is_ok());
    assert!(
        validate_sampler_heap_size(&capable, D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE).is_ok()
    );
    assert_eq!(
        validate_sampler_heap_size(&capable, 0).map_err(GfxError::from),
        Err(GfxError::InvalidSamplerHeapSize {
            descriptor_count: 0,
            max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        })
    );
    assert_eq!(
        validate_sampler_heap_size(&capable, D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 1)
            .map_err(GfxError::from),
        Err(GfxError::InvalidSamplerHeapSize {
            descriptor_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 1,
            max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        })
    );
    assert_eq!(
        validate_sampler_heap_size(&incapable, 16).map_err(GfxError::from),
        Err(GfxError::UnsupportedFeature {
            missing: GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
        })
    );
}

#[test]
fn variable_uab_sampler_heap_binding_is_skipped_by_per_draw_resolve_and_backfill() {
    let heap_spec = DescriptorBindingSpec {
        set: SAMPLER_HEAP_DESCRIPTOR_SET,
        binding: SAMPLER_HEAP_BINDING,
        kind: DescriptorBindingKind::Sampler,
        count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        stages: PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE,
        shape: DescriptorBindingShape::VariableUpdateAfterBind {
            max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        },
        image_component_type: None,
        image_view_kind: None,
    };
    let sampler = SamplerDesc {
        mag_filter: SamplerFilter::Linear,
        min_filter: SamplerFilter::Linear,
        mipmap_mode: SamplerFilter::Linear,
        address_u: SamplerAddressMode::Repeat,
        address_v: SamplerAddressMode::Repeat,
        address_w: SamplerAddressMode::Repeat,
        mip_lod_bias_bits: 0,
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op: None,
        min_lod_bits: 0,
        max_lod_bits: f32::MAX.to_bits(),
        border_color: SamplerBorderColor::TransparentBlack,
    };
    let writes = [DescriptorBindingWrite {
        set: 2,
        binding: 0,
        resource: DescriptorResourceRef::Sampler(sampler),
    }];
    let resolved = resolve_descriptor_bindings(&[heap_spec], &writes, |_, _, _, _, _| true);
    assert_eq!(resolved, []);

    assert_eq!(
        map_stage_mask(PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE),
        vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE
    );
}

#[test]
fn pipeline_layout_validation_sums_set2_and_set4_samplers_against_uab_limits() {
    let heap_binding = |stages: PipelineStageMask| DescriptorBindingSpec {
        set: SAMPLER_HEAP_DESCRIPTOR_SET,
        binding: SAMPLER_HEAP_BINDING,
        kind: DescriptorBindingKind::Sampler,
        count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        stages,
        shape: DescriptorBindingShape::VariableUpdateAfterBind {
            max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        },
        image_component_type: None,
        image_view_kind: None,
    };
    let set2_sampler = |stages: PipelineStageMask, count: u32| DescriptorBindingSpec {
        set: 2,
        binding: 0,
        kind: DescriptorBindingKind::Sampler,
        count,
        stages,
        shape: DescriptorBindingShape::Fixed,
        image_component_type: None,
        image_view_kind: None,
    };
    let expected_err = Err(GfxError::PipelineFailed {
        reason: PipelineErrorKind::InvalidVariableDescriptorBinding {
            set: SAMPLER_HEAP_DESCRIPTOR_SET,
            binding: SAMPLER_HEAP_BINDING,
            max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        },
    });

    let tight_both = make_caps(
        GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
        make_limits(
            SAMPLER_HEAP_DESCRIPTOR_SET + 1,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        ),
    );
    let combined = PipelineLayoutDesc {
        bindings: vec![
            set2_sampler(PipelineStageMask::FRAGMENT, 1),
            heap_binding(PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE),
        ],
        push_constant_bytes: 0,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&tight_both, &combined).map_err(GfxError::from),
        expected_err
    );

    let tight_per_stage = make_caps(
        GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
        make_limits(
            SAMPLER_HEAP_DESCRIPTOR_SET + 1,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 8,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        ),
    );
    assert_eq!(
        validate_pipeline_layout_limits(&tight_per_stage, &combined).map_err(GfxError::from),
        expected_err
    );

    let tight_per_layout = make_caps(
        GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
        make_limits(
            SAMPLER_HEAP_DESCRIPTOR_SET + 1,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 8,
        ),
    );
    let disjoint_stages = PipelineLayoutDesc {
        bindings: vec![
            set2_sampler(PipelineStageMask::VERTEX, 1),
            heap_binding(PipelineStageMask::FRAGMENT),
        ],
        push_constant_bytes: 0,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&tight_per_layout, &disjoint_stages)
            .map_err(GfxError::from),
        expected_err
    );

    let ample = make_caps(
        GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
        make_limits(
            SAMPLER_HEAP_DESCRIPTOR_SET + 1,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 16,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 16,
        ),
    );
    assert!(validate_pipeline_layout_limits(&ample, &combined).is_ok());
}
