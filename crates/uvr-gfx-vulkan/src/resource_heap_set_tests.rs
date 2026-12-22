// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    Alignment, ApiVersion, D3D12_MAX_ROOT_COST, D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
    DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec, DeviceKind, DeviceLimits,
    DriverIdentity, GfxError, GpuCapabilities, GpuFeatureFlags, PipelineCacheIdentity,
    PipelineErrorKind, PipelineLayoutDesc, PipelineStageMask, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_BUFFER_SET,
    RESOURCE_HEAP_STORAGE_IMAGE_SET, SubgroupCapabilities, SubgroupControlFlags,
    SubgroupOperationFlags,
};

use crate::feature_flags::assemble_feature_flags;
use crate::features::{ResolvedDevicePlan, resolve_device_plan};
use crate::instance::InstanceExtensionSet;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask, VK_API_1_2};
use crate::pipeline_layout::validate_pipeline_layout_limits;
use crate::probe_queries::ExtendedPropertyFlags;
use crate::resource_heap_state::validate_resource_heap_size;

fn make_limits(max_bound_descriptor_sets: u32, uab: [u32; 6]) -> DeviceLimits {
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
        max_descriptor_set_update_after_bind_samplers: 2048,
        max_per_stage_descriptor_update_after_bind_samplers: 2048,
        max_descriptor_set_update_after_bind_storage_buffers: uab[0],
        max_per_stage_descriptor_update_after_bind_storage_buffers: uab[1],
        max_descriptor_set_update_after_bind_sampled_images: uab[2],
        max_per_stage_descriptor_update_after_bind_sampled_images: uab[3],
        max_descriptor_set_update_after_bind_storage_images: uab[4],
        max_per_stage_descriptor_update_after_bind_storage_images: uab[5],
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
        device_name: String::from("ResourceHeapTestGpu"),
        device_kind: DeviceKind::Discrete,
        vendor_id: 0x10DE,
        device_id: 0x2684,
        device_uuid: [0x22; 16],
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
            vendor_id: 0x10DE,
            device_id: 0x2684,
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
fn resource_heap_indexing_requires_all_descriptor_indexing_features_sets_and_limits() {
    let required = [
        SupportedFeatureMask::DESCRIPTOR_INDEXING,
        SupportedFeatureMask::RUNTIME_DESCRIPTOR_ARRAY,
        SupportedFeatureMask::DESCRIPTOR_BINDING_PARTIALLY_BOUND,
        SupportedFeatureMask::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT,
        SupportedFeatureMask::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING,
        SupportedFeatureMask::DESCRIPTOR_BINDING_STORAGE_BUFFER_UPDATE_AFTER_BIND,
        SupportedFeatureMask::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND,
        SupportedFeatureMask::DESCRIPTOR_BINDING_STORAGE_IMAGE_UPDATE_AFTER_BIND,
        SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING,
        SupportedFeatureMask::SHADER_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING,
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING,
        SupportedFeatureMask::SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
        SupportedFeatureMask::NULL_DESCRIPTOR,
    ];
    let all_required = required
        .into_iter()
        .fold(SupportedFeatureMask::empty(), |acc, f| acc | f);
    let good_limits = make_limits(RESOURCE_HEAP_STORAGE_IMAGE_SET + 1, [1_000_000; 6]);

    let full_plan = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::ROBUSTNESS2,
        all_required,
        VK_API_1_2,
        false,
    );
    assert_eq!(
        full_plan
            .core_features
            .shader_storage_buffer_array_dynamic_indexing,
        vk::TRUE
    );
    assert_eq!(
        full_plan
            .core_features
            .shader_storage_image_array_dynamic_indexing,
        vk::TRUE
    );
    assert_eq!(
        full_plan
            .vk12
            .descriptor_binding_storage_buffer_update_after_bind,
        vk::TRUE
    );
    assert_eq!(
        full_plan
            .vk12
            .descriptor_binding_storage_image_update_after_bind,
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
    assert!(flags_for(&full_plan, &good_limits).contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING));

    for dropped in required {
        let partial = resolve_device_plan(
            InstanceExtensionSet::empty(),
            DeviceExtensionSet::ROBUSTNESS2,
            all_required - dropped,
            VK_API_1_2,
            false,
        );
        assert!(
            !flags_for(&partial, &good_limits).contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING),
            "dropping {dropped:?} must disable RESOURCE_HEAP_INDEXING"
        );
    }

    let low_sets = make_limits(RESOURCE_HEAP_STORAGE_IMAGE_SET, [1_000_000; 6]);
    assert!(!flags_for(&full_plan, &low_sets).contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING));

    for slot in 0..6 {
        let mut uab = [1_000_000; 6];
        uab[slot] = D3D12_MAX_ROOT_COST + 8;
        let bad_limits = make_limits(RESOURCE_HEAP_STORAGE_IMAGE_SET + 1, uab);
        assert!(
            !flags_for(&full_plan, &bad_limits).contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING),
            "headroom-only limit at slot {slot} must disable RESOURCE_HEAP_INDEXING"
        );
    }

    let mut low_stage_res = good_limits;
    low_stage_res.max_per_stage_update_after_bind_resources =
        D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + D3D12_MAX_ROOT_COST * 4;
    assert!(
        !flags_for(&full_plan, &low_stage_res).contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING)
    );

    let mut low_all_pools = good_limits;
    low_all_pools.max_update_after_bind_descriptors_in_all_pools = 2;
    assert!(
        !flags_for(&full_plan, &low_all_pools).contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING)
    );
}

fn var_heap_spec(set: u32, kind: DescriptorBindingKind, max_count: u32) -> DescriptorBindingSpec {
    DescriptorBindingSpec {
        set,
        binding: RESOURCE_HEAP_BINDING,
        kind,
        count: max_count,
        stages: PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE,
        shape: DescriptorBindingShape::VariableUpdateAfterBind { max_count },
        image_component_type: None,
        image_view_kind: None,
    }
}

#[test]
fn pipeline_layout_validation_handles_sets_6_7_8_variable_bindings() {
    let caps = make_caps(
        GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
        make_limits(16, [1024, 512, 2048, 1024, 512, 256]),
    );
    let incapable = make_caps(
        GpuFeatureFlags::empty(),
        make_limits(16, [1024, 512, 2048, 1024, 512, 256]),
    );

    let valid = PipelineLayoutDesc {
        bindings: vec![
            var_heap_spec(
                RESOURCE_HEAP_STORAGE_BUFFER_SET,
                DescriptorBindingKind::StorageBuffer,
                512,
            ),
            var_heap_spec(
                RESOURCE_HEAP_SAMPLED_IMAGE_SET,
                DescriptorBindingKind::SampledTexture,
                1024,
            ),
            var_heap_spec(
                RESOURCE_HEAP_STORAGE_IMAGE_SET,
                DescriptorBindingKind::StorageTexture,
                256,
            ),
        ],
        push_constant_bytes: 0,
    };
    assert!(validate_pipeline_layout_limits(&caps, &valid).is_ok());

    assert_eq!(
        validate_pipeline_layout_limits(&incapable, &valid).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedFeature {
                feature: GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
            },
        })
    );

    let unsupported_kind = PipelineLayoutDesc {
        bindings: vec![var_heap_spec(6, DescriptorBindingKind::UniformBuffer, 64)],
        push_constant_bytes: 0,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&caps, &unsupported_kind).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::InvalidVariableDescriptorBinding {
                set: 6,
                binding: 0,
                max_count: 64,
            },
        })
    );
}

#[test]
fn pipeline_layout_validation_enforces_per_stage_uab_resource_limit() {
    let mut limits = make_limits(16, [1024, 512, 2048, 1024, 512, 256]);
    limits.max_per_stage_update_after_bind_resources = 1000;
    let caps = make_caps(GpuFeatureFlags::RESOURCE_HEAP_INDEXING, limits);
    let exceeds_combined_stage = PipelineLayoutDesc {
        bindings: vec![
            DescriptorBindingSpec {
                set: 0,
                binding: 0,
                kind: DescriptorBindingKind::UniformBuffer,
                count: 50,
                stages: PipelineStageMask::FRAGMENT,
                shape: DescriptorBindingShape::Fixed,
                image_component_type: None,
                image_view_kind: None,
            },
            var_heap_spec(
                RESOURCE_HEAP_STORAGE_BUFFER_SET,
                DescriptorBindingKind::StorageBuffer,
                400,
            ),
            var_heap_spec(
                RESOURCE_HEAP_SAMPLED_IMAGE_SET,
                DescriptorBindingKind::SampledTexture,
                400,
            ),
            var_heap_spec(
                RESOURCE_HEAP_STORAGE_IMAGE_SET,
                DescriptorBindingKind::StorageTexture,
                200,
            ),
        ],
        push_constant_bytes: 0,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&caps, &exceeds_combined_stage).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::InvalidVariableDescriptorBinding {
                set: RESOURCE_HEAP_STORAGE_BUFFER_SET,
                binding: RESOURCE_HEAP_BINDING,
                max_count: 400,
            },
        })
    );
}

#[test]
fn pipeline_layout_validation_enforces_per_kind_uab_totals() {
    let caps = make_caps(
        GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
        make_limits(16, [1024, 512, 2048, 1024, 512, 256]),
    );
    let exceeds_per_stage = PipelineLayoutDesc {
        bindings: vec![
            DescriptorBindingSpec {
                set: 0,
                binding: 0,
                kind: DescriptorBindingKind::StorageBuffer,
                count: 1,
                stages: PipelineStageMask::FRAGMENT,
                shape: DescriptorBindingShape::Fixed,
                image_component_type: None,
                image_view_kind: None,
            },
            var_heap_spec(
                RESOURCE_HEAP_STORAGE_BUFFER_SET,
                DescriptorBindingKind::StorageBuffer,
                512,
            ),
        ],
        push_constant_bytes: 0,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&caps, &exceeds_per_stage).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::InvalidVariableDescriptorBinding {
                set: RESOURCE_HEAP_STORAGE_BUFFER_SET,
                binding: RESOURCE_HEAP_BINDING,
                max_count: 512,
            },
        })
    );

    let exceeds_storage_img_set = PipelineLayoutDesc {
        bindings: vec![
            DescriptorBindingSpec {
                set: 3,
                binding: 0,
                kind: DescriptorBindingKind::StorageTexture,
                count: 300,
                stages: PipelineStageMask::VERTEX,
                shape: DescriptorBindingShape::Fixed,
                image_component_type: None,
                image_view_kind: None,
            },
            DescriptorBindingSpec {
                set: RESOURCE_HEAP_STORAGE_IMAGE_SET,
                binding: RESOURCE_HEAP_BINDING,
                kind: DescriptorBindingKind::StorageTexture,
                count: 256,
                stages: PipelineStageMask::FRAGMENT,
                shape: DescriptorBindingShape::VariableUpdateAfterBind { max_count: 256 },
                image_component_type: None,
                image_view_kind: None,
            },
        ],
        push_constant_bytes: 0,
    };
    assert_eq!(
        validate_pipeline_layout_limits(&caps, &exceeds_storage_img_set).map_err(GfxError::from),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::InvalidVariableDescriptorBinding {
                set: RESOURCE_HEAP_STORAGE_IMAGE_SET,
                binding: RESOURCE_HEAP_BINDING,
                max_count: 256,
            },
        })
    );
}

#[test]
fn resource_heap_size_validation_enforces_feature_and_bounds() {
    let headroom = D3D12_MAX_ROOT_COST + 8;
    let capable = make_caps(
        GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
        make_limits(
            16,
            [
                2_000_000,
                2_000_000,
                500_000 + headroom,
                2_000_000,
                2_000_000,
                2_000_000,
            ],
        ),
    );
    let incapable = make_caps(GpuFeatureFlags::empty(), make_limits(16, [2_000_000; 6]));

    assert_eq!(
        validate_resource_heap_size(&capable, 500_000).ok(),
        Some(500_000)
    );
    assert_eq!(
        validate_resource_heap_size(&capable, 0).map_err(GfxError::from),
        Err(GfxError::InvalidResourceHeapSize {
            descriptor_count: 0,
            max_count: 500_000,
        })
    );
    assert_eq!(
        validate_resource_heap_size(&capable, 500_001).map_err(GfxError::from),
        Err(GfxError::InvalidResourceHeapSize {
            descriptor_count: 500_001,
            max_count: 500_000,
        })
    );
    assert_eq!(
        validate_resource_heap_size(&incapable, 1).map_err(GfxError::from),
        Err(GfxError::UnsupportedFeature {
            missing: GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
        })
    );
}
