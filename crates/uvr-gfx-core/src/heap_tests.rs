// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use crate::{
    Alignment, ApiVersion, D3D12_MAX_ROOT_COST, D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
    DeviceKind, DeviceLimits, DriverIdentity, GfxError, GpuCapabilities, GpuFeatureFlags,
    PipelineCacheIdentity, PipelineStageMask, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_META_STRIDE_BYTES, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET,
    RESOURCE_HEAP_STRIDE_BINDING, ResourceHeapSetHandle, SubgroupCapabilities,
    SubgroupControlFlags, SubgroupOperationFlags,
};

#[test]
fn resource_heap_constants_and_errors_hold() {
    assert_eq!(RESOURCE_HEAP_STORAGE_BUFFER_SET, 6);
    assert_eq!(RESOURCE_HEAP_SAMPLED_IMAGE_SET, 7);
    assert_eq!(RESOURCE_HEAP_STORAGE_IMAGE_SET, 8);
    assert_eq!(RESOURCE_HEAP_BINDING, 0);
    assert_eq!(RESOURCE_HEAP_STRIDE_BINDING, 2);
    assert_eq!(RESOURCE_HEAP_META_STRIDE_BYTES, 8);
    assert_eq!(
        GpuFeatureFlags::RESOURCE_HEAP_INDEXING.to_string(),
        "resource_heap_indexing"
    );

    let Some(five) = NonZeroU64::new(5) else {
        panic!("5 is non-zero");
    };
    let handle = ResourceHeapSetHandle::new(five);
    assert_eq!(handle.get(), 5);
    assert_eq!(handle.to_string(), "resource_heap_set#5");
    assert_eq!(
        GfxError::InvalidResourceHeapSetHandle { handle }.to_string(),
        "invalid resource heap set handle resource_heap_set#5"
    );
    assert!(
        GfxError::InvalidResourceHeapSize {
            descriptor_count: 0,
            max_count: 65_536,
        }
        .to_string()
        .contains("1..=65536")
    );
    assert!(
        GfxError::ResourceHeapIndexOutOfBounds {
            index: 12,
            descriptor_count: 8,
        }
        .to_string()
        .contains("12")
    );
}

fn sample_resource_heap_caps() -> GpuCapabilities {
    let Ok(align_64) = Alignment::new(64) else {
        panic!("64 is power of two");
    };
    GpuCapabilities {
        device_name: String::from("Test"),
        device_kind: DeviceKind::Discrete,
        vendor_id: 1,
        device_id: 2,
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
            vendor_id: 1,
            device_id: 2,
            cache_uuid: [0; 16],
            driver_version: 1,
        },
        pipeline_cache_probe: None,
        subgroup: SubgroupCapabilities {
            size: 32,
            min_size: None,
            max_size: None,
            max_compute_workgroup_subgroups: None,
            supported_stages: PipelineStageMask::COMPUTE,
            required_size_stages: PipelineStageMask::empty(),
            quad_operations_in_all_stages: false,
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
            max_bound_descriptor_sets: 16,
            max_push_constants_size: 256,
            max_descriptor_set_update_after_bind_samplers: 2048,
            max_per_stage_descriptor_update_after_bind_samplers: 2048,
            max_descriptor_set_update_after_bind_storage_buffers: 2_000_000,
            max_per_stage_descriptor_update_after_bind_storage_buffers: 2_000_000,
            max_descriptor_set_update_after_bind_sampled_images: 2_000_000,
            max_per_stage_descriptor_update_after_bind_sampled_images: 2_000_000,
            max_descriptor_set_update_after_bind_storage_images: 2_000_000,
            max_per_stage_descriptor_update_after_bind_storage_images: 2_000_000,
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
        features: GpuFeatureFlags::empty(),
    }
}

#[test]
fn max_resource_heap_descriptors_clamps_to_limits_and_feature() {
    let mut caps = sample_resource_heap_caps();
    assert_eq!(caps.max_resource_heap_descriptors(), 0);
    caps.features = GpuFeatureFlags::RESOURCE_HEAP_INDEXING;
    let stage_headroom = D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + D3D12_MAX_ROOT_COST * 4;
    assert_eq!(
        caps.max_resource_heap_descriptors(),
        (4_000_000 - stage_headroom) / 3
    );

    let per_kind_headroom = D3D12_MAX_ROOT_COST + 8;
    caps.limits
        .max_per_stage_descriptor_update_after_bind_storage_images = 500_000;
    assert_eq!(
        caps.max_resource_heap_descriptors(),
        500_000 - per_kind_headroom
    );

    caps.limits
        .max_per_stage_descriptor_update_after_bind_storage_images = per_kind_headroom;
    assert_eq!(caps.max_resource_heap_descriptors(), 0);

    caps.limits
        .max_per_stage_descriptor_update_after_bind_storage_images = 2_000_000;
    caps.limits.max_per_stage_update_after_bind_resources = stage_headroom + 300;
    assert_eq!(caps.max_resource_heap_descriptors(), 100);

    caps.limits.max_per_stage_update_after_bind_resources = stage_headroom + 2;
    assert_eq!(caps.max_resource_heap_descriptors(), 0);

    caps.limits.max_per_stage_update_after_bind_resources = 4_000_000;
    caps.limits.max_update_after_bind_descriptors_in_all_pools = 150;
    assert_eq!(caps.max_resource_heap_descriptors(), 50);

    caps.limits.max_update_after_bind_descriptors_in_all_pools = 2;
    assert_eq!(caps.max_resource_heap_descriptors(), 0);

    caps.limits.max_update_after_bind_descriptors_in_all_pools = 4_000_000;
    caps.limits.max_storage_buffer_range = 800;
    assert_eq!(caps.max_resource_heap_descriptors(), 100);
}
