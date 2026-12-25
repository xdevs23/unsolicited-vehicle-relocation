// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    Alignment, ApiVersion, DeviceKind, DeviceLimits, DriverIdentity, GpuCapabilities,
    GpuFeatureFlags, PipelineCacheIdentity, PipelineStageMask, SubgroupCapabilities,
    SubgroupControlFlags, SubgroupOperationFlags,
};

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub enum BdaSupport {
    #[default]
    Enabled,
    Disabled,
}

pub(crate) fn mock_caps() -> GpuCapabilities {
    mock_caps_with_bda(true)
}

pub(super) fn mock_caps_with_bda(enable_bda: bool) -> GpuCapabilities {
    let Ok(align_256) = Alignment::new(256) else {
        panic!("256 is power of two");
    };
    let Ok(align_64) = Alignment::new(64) else {
        panic!("64 is power of two");
    };
    GpuCapabilities {
        device_name: String::from("MockGPU"),
        device_kind: DeviceKind::Discrete,
        vendor_id: 0x1002,
        device_id: 0x744C,
        device_uuid: [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
        api_version: ApiVersion {
            major: 1,
            minor: 3,
            patch: 0,
        },
        driver: DriverIdentity {
            name: String::from("mock"),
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
            size: 64,
            min_size: Some(32),
            max_size: Some(64),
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
            min_uniform_buffer_offset_alignment: align_256,
            min_storage_buffer_offset_alignment: align_64,
            min_texel_buffer_offset_alignment: align_64,
            optimal_buffer_copy_offset_alignment: align_64,
            optimal_buffer_copy_row_pitch_alignment: align_64,
            max_memory_allocation_count: 4096,
            max_memory_allocation_size: 1 << 30,
            max_buffer_size: Some(1 << 30),
            max_compute_shared_memory_size: 32_768,
            max_uniform_buffer_range: 65_536,
            max_storage_buffer_range: 134_217_728,
            max_bound_descriptor_sets: 32,
            max_push_constants_size: 256,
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
        features: if enable_bda {
            GpuFeatureFlags::TIMELINE_SEMAPHORE
                | GpuFeatureFlags::MESH_SHADERS
                | GpuFeatureFlags::GEOMETRY_SHADER
                | GpuFeatureFlags::SAMPLER_HEAP_INDEXING
                | GpuFeatureFlags::RESOURCE_HEAP_INDEXING
                | GpuFeatureFlags::BUFFER_DEVICE_ADDRESS
                | GpuFeatureFlags::MULTI_DRAW_INDIRECT
                | GpuFeatureFlags::DRAW_INDIRECT_COUNT
        } else {
            GpuFeatureFlags::TIMELINE_SEMAPHORE
                | GpuFeatureFlags::MESH_SHADERS
                | GpuFeatureFlags::GEOMETRY_SHADER
                | GpuFeatureFlags::SAMPLER_HEAP_INDEXING
                | GpuFeatureFlags::RESOURCE_HEAP_INDEXING
                | GpuFeatureFlags::MULTI_DRAW_INDIRECT
                | GpuFeatureFlags::DRAW_INDIRECT_COUNT
        },
        queue_families: Vec::new(),
        memory_heaps: Vec::new(),
        memory_types: Vec::new(),
        memory_budgets: None,
        memory_pressure: None,
    }
}
