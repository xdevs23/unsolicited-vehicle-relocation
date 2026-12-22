// SPDX-License-Identifier: MIT

use bitflags::bitflags;
use uvr_gfx_core::{
    GLOBAL_VA_TABLE_DESCRIPTOR_SET, GpuCapabilities, GpuFeatureFlags, PipelineStageMask,
    RESOURCE_HEAP_STORAGE_IMAGE_SET, SAMPLER_HEAP_DESCRIPTOR_SET, ShaderStage,
    SubgroupControlFlags, SubgroupOperationFlags,
};

use crate::stage::WaveSize;

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct LoweringFeatureFlags: u32 {
        const DEMOTE_TO_HELPER = 1 << 0;
        const FLOAT16 = 1 << 1;
        const INT16 = 1 << 2;
        const FLOAT64 = 1 << 3;
        const INT64 = 1 << 4;
        const STORAGE_IMAGE_FORMATLESS = 1 << 5;
        const STORAGE_IMAGE_MULTISAMPLE = 1 << 6;
        const SAMPLER_HEAP_INDEXING = 1 << 7;
        const BUFFER_DEVICE_ADDRESS = 1 << 8;
        const MESH_SHADERS = 1 << 9;
        const DUAL_SRC_BLEND = 1 << 10;
        const GRAPHICS_PIPELINE_LIBRARY = 1 << 11;
        const GPL_FAST_LINKING = 1 << 12;
        const SHADER_RESOURCE_MIN_LOD = 1 << 13;
        const SHADER_IMAGE_INT64_ATOMICS = 1 << 14;
        const RESOURCE_HEAP_INDEXING = 1 << 15;
        const SHADER_DRAW_PARAMETERS = 1 << 16;
        const SAMPLE_RATE_SHADING = 1 << 17;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoweringTarget {
    pub subgroup_size: u32,
    pub subgroup_min_size: Option<u32>,
    pub subgroup_max_size: Option<u32>,
    pub max_compute_workgroup_subgroups: Option<u32>,
    pub max_compute_shared_memory_bytes: u32,
    pub max_uniform_buffer_bytes: u32,
    pub subgroup_supported_stages: PipelineStageMask,
    pub subgroup_required_size_stages: PipelineStageMask,
    pub subgroup_quad_operations_in_all_stages: bool,
    pub subgroup_operations: SubgroupOperationFlags,
    pub subgroup_controls: SubgroupControlFlags,
    pub features: LoweringFeatureFlags,
}

impl LoweringTarget {
    #[must_use]
    pub fn from_gpu_capabilities(caps: &GpuCapabilities) -> Self {
        let mut features = LoweringFeatureFlags::empty();
        let pairs = [
            (
                GpuFeatureFlags::SHADER_DEMOTE_TO_HELPER,
                LoweringFeatureFlags::DEMOTE_TO_HELPER,
            ),
            (
                GpuFeatureFlags::SHADER_FLOAT16,
                LoweringFeatureFlags::FLOAT16,
            ),
            (GpuFeatureFlags::SHADER_INT16, LoweringFeatureFlags::INT16),
            (
                GpuFeatureFlags::SHADER_FLOAT64,
                LoweringFeatureFlags::FLOAT64,
            ),
            (GpuFeatureFlags::SHADER_INT64, LoweringFeatureFlags::INT64),
            (
                GpuFeatureFlags::STORAGE_IMAGE_FORMATLESS,
                LoweringFeatureFlags::STORAGE_IMAGE_FORMATLESS,
            ),
            (
                GpuFeatureFlags::STORAGE_IMAGE_MULTISAMPLE,
                LoweringFeatureFlags::STORAGE_IMAGE_MULTISAMPLE,
            ),
            (
                GpuFeatureFlags::MESH_SHADERS,
                LoweringFeatureFlags::MESH_SHADERS,
            ),
            (
                GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY,
                LoweringFeatureFlags::GRAPHICS_PIPELINE_LIBRARY,
            ),
            (
                GpuFeatureFlags::GPL_FAST_LINKING,
                LoweringFeatureFlags::GPL_FAST_LINKING,
            ),
            (
                GpuFeatureFlags::SHADER_RESOURCE_MIN_LOD,
                LoweringFeatureFlags::SHADER_RESOURCE_MIN_LOD,
            ),
            (
                GpuFeatureFlags::SHADER_DRAW_PARAMETERS,
                LoweringFeatureFlags::SHADER_DRAW_PARAMETERS,
            ),
            (
                GpuFeatureFlags::SAMPLE_RATE_SHADING,
                LoweringFeatureFlags::SAMPLE_RATE_SHADING,
            ),
        ];
        for (gpu_flag, lowering_flag) in pairs {
            if caps.features.contains(gpu_flag) {
                features.insert(lowering_flag);
            }
        }
        if caps
            .features
            .contains(GpuFeatureFlags::SAMPLER_HEAP_INDEXING)
            && caps.limits.max_bound_descriptor_sets > SAMPLER_HEAP_DESCRIPTOR_SET
        {
            features.insert(LoweringFeatureFlags::SAMPLER_HEAP_INDEXING);
        }
        if caps
            .features
            .contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING)
            && caps.limits.max_bound_descriptor_sets > RESOURCE_HEAP_STORAGE_IMAGE_SET
        {
            features.insert(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
        }
        if caps
            .features
            .contains(GpuFeatureFlags::BUFFER_DEVICE_ADDRESS)
            && caps.features.contains(GpuFeatureFlags::SHADER_INT64)
            && caps.limits.max_bound_descriptor_sets > GLOBAL_VA_TABLE_DESCRIPTOR_SET
        {
            features.insert(LoweringFeatureFlags::BUFFER_DEVICE_ADDRESS);
        }
        if caps
            .features
            .contains(GpuFeatureFlags::SHADER_IMAGE_INT64_ATOMICS)
            && caps.features.contains(GpuFeatureFlags::SHADER_INT64)
        {
            features.insert(LoweringFeatureFlags::SHADER_IMAGE_INT64_ATOMICS);
        }

        Self {
            subgroup_size: caps.subgroup.size,
            subgroup_min_size: caps.subgroup.min_size,
            subgroup_max_size: caps.subgroup.max_size,
            max_compute_workgroup_subgroups: caps.subgroup.max_compute_workgroup_subgroups,
            max_compute_shared_memory_bytes: caps.limits.max_compute_shared_memory_size,
            max_uniform_buffer_bytes: caps.limits.max_uniform_buffer_range,
            subgroup_supported_stages: caps.subgroup.supported_stages,
            subgroup_required_size_stages: caps.subgroup.required_size_stages,
            subgroup_quad_operations_in_all_stages: caps.subgroup.quad_operations_in_all_stages,
            subgroup_operations: caps.subgroup.operations,
            subgroup_controls: caps.subgroup.controls,
            features,
        }
    }

    #[must_use]
    pub const fn supports_demote_to_helper(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::DEMOTE_TO_HELPER)
    }

    #[must_use]
    pub const fn supports_float16(&self) -> bool {
        self.features.contains(LoweringFeatureFlags::FLOAT16)
    }

    #[must_use]
    pub const fn supports_int16(&self) -> bool {
        self.features.contains(LoweringFeatureFlags::INT16)
    }

    #[must_use]
    pub const fn supports_float64(&self) -> bool {
        self.features.contains(LoweringFeatureFlags::FLOAT64)
    }

    #[must_use]
    pub const fn supports_int64(&self) -> bool {
        self.features.contains(LoweringFeatureFlags::INT64)
    }

    #[must_use]
    pub const fn supports_storage_image_formatless(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::STORAGE_IMAGE_FORMATLESS)
    }

    #[must_use]
    pub const fn supports_storage_image_multisample(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::STORAGE_IMAGE_MULTISAMPLE)
    }

    #[must_use]
    pub const fn supports_sampler_heap_indexing(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::SAMPLER_HEAP_INDEXING)
    }

    #[must_use]
    pub const fn supports_resource_heap_indexing(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING)
    }

    #[must_use]
    pub const fn supports_buffer_device_address(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::BUFFER_DEVICE_ADDRESS)
    }

    #[must_use]
    pub const fn supports_mesh_shaders(&self) -> bool {
        self.features.contains(LoweringFeatureFlags::MESH_SHADERS)
    }

    #[must_use]
    pub const fn dual_src_blend(&self) -> bool {
        self.features.contains(LoweringFeatureFlags::DUAL_SRC_BLEND)
    }

    #[must_use]
    pub const fn supports_graphics_pipeline_library(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::GRAPHICS_PIPELINE_LIBRARY)
    }

    #[must_use]
    pub const fn supports_gpl_fast_linking(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::GPL_FAST_LINKING)
    }

    #[must_use]
    pub const fn supports_shader_resource_min_lod(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::SHADER_RESOURCE_MIN_LOD)
    }

    #[must_use]
    pub const fn supports_shader_image_int64_atomics(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::SHADER_IMAGE_INT64_ATOMICS)
    }

    #[must_use]
    pub const fn supports_shader_draw_parameters(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::SHADER_DRAW_PARAMETERS)
    }

    #[must_use]
    pub const fn supports_sample_rate_shading(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::SAMPLE_RATE_SHADING)
    }

    #[must_use]
    pub const fn subgroup_min_bound(&self) -> u32 {
        match self.subgroup_min_size {
            Some(min) => min,
            None => self.subgroup_size,
        }
    }

    #[must_use]
    pub const fn subgroup_max_bound(&self) -> u32 {
        match self.subgroup_max_size {
            Some(max) => max,
            None => self.subgroup_size,
        }
    }

    #[must_use]
    pub const fn supports_wave64(&self) -> bool {
        let wave64 = WaveSize::Wave64.lanes();
        self.subgroup_min_bound() <= wave64 && wave64 <= self.subgroup_max_bound()
    }

    #[must_use]
    pub const fn supports_required_subgroup_size(&self, stage: ShaderStage, width: u32) -> bool {
        if !width.is_power_of_two()
            || !self
                .subgroup_controls
                .contains(SubgroupControlFlags::SIZE_CONTROL)
        {
            return false;
        }
        let stage_mask = stage.to_stage_mask();
        self.subgroup_required_size_stages.contains(stage_mask)
            && width >= self.subgroup_min_bound()
            && width <= self.subgroup_max_bound()
    }

    #[must_use]
    pub fn with_dual_src_blend(mut self, enabled: bool) -> Self {
        self.features
            .set(LoweringFeatureFlags::DUAL_SRC_BLEND, enabled);
        self
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use uvr_gfx_core::{
        Alignment, ApiVersion, DeviceKind, DeviceLimits, DriverIdentity,
        GLOBAL_VA_TABLE_DESCRIPTOR_SET, GpuCapabilities, GpuFeatureFlags, PipelineCacheIdentity,
        PipelineStageMask, RESOURCE_HEAP_STORAGE_IMAGE_SET, SAMPLER_HEAP_DESCRIPTOR_SET,
        SubgroupCapabilities, SubgroupControlFlags, SubgroupOperationFlags,
    };

    use super::LoweringTarget;

    pub(crate) fn make_caps(
        features: GpuFeatureFlags,
        max_bound_descriptor_sets: u32,
    ) -> GpuCapabilities {
        let Ok(align_64) = Alignment::new(64) else {
            panic!("64 is a valid power-of-two alignment");
        };
        GpuCapabilities {
            device_name: String::from("test-gpu"),
            device_kind: DeviceKind::Discrete,
            vendor_id: 0,
            device_id: 0,
            device_uuid: [0; 16],
            api_version: ApiVersion {
                major: 1,
                minor: 3,
                patch: 0,
            },
            driver: DriverIdentity {
                name: String::from("test"),
                info: String::new(),
                version: 1,
                driver_uuid: [0; 16],
            },
            pipeline_cache_id: PipelineCacheIdentity {
                vendor_id: 0,
                device_id: 0,
                cache_uuid: [0; 16],
                driver_version: 1,
            },
            pipeline_cache_probe: None,
            subgroup: SubgroupCapabilities {
                size: 32,
                min_size: Some(32),
                max_size: Some(64),
                max_compute_workgroup_subgroups: None,
                supported_stages: PipelineStageMask::all(),
                required_size_stages: PipelineStageMask::COMPUTE,
                quad_operations_in_all_stages: true,
                operations: SubgroupOperationFlags::all(),
                controls: SubgroupControlFlags::SIZE_CONTROL,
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
                max_bound_descriptor_sets,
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
            queue_families: Vec::new(),
            memory_heaps: Vec::new(),
            memory_types: Vec::new(),
            memory_budgets: None,
            memory_pressure: None,
            features,
        }
    }

    #[test]
    fn sampler_heap_indexing_requires_dedicated_gpu_flag_and_set_limit() {
        let desc_only = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::DESCRIPTOR_INDEXING,
            32,
        ));
        assert!(!desc_only.supports_sampler_heap_indexing());

        let too_few_sets = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::DESCRIPTOR_INDEXING | GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
            SAMPLER_HEAP_DESCRIPTOR_SET,
        ));
        assert!(!too_few_sets.supports_sampler_heap_indexing());

        let enabled = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
            SAMPLER_HEAP_DESCRIPTOR_SET + 1,
        ));
        assert!(enabled.supports_sampler_heap_indexing());
        assert!(!enabled.supports_resource_heap_indexing());

        let res_too_few = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
        ));
        assert!(!res_too_few.supports_resource_heap_indexing());

        let res_enabled = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
            RESOURCE_HEAP_STORAGE_IMAGE_SET + 1,
        ));
        assert!(res_enabled.supports_resource_heap_indexing());
    }

    #[test]
    fn buffer_device_address_requires_bda_int64_and_set_limit() {
        let no_int64 = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::BUFFER_DEVICE_ADDRESS,
            32,
        ));
        assert!(!no_int64.supports_buffer_device_address());

        let no_bda =
            LoweringTarget::from_gpu_capabilities(&make_caps(GpuFeatureFlags::SHADER_INT64, 32));
        assert!(!no_bda.supports_buffer_device_address());

        let too_few_sets = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::BUFFER_DEVICE_ADDRESS | GpuFeatureFlags::SHADER_INT64,
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
        ));
        assert!(!too_few_sets.supports_buffer_device_address());

        let enabled = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::BUFFER_DEVICE_ADDRESS | GpuFeatureFlags::SHADER_INT64,
            GLOBAL_VA_TABLE_DESCRIPTOR_SET + 1,
        ));
        assert!(enabled.supports_buffer_device_address());
        assert!(!enabled.supports_shader_resource_min_lod());

        let min_lod = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::SHADER_RESOURCE_MIN_LOD,
            32,
        ));
        assert!(min_lod.supports_shader_resource_min_lod());
        assert!(!min_lod.supports_shader_image_int64_atomics());

        let img64_no_int64 = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::SHADER_IMAGE_INT64_ATOMICS,
            32,
        ));
        assert!(!img64_no_int64.supports_shader_image_int64_atomics());

        let img64_enabled = LoweringTarget::from_gpu_capabilities(&make_caps(
            GpuFeatureFlags::SHADER_IMAGE_INT64_ATOMICS | GpuFeatureFlags::SHADER_INT64,
            32,
        ));
        assert!(img64_enabled.supports_shader_image_int64_atomics());
    }
}
