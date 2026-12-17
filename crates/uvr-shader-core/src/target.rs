// SPDX-License-Identifier: MIT

use bitflags::bitflags;
use uvr_gfx_core::{
    GpuCapabilities, GpuFeatureFlags, PipelineStageMask, SubgroupControlFlags,
    SubgroupOperationFlags,
};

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
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
        ];
        for (gpu_flag, lowering_flag) in pairs {
            if caps.features.contains(gpu_flag) {
                features.insert(lowering_flag);
            }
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
    pub const fn supports_storage_image_multisample(&self) -> bool {
        self.features
            .contains(LoweringFeatureFlags::STORAGE_IMAGE_MULTISAMPLE)
    }
}
