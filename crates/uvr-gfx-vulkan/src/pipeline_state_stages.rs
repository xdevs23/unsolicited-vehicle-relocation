// SPDX-License-Identifier: MIT

use std::ffi::CString;

use ash::vk;
use uvr_gfx_core::{
    CompiledShaderStage, GfxOperation, GpuCapabilities, GpuFeatureFlags, PipelineErrorKind,
    ShaderStage, SubgroupControlFlags,
};

use super::pipe_err;
use crate::error::VulkanError;
use crate::pipeline_formats::map_shader_stage;

pub struct ShaderModuleBatch<'a> {
    device: &'a ash::Device,
    modules: Vec<vk::ShaderModule>,
}

impl<'a> ShaderModuleBatch<'a> {
    #[must_use]
    pub const fn new(device: &'a ash::Device) -> Self {
        Self {
            device,
            modules: Vec::new(),
        }
    }

    pub fn create(&mut self, spirv_words: &[u32]) -> Result<vk::ShaderModule, VulkanError> {
        if spirv_words.is_empty() {
            return Err(pipe_err(PipelineErrorKind::EmptyShaderBytecode));
        }
        let info = vk::ShaderModuleCreateInfo::default().code(spirv_words);
        // SAFETY: `self.device` is live and `spirv_words` is a non-empty `u32`-aligned slice.
        let module = unsafe { self.device.create_shader_module(&info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateShaderModule, err))?;
        self.modules.push(module);
        Ok(module)
    }
}

impl Drop for ShaderModuleBatch<'_> {
    fn drop(&mut self) {
        for module in self.modules.drain(..) {
            // SAFETY: Every shader module in `self.modules` was created by `self.device` and is
            // no longer needed once pipeline creation returns.
            unsafe {
                self.device.destroy_shader_module(module, None);
            }
        }
    }
}

struct ValidatedSubgroupState {
    flags: vk::PipelineShaderStageCreateFlags,
    required_subgroup: Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>>,
}

fn validate_shader_stage_subgroup(
    caps: &GpuCapabilities,
    stage: &CompiledShaderStage,
) -> Result<ValidatedSubgroupState, VulkanError> {
    let required_subgroup = if let Some(size) = stage.required_subgroup_size {
        let stage_mask = stage.stage.to_stage_mask();
        let in_range = match (caps.subgroup.min_size, caps.subgroup.max_size) {
            (Some(min_s), Some(max_s)) => size >= min_s && size <= max_s,
            _ => false,
        };
        if !caps
            .subgroup
            .controls
            .contains(SubgroupControlFlags::SIZE_CONTROL)
            || !caps.subgroup.required_size_stages.contains(stage_mask)
            || !size.is_power_of_two()
            || !in_range
        {
            return Err(pipe_err(PipelineErrorKind::UnsupportedSubgroupRequirement));
        }
        Some(
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(size),
        )
    } else {
        None
    };

    let mut flags = vk::PipelineShaderStageCreateFlags::empty();
    if stage.require_full_subgroups {
        if stage.stage != ShaderStage::Compute
            || !caps
                .subgroup
                .controls
                .contains(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS)
        {
            return Err(pipe_err(PipelineErrorKind::UnsupportedSubgroupRequirement));
        }
        flags |= vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
    }

    Ok(ValidatedSubgroupState {
        flags,
        required_subgroup,
    })
}

pub struct PreparedShaderStage {
    pub module: vk::ShaderModule,
    pub vk_stage: vk::ShaderStageFlags,
    pub flags: vk::PipelineShaderStageCreateFlags,
    pub entry_point: CString,
    pub required_subgroup: Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>>,
}

pub fn validate_shader_stage_supported(
    caps: &GpuCapabilities,
    stage: ShaderStage,
) -> Result<(), VulkanError> {
    match stage {
        ShaderStage::Geometry if !caps.features.contains(GpuFeatureFlags::GEOMETRY_SHADER) => {
            Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage,
            }))
        }
        ShaderStage::Mesh if !caps.features.contains(GpuFeatureFlags::MESH_SHADERS) => {
            Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage,
            }))
        }
        ShaderStage::Task if !caps.features.contains(GpuFeatureFlags::TASK_SHADERS) => {
            Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage,
            }))
        }
        _ => Ok(()),
    }
}

pub fn prepare_shader_stage(
    batch: &mut ShaderModuleBatch<'_>,
    caps: &GpuCapabilities,
    stage: &CompiledShaderStage,
) -> Result<PreparedShaderStage, VulkanError> {
    if stage.entry_point.is_empty() {
        return Err(pipe_err(PipelineErrorKind::InvalidEntryPoint));
    }
    let entry_point = CString::new(stage.entry_point.as_str())
        .map_err(|_| pipe_err(PipelineErrorKind::InvalidEntryPoint))?;
    let vk_stage = map_shader_stage(stage.stage)?;
    let subgroup = validate_shader_stage_subgroup(caps, stage)?;
    let module = batch.create(&stage.spirv_words)?;

    Ok(PreparedShaderStage {
        module,
        vk_stage,
        flags: subgroup.flags,
        entry_point,
        required_subgroup: subgroup.required_subgroup,
    })
}

pub fn build_stage_create_info(
    prepared: &mut PreparedShaderStage,
) -> vk::PipelineShaderStageCreateInfo<'_> {
    let mut info = vk::PipelineShaderStageCreateInfo::default()
        .flags(prepared.flags)
        .stage(prepared.vk_stage)
        .module(prepared.module)
        .name(prepared.entry_point.as_c_str());
    if let Some(sub) = prepared.required_subgroup.as_mut() {
        info = info.push_next(sub);
    }
    info
}

#[cfg(test)]
mod tests {
    use uvr_gfx_core::{
        Alignment, ApiVersion, CompiledShaderStage, DeviceKind, DeviceLimits, DriverIdentity,
        GfxError, GpuCapabilities, GpuFeatureFlags, PipelineCacheIdentity, PipelineErrorKind,
        PipelineStageMask, ShaderStage, SubgroupCapabilities, SubgroupControlFlags,
        SubgroupOperationFlags,
    };

    use super::validate_shader_stage_subgroup;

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
    fn subgroup_requirements_validate_strictly() {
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
}
