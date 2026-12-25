// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::ffi::{CStr, CString};

use ash::vk;
use bitflags::bitflags;
use uvr_gfx_core::{
    Alignment, ApiVersion, DeviceKind, DeviceLimits, GfxError, MemoryPropertyFlags,
    PipelineStageMask, ProbeFailureKind, QueueCapabilityFlags, SubgroupOperationFlags,
};

use crate::error::VulkanError;
use crate::ext_features::{
    VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME, VK_KHR_MAINTENANCE_9_EXTENSION_NAME,
};

pub const VK_API_1_2: ApiVersion = ApiVersion {
    major: 1,
    minor: 2,
    patch: 0,
};

pub const VK_API_1_3: ApiVersion = ApiVersion {
    major: 1,
    minor: 3,
    patch: 0,
};

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct DeviceExtensionSet: u32 {
        const SWAPCHAIN = 1 << 0;
        const EXTERNAL_SEMAPHORE_FD = 1 << 1;
        const MEMORY_BUDGET = 1 << 2;
        const PIPELINE_LIBRARY = 1 << 3;
        const GRAPHICS_PIPELINE_LIBRARY = 1 << 4;
        const SHADER_OBJECT = 1 << 5;
        const DESCRIPTOR_BUFFER = 1 << 6;
        const EXTENDED_DYNAMIC_STATE3 = 1 << 7;
        const DYNAMIC_RENDERING_LOCAL_READ = 1 << 8;
        const EXTERNAL_MEMORY_HOST = 1 << 9;
        const SWAPCHAIN_MAINTENANCE1 = 1 << 10;
        const MESH_SHADER = 1 << 11;
        const ACCELERATION_STRUCTURE = 1 << 12;
        const DEFERRED_HOST_OPERATIONS = 1 << 13;
        const RAY_TRACING_PIPELINE = 1 << 14;
        const RAY_QUERY = 1 << 15;
        const MAINTENANCE5 = 1 << 16;
        const SAMPLER_MIRROR_CLAMP_TO_EDGE = 1 << 17;
        const ROBUSTNESS2 = 1 << 18;
        const MAINTENANCE9 = 1 << 19;
        const VERTEX_ATTRIBUTE_ROBUSTNESS = 1 << 20;
        const SHADER_IMAGE_ATOMIC_INT64 = 1 << 21;
        const DYNAMIC_RENDERING_UNUSED_ATTACHMENTS = 1 << 22;
        const DEPTH_RANGE_UNRESTRICTED = 1 << 23;
    }
}

pub fn collect_extension_names(
    props: &[vk::ExtensionProperties],
) -> Result<BTreeSet<CString>, VulkanError> {
    props
        .iter()
        .map(|prop| {
            prop.extension_name_as_c_str()
                .map(CStr::to_owned)
                .map_err(|_| {
                    VulkanError::from(GfxError::CapabilityProbeFailed {
                        detail: ProbeFailureKind::DriverQueryFailed,
                    })
                })
        })
        .collect()
}

impl DeviceExtensionSet {
    pub fn from_properties(props: &[vk::ExtensionProperties]) -> Result<Self, VulkanError> {
        let names = collect_extension_names(props)?;
        Ok(Self::from_names(&names))
    }

    fn from_names(names: &BTreeSet<CString>) -> Self {
        let mut set = Self::empty();
        let pairs = [
            (ash::khr::swapchain::NAME, Self::SWAPCHAIN),
            (
                ash::khr::external_semaphore_fd::NAME,
                Self::EXTERNAL_SEMAPHORE_FD,
            ),
            (ash::ext::memory_budget::NAME, Self::MEMORY_BUDGET),
            (ash::khr::pipeline_library::NAME, Self::PIPELINE_LIBRARY),
            (
                ash::ext::graphics_pipeline_library::NAME,
                Self::GRAPHICS_PIPELINE_LIBRARY,
            ),
            (ash::ext::shader_object::NAME, Self::SHADER_OBJECT),
            (ash::ext::descriptor_buffer::NAME, Self::DESCRIPTOR_BUFFER),
            (
                ash::ext::extended_dynamic_state3::NAME,
                Self::EXTENDED_DYNAMIC_STATE3,
            ),
            (
                ash::khr::dynamic_rendering_local_read::NAME,
                Self::DYNAMIC_RENDERING_LOCAL_READ,
            ),
            (
                ash::ext::external_memory_host::NAME,
                Self::EXTERNAL_MEMORY_HOST,
            ),
            (
                ash::ext::swapchain_maintenance1::NAME,
                Self::SWAPCHAIN_MAINTENANCE1,
            ),
            (ash::ext::mesh_shader::NAME, Self::MESH_SHADER),
            (
                ash::khr::acceleration_structure::NAME,
                Self::ACCELERATION_STRUCTURE,
            ),
            (
                ash::khr::deferred_host_operations::NAME,
                Self::DEFERRED_HOST_OPERATIONS,
            ),
            (
                ash::khr::ray_tracing_pipeline::NAME,
                Self::RAY_TRACING_PIPELINE,
            ),
            (ash::khr::ray_query::NAME, Self::RAY_QUERY),
            (ash::khr::maintenance5::NAME, Self::MAINTENANCE5),
            (
                ash::khr::sampler_mirror_clamp_to_edge::NAME,
                Self::SAMPLER_MIRROR_CLAMP_TO_EDGE,
            ),
            (ash::ext::robustness2::NAME, Self::ROBUSTNESS2),
            (VK_KHR_MAINTENANCE_9_EXTENSION_NAME, Self::MAINTENANCE9),
            (
                VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME,
                Self::VERTEX_ATTRIBUTE_ROBUSTNESS,
            ),
            (
                ash::ext::shader_image_atomic_int64::NAME,
                Self::SHADER_IMAGE_ATOMIC_INT64,
            ),
            (
                ash::ext::dynamic_rendering_unused_attachments::NAME,
                Self::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
            ),
            (
                ash::ext::depth_range_unrestricted::NAME,
                Self::DEPTH_RANGE_UNRESTRICTED,
            ),
        ];
        for (name, flag) in pairs {
            if names.contains(name) {
                set.insert(flag);
            }
        }
        set
    }
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct SupportedFeatureMask: u128 {
        const TIMELINE_SEMAPHORE = 1 << 0;
        const SYNCHRONIZATION2 = 1 << 1;
        const DYNAMIC_RENDERING = 1 << 2;
        const BUFFER_DEVICE_ADDRESS = 1 << 3;
        const DESCRIPTOR_INDEXING = 1 << 4;
        const SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING = 1 << 5;
        const SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING = 1 << 6;
        const SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING = 1 << 7;
        const DESCRIPTOR_BINDING_PARTIALLY_BOUND = 1 << 8;
        const DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT = 1 << 9;
        const RUNTIME_DESCRIPTOR_ARRAY = 1 << 10;
        const SCALAR_BLOCK_LAYOUT = 1 << 11;
        const SHADER_DEMOTE_TO_HELPER = 1 << 12;
        const PIPELINE_CREATION_CACHE_CONTROL = 1 << 13;
        const MAINTENANCE4 = 1 << 14;
        const SUBGROUP_SIZE_CONTROL = 1 << 15;
        const COMPUTE_FULL_SUBGROUPS = 1 << 16;
        const GRAPHICS_PIPELINE_LIBRARY = 1 << 17;
        const SHADER_OBJECT = 1 << 18;
        const DESCRIPTOR_BUFFER = 1 << 19;
        const EXTENDED_DYNAMIC_STATE3 = 1 << 20;
        const DYNAMIC_RENDERING_LOCAL_READ = 1 << 21;
        const SWAPCHAIN_MAINTENANCE1 = 1 << 22;
        const MESH_SHADERS = 1 << 23;
        const TASK_SHADERS = 1 << 24;
        const ACCELERATION_STRUCTURE = 1 << 25;
        const RAY_TRACING_PIPELINE = 1 << 26;
        const RAY_QUERY = 1 << 27;
        const SHADER_FLOAT16 = 1 << 28;
        const SHADER_INT16 = 1 << 29;
        const STORAGE_BUFFER_16BIT_ACCESS = 1 << 30;
        const SHADER_FLOAT64 = 1 << 31;
        const SHADER_INT64 = 1 << 32;
        const FILL_MODE_NON_SOLID = 1 << 33;
        const DUAL_SRC_BLEND = 1 << 34;
        const INDEPENDENT_BLEND = 1 << 35;
        const DEPTH_BIAS_CLAMP = 1 << 36;
        const DEPTH_CLAMP = 1 << 37;
        const DEPTH_BOUNDS = 1 << 38;
        const LOGIC_OP = 1 << 39;
        const MAINTENANCE5 = 1 << 40;
        const SAMPLER_ANISOTROPY = 1 << 41;
        const SAMPLER_MIRROR_CLAMP_TO_EDGE = 1 << 42;
        const ROBUST_BUFFER_ACCESS = 1 << 43;
        const SHADER_IMAGE_GATHER_EXTENDED = 1 << 44;
        const ROBUST_IMAGE_ACCESS = 1 << 45;
        const ROBUST_BUFFER_ACCESS2 = 1 << 46;
        const ROBUST_IMAGE_ACCESS2 = 1 << 47;
        const MAINTENANCE9 = 1 << 48;
        const VERTEX_ATTRIBUTE_ROBUSTNESS = 1 << 49;
        const NULL_DESCRIPTOR = 1 << 50;
        const SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT = 1 << 51;
        const SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT = 1 << 52;
        const SHADER_STORAGE_IMAGE_MULTISAMPLE = 1 << 53;
        const FRAGMENT_STORES_AND_ATOMICS = 1 << 54;
        const VERTEX_PIPELINE_STORES_AND_ATOMICS = 1 << 55;
        const DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND = 1 << 56;
        const SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING = 1 << 57;
        const DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING = 1 << 58;
        const MULTI_VIEWPORT = 1 << 59;
        const MULTI_DRAW_INDIRECT = 1 << 60;
        const DRAW_INDIRECT_COUNT = 1 << 61;
        const DRAW_INDIRECT_FIRST_INSTANCE = 1 << 62;
        const SHADER_RESOURCE_MIN_LOD = 1 << 63;
        const SHADER_IMAGE_INT64_ATOMICS = 1 << 64;
        const DESCRIPTOR_BINDING_STORAGE_BUFFER_UPDATE_AFTER_BIND = 1 << 65;
        const DESCRIPTOR_BINDING_STORAGE_IMAGE_UPDATE_AFTER_BIND = 1 << 66;
        const SHADER_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING = 1 << 67;
        const SHADER_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING = 1 << 68;
        const SHADER_DRAW_PARAMETERS = 1 << 69;
        const GEOMETRY_SHADER = 1 << 70;
        const DYNAMIC_RENDERING_UNUSED_ATTACHMENTS = 1 << 71;
        const SAMPLE_RATE_SHADING = 1 << 72;
    }
}

#[must_use]
pub const fn map_api_version(raw: u32) -> ApiVersion {
    ApiVersion {
        major: vk::api_version_major(raw),
        minor: vk::api_version_minor(raw),
        patch: vk::api_version_patch(raw),
    }
}

#[must_use]
pub fn effective_api_version(instance_version: ApiVersion, device_raw: u32) -> ApiVersion {
    instance_version.min(map_api_version(device_raw))
}

#[must_use]
pub fn map_device_kind(kind: vk::PhysicalDeviceType) -> DeviceKind {
    match kind {
        vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Discrete,
        vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceKind::Integrated,
        vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceKind::Virtual,
        vk::PhysicalDeviceType::CPU => DeviceKind::Cpu,
        _ => DeviceKind::Other,
    }
}

#[must_use]
pub fn map_shader_stages(stages: vk::ShaderStageFlags) -> PipelineStageMask {
    let mut mask = PipelineStageMask::empty();
    let pairs = [
        (vk::ShaderStageFlags::VERTEX, PipelineStageMask::VERTEX),
        (
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
            PipelineStageMask::TESSELLATION_CONTROL,
        ),
        (
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            PipelineStageMask::TESSELLATION_EVALUATION,
        ),
        (vk::ShaderStageFlags::GEOMETRY, PipelineStageMask::GEOMETRY),
        (vk::ShaderStageFlags::TASK_EXT, PipelineStageMask::TASK),
        (vk::ShaderStageFlags::MESH_EXT, PipelineStageMask::MESH),
        (vk::ShaderStageFlags::FRAGMENT, PipelineStageMask::FRAGMENT),
        (vk::ShaderStageFlags::COMPUTE, PipelineStageMask::COMPUTE),
    ];
    for (vk_flag, core_flag) in pairs {
        if stages.contains(vk_flag) {
            mask.insert(core_flag);
        }
    }
    mask
}

#[must_use]
pub fn map_subgroup_operations(ops: vk::SubgroupFeatureFlags) -> SubgroupOperationFlags {
    let mut flags = SubgroupOperationFlags::empty();
    let pairs = [
        (
            vk::SubgroupFeatureFlags::BASIC,
            SubgroupOperationFlags::BASIC,
        ),
        (vk::SubgroupFeatureFlags::VOTE, SubgroupOperationFlags::VOTE),
        (
            vk::SubgroupFeatureFlags::ARITHMETIC,
            SubgroupOperationFlags::ARITHMETIC,
        ),
        (
            vk::SubgroupFeatureFlags::BALLOT,
            SubgroupOperationFlags::BALLOT,
        ),
        (
            vk::SubgroupFeatureFlags::SHUFFLE,
            SubgroupOperationFlags::SHUFFLE,
        ),
        (
            vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE,
            SubgroupOperationFlags::SHUFFLE_RELATIVE,
        ),
        (
            vk::SubgroupFeatureFlags::CLUSTERED,
            SubgroupOperationFlags::CLUSTERED,
        ),
        (vk::SubgroupFeatureFlags::QUAD, SubgroupOperationFlags::QUAD),
    ];
    for (vk_flag, core_flag) in pairs {
        if ops.contains(vk_flag) {
            flags.insert(core_flag);
        }
    }
    flags
}

#[must_use]
pub fn map_memory_properties(props: vk::MemoryPropertyFlags) -> MemoryPropertyFlags {
    let mut flags = MemoryPropertyFlags::empty();
    let pairs = [
        (
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            MemoryPropertyFlags::DEVICE_LOCAL,
        ),
        (
            vk::MemoryPropertyFlags::HOST_VISIBLE,
            MemoryPropertyFlags::HOST_VISIBLE,
        ),
        (
            vk::MemoryPropertyFlags::HOST_COHERENT,
            MemoryPropertyFlags::HOST_COHERENT,
        ),
        (
            vk::MemoryPropertyFlags::HOST_CACHED,
            MemoryPropertyFlags::HOST_CACHED,
        ),
        (
            vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
            MemoryPropertyFlags::LAZILY_ALLOCATED,
        ),
        (
            vk::MemoryPropertyFlags::PROTECTED,
            MemoryPropertyFlags::PROTECTED,
        ),
    ];
    for (vk_flag, core_flag) in pairs {
        if props.contains(vk_flag) {
            flags.insert(core_flag);
        }
    }
    flags
}

#[must_use]
pub fn map_queue_capabilities(flags: vk::QueueFlags) -> QueueCapabilityFlags {
    let mut caps = QueueCapabilityFlags::empty();
    let pairs = [
        (vk::QueueFlags::GRAPHICS, QueueCapabilityFlags::GRAPHICS),
        (vk::QueueFlags::COMPUTE, QueueCapabilityFlags::COMPUTE),
        (vk::QueueFlags::TRANSFER, QueueCapabilityFlags::TRANSFER),
        (
            vk::QueueFlags::SPARSE_BINDING,
            QueueCapabilityFlags::SPARSE_BINDING,
        ),
    ];
    for (vk_flag, core_flag) in pairs {
        if flags.contains(vk_flag) {
            caps.insert(core_flag);
        }
    }
    caps
}

pub fn map_device_limits(
    limits: &vk::PhysicalDeviceLimits,
    max_memory_allocation_size: u64,
    vk12: &vk::PhysicalDeviceVulkan12Properties<'_>,
    max_buffer_size: Option<u64>,
) -> Result<DeviceLimits, GfxError> {
    let min_map_align = u64::try_from(limits.min_memory_map_alignment)
        .map_err(|_| GfxError::InvalidAlignment { value: 0 })?;
    Ok(DeviceLimits {
        buffer_image_granularity: Alignment::new(limits.buffer_image_granularity)?,
        non_coherent_atom_size: Alignment::new(limits.non_coherent_atom_size)?,
        min_memory_map_alignment: Alignment::new(min_map_align)?,
        min_uniform_buffer_offset_alignment: Alignment::new(
            limits.min_uniform_buffer_offset_alignment,
        )?,
        min_storage_buffer_offset_alignment: Alignment::new(
            limits.min_storage_buffer_offset_alignment,
        )?,
        min_texel_buffer_offset_alignment: Alignment::new(
            limits.min_texel_buffer_offset_alignment,
        )?,
        optimal_buffer_copy_offset_alignment: Alignment::new(
            limits.optimal_buffer_copy_offset_alignment,
        )?,
        optimal_buffer_copy_row_pitch_alignment: Alignment::new(
            limits.optimal_buffer_copy_row_pitch_alignment,
        )?,
        max_memory_allocation_count: limits.max_memory_allocation_count,
        max_memory_allocation_size,
        max_buffer_size,
        max_compute_shared_memory_size: limits.max_compute_shared_memory_size,
        max_uniform_buffer_range: limits.max_uniform_buffer_range,
        max_storage_buffer_range: limits.max_storage_buffer_range,
        max_bound_descriptor_sets: limits.max_bound_descriptor_sets,
        max_push_constants_size: limits.max_push_constants_size,
        max_descriptor_set_update_after_bind_samplers: vk12
            .max_descriptor_set_update_after_bind_samplers,
        max_per_stage_descriptor_update_after_bind_samplers: vk12
            .max_per_stage_descriptor_update_after_bind_samplers,
        max_descriptor_set_update_after_bind_storage_buffers: vk12
            .max_descriptor_set_update_after_bind_storage_buffers,
        max_per_stage_descriptor_update_after_bind_storage_buffers: vk12
            .max_per_stage_descriptor_update_after_bind_storage_buffers,
        max_descriptor_set_update_after_bind_sampled_images: vk12
            .max_descriptor_set_update_after_bind_sampled_images,
        max_per_stage_descriptor_update_after_bind_sampled_images: vk12
            .max_per_stage_descriptor_update_after_bind_sampled_images,
        max_descriptor_set_update_after_bind_storage_images: vk12
            .max_descriptor_set_update_after_bind_storage_images,
        max_per_stage_descriptor_update_after_bind_storage_images: vk12
            .max_per_stage_descriptor_update_after_bind_storage_images,
        max_per_stage_update_after_bind_resources: vk12.max_per_stage_update_after_bind_resources,
        max_update_after_bind_descriptors_in_all_pools: vk12
            .max_update_after_bind_descriptors_in_all_pools,
        max_viewports: limits.max_viewports,
        max_framebuffer_width: limits.max_framebuffer_width,
        max_framebuffer_height: limits.max_framebuffer_height,
        timestamp_period_ns_bits: limits.timestamp_period.to_bits(),
    })
}
