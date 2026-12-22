// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE, DeviceLimits, GpuFeatureFlags, MemoryHeapInfo,
    MemoryPropertyFlags, MemoryTypeInfo, PipelineStageMask, RESOURCE_HEAP_STORAGE_IMAGE_SET,
    SAMPLER_HEAP_DESCRIPTOR_SET, SubgroupCapabilities, SubgroupControlFlags,
};

use crate::features::ResolvedDevicePlan;
use crate::instance::InstanceExtensionSet;
use crate::mapping::{
    DeviceExtensionSet, SupportedFeatureMask, map_shader_stages, map_subgroup_operations,
};
use crate::probe_queries::{ExtendedProperties, ExtendedPropertyFlags};

pub fn build_subgroup_capabilities(
    props: &ExtendedProperties,
    enabled: SupportedFeatureMask,
) -> SubgroupCapabilities {
    let mut controls = SubgroupControlFlags::empty();
    if enabled.contains(SupportedFeatureMask::SUBGROUP_SIZE_CONTROL) {
        controls.insert(SubgroupControlFlags::SIZE_CONTROL);
    }
    if enabled.contains(SupportedFeatureMask::COMPUTE_FULL_SUBGROUPS) {
        controls.insert(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS);
    }

    SubgroupCapabilities {
        size: props.vk11.subgroup_size,
        min_size: props.vk13.map(|v| v.min_subgroup_size),
        max_size: props.vk13.map(|v| v.max_subgroup_size),
        max_compute_workgroup_subgroups: props.vk13.map(|v| v.max_compute_workgroup_subgroups),
        supported_stages: map_shader_stages(props.vk11.subgroup_supported_stages),
        required_size_stages: props.vk13.map_or(PipelineStageMask::empty(), |v| {
            map_shader_stages(v.required_subgroup_size_stages)
        }),
        quad_operations_in_all_stages: props.vk11.subgroup_quad_operations_in_all_stages
            == vk::TRUE,
        operations: map_subgroup_operations(props.vk11.subgroup_supported_operations),
        controls,
    }
}

const ENABLED_FEATURE_PAIRS: &[(SupportedFeatureMask, GpuFeatureFlags)] = &[
    (
        SupportedFeatureMask::DESCRIPTOR_INDEXING,
        GpuFeatureFlags::DESCRIPTOR_INDEXING,
    ),
    (
        SupportedFeatureMask::MESH_SHADERS,
        GpuFeatureFlags::MESH_SHADERS,
    ),
    (
        SupportedFeatureMask::TASK_SHADERS,
        GpuFeatureFlags::TASK_SHADERS,
    ),
    (
        SupportedFeatureMask::TIMELINE_SEMAPHORE,
        GpuFeatureFlags::TIMELINE_SEMAPHORE,
    ),
    (
        SupportedFeatureMask::SYNCHRONIZATION2,
        GpuFeatureFlags::SYNCHRONIZATION2,
    ),
    (
        SupportedFeatureMask::DYNAMIC_RENDERING,
        GpuFeatureFlags::DYNAMIC_RENDERING,
    ),
    (
        SupportedFeatureMask::BUFFER_DEVICE_ADDRESS,
        GpuFeatureFlags::BUFFER_DEVICE_ADDRESS,
    ),
    (
        SupportedFeatureMask::SCALAR_BLOCK_LAYOUT,
        GpuFeatureFlags::SCALAR_BLOCK_LAYOUT,
    ),
    (
        SupportedFeatureMask::SHADER_DEMOTE_TO_HELPER,
        GpuFeatureFlags::SHADER_DEMOTE_TO_HELPER,
    ),
    (
        SupportedFeatureMask::PIPELINE_CREATION_CACHE_CONTROL,
        GpuFeatureFlags::PIPELINE_CREATION_CACHE_CONTROL,
    ),
    (
        SupportedFeatureMask::MAINTENANCE4,
        GpuFeatureFlags::MAINTENANCE4,
    ),
    (
        SupportedFeatureMask::GRAPHICS_PIPELINE_LIBRARY,
        GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY,
    ),
    (
        SupportedFeatureMask::SHADER_OBJECT,
        GpuFeatureFlags::SHADER_OBJECT,
    ),
    (
        SupportedFeatureMask::DESCRIPTOR_BUFFER,
        GpuFeatureFlags::DESCRIPTOR_BUFFER,
    ),
    (
        SupportedFeatureMask::EXTENDED_DYNAMIC_STATE3,
        GpuFeatureFlags::EXTENDED_DYNAMIC_STATE3,
    ),
    (
        SupportedFeatureMask::DYNAMIC_RENDERING_LOCAL_READ,
        GpuFeatureFlags::DYNAMIC_RENDERING_LOCAL_READ,
    ),
    (
        SupportedFeatureMask::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
        GpuFeatureFlags::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
    ),
    (
        SupportedFeatureMask::SWAPCHAIN_MAINTENANCE1,
        GpuFeatureFlags::SWAPCHAIN_MAINTENANCE1,
    ),
    (
        SupportedFeatureMask::SHADER_FLOAT16,
        GpuFeatureFlags::SHADER_FLOAT16,
    ),
    (
        SupportedFeatureMask::SHADER_INT16,
        GpuFeatureFlags::SHADER_INT16,
    ),
    (
        SupportedFeatureMask::STORAGE_BUFFER_16BIT_ACCESS,
        GpuFeatureFlags::STORAGE_BUFFER_16BIT_ACCESS,
    ),
    (
        SupportedFeatureMask::SHADER_FLOAT64,
        GpuFeatureFlags::SHADER_FLOAT64,
    ),
    (
        SupportedFeatureMask::SHADER_INT64,
        GpuFeatureFlags::SHADER_INT64,
    ),
    (
        SupportedFeatureMask::FILL_MODE_NON_SOLID,
        GpuFeatureFlags::FILL_MODE_NON_SOLID,
    ),
    (
        SupportedFeatureMask::DUAL_SRC_BLEND,
        GpuFeatureFlags::DUAL_SRC_BLEND,
    ),
    (
        SupportedFeatureMask::INDEPENDENT_BLEND,
        GpuFeatureFlags::INDEPENDENT_BLEND,
    ),
    (
        SupportedFeatureMask::DEPTH_BIAS_CLAMP,
        GpuFeatureFlags::DEPTH_BIAS_CLAMP,
    ),
    (
        SupportedFeatureMask::DEPTH_CLAMP,
        GpuFeatureFlags::DEPTH_CLAMP,
    ),
    (
        SupportedFeatureMask::DEPTH_BOUNDS,
        GpuFeatureFlags::DEPTH_BOUNDS,
    ),
    (SupportedFeatureMask::LOGIC_OP, GpuFeatureFlags::LOGIC_OP),
    (
        SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE,
        GpuFeatureFlags::SAMPLER_MIRROR_CLAMP_TO_EDGE,
    ),
    (
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_MULTISAMPLE,
        GpuFeatureFlags::STORAGE_IMAGE_MULTISAMPLE,
    ),
    (
        SupportedFeatureMask::FRAGMENT_STORES_AND_ATOMICS,
        GpuFeatureFlags::FRAGMENT_STORES_AND_ATOMICS,
    ),
    (
        SupportedFeatureMask::VERTEX_PIPELINE_STORES_AND_ATOMICS,
        GpuFeatureFlags::VERTEX_PIPELINE_STORES_AND_ATOMICS,
    ),
    (
        SupportedFeatureMask::MULTI_VIEWPORT,
        GpuFeatureFlags::MULTI_VIEWPORT,
    ),
    (
        SupportedFeatureMask::MULTI_DRAW_INDIRECT,
        GpuFeatureFlags::MULTI_DRAW_INDIRECT,
    ),
    (
        SupportedFeatureMask::DRAW_INDIRECT_COUNT,
        GpuFeatureFlags::DRAW_INDIRECT_COUNT,
    ),
    (
        SupportedFeatureMask::SHADER_RESOURCE_MIN_LOD,
        GpuFeatureFlags::SHADER_RESOURCE_MIN_LOD,
    ),
    (
        SupportedFeatureMask::SHADER_IMAGE_INT64_ATOMICS,
        GpuFeatureFlags::SHADER_IMAGE_INT64_ATOMICS,
    ),
    (
        SupportedFeatureMask::SHADER_DRAW_PARAMETERS,
        GpuFeatureFlags::SHADER_DRAW_PARAMETERS,
    ),
    (
        SupportedFeatureMask::GEOMETRY_SHADER,
        GpuFeatureFlags::GEOMETRY_SHADER,
    ),
    (
        SupportedFeatureMask::SAMPLE_RATE_SHADING,
        GpuFeatureFlags::SAMPLE_RATE_SHADING,
    ),
];

fn map_enabled_feature_flags(enabled: SupportedFeatureMask) -> GpuFeatureFlags {
    let mut flags = GpuFeatureFlags::empty();
    for &(req, out) in ENABLED_FEATURE_PAIRS {
        if enabled.contains(req) {
            flags.insert(out);
        }
    }
    if enabled.contains(SupportedFeatureMask::ACCELERATION_STRUCTURE)
        && (enabled.contains(SupportedFeatureMask::RAY_TRACING_PIPELINE)
            || enabled.contains(SupportedFeatureMask::RAY_QUERY))
    {
        flags.insert(GpuFeatureFlags::RAY_TRACING);
    }
    if enabled.contains(
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT
            | SupportedFeatureMask::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
    ) {
        flags.insert(GpuFeatureFlags::STORAGE_IMAGE_FORMATLESS);
    }
    flags
}

const SAMPLER_HEAP_REQUIRED_FEATURES: SupportedFeatureMask =
    SupportedFeatureMask::DESCRIPTOR_INDEXING
        .union(SupportedFeatureMask::RUNTIME_DESCRIPTOR_ARRAY)
        .union(SupportedFeatureMask::DESCRIPTOR_BINDING_PARTIALLY_BOUND)
        .union(SupportedFeatureMask::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT)
        .union(SupportedFeatureMask::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND)
        .union(SupportedFeatureMask::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING)
        .union(SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING)
        .union(SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);

const RESOURCE_HEAP_REQUIRED_FEATURES: SupportedFeatureMask =
    SupportedFeatureMask::DESCRIPTOR_INDEXING
        .union(SupportedFeatureMask::RUNTIME_DESCRIPTOR_ARRAY)
        .union(SupportedFeatureMask::DESCRIPTOR_BINDING_PARTIALLY_BOUND)
        .union(SupportedFeatureMask::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT)
        .union(SupportedFeatureMask::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING)
        .union(SupportedFeatureMask::DESCRIPTOR_BINDING_STORAGE_BUFFER_UPDATE_AFTER_BIND)
        .union(SupportedFeatureMask::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND)
        .union(SupportedFeatureMask::DESCRIPTOR_BINDING_STORAGE_IMAGE_UPDATE_AFTER_BIND)
        .union(SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING)
        .union(SupportedFeatureMask::SHADER_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING)
        .union(SupportedFeatureMask::SHADER_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING)
        .union(SupportedFeatureMask::SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING)
        .union(SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING)
        .union(SupportedFeatureMask::SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING)
        .union(SupportedFeatureMask::NULL_DESCRIPTOR);

pub fn assemble_feature_flags(
    inst_exts: InstanceExtensionSet,
    plan: &ResolvedDevicePlan,
    prop_flags: ExtendedPropertyFlags,
    limits: &DeviceLimits,
    sync_fd_export: bool,
    memory_heaps: &[MemoryHeapInfo],
    memory_types: &[MemoryTypeInfo],
) -> GpuFeatureFlags {
    let mut flags = map_enabled_feature_flags(plan.enabled_features);
    if plan
        .enabled_features
        .contains(SAMPLER_HEAP_REQUIRED_FEATURES)
        && limits.max_bound_descriptor_sets > SAMPLER_HEAP_DESCRIPTOR_SET
        && limits.max_descriptor_set_update_after_bind_samplers
            >= D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE
        && limits.max_per_stage_descriptor_update_after_bind_samplers
            >= D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE
    {
        flags.insert(GpuFeatureFlags::SAMPLER_HEAP_INDEXING);
    }
    if plan
        .enabled_features
        .contains(RESOURCE_HEAP_REQUIRED_FEATURES)
        && limits.max_bound_descriptor_sets > RESOURCE_HEAP_STORAGE_IMAGE_SET
        && limits.max_resource_heap_descriptors() > 0
    {
        flags.insert(GpuFeatureFlags::RESOURCE_HEAP_INDEXING);
    }
    let unified = !memory_heaps.is_empty()
        && memory_heaps.iter().all(|h| h.device_local)
        && memory_types.iter().any(|t| {
            t.properties
                .contains(MemoryPropertyFlags::DEVICE_LOCAL | MemoryPropertyFlags::HOST_VISIBLE)
        });
    if unified {
        flags.insert(GpuFeatureFlags::UNIFIED_MEMORY);
    }

    let dev_exts = plan.enabled_extensions;
    if plan
        .enabled_features
        .contains(SupportedFeatureMask::GRAPHICS_PIPELINE_LIBRARY)
        && prop_flags.contains(ExtendedPropertyFlags::GPL_FAST_LINKING)
    {
        flags.insert(GpuFeatureFlags::GPL_FAST_LINKING);
    }
    if dev_exts.contains(DeviceExtensionSet::MEMORY_BUDGET) {
        flags.insert(GpuFeatureFlags::MEMORY_BUDGET);
    }
    if dev_exts.contains(DeviceExtensionSet::EXTERNAL_SEMAPHORE_FD) && sync_fd_export {
        flags.insert(GpuFeatureFlags::SYNC_FD_EXPORT);
    }
    if dev_exts.contains(DeviceExtensionSet::EXTERNAL_MEMORY_HOST) {
        flags.insert(GpuFeatureFlags::EXTERNAL_MEMORY_HOST);
    }
    if dev_exts.contains(DeviceExtensionSet::SWAPCHAIN)
        && inst_exts.contains(InstanceExtensionSet::WAYLAND_SURFACE)
    {
        flags.insert(GpuFeatureFlags::PRESENT_WAYLAND);
    }
    if dev_exts.contains(DeviceExtensionSet::SWAPCHAIN)
        && inst_exts.contains(InstanceExtensionSet::HEADLESS_SURFACE)
    {
        flags.insert(GpuFeatureFlags::PRESENT_HEADLESS);
    }

    flags
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "feature_flags_tests.rs"]
mod tests;
