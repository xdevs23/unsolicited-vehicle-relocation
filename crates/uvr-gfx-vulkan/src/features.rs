// SPDX-License-Identifier: MIT

use std::ffi::CStr;

use ash::vk;
use uvr_gfx_core::ApiVersion;

use crate::ext_features::{
    VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME, VK_KHR_MAINTENANCE_9_EXTENSION_NAME,
};
use crate::instance::InstanceExtensionSet;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask, VK_API_1_3};

pub struct ResolvedDevicePlan {
    pub extension_names: Vec<&'static CStr>,
    pub enabled_extensions: DeviceExtensionSet,
    pub enabled_features: SupportedFeatureMask,
    pub core_features: vk::PhysicalDeviceFeatures,
    pub vk11: vk::PhysicalDeviceVulkan11Features<'static>,
    pub vk12: vk::PhysicalDeviceVulkan12Features<'static>,
    pub vk13: vk::PhysicalDeviceVulkan13Features<'static>,
    pub enable_v13: bool,
}

struct ExtensionBuilder {
    names: Vec<&'static CStr>,
    extensions: DeviceExtensionSet,
    features: SupportedFeatureMask,
}

impl ExtensionBuilder {
    fn new(features: SupportedFeatureMask) -> Self {
        Self {
            names: Vec::new(),
            extensions: DeviceExtensionSet::empty(),
            features,
        }
    }

    fn enable_ext(&mut self, flag: DeviceExtensionSet, name: &'static CStr) {
        if !self.extensions.contains(flag) {
            self.names.push(name);
            self.extensions.insert(flag);
        }
    }
}

struct EnabledCoreFeatures {
    core: vk::PhysicalDeviceFeatures,
    vk11: vk::PhysicalDeviceVulkan11Features<'static>,
    vk12: vk::PhysicalDeviceVulkan12Features<'static>,
    vk13: vk::PhysicalDeviceVulkan13Features<'static>,
    mask: SupportedFeatureMask,
}

fn select_core_feature_mask(sup: SupportedFeatureMask, enable_v13: bool) -> SupportedFeatureMask {
    let mut enabled = SupportedFeatureMask::empty();
    let unconditional = [
        SupportedFeatureMask::TIMELINE_SEMAPHORE,
        SupportedFeatureMask::BUFFER_DEVICE_ADDRESS,
        SupportedFeatureMask::DESCRIPTOR_INDEXING,
        SupportedFeatureMask::SCALAR_BLOCK_LAYOUT,
        SupportedFeatureMask::SHADER_FLOAT16,
        SupportedFeatureMask::SHADER_INT16,
        SupportedFeatureMask::STORAGE_BUFFER_16BIT_ACCESS,
        SupportedFeatureMask::SHADER_FLOAT64,
        SupportedFeatureMask::SHADER_INT64,
        SupportedFeatureMask::FILL_MODE_NON_SOLID,
        SupportedFeatureMask::DUAL_SRC_BLEND,
        SupportedFeatureMask::INDEPENDENT_BLEND,
        SupportedFeatureMask::DEPTH_BIAS_CLAMP,
        SupportedFeatureMask::DEPTH_CLAMP,
        SupportedFeatureMask::DEPTH_BOUNDS,
        SupportedFeatureMask::LOGIC_OP,
        SupportedFeatureMask::SAMPLER_ANISOTROPY,
        SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE,
        SupportedFeatureMask::ROBUST_BUFFER_ACCESS,
        SupportedFeatureMask::SHADER_IMAGE_GATHER_EXTENDED,
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT,
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_MULTISAMPLE,
        SupportedFeatureMask::FRAGMENT_STORES_AND_ATOMICS,
        SupportedFeatureMask::VERTEX_PIPELINE_STORES_AND_ATOMICS,
        SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING,
        SupportedFeatureMask::MULTI_VIEWPORT,
        SupportedFeatureMask::MULTI_DRAW_INDIRECT,
        SupportedFeatureMask::DRAW_INDIRECT_COUNT,
        SupportedFeatureMask::DRAW_INDIRECT_FIRST_INSTANCE,
    ];
    for flag in unconditional {
        if sup.contains(flag) {
            enabled.insert(flag);
        }
    }
    if sup.contains(SupportedFeatureMask::DESCRIPTOR_INDEXING) {
        let desc_idx_flags = [
            SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
            SupportedFeatureMask::SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            SupportedFeatureMask::SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
            SupportedFeatureMask::DESCRIPTOR_BINDING_PARTIALLY_BOUND,
            SupportedFeatureMask::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT,
            SupportedFeatureMask::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND,
            SupportedFeatureMask::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING,
            SupportedFeatureMask::RUNTIME_DESCRIPTOR_ARRAY,
        ];
        for flag in desc_idx_flags {
            if sup.contains(flag) {
                enabled.insert(flag);
            }
        }
    }
    if enable_v13 {
        let vk13_flags = [
            SupportedFeatureMask::SYNCHRONIZATION2,
            SupportedFeatureMask::DYNAMIC_RENDERING,
            SupportedFeatureMask::SHADER_DEMOTE_TO_HELPER,
            SupportedFeatureMask::PIPELINE_CREATION_CACHE_CONTROL,
            SupportedFeatureMask::MAINTENANCE4,
            SupportedFeatureMask::SUBGROUP_SIZE_CONTROL,
            SupportedFeatureMask::COMPUTE_FULL_SUBGROUPS,
            SupportedFeatureMask::ROBUST_IMAGE_ACCESS,
        ];
        for flag in vk13_flags {
            if sup.contains(flag) {
                enabled.insert(flag);
            }
        }
    }
    enabled
}

fn enable_core_features(sup: SupportedFeatureMask, enable_v13: bool) -> EnabledCoreFeatures {
    let enabled = select_core_feature_mask(sup, enable_v13);

    let core = vk::PhysicalDeviceFeatures::default()
        .shader_int16(enabled.contains(SupportedFeatureMask::SHADER_INT16))
        .shader_float64(enabled.contains(SupportedFeatureMask::SHADER_FLOAT64))
        .shader_int64(enabled.contains(SupportedFeatureMask::SHADER_INT64))
        .fill_mode_non_solid(enabled.contains(SupportedFeatureMask::FILL_MODE_NON_SOLID))
        .dual_src_blend(enabled.contains(SupportedFeatureMask::DUAL_SRC_BLEND))
        .independent_blend(enabled.contains(SupportedFeatureMask::INDEPENDENT_BLEND))
        .depth_bias_clamp(enabled.contains(SupportedFeatureMask::DEPTH_BIAS_CLAMP))
        .depth_clamp(enabled.contains(SupportedFeatureMask::DEPTH_CLAMP))
        .depth_bounds(enabled.contains(SupportedFeatureMask::DEPTH_BOUNDS))
        .logic_op(enabled.contains(SupportedFeatureMask::LOGIC_OP))
        .sampler_anisotropy(enabled.contains(SupportedFeatureMask::SAMPLER_ANISOTROPY))
        .robust_buffer_access(enabled.contains(SupportedFeatureMask::ROBUST_BUFFER_ACCESS))
        .shader_image_gather_extended(
            enabled.contains(SupportedFeatureMask::SHADER_IMAGE_GATHER_EXTENDED),
        )
        .shader_storage_image_read_without_format(
            enabled.contains(SupportedFeatureMask::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT),
        )
        .shader_storage_image_write_without_format(
            enabled.contains(SupportedFeatureMask::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT),
        )
        .shader_storage_image_multisample(
            enabled.contains(SupportedFeatureMask::SHADER_STORAGE_IMAGE_MULTISAMPLE),
        )
        .fragment_stores_and_atomics(
            enabled.contains(SupportedFeatureMask::FRAGMENT_STORES_AND_ATOMICS),
        )
        .vertex_pipeline_stores_and_atomics(
            enabled.contains(SupportedFeatureMask::VERTEX_PIPELINE_STORES_AND_ATOMICS),
        )
        .shader_sampled_image_array_dynamic_indexing(
            enabled.contains(SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING),
        )
        .multi_viewport(enabled.contains(SupportedFeatureMask::MULTI_VIEWPORT))
        .multi_draw_indirect(enabled.contains(SupportedFeatureMask::MULTI_DRAW_INDIRECT))
        .draw_indirect_first_instance(
            enabled.contains(SupportedFeatureMask::DRAW_INDIRECT_FIRST_INSTANCE),
        );

    let vk11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(
        enabled.contains(SupportedFeatureMask::STORAGE_BUFFER_16BIT_ACCESS),
    );

    let vk12 = vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(enabled.contains(SupportedFeatureMask::TIMELINE_SEMAPHORE))
        .buffer_device_address(enabled.contains(SupportedFeatureMask::BUFFER_DEVICE_ADDRESS))
        .descriptor_indexing(enabled.contains(SupportedFeatureMask::DESCRIPTOR_INDEXING))
        .shader_sampled_image_array_non_uniform_indexing(
            enabled.contains(SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
        )
        .shader_storage_buffer_array_non_uniform_indexing(
            enabled
                .contains(SupportedFeatureMask::SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING),
        )
        .shader_storage_image_array_non_uniform_indexing(
            enabled.contains(SupportedFeatureMask::SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
        )
        .descriptor_binding_partially_bound(
            enabled.contains(SupportedFeatureMask::DESCRIPTOR_BINDING_PARTIALLY_BOUND),
        )
        .descriptor_binding_variable_descriptor_count(
            enabled.contains(SupportedFeatureMask::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT),
        )
        .descriptor_binding_sampled_image_update_after_bind(
            enabled
                .contains(SupportedFeatureMask::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND),
        )
        .descriptor_binding_update_unused_while_pending(
            enabled.contains(SupportedFeatureMask::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING),
        )
        .runtime_descriptor_array(enabled.contains(SupportedFeatureMask::RUNTIME_DESCRIPTOR_ARRAY))
        .scalar_block_layout(enabled.contains(SupportedFeatureMask::SCALAR_BLOCK_LAYOUT))
        .shader_float16(enabled.contains(SupportedFeatureMask::SHADER_FLOAT16))
        .sampler_mirror_clamp_to_edge(
            enabled.contains(SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE),
        )
        .draw_indirect_count(enabled.contains(SupportedFeatureMask::DRAW_INDIRECT_COUNT));

    let vk13 = vk::PhysicalDeviceVulkan13Features::default()
        .synchronization2(enabled.contains(SupportedFeatureMask::SYNCHRONIZATION2))
        .dynamic_rendering(enabled.contains(SupportedFeatureMask::DYNAMIC_RENDERING))
        .shader_demote_to_helper_invocation(
            enabled.contains(SupportedFeatureMask::SHADER_DEMOTE_TO_HELPER),
        )
        .pipeline_creation_cache_control(
            enabled.contains(SupportedFeatureMask::PIPELINE_CREATION_CACHE_CONTROL),
        )
        .maintenance4(enabled.contains(SupportedFeatureMask::MAINTENANCE4))
        .subgroup_size_control(enabled.contains(SupportedFeatureMask::SUBGROUP_SIZE_CONTROL))
        .compute_full_subgroups(enabled.contains(SupportedFeatureMask::COMPUTE_FULL_SUBGROUPS))
        .robust_image_access(enabled.contains(SupportedFeatureMask::ROBUST_IMAGE_ACCESS));

    EnabledCoreFeatures {
        core,
        vk11,
        vk12,
        vk13,
        mask: enabled,
    }
}

fn enable_presentation_extensions(
    out: &mut ExtensionBuilder,
    inst_exts: InstanceExtensionSet,
    dev_exts: DeviceExtensionSet,
    sup: SupportedFeatureMask,
    enable_presentation: bool,
) {
    if enable_presentation
        && inst_exts.contains(InstanceExtensionSet::SURFACE)
        && dev_exts.contains(DeviceExtensionSet::SWAPCHAIN)
    {
        out.enable_ext(DeviceExtensionSet::SWAPCHAIN, ash::khr::swapchain::NAME);
    }
    if out.extensions.contains(DeviceExtensionSet::SWAPCHAIN)
        && inst_exts.contains(InstanceExtensionSet::SURFACE_MAINTENANCE1)
        && dev_exts.contains(DeviceExtensionSet::SWAPCHAIN_MAINTENANCE1)
        && sup.contains(SupportedFeatureMask::SWAPCHAIN_MAINTENANCE1)
    {
        out.enable_ext(
            DeviceExtensionSet::SWAPCHAIN_MAINTENANCE1,
            ash::ext::swapchain_maintenance1::NAME,
        );
        out.features
            .insert(SupportedFeatureMask::SWAPCHAIN_MAINTENANCE1);
    }
}

fn enable_pipeline_and_utility_extensions(
    out: &mut ExtensionBuilder,
    dev_exts: DeviceExtensionSet,
    sup: SupportedFeatureMask,
    enable_v13: bool,
) {
    let unconditional = [
        (
            DeviceExtensionSet::EXTERNAL_SEMAPHORE_FD,
            ash::khr::external_semaphore_fd::NAME,
        ),
        (
            DeviceExtensionSet::MEMORY_BUDGET,
            ash::ext::memory_budget::NAME,
        ),
        (
            DeviceExtensionSet::EXTERNAL_MEMORY_HOST,
            ash::ext::external_memory_host::NAME,
        ),
    ];
    for (flag, name) in unconditional {
        if dev_exts.contains(flag) {
            out.enable_ext(flag, name);
        }
    }

    if dev_exts.contains(
        DeviceExtensionSet::PIPELINE_LIBRARY | DeviceExtensionSet::GRAPHICS_PIPELINE_LIBRARY,
    ) && sup.contains(SupportedFeatureMask::GRAPHICS_PIPELINE_LIBRARY)
    {
        out.enable_ext(
            DeviceExtensionSet::PIPELINE_LIBRARY,
            ash::khr::pipeline_library::NAME,
        );
        out.enable_ext(
            DeviceExtensionSet::GRAPHICS_PIPELINE_LIBRARY,
            ash::ext::graphics_pipeline_library::NAME,
        );
        out.features
            .insert(SupportedFeatureMask::GRAPHICS_PIPELINE_LIBRARY);
    }
    let single_ext_features = [
        (
            DeviceExtensionSet::SHADER_OBJECT,
            SupportedFeatureMask::SHADER_OBJECT,
            SupportedFeatureMask::DYNAMIC_RENDERING,
            ash::ext::shader_object::NAME,
        ),
        (
            DeviceExtensionSet::DESCRIPTOR_BUFFER,
            SupportedFeatureMask::DESCRIPTOR_BUFFER,
            SupportedFeatureMask::BUFFER_DEVICE_ADDRESS
                | SupportedFeatureMask::DESCRIPTOR_INDEXING
                | SupportedFeatureMask::SYNCHRONIZATION2,
            ash::ext::descriptor_buffer::NAME,
        ),
        (
            DeviceExtensionSet::EXTENDED_DYNAMIC_STATE3,
            SupportedFeatureMask::EXTENDED_DYNAMIC_STATE3,
            SupportedFeatureMask::empty(),
            ash::ext::extended_dynamic_state3::NAME,
        ),
        (
            DeviceExtensionSet::DYNAMIC_RENDERING_LOCAL_READ,
            SupportedFeatureMask::DYNAMIC_RENDERING_LOCAL_READ,
            SupportedFeatureMask::DYNAMIC_RENDERING,
            ash::khr::dynamic_rendering_local_read::NAME,
        ),
    ];
    for (ext_flag, feat_flag, prereqs, name) in single_ext_features {
        if dev_exts.contains(ext_flag) && sup.contains(feat_flag) && out.features.contains(prereqs)
        {
            out.enable_ext(ext_flag, name);
            out.features.insert(feat_flag);
        }
    }
    if enable_v13
        && dev_exts.contains(DeviceExtensionSet::MAINTENANCE5)
        && sup.contains(SupportedFeatureMask::MAINTENANCE5)
    {
        out.enable_ext(
            DeviceExtensionSet::MAINTENANCE5,
            ash::khr::maintenance5::NAME,
        );
        out.features.insert(SupportedFeatureMask::MAINTENANCE5);
    }
    enable_robustness_extensions(out, dev_exts, sup);
    if !out
        .features
        .contains(SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE)
        && dev_exts.contains(DeviceExtensionSet::SAMPLER_MIRROR_CLAMP_TO_EDGE)
    {
        out.enable_ext(
            DeviceExtensionSet::SAMPLER_MIRROR_CLAMP_TO_EDGE,
            ash::khr::sampler_mirror_clamp_to_edge::NAME,
        );
        out.features
            .insert(SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE);
    }
}

fn enable_robustness_extensions(
    out: &mut ExtensionBuilder,
    dev_exts: DeviceExtensionSet,
    sup: SupportedFeatureMask,
) {
    let rob2_buf = sup.contains(SupportedFeatureMask::ROBUST_BUFFER_ACCESS2)
        && out
            .features
            .contains(SupportedFeatureMask::ROBUST_BUFFER_ACCESS);
    let rob2_img = sup.contains(SupportedFeatureMask::ROBUST_IMAGE_ACCESS2);
    let rob2_null = sup.contains(SupportedFeatureMask::NULL_DESCRIPTOR);
    if dev_exts.contains(DeviceExtensionSet::ROBUSTNESS2) && (rob2_buf || rob2_img || rob2_null) {
        out.enable_ext(DeviceExtensionSet::ROBUSTNESS2, ash::ext::robustness2::NAME);
        if rob2_buf {
            out.features
                .insert(SupportedFeatureMask::ROBUST_BUFFER_ACCESS2);
        }
        if rob2_img {
            out.features
                .insert(SupportedFeatureMask::ROBUST_IMAGE_ACCESS2);
        }
        if rob2_null {
            out.features.insert(SupportedFeatureMask::NULL_DESCRIPTOR);
        }
    }
    let vertex_input_exts = [
        (
            DeviceExtensionSet::MAINTENANCE9,
            SupportedFeatureMask::MAINTENANCE9,
            VK_KHR_MAINTENANCE_9_EXTENSION_NAME,
        ),
        (
            DeviceExtensionSet::VERTEX_ATTRIBUTE_ROBUSTNESS,
            SupportedFeatureMask::VERTEX_ATTRIBUTE_ROBUSTNESS,
            VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME,
        ),
    ];
    for (ext_flag, feat_flag, name) in vertex_input_exts {
        if dev_exts.contains(ext_flag) && sup.contains(feat_flag) {
            out.enable_ext(ext_flag, name);
            out.features.insert(feat_flag);
        }
    }
}

fn enable_mesh_and_ray_tracing_extensions(
    out: &mut ExtensionBuilder,
    dev_exts: DeviceExtensionSet,
    sup: SupportedFeatureMask,
) {
    if dev_exts.contains(DeviceExtensionSet::MESH_SHADER)
        && sup.contains(SupportedFeatureMask::MESH_SHADERS)
    {
        out.enable_ext(DeviceExtensionSet::MESH_SHADER, ash::ext::mesh_shader::NAME);
        out.features.insert(SupportedFeatureMask::MESH_SHADERS);
        if sup.contains(SupportedFeatureMask::TASK_SHADERS) {
            out.features.insert(SupportedFeatureMask::TASK_SHADERS);
        }
    }

    let rt_pipe_ready = dev_exts
        .contains(DeviceExtensionSet::RAY_TRACING_PIPELINE | DeviceExtensionSet::PIPELINE_LIBRARY)
        && sup.contains(SupportedFeatureMask::RAY_TRACING_PIPELINE);
    let rt_query_ready = dev_exts.contains(DeviceExtensionSet::RAY_QUERY)
        && sup.contains(SupportedFeatureMask::RAY_QUERY);
    if dev_exts.contains(
        DeviceExtensionSet::ACCELERATION_STRUCTURE | DeviceExtensionSet::DEFERRED_HOST_OPERATIONS,
    ) && sup.contains(SupportedFeatureMask::ACCELERATION_STRUCTURE)
        && out.features.contains(
            SupportedFeatureMask::BUFFER_DEVICE_ADDRESS | SupportedFeatureMask::DESCRIPTOR_INDEXING,
        )
        && (rt_pipe_ready || rt_query_ready)
    {
        out.enable_ext(
            DeviceExtensionSet::DEFERRED_HOST_OPERATIONS,
            ash::khr::deferred_host_operations::NAME,
        );
        out.enable_ext(
            DeviceExtensionSet::ACCELERATION_STRUCTURE,
            ash::khr::acceleration_structure::NAME,
        );
        out.features
            .insert(SupportedFeatureMask::ACCELERATION_STRUCTURE);
        if rt_pipe_ready {
            out.enable_ext(
                DeviceExtensionSet::PIPELINE_LIBRARY,
                ash::khr::pipeline_library::NAME,
            );
            out.enable_ext(
                DeviceExtensionSet::RAY_TRACING_PIPELINE,
                ash::khr::ray_tracing_pipeline::NAME,
            );
            out.features
                .insert(SupportedFeatureMask::RAY_TRACING_PIPELINE);
        }
        if rt_query_ready {
            out.enable_ext(DeviceExtensionSet::RAY_QUERY, ash::khr::ray_query::NAME);
            out.features.insert(SupportedFeatureMask::RAY_QUERY);
        }
    }
}

#[must_use]
pub fn resolve_device_plan(
    inst_exts: InstanceExtensionSet,
    dev_exts: DeviceExtensionSet,
    sup: SupportedFeatureMask,
    effective_version: ApiVersion,
    enable_presentation: bool,
) -> ResolvedDevicePlan {
    let enable_v13 = effective_version >= VK_API_1_3;
    let core = enable_core_features(sup, enable_v13);
    let mut builder = ExtensionBuilder::new(core.mask);

    enable_presentation_extensions(&mut builder, inst_exts, dev_exts, sup, enable_presentation);
    enable_pipeline_and_utility_extensions(&mut builder, dev_exts, sup, enable_v13);
    enable_mesh_and_ray_tracing_extensions(&mut builder, dev_exts, sup);

    ResolvedDevicePlan {
        extension_names: builder.names,
        enabled_extensions: builder.extensions,
        enabled_features: builder.features,
        core_features: core.core,
        vk11: core.vk11,
        vk12: core.vk12,
        vk13: core.vk13,
        enable_v13,
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "features_tests.rs"]
mod tests;
