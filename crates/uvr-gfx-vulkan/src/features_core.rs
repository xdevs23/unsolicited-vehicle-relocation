// SPDX-License-Identifier: MIT

use ash::vk;

use crate::mapping::SupportedFeatureMask;

pub(crate) struct EnabledCoreFeatures {
    pub(crate) core: vk::PhysicalDeviceFeatures,
    pub(crate) vk11: vk::PhysicalDeviceVulkan11Features<'static>,
    pub(crate) vk12: vk::PhysicalDeviceVulkan12Features<'static>,
    pub(crate) vk13: vk::PhysicalDeviceVulkan13Features<'static>,
    pub(crate) mask: SupportedFeatureMask,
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
        SupportedFeatureMask::SHADER_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING,
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING,
        SupportedFeatureMask::MULTI_VIEWPORT,
        SupportedFeatureMask::MULTI_DRAW_INDIRECT,
        SupportedFeatureMask::DRAW_INDIRECT_COUNT,
        SupportedFeatureMask::DRAW_INDIRECT_FIRST_INSTANCE,
        SupportedFeatureMask::SHADER_RESOURCE_MIN_LOD,
        SupportedFeatureMask::SHADER_DRAW_PARAMETERS,
        SupportedFeatureMask::GEOMETRY_SHADER,
        SupportedFeatureMask::SAMPLE_RATE_SHADING,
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
            SupportedFeatureMask::DESCRIPTOR_BINDING_STORAGE_BUFFER_UPDATE_AFTER_BIND,
            SupportedFeatureMask::DESCRIPTOR_BINDING_STORAGE_IMAGE_UPDATE_AFTER_BIND,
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

pub(crate) fn enable_core_features(
    sup: SupportedFeatureMask,
    enable_v13: bool,
) -> EnabledCoreFeatures {
    use SupportedFeatureMask as F;
    let enabled = select_core_feature_mask(sup, enable_v13);

    let core = vk::PhysicalDeviceFeatures::default()
        .shader_int16(enabled.contains(F::SHADER_INT16))
        .shader_float64(enabled.contains(F::SHADER_FLOAT64))
        .shader_int64(enabled.contains(F::SHADER_INT64))
        .fill_mode_non_solid(enabled.contains(F::FILL_MODE_NON_SOLID))
        .dual_src_blend(enabled.contains(F::DUAL_SRC_BLEND))
        .independent_blend(enabled.contains(F::INDEPENDENT_BLEND))
        .depth_bias_clamp(enabled.contains(F::DEPTH_BIAS_CLAMP))
        .depth_clamp(enabled.contains(F::DEPTH_CLAMP))
        .depth_bounds(enabled.contains(F::DEPTH_BOUNDS))
        .logic_op(enabled.contains(F::LOGIC_OP))
        .sampler_anisotropy(enabled.contains(F::SAMPLER_ANISOTROPY))
        .robust_buffer_access(enabled.contains(F::ROBUST_BUFFER_ACCESS))
        .shader_image_gather_extended(enabled.contains(F::SHADER_IMAGE_GATHER_EXTENDED))
        .shader_storage_image_read_without_format(
            enabled.contains(F::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT),
        )
        .shader_storage_image_write_without_format(
            enabled.contains(F::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT),
        )
        .shader_storage_image_multisample(enabled.contains(F::SHADER_STORAGE_IMAGE_MULTISAMPLE))
        .fragment_stores_and_atomics(enabled.contains(F::FRAGMENT_STORES_AND_ATOMICS))
        .vertex_pipeline_stores_and_atomics(enabled.contains(F::VERTEX_PIPELINE_STORES_AND_ATOMICS))
        .shader_sampled_image_array_dynamic_indexing(
            enabled.contains(F::SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING),
        )
        .shader_storage_buffer_array_dynamic_indexing(
            enabled.contains(F::SHADER_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING),
        )
        .shader_storage_image_array_dynamic_indexing(
            enabled.contains(F::SHADER_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING),
        )
        .multi_viewport(enabled.contains(F::MULTI_VIEWPORT))
        .multi_draw_indirect(enabled.contains(F::MULTI_DRAW_INDIRECT))
        .draw_indirect_first_instance(enabled.contains(F::DRAW_INDIRECT_FIRST_INSTANCE))
        .shader_resource_min_lod(enabled.contains(F::SHADER_RESOURCE_MIN_LOD))
        .geometry_shader(enabled.contains(F::GEOMETRY_SHADER))
        .sample_rate_shading(enabled.contains(F::SAMPLE_RATE_SHADING));

    let vk11 = vk::PhysicalDeviceVulkan11Features::default()
        .storage_buffer16_bit_access(enabled.contains(F::STORAGE_BUFFER_16BIT_ACCESS))
        .shader_draw_parameters(enabled.contains(F::SHADER_DRAW_PARAMETERS));

    let vk12 = vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(enabled.contains(F::TIMELINE_SEMAPHORE))
        .buffer_device_address(enabled.contains(F::BUFFER_DEVICE_ADDRESS))
        .descriptor_indexing(enabled.contains(F::DESCRIPTOR_INDEXING))
        .shader_sampled_image_array_non_uniform_indexing(
            enabled.contains(F::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
        )
        .shader_storage_buffer_array_non_uniform_indexing(
            enabled.contains(F::SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING),
        )
        .shader_storage_image_array_non_uniform_indexing(
            enabled.contains(F::SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
        )
        .descriptor_binding_partially_bound(enabled.contains(F::DESCRIPTOR_BINDING_PARTIALLY_BOUND))
        .descriptor_binding_variable_descriptor_count(
            enabled.contains(F::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT),
        )
        .descriptor_binding_sampled_image_update_after_bind(
            enabled.contains(F::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND),
        )
        .descriptor_binding_storage_buffer_update_after_bind(
            enabled.contains(F::DESCRIPTOR_BINDING_STORAGE_BUFFER_UPDATE_AFTER_BIND),
        )
        .descriptor_binding_storage_image_update_after_bind(
            enabled.contains(F::DESCRIPTOR_BINDING_STORAGE_IMAGE_UPDATE_AFTER_BIND),
        )
        .descriptor_binding_update_unused_while_pending(
            enabled.contains(F::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING),
        )
        .runtime_descriptor_array(enabled.contains(F::RUNTIME_DESCRIPTOR_ARRAY))
        .scalar_block_layout(enabled.contains(F::SCALAR_BLOCK_LAYOUT))
        .shader_float16(enabled.contains(F::SHADER_FLOAT16))
        .sampler_mirror_clamp_to_edge(enabled.contains(F::SAMPLER_MIRROR_CLAMP_TO_EDGE))
        .draw_indirect_count(enabled.contains(F::DRAW_INDIRECT_COUNT));

    let vk13 = vk::PhysicalDeviceVulkan13Features::default()
        .synchronization2(enabled.contains(F::SYNCHRONIZATION2))
        .dynamic_rendering(enabled.contains(F::DYNAMIC_RENDERING))
        .shader_demote_to_helper_invocation(enabled.contains(F::SHADER_DEMOTE_TO_HELPER))
        .pipeline_creation_cache_control(enabled.contains(F::PIPELINE_CREATION_CACHE_CONTROL))
        .maintenance4(enabled.contains(F::MAINTENANCE4))
        .subgroup_size_control(enabled.contains(F::SUBGROUP_SIZE_CONTROL))
        .compute_full_subgroups(enabled.contains(F::COMPUTE_FULL_SUBGROUPS))
        .robust_image_access(enabled.contains(F::ROBUST_IMAGE_ACCESS));

    EnabledCoreFeatures {
        core,
        vk11,
        vk12,
        vk13,
        mask: enabled,
    }
}
