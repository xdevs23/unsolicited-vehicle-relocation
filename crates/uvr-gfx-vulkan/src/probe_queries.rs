// SPDX-License-Identifier: MIT

use ash::vk;
use bitflags::bitflags;
use uvr_gfx_core::ApiVersion;

use crate::ext_features::{
    PhysicalDeviceMaintenance9FeaturesKHR, PhysicalDeviceVertexAttributeRobustnessFeaturesEXT,
};
use crate::instance::VulkanInstance;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask, VK_API_1_2, VK_API_1_3};
pub use crate::probe_formats::{
    FormatSupport, probe_sync_fd_export, query_format_support, supports_a8_unorm_features,
};

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct ExtendedPropertyFlags: u8 {
        const GPL_FAST_LINKING = 1 << 0;
    }
}

pub struct ExtendedProperties {
    pub core: vk::PhysicalDeviceProperties,
    pub vk11: vk::PhysicalDeviceVulkan11Properties<'static>,
    pub vk12: vk::PhysicalDeviceVulkan12Properties<'static>,
    pub vk13: Option<vk::PhysicalDeviceVulkan13Properties<'static>>,
    pub flags: ExtendedPropertyFlags,
}

pub fn query_extended_properties(
    instance: &VulkanInstance,
    physical_device: vk::PhysicalDevice,
    exts: DeviceExtensionSet,
    effective_version: ApiVersion,
) -> ExtendedProperties {
    let has_v12 = effective_version >= VK_API_1_2;
    let has_v13 = effective_version >= VK_API_1_3;

    let mut vk11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut vk12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut vk13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();

    let core = {
        let mut props2 = vk::PhysicalDeviceProperties2::default();
        if has_v12 {
            props2 = props2.push_next(&mut vk11).push_next(&mut vk12);
        }
        if has_v13 {
            props2 = props2.push_next(&mut vk13);
        }
        if exts.contains(DeviceExtensionSet::GRAPHICS_PIPELINE_LIBRARY) {
            props2 = props2.push_next(&mut gpl);
        }

        // SAFETY: `physical_device` belongs to `instance`, every struct in the `pNext`
        // chain lives on the stack for the full duration of this call, and versioned or
        // extension structs are chained only when supported by the effective API version
        // and advertised device extensions.
        unsafe {
            instance
                .raw()
                .get_physical_device_properties2(physical_device, &mut props2);
        }
        props2.properties
    };

    let mut flags = ExtendedPropertyFlags::empty();
    if exts.contains(DeviceExtensionSet::GRAPHICS_PIPELINE_LIBRARY)
        && gpl.graphics_pipeline_library_fast_linking == vk::TRUE
    {
        flags.insert(ExtendedPropertyFlags::GPL_FAST_LINKING);
    }

    ExtendedProperties {
        core,
        vk11,
        vk12,
        vk13: has_v13.then_some(vk13),
        flags,
    }
}

#[derive(Default)]
struct RawQueriedFeatures {
    core: vk::PhysicalDeviceFeatures,
    vk11: vk::PhysicalDeviceVulkan11Features<'static>,
    vk12: vk::PhysicalDeviceVulkan12Features<'static>,
    vk13: vk::PhysicalDeviceVulkan13Features<'static>,
    gpl: vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT<'static>,
    shader_obj: vk::PhysicalDeviceShaderObjectFeaturesEXT<'static>,
    desc_buf: vk::PhysicalDeviceDescriptorBufferFeaturesEXT<'static>,
    eds3: vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static>,
    local_read: vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR<'static>,
    swapchain_m1: vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT<'static>,
    mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT<'static>,
    accel_struct: vk::PhysicalDeviceAccelerationStructureFeaturesKHR<'static>,
    rt_pipe: vk::PhysicalDeviceRayTracingPipelineFeaturesKHR<'static>,
    rt_query: vk::PhysicalDeviceRayQueryFeaturesKHR<'static>,
    maintenance5: vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>,
    robustness2: vk::PhysicalDeviceRobustness2FeaturesEXT<'static>,
    maintenance9: PhysicalDeviceMaintenance9FeaturesKHR,
    vertex_attr_robustness: PhysicalDeviceVertexAttributeRobustnessFeaturesEXT,
    shader_image_atomic_int64: vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT<'static>,
}

pub fn query_supported_features(
    instance: &VulkanInstance,
    physical_device: vk::PhysicalDevice,
    exts: DeviceExtensionSet,
    effective_version: ApiVersion,
) -> SupportedFeatureMask {
    let has_v12 = effective_version >= VK_API_1_2;
    let has_v13 = effective_version >= VK_API_1_3;

    let mut raw = RawQueriedFeatures::default();

    {
        let mut features2 = vk::PhysicalDeviceFeatures2::default();
        if has_v12 {
            features2 = features2.push_next(&mut raw.vk11).push_next(&mut raw.vk12);
        }
        if has_v13 {
            features2 = features2.push_next(&mut raw.vk13);
        }
        if exts.contains(DeviceExtensionSet::GRAPHICS_PIPELINE_LIBRARY) {
            features2 = features2.push_next(&mut raw.gpl);
        }
        if exts.contains(DeviceExtensionSet::SHADER_OBJECT) {
            features2 = features2.push_next(&mut raw.shader_obj);
        }
        if exts.contains(DeviceExtensionSet::DESCRIPTOR_BUFFER) {
            features2 = features2.push_next(&mut raw.desc_buf);
        }
        if exts.contains(DeviceExtensionSet::EXTENDED_DYNAMIC_STATE3) {
            features2 = features2.push_next(&mut raw.eds3);
        }
        if exts.contains(DeviceExtensionSet::DYNAMIC_RENDERING_LOCAL_READ) {
            features2 = features2.push_next(&mut raw.local_read);
        }
        if exts.contains(DeviceExtensionSet::MAINTENANCE5) {
            features2 = features2.push_next(&mut raw.maintenance5);
        }
        if exts.contains(DeviceExtensionSet::ROBUSTNESS2) {
            features2 = features2.push_next(&mut raw.robustness2);
        }
        if exts.contains(DeviceExtensionSet::MAINTENANCE9) {
            features2 = features2.push_next(&mut raw.maintenance9);
        }
        if exts.contains(DeviceExtensionSet::VERTEX_ATTRIBUTE_ROBUSTNESS) {
            features2 = features2.push_next(&mut raw.vertex_attr_robustness);
        }
        if exts.contains(DeviceExtensionSet::SHADER_IMAGE_ATOMIC_INT64) {
            features2 = features2.push_next(&mut raw.shader_image_atomic_int64);
        }
        if exts.contains(DeviceExtensionSet::SWAPCHAIN_MAINTENANCE1) {
            features2 = features2.push_next(&mut raw.swapchain_m1);
        }
        if exts.contains(DeviceExtensionSet::MESH_SHADER) {
            features2 = features2.push_next(&mut raw.mesh);
        }
        if exts.contains(DeviceExtensionSet::ACCELERATION_STRUCTURE) {
            features2 = features2.push_next(&mut raw.accel_struct);
            if exts.contains(DeviceExtensionSet::RAY_TRACING_PIPELINE) {
                features2 = features2.push_next(&mut raw.rt_pipe);
            }
            if exts.contains(DeviceExtensionSet::RAY_QUERY) {
                features2 = features2.push_next(&mut raw.rt_query);
            }
        }

        // SAFETY: `physical_device` belongs to `instance`, every feature struct outlives
        // `features2`, and versioned or extension structs are chained only when supported
        // by the effective API version and advertised device extensions.
        unsafe {
            instance
                .raw()
                .get_physical_device_features2(physical_device, &mut features2);
        }
        raw.core = features2.features;
    }

    collect_feature_mask(&raw, has_v12, has_v13)
}

fn collect_vk10_feature_mask(core: &vk::PhysicalDeviceFeatures) -> SupportedFeatureMask {
    use SupportedFeatureMask as F;
    let mut mask = F::empty();
    let entries = [
        (core.shader_int16, F::SHADER_INT16),
        (core.shader_float64, F::SHADER_FLOAT64),
        (core.shader_int64, F::SHADER_INT64),
        (core.fill_mode_non_solid, F::FILL_MODE_NON_SOLID),
        (core.dual_src_blend, F::DUAL_SRC_BLEND),
        (core.independent_blend, F::INDEPENDENT_BLEND),
        (core.depth_bias_clamp, F::DEPTH_BIAS_CLAMP),
        (core.depth_clamp, F::DEPTH_CLAMP),
        (core.depth_bounds, F::DEPTH_BOUNDS),
        (core.logic_op, F::LOGIC_OP),
        (core.sampler_anisotropy, F::SAMPLER_ANISOTROPY),
        (core.robust_buffer_access, F::ROBUST_BUFFER_ACCESS),
        (
            core.shader_image_gather_extended,
            F::SHADER_IMAGE_GATHER_EXTENDED,
        ),
        (
            core.shader_storage_image_read_without_format,
            F::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT,
        ),
        (
            core.shader_storage_image_write_without_format,
            F::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
        ),
        (
            core.shader_storage_image_multisample,
            F::SHADER_STORAGE_IMAGE_MULTISAMPLE,
        ),
        (
            core.fragment_stores_and_atomics,
            F::FRAGMENT_STORES_AND_ATOMICS,
        ),
        (
            core.vertex_pipeline_stores_and_atomics,
            F::VERTEX_PIPELINE_STORES_AND_ATOMICS,
        ),
        (
            core.shader_sampled_image_array_dynamic_indexing,
            F::SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING,
        ),
        (
            core.shader_storage_buffer_array_dynamic_indexing,
            F::SHADER_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING,
        ),
        (
            core.shader_storage_image_array_dynamic_indexing,
            F::SHADER_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING,
        ),
        (core.multi_viewport, F::MULTI_VIEWPORT),
        (core.multi_draw_indirect, F::MULTI_DRAW_INDIRECT),
        (
            core.draw_indirect_first_instance,
            F::DRAW_INDIRECT_FIRST_INSTANCE,
        ),
        (core.shader_resource_min_lod, F::SHADER_RESOURCE_MIN_LOD),
    ];
    for (enabled, flag) in entries {
        if enabled == vk::TRUE {
            mask.insert(flag);
        }
    }
    mask
}

fn collect_vk13_feature_mask(
    vk13: &vk::PhysicalDeviceVulkan13Features<'_>,
) -> SupportedFeatureMask {
    let mut mask = SupportedFeatureMask::empty();
    let entries = [
        (
            vk13.synchronization2 == vk::TRUE,
            SupportedFeatureMask::SYNCHRONIZATION2,
        ),
        (
            vk13.dynamic_rendering == vk::TRUE,
            SupportedFeatureMask::DYNAMIC_RENDERING,
        ),
        (
            vk13.shader_demote_to_helper_invocation == vk::TRUE,
            SupportedFeatureMask::SHADER_DEMOTE_TO_HELPER,
        ),
        (
            vk13.pipeline_creation_cache_control == vk::TRUE,
            SupportedFeatureMask::PIPELINE_CREATION_CACHE_CONTROL,
        ),
        (
            vk13.maintenance4 == vk::TRUE,
            SupportedFeatureMask::MAINTENANCE4,
        ),
        (
            vk13.subgroup_size_control == vk::TRUE,
            SupportedFeatureMask::SUBGROUP_SIZE_CONTROL,
        ),
        (
            vk13.compute_full_subgroups == vk::TRUE,
            SupportedFeatureMask::COMPUTE_FULL_SUBGROUPS,
        ),
        (
            vk13.robust_image_access == vk::TRUE,
            SupportedFeatureMask::ROBUST_IMAGE_ACCESS,
        ),
    ];
    for (condition, flag) in entries {
        if condition {
            mask.insert(flag);
        }
    }
    mask
}

fn collect_core_feature_mask(
    raw: &RawQueriedFeatures,
    has_v12: bool,
    has_v13: bool,
) -> SupportedFeatureMask {
    let mut mask = collect_vk10_feature_mask(&raw.core);
    if has_v12 {
        let vk12_entries = [
            (
                raw.vk12.timeline_semaphore == vk::TRUE,
                SupportedFeatureMask::TIMELINE_SEMAPHORE,
            ),
            (
                raw.vk12.buffer_device_address == vk::TRUE,
                SupportedFeatureMask::BUFFER_DEVICE_ADDRESS,
            ),
            (
                raw.vk12.descriptor_indexing == vk::TRUE,
                SupportedFeatureMask::DESCRIPTOR_INDEXING,
            ),
            (
                raw.vk12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE,
                SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
            ),
            (
                raw.vk12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE,
                SupportedFeatureMask::SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            ),
            (
                raw.vk12.shader_storage_image_array_non_uniform_indexing == vk::TRUE,
                SupportedFeatureMask::SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
            ),
            (
                raw.vk12.descriptor_binding_partially_bound == vk::TRUE,
                SupportedFeatureMask::DESCRIPTOR_BINDING_PARTIALLY_BOUND,
            ),
            (
                raw.vk12.descriptor_binding_variable_descriptor_count == vk::TRUE,
                SupportedFeatureMask::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT,
            ),
            (
                raw.vk12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE,
                SupportedFeatureMask::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND,
            ),
            (
                raw.vk12.descriptor_binding_storage_buffer_update_after_bind == vk::TRUE,
                SupportedFeatureMask::DESCRIPTOR_BINDING_STORAGE_BUFFER_UPDATE_AFTER_BIND,
            ),
            (
                raw.vk12.descriptor_binding_storage_image_update_after_bind == vk::TRUE,
                SupportedFeatureMask::DESCRIPTOR_BINDING_STORAGE_IMAGE_UPDATE_AFTER_BIND,
            ),
            (
                raw.vk12.descriptor_binding_update_unused_while_pending == vk::TRUE,
                SupportedFeatureMask::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING,
            ),
            (
                raw.vk12.runtime_descriptor_array == vk::TRUE,
                SupportedFeatureMask::RUNTIME_DESCRIPTOR_ARRAY,
            ),
            (
                raw.vk12.scalar_block_layout == vk::TRUE,
                SupportedFeatureMask::SCALAR_BLOCK_LAYOUT,
            ),
            (
                raw.vk12.shader_float16 == vk::TRUE,
                SupportedFeatureMask::SHADER_FLOAT16,
            ),
            (
                raw.vk12.sampler_mirror_clamp_to_edge == vk::TRUE,
                SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE,
            ),
            (
                raw.vk12.draw_indirect_count == vk::TRUE,
                SupportedFeatureMask::DRAW_INDIRECT_COUNT,
            ),
            (
                raw.vk11.storage_buffer16_bit_access == vk::TRUE,
                SupportedFeatureMask::STORAGE_BUFFER_16BIT_ACCESS,
            ),
        ];
        for (condition, flag) in vk12_entries {
            if condition {
                mask.insert(flag);
            }
        }
    }
    if has_v13 {
        mask.insert(collect_vk13_feature_mask(&raw.vk13));
    }
    mask
}

fn collect_extension_feature_mask(raw: &RawQueriedFeatures) -> SupportedFeatureMask {
    let mut mask = SupportedFeatureMask::empty();
    let entries = [
        (
            raw.gpl.graphics_pipeline_library == vk::TRUE,
            SupportedFeatureMask::GRAPHICS_PIPELINE_LIBRARY,
        ),
        (
            raw.shader_obj.shader_object == vk::TRUE,
            SupportedFeatureMask::SHADER_OBJECT,
        ),
        (
            raw.desc_buf.descriptor_buffer == vk::TRUE,
            SupportedFeatureMask::DESCRIPTOR_BUFFER,
        ),
        (
            raw.eds3.extended_dynamic_state3_polygon_mode == vk::TRUE
                || raw.eds3.extended_dynamic_state3_color_blend_enable == vk::TRUE
                || raw.eds3.extended_dynamic_state3_rasterization_samples == vk::TRUE,
            SupportedFeatureMask::EXTENDED_DYNAMIC_STATE3,
        ),
        (
            raw.local_read.dynamic_rendering_local_read == vk::TRUE,
            SupportedFeatureMask::DYNAMIC_RENDERING_LOCAL_READ,
        ),
        (
            raw.swapchain_m1.swapchain_maintenance1 == vk::TRUE,
            SupportedFeatureMask::SWAPCHAIN_MAINTENANCE1,
        ),
        (
            raw.mesh.mesh_shader == vk::TRUE,
            SupportedFeatureMask::MESH_SHADERS,
        ),
        (
            raw.mesh.task_shader == vk::TRUE,
            SupportedFeatureMask::TASK_SHADERS,
        ),
        (
            raw.accel_struct.acceleration_structure == vk::TRUE,
            SupportedFeatureMask::ACCELERATION_STRUCTURE,
        ),
        (
            raw.rt_pipe.ray_tracing_pipeline == vk::TRUE,
            SupportedFeatureMask::RAY_TRACING_PIPELINE,
        ),
        (
            raw.rt_query.ray_query == vk::TRUE,
            SupportedFeatureMask::RAY_QUERY,
        ),
        (
            raw.maintenance5.maintenance5 == vk::TRUE,
            SupportedFeatureMask::MAINTENANCE5,
        ),
        (
            raw.robustness2.robust_buffer_access2 == vk::TRUE,
            SupportedFeatureMask::ROBUST_BUFFER_ACCESS2,
        ),
        (
            raw.robustness2.robust_image_access2 == vk::TRUE,
            SupportedFeatureMask::ROBUST_IMAGE_ACCESS2,
        ),
        (
            raw.robustness2.null_descriptor == vk::TRUE,
            SupportedFeatureMask::NULL_DESCRIPTOR,
        ),
        (
            raw.maintenance9.maintenance9 == vk::TRUE,
            SupportedFeatureMask::MAINTENANCE9,
        ),
        (
            raw.vertex_attr_robustness.vertex_attribute_robustness == vk::TRUE,
            SupportedFeatureMask::VERTEX_ATTRIBUTE_ROBUSTNESS,
        ),
        (
            raw.shader_image_atomic_int64.shader_image_int64_atomics == vk::TRUE,
            SupportedFeatureMask::SHADER_IMAGE_INT64_ATOMICS,
        ),
    ];
    for (condition, flag) in entries {
        if condition {
            mask.insert(flag);
        }
    }
    mask
}

fn collect_feature_mask(
    raw: &RawQueriedFeatures,
    has_v12: bool,
    has_v13: bool,
) -> SupportedFeatureMask {
    collect_core_feature_mask(raw, has_v12, has_v13).union(collect_extension_feature_mask(raw))
}
