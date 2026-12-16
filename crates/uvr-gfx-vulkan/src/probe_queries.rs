// SPDX-License-Identifier: MIT

use ash::vk;
use bitflags::bitflags;
use uvr_gfx_core::ApiVersion;

use crate::instance::VulkanInstance;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask, VK_API_1_2, VK_API_1_3};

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
}

pub fn query_supported_features(
    instance: &VulkanInstance,
    physical_device: vk::PhysicalDevice,
    exts: DeviceExtensionSet,
    effective_version: ApiVersion,
) -> SupportedFeatureMask {
    let has_v12 = effective_version >= VK_API_1_2;
    let has_v13 = effective_version >= VK_API_1_3;

    let mut raw = RawQueriedFeatures {
        core: vk::PhysicalDeviceFeatures::default(),
        vk11: vk::PhysicalDeviceVulkan11Features::default(),
        vk12: vk::PhysicalDeviceVulkan12Features::default(),
        vk13: vk::PhysicalDeviceVulkan13Features::default(),
        gpl: vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default(),
        shader_obj: vk::PhysicalDeviceShaderObjectFeaturesEXT::default(),
        desc_buf: vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default(),
        eds3: vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default(),
        local_read: vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default(),
        swapchain_m1: vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default(),
        mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT::default(),
        accel_struct: vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default(),
        rt_pipe: vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default(),
        rt_query: vk::PhysicalDeviceRayQueryFeaturesKHR::default(),
        maintenance5: vk::PhysicalDeviceMaintenance5FeaturesKHR::default(),
    };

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
    let mut mask = SupportedFeatureMask::empty();
    let entries = [
        (
            core.shader_int16 == vk::TRUE,
            SupportedFeatureMask::SHADER_INT16,
        ),
        (
            core.shader_float64 == vk::TRUE,
            SupportedFeatureMask::SHADER_FLOAT64,
        ),
        (
            core.shader_int64 == vk::TRUE,
            SupportedFeatureMask::SHADER_INT64,
        ),
        (
            core.fill_mode_non_solid == vk::TRUE,
            SupportedFeatureMask::FILL_MODE_NON_SOLID,
        ),
        (
            core.dual_src_blend == vk::TRUE,
            SupportedFeatureMask::DUAL_SRC_BLEND,
        ),
        (
            core.independent_blend == vk::TRUE,
            SupportedFeatureMask::INDEPENDENT_BLEND,
        ),
        (
            core.depth_bias_clamp == vk::TRUE,
            SupportedFeatureMask::DEPTH_BIAS_CLAMP,
        ),
        (
            core.depth_clamp == vk::TRUE,
            SupportedFeatureMask::DEPTH_CLAMP,
        ),
        (
            core.depth_bounds == vk::TRUE,
            SupportedFeatureMask::DEPTH_BOUNDS,
        ),
        (core.logic_op == vk::TRUE, SupportedFeatureMask::LOGIC_OP),
        (
            core.sampler_anisotropy == vk::TRUE,
            SupportedFeatureMask::SAMPLER_ANISOTROPY,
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
    let entries = [
        (
            has_v12 && raw.vk12.timeline_semaphore == vk::TRUE,
            SupportedFeatureMask::TIMELINE_SEMAPHORE,
        ),
        (
            has_v12 && raw.vk12.buffer_device_address == vk::TRUE,
            SupportedFeatureMask::BUFFER_DEVICE_ADDRESS,
        ),
        (
            has_v12 && raw.vk12.descriptor_indexing == vk::TRUE,
            SupportedFeatureMask::DESCRIPTOR_INDEXING,
        ),
        (
            has_v12 && raw.vk12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE,
            SupportedFeatureMask::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            has_v12 && raw.vk12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE,
            SupportedFeatureMask::SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            has_v12 && raw.vk12.shader_storage_image_array_non_uniform_indexing == vk::TRUE,
            SupportedFeatureMask::SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            has_v12 && raw.vk12.descriptor_binding_partially_bound == vk::TRUE,
            SupportedFeatureMask::DESCRIPTOR_BINDING_PARTIALLY_BOUND,
        ),
        (
            has_v12 && raw.vk12.descriptor_binding_variable_descriptor_count == vk::TRUE,
            SupportedFeatureMask::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT,
        ),
        (
            has_v12 && raw.vk12.runtime_descriptor_array == vk::TRUE,
            SupportedFeatureMask::RUNTIME_DESCRIPTOR_ARRAY,
        ),
        (
            has_v12 && raw.vk12.scalar_block_layout == vk::TRUE,
            SupportedFeatureMask::SCALAR_BLOCK_LAYOUT,
        ),
        (
            has_v12 && raw.vk12.shader_float16 == vk::TRUE,
            SupportedFeatureMask::SHADER_FLOAT16,
        ),
        (
            has_v12 && raw.vk12.sampler_mirror_clamp_to_edge == vk::TRUE,
            SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE,
        ),
        (
            has_v12 && raw.vk11.storage_buffer16_bit_access == vk::TRUE,
            SupportedFeatureMask::STORAGE_BUFFER_16BIT_ACCESS,
        ),
        (
            has_v13 && raw.vk13.synchronization2 == vk::TRUE,
            SupportedFeatureMask::SYNCHRONIZATION2,
        ),
        (
            has_v13 && raw.vk13.dynamic_rendering == vk::TRUE,
            SupportedFeatureMask::DYNAMIC_RENDERING,
        ),
        (
            has_v13 && raw.vk13.shader_demote_to_helper_invocation == vk::TRUE,
            SupportedFeatureMask::SHADER_DEMOTE_TO_HELPER,
        ),
        (
            has_v13 && raw.vk13.pipeline_creation_cache_control == vk::TRUE,
            SupportedFeatureMask::PIPELINE_CREATION_CACHE_CONTROL,
        ),
        (
            has_v13 && raw.vk13.maintenance4 == vk::TRUE,
            SupportedFeatureMask::MAINTENANCE4,
        ),
        (
            has_v13 && raw.vk13.subgroup_size_control == vk::TRUE,
            SupportedFeatureMask::SUBGROUP_SIZE_CONTROL,
        ),
        (
            has_v13 && raw.vk13.compute_full_subgroups == vk::TRUE,
            SupportedFeatureMask::COMPUTE_FULL_SUBGROUPS,
        ),
    ];
    for (condition, flag) in entries {
        if condition {
            mask.insert(flag);
        }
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

pub fn probe_sync_fd_export(
    instance: &VulkanInstance,
    physical_device: vk::PhysicalDevice,
    exts: DeviceExtensionSet,
) -> bool {
    if !exts.contains(DeviceExtensionSet::EXTERNAL_SEMAPHORE_FD) {
        return false;
    }
    let mut sem_type =
        vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::BINARY);
    let info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
        .push_next(&mut sem_type);
    let mut props = vk::ExternalSemaphoreProperties::default();

    // SAFETY: `physical_device` belongs to `instance`, `sem_type` outlives `info`, and
    // Vulkan 1.1+ guarantees `get_physical_device_external_semaphore_properties`.
    unsafe {
        instance
            .raw()
            .get_physical_device_external_semaphore_properties(physical_device, &info, &mut props);
    }

    props
        .external_semaphore_features
        .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
}

#[must_use]
pub fn supports_a8_unorm_features(features: vk::FormatFeatureFlags) -> bool {
    features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT)
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct FormatSupport: u8 {
        const D16_UNORM_S8_UINT = 1 << 0;
        const D24_UNORM_S8_UINT = 1 << 1;
        const D32_SFLOAT_S8_UINT = 1 << 2;
        const A8_UNORM = 1 << 3;
    }
}

#[must_use]
pub fn query_format_support(
    instance: &VulkanInstance,
    physical_device: vk::PhysicalDevice,
    maintenance5_enabled: bool,
) -> FormatSupport {
    let query_optimal = |format: vk::Format| {
        // SAFETY: `physical_device` belongs to `instance`; querying format properties has no extra preconditions.
        let props = unsafe {
            instance
                .raw()
                .get_physical_device_format_properties(physical_device, format)
        };
        props.optimal_tiling_features
    };
    let mut support = FormatSupport::empty();
    let depth_pairs = [
        (
            vk::Format::D16_UNORM_S8_UINT,
            FormatSupport::D16_UNORM_S8_UINT,
        ),
        (
            vk::Format::D24_UNORM_S8_UINT,
            FormatSupport::D24_UNORM_S8_UINT,
        ),
        (
            vk::Format::D32_SFLOAT_S8_UINT,
            FormatSupport::D32_SFLOAT_S8_UINT,
        ),
    ];
    for (format, flag) in depth_pairs {
        if query_optimal(format).contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
            support.insert(flag);
        }
    }
    if maintenance5_enabled && supports_a8_unorm_features(query_optimal(vk::Format::A8_UNORM_KHR)) {
        support.insert(FormatSupport::A8_UNORM);
    }
    support
}
