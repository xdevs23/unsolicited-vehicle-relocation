// SPDX-License-Identifier: MIT

use std::ffi::CStr;

use ash::vk;
use uvr_gfx_core::ApiVersion;

use crate::ext_features::{
    VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME, VK_KHR_MAINTENANCE_9_EXTENSION_NAME,
};
use crate::features_core::enable_core_features;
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

impl ResolvedDevicePlan {
    #[must_use]
    pub(crate) const fn supports_pipeline_cache_control(&self) -> bool {
        self.enable_v13 && self.vk13.pipeline_creation_cache_control == vk::TRUE
    }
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

const SINGLE_EXT_FEATURES: &[(
    DeviceExtensionSet,
    SupportedFeatureMask,
    SupportedFeatureMask,
    &CStr,
)] = &[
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
            .union(SupportedFeatureMask::DESCRIPTOR_INDEXING)
            .union(SupportedFeatureMask::SYNCHRONIZATION2),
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
    (
        DeviceExtensionSet::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
        SupportedFeatureMask::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
        SupportedFeatureMask::DYNAMIC_RENDERING,
        ash::ext::dynamic_rendering_unused_attachments::NAME,
    ),
    (
        DeviceExtensionSet::SHADER_IMAGE_ATOMIC_INT64,
        SupportedFeatureMask::SHADER_IMAGE_INT64_ATOMICS,
        SupportedFeatureMask::SHADER_INT64,
        ash::ext::shader_image_atomic_int64::NAME,
    ),
];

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
    for &(ext_flag, feat_flag, prereqs, name) in SINGLE_EXT_FEATURES {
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
    if dev_exts.contains(DeviceExtensionSet::DEPTH_RANGE_UNRESTRICTED) {
        out.enable_ext(
            DeviceExtensionSet::DEPTH_RANGE_UNRESTRICTED,
            ash::ext::depth_range_unrestricted::NAME,
        );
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
