// SPDX-License-Identifier: MIT

use std::ffi::c_char;

use ash::vk;
use uvr_gfx_core::{GfxOperation, QueueRole};

use crate::error::VulkanError;
use crate::ext_features::{
    PhysicalDeviceMaintenance9FeaturesKHR, PhysicalDeviceVertexAttributeRobustnessFeaturesEXT,
};
use crate::instance::VulkanInstance;
use crate::mapping::SupportedFeatureMask;
use crate::probe::{ProbedDevice, QueueSelection};

fn query_eds3_features(
    instance: &VulkanInstance,
    physical_device: vk::PhysicalDevice,
) -> vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static> {
    let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut eds3);
    // SAFETY: `physical_device` belongs to `instance`, `eds3` outlives `features2`, and
    // callers invoke this only when `VK_EXT_extended_dynamic_state3` is supported.
    unsafe {
        instance
            .raw()
            .get_physical_device_features2(physical_device, &mut features2);
    }
    eds3.p_next = std::ptr::null_mut();
    eds3
}

fn build_queue_create_infos(
    selection: QueueSelection,
    priority: &[f32; 1],
) -> Vec<vk::DeviceQueueCreateInfo<'_>> {
    let graphics_family = selection.family_for_role(QueueRole::Graphics);
    let transfer_family = selection.family_for_role(QueueRole::Transfer);

    let mut queue_infos = Vec::with_capacity(2);
    queue_infos.push(
        vk::DeviceQueueCreateInfo::default()
            .queue_family_index(graphics_family)
            .queue_priorities(priority),
    );
    if transfer_family != graphics_family {
        queue_infos.push(
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(transfer_family)
                .queue_priorities(priority),
        );
    }
    queue_infos
}

struct ExtensionFeatureChain {
    gpl: vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT<'static>,
    shader_obj: vk::PhysicalDeviceShaderObjectFeaturesEXT<'static>,
    desc_buf: vk::PhysicalDeviceDescriptorBufferFeaturesEXT<'static>,
    eds3: vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static>,
    local_read: vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR<'static>,
    unused_attachments: vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT<'static>,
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

impl ExtensionFeatureChain {
    fn build(
        instance: &VulkanInstance,
        physical_device: vk::PhysicalDevice,
        ef: SupportedFeatureMask,
    ) -> Self {
        let eds3 = if ef.contains(SupportedFeatureMask::EXTENDED_DYNAMIC_STATE3) {
            query_eds3_features(instance, physical_device)
        } else {
            vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
        };
        Self {
            gpl: vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
                .graphics_pipeline_library(
                    ef.contains(SupportedFeatureMask::GRAPHICS_PIPELINE_LIBRARY),
                ),
            shader_obj: vk::PhysicalDeviceShaderObjectFeaturesEXT::default()
                .shader_object(ef.contains(SupportedFeatureMask::SHADER_OBJECT)),
            desc_buf: vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default()
                .descriptor_buffer(ef.contains(SupportedFeatureMask::DESCRIPTOR_BUFFER)),
            eds3,
            local_read: vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default()
                .dynamic_rendering_local_read(
                    ef.contains(SupportedFeatureMask::DYNAMIC_RENDERING_LOCAL_READ),
                ),
            unused_attachments:
                vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
                    .dynamic_rendering_unused_attachments(
                        ef.contains(SupportedFeatureMask::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS),
                    ),
            swapchain_m1: vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default()
                .swapchain_maintenance1(ef.contains(SupportedFeatureMask::SWAPCHAIN_MAINTENANCE1)),
            mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
                .mesh_shader(ef.contains(SupportedFeatureMask::MESH_SHADERS))
                .task_shader(ef.contains(SupportedFeatureMask::TASK_SHADERS)),
            accel_struct: vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(ef.contains(SupportedFeatureMask::ACCELERATION_STRUCTURE)),
            rt_pipe: vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default()
                .ray_tracing_pipeline(ef.contains(SupportedFeatureMask::RAY_TRACING_PIPELINE)),
            rt_query: vk::PhysicalDeviceRayQueryFeaturesKHR::default()
                .ray_query(ef.contains(SupportedFeatureMask::RAY_QUERY)),
            maintenance5: vk::PhysicalDeviceMaintenance5FeaturesKHR::default()
                .maintenance5(ef.contains(SupportedFeatureMask::MAINTENANCE5)),
            robustness2: vk::PhysicalDeviceRobustness2FeaturesEXT::default()
                .robust_buffer_access2(ef.contains(SupportedFeatureMask::ROBUST_BUFFER_ACCESS2))
                .robust_image_access2(ef.contains(SupportedFeatureMask::ROBUST_IMAGE_ACCESS2))
                .null_descriptor(ef.contains(SupportedFeatureMask::NULL_DESCRIPTOR)),
            maintenance9: PhysicalDeviceMaintenance9FeaturesKHR::default()
                .maintenance9(ef.contains(SupportedFeatureMask::MAINTENANCE9)),
            vertex_attr_robustness: PhysicalDeviceVertexAttributeRobustnessFeaturesEXT::default()
                .vertex_attribute_robustness(
                    ef.contains(SupportedFeatureMask::VERTEX_ATTRIBUTE_ROBUSTNESS),
                ),
            shader_image_atomic_int64:
                vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
                    .shader_image_int64_atomics(
                        ef.contains(SupportedFeatureMask::SHADER_IMAGE_INT64_ATOMICS),
                    ),
        }
    }

    fn attach<'a>(
        &'a mut self,
        mut features2: vk::PhysicalDeviceFeatures2<'a>,
        ef: SupportedFeatureMask,
    ) -> vk::PhysicalDeviceFeatures2<'a> {
        if ef.contains(SupportedFeatureMask::GRAPHICS_PIPELINE_LIBRARY) {
            features2 = features2.push_next(&mut self.gpl);
        }
        if ef.contains(SupportedFeatureMask::SHADER_OBJECT) {
            features2 = features2.push_next(&mut self.shader_obj);
        }
        if ef.contains(SupportedFeatureMask::DESCRIPTOR_BUFFER) {
            features2 = features2.push_next(&mut self.desc_buf);
        }
        if ef.contains(SupportedFeatureMask::EXTENDED_DYNAMIC_STATE3) {
            features2 = features2.push_next(&mut self.eds3);
        }
        if ef.contains(SupportedFeatureMask::DYNAMIC_RENDERING_LOCAL_READ) {
            features2 = features2.push_next(&mut self.local_read);
        }
        if ef.contains(SupportedFeatureMask::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS) {
            features2 = features2.push_next(&mut self.unused_attachments);
        }
        if ef.contains(SupportedFeatureMask::SWAPCHAIN_MAINTENANCE1) {
            features2 = features2.push_next(&mut self.swapchain_m1);
        }
        if ef.contains(SupportedFeatureMask::MESH_SHADERS) {
            features2 = features2.push_next(&mut self.mesh);
        }
        if ef.contains(SupportedFeatureMask::ACCELERATION_STRUCTURE) {
            features2 = features2.push_next(&mut self.accel_struct);
        }
        if ef.contains(SupportedFeatureMask::RAY_TRACING_PIPELINE) {
            features2 = features2.push_next(&mut self.rt_pipe);
        }
        if ef.contains(SupportedFeatureMask::RAY_QUERY) {
            features2 = features2.push_next(&mut self.rt_query);
        }
        if ef.contains(SupportedFeatureMask::MAINTENANCE5) {
            features2 = features2.push_next(&mut self.maintenance5);
        }
        if ef.intersects(
            SupportedFeatureMask::ROBUST_BUFFER_ACCESS2
                | SupportedFeatureMask::ROBUST_IMAGE_ACCESS2
                | SupportedFeatureMask::NULL_DESCRIPTOR,
        ) {
            features2 = features2.push_next(&mut self.robustness2);
        }
        if ef.contains(SupportedFeatureMask::MAINTENANCE9) {
            features2 = features2.push_next(&mut self.maintenance9);
        }
        if ef.contains(SupportedFeatureMask::VERTEX_ATTRIBUTE_ROBUSTNESS) {
            features2 = features2.push_next(&mut self.vertex_attr_robustness);
        }
        if ef.contains(SupportedFeatureMask::SHADER_IMAGE_INT64_ATOMICS) {
            features2 = features2.push_next(&mut self.shader_image_atomic_int64);
        }
        features2
    }
}

pub fn create_logical_device(
    instance: &VulkanInstance,
    probed: &ProbedDevice,
) -> Result<ash::Device, VulkanError> {
    let plan = &probed.plan;
    let priority = [1.0f32];
    let queue_infos = build_queue_create_infos(probed.queue_selection, &priority);

    let ext_ptrs: Vec<*const c_char> = plan
        .extension_names
        .iter()
        .map(|name| name.as_ptr())
        .collect();

    let mut vk11 = plan.vk11;
    let mut vk12 = plan.vk12;
    let mut vk13 = plan.vk13;
    let mut ext_chain =
        ExtensionFeatureChain::build(instance, probed.physical_device, plan.enabled_features);

    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .features(plan.core_features)
        .push_next(&mut vk11)
        .push_next(&mut vk12);
    if plan.enable_v13 {
        features2 = features2.push_next(&mut vk13);
    }
    features2 = ext_chain.attach(features2, plan.enabled_features);

    let create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&ext_ptrs)
        .push_next(&mut features2);

    // SAFETY: `probed.physical_device` belongs to `instance`, every feature struct and
    // extension name pointer outlives `create_device`, and every requested extension and
    // feature was intersected against the physical device's live capabilities.
    unsafe {
        instance
            .raw()
            .create_device(probed.physical_device, &create_info, None)
    }
    .map_err(|err| VulkanError::driver(GfxOperation::CreateDevice, err))
}
