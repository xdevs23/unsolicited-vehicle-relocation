// SPDX-License-Identifier: MIT

use std::ffi::c_char;

use ash::vk;
use uvr_gfx_core::{GfxOperation, QueueRole};

use crate::error::VulkanError;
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

    let ef = plan.enabled_features;
    let enable_gpl = ef.contains(SupportedFeatureMask::GRAPHICS_PIPELINE_LIBRARY);
    let enable_shader_object = ef.contains(SupportedFeatureMask::SHADER_OBJECT);
    let enable_descriptor_buffer = ef.contains(SupportedFeatureMask::DESCRIPTOR_BUFFER);
    let enable_eds3 = ef.contains(SupportedFeatureMask::EXTENDED_DYNAMIC_STATE3);
    let enable_local_read = ef.contains(SupportedFeatureMask::DYNAMIC_RENDERING_LOCAL_READ);
    let enable_swapchain_m1 = ef.contains(SupportedFeatureMask::SWAPCHAIN_MAINTENANCE1);
    let enable_mesh = ef.contains(SupportedFeatureMask::MESH_SHADERS);
    let enable_task = ef.contains(SupportedFeatureMask::TASK_SHADERS);
    let enable_accel = ef.contains(SupportedFeatureMask::ACCELERATION_STRUCTURE);
    let enable_rt_pipe = ef.contains(SupportedFeatureMask::RAY_TRACING_PIPELINE);
    let enable_rt_query = ef.contains(SupportedFeatureMask::RAY_QUERY);
    let enable_maintenance5 = ef.contains(SupportedFeatureMask::MAINTENANCE5);

    let mut vk11 = plan.vk11;
    let mut vk12 = plan.vk12;
    let mut vk13 = plan.vk13;
    let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
        .graphics_pipeline_library(enable_gpl);
    let mut shader_obj =
        vk::PhysicalDeviceShaderObjectFeaturesEXT::default().shader_object(enable_shader_object);
    let mut desc_buf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default()
        .descriptor_buffer(enable_descriptor_buffer);
    let mut eds3 = if enable_eds3 {
        query_eds3_features(instance, probed.physical_device)
    } else {
        vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
    };
    let mut local_read = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default()
        .dynamic_rendering_local_read(enable_local_read);
    let mut swapchain_m1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default()
        .swapchain_maintenance1(enable_swapchain_m1);
    let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
        .mesh_shader(enable_mesh)
        .task_shader(enable_task);
    let mut accel_struct = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
        .acceleration_structure(enable_accel);
    let mut rt_pipe = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default()
        .ray_tracing_pipeline(enable_rt_pipe);
    let mut rt_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(enable_rt_query);
    let mut maintenance5 =
        vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(enable_maintenance5);

    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .features(plan.core_features)
        .push_next(&mut vk11)
        .push_next(&mut vk12);
    if plan.enable_v13 {
        features2 = features2.push_next(&mut vk13);
    }
    if enable_gpl {
        features2 = features2.push_next(&mut gpl);
    }
    if enable_shader_object {
        features2 = features2.push_next(&mut shader_obj);
    }
    if enable_descriptor_buffer {
        features2 = features2.push_next(&mut desc_buf);
    }
    if enable_eds3 {
        features2 = features2.push_next(&mut eds3);
    }
    if enable_local_read {
        features2 = features2.push_next(&mut local_read);
    }
    if enable_swapchain_m1 {
        features2 = features2.push_next(&mut swapchain_m1);
    }
    if enable_mesh {
        features2 = features2.push_next(&mut mesh);
    }
    if enable_accel {
        features2 = features2.push_next(&mut accel_struct);
    }
    if enable_rt_pipe {
        features2 = features2.push_next(&mut rt_pipe);
    }
    if enable_rt_query {
        features2 = features2.push_next(&mut rt_query);
    }
    if enable_maintenance5 {
        features2 = features2.push_next(&mut maintenance5);
    }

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
