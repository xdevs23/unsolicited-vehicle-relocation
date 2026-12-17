// SPDX-License-Identifier: MIT

use ash::vk;
use bitflags::bitflags;

use crate::instance::VulkanInstance;
use crate::mapping::DeviceExtensionSet;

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
