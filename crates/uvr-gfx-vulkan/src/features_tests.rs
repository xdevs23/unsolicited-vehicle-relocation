// SPDX-License-Identifier: MIT

use crate::features::resolve_device_plan;
use crate::instance::InstanceExtensionSet;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask, VK_API_1_2, VK_API_1_3};

#[test]
fn enables_maintenance5_only_when_supported_on_vulkan_1_3() {
    let plan_v13 = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::MAINTENANCE5,
        SupportedFeatureMask::MAINTENANCE5,
        VK_API_1_3,
        false,
    );
    assert!(
        plan_v13
            .enabled_extensions
            .contains(DeviceExtensionSet::MAINTENANCE5)
    );
    assert!(
        plan_v13
            .enabled_features
            .contains(SupportedFeatureMask::MAINTENANCE5)
    );
    assert!(
        plan_v13
            .extension_names
            .contains(&ash::khr::maintenance5::NAME)
    );

    let plan_v12 = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::MAINTENANCE5,
        SupportedFeatureMask::MAINTENANCE5,
        VK_API_1_2,
        false,
    );
    assert!(
        !plan_v12
            .enabled_extensions
            .contains(DeviceExtensionSet::MAINTENANCE5)
    );
    assert!(
        !plan_v12
            .enabled_features
            .contains(SupportedFeatureMask::MAINTENANCE5)
    );

    let plan_no_feat = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::MAINTENANCE5,
        SupportedFeatureMask::empty(),
        VK_API_1_3,
        false,
    );
    assert!(
        !plan_no_feat
            .enabled_extensions
            .contains(DeviceExtensionSet::MAINTENANCE5)
    );
    assert!(
        !plan_no_feat
            .enabled_features
            .contains(SupportedFeatureMask::MAINTENANCE5)
    );
}

#[test]
fn enables_mirror_clamp_extension_only_when_core_feature_absent() {
    let ext_only = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::SAMPLER_MIRROR_CLAMP_TO_EDGE,
        SupportedFeatureMask::empty(),
        VK_API_1_2,
        false,
    );
    assert!(
        ext_only
            .enabled_features
            .contains(SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE)
    );
    assert!(
        ext_only
            .extension_names
            .contains(&ash::khr::sampler_mirror_clamp_to_edge::NAME)
    );

    let core_and_ext = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::SAMPLER_MIRROR_CLAMP_TO_EDGE,
        SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE,
        VK_API_1_2,
        false,
    );
    assert!(
        core_and_ext
            .enabled_features
            .contains(SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE)
    );
    assert!(
        !core_and_ext
            .extension_names
            .contains(&ash::khr::sampler_mirror_clamp_to_edge::NAME)
    );
}

#[test]
fn enables_robustness_and_image_gather_extended_when_supported() {
    let full = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::ROBUSTNESS2,
        SupportedFeatureMask::ROBUST_BUFFER_ACCESS
            | SupportedFeatureMask::SHADER_IMAGE_GATHER_EXTENDED
            | SupportedFeatureMask::ROBUST_IMAGE_ACCESS
            | SupportedFeatureMask::ROBUST_BUFFER_ACCESS2
            | SupportedFeatureMask::ROBUST_IMAGE_ACCESS2,
        VK_API_1_3,
        false,
    );
    assert_eq!(full.core_features.robust_buffer_access, ash::vk::TRUE);
    assert_eq!(
        full.core_features.shader_image_gather_extended,
        ash::vk::TRUE
    );
    assert_eq!(full.vk13.robust_image_access, ash::vk::TRUE);
    assert!(
        full.enabled_extensions
            .contains(DeviceExtensionSet::ROBUSTNESS2)
    );
    assert!(full.extension_names.contains(&ash::ext::robustness2::NAME));
    assert!(
        full.enabled_features
            .contains(SupportedFeatureMask::ROBUST_BUFFER_ACCESS2)
    );
    assert!(
        full.enabled_features
            .contains(SupportedFeatureMask::ROBUST_IMAGE_ACCESS2)
    );

    let no_core_rob_buf = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::ROBUSTNESS2,
        SupportedFeatureMask::ROBUST_BUFFER_ACCESS2 | SupportedFeatureMask::ROBUST_IMAGE_ACCESS,
        VK_API_1_2,
        false,
    );
    assert_eq!(no_core_rob_buf.vk13.robust_image_access, ash::vk::FALSE);
    assert!(
        !no_core_rob_buf
            .enabled_extensions
            .contains(DeviceExtensionSet::ROBUSTNESS2)
    );
    assert!(
        !no_core_rob_buf
            .enabled_features
            .contains(SupportedFeatureMask::ROBUST_BUFFER_ACCESS2)
    );

    let img2_only = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::ROBUSTNESS2,
        SupportedFeatureMask::ROBUST_IMAGE_ACCESS2,
        VK_API_1_2,
        false,
    );
    assert!(
        img2_only
            .enabled_extensions
            .contains(DeviceExtensionSet::ROBUSTNESS2)
    );
    assert!(
        !img2_only
            .enabled_features
            .contains(SupportedFeatureMask::ROBUST_BUFFER_ACCESS2)
    );
    assert!(
        img2_only
            .enabled_features
            .contains(SupportedFeatureMask::ROBUST_IMAGE_ACCESS2)
    );
}
