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
