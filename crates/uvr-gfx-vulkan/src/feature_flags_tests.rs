// SPDX-License-Identifier: MIT

use uvr_gfx_core::GpuFeatureFlags;

use crate::feature_flags::map_enabled_feature_flags;
use crate::features::resolve_device_plan;
use crate::instance::InstanceExtensionSet;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask, VK_API_1_3};

#[test]
fn enables_shader_image_int64_atomics_only_with_extension_feature_and_shader_int64() {
    let with_all = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::SHADER_IMAGE_ATOMIC_INT64,
        SupportedFeatureMask::SHADER_INT64 | SupportedFeatureMask::SHADER_IMAGE_INT64_ATOMICS,
        VK_API_1_3,
        false,
    );
    assert!(
        with_all
            .enabled_extensions
            .contains(DeviceExtensionSet::SHADER_IMAGE_ATOMIC_INT64)
    );
    assert!(
        with_all
            .enabled_features
            .contains(SupportedFeatureMask::SHADER_IMAGE_INT64_ATOMICS)
    );
    assert!(
        map_enabled_feature_flags(with_all.enabled_features)
            .contains(GpuFeatureFlags::SHADER_IMAGE_INT64_ATOMICS)
    );

    let no_int64 = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::SHADER_IMAGE_ATOMIC_INT64,
        SupportedFeatureMask::SHADER_IMAGE_INT64_ATOMICS,
        VK_API_1_3,
        false,
    );
    assert!(
        !no_int64
            .enabled_extensions
            .contains(DeviceExtensionSet::SHADER_IMAGE_ATOMIC_INT64)
    );
    assert!(
        !map_enabled_feature_flags(no_int64.enabled_features)
            .contains(GpuFeatureFlags::SHADER_IMAGE_INT64_ATOMICS)
    );
}
