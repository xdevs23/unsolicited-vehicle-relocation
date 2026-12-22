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

#[test]
fn enables_and_reports_shader_draw_parameters_sample_rate_shading_and_geometry_shader() {
    let all = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::empty(),
        SupportedFeatureMask::SHADER_DRAW_PARAMETERS
            | SupportedFeatureMask::GEOMETRY_SHADER
            | SupportedFeatureMask::SAMPLE_RATE_SHADING,
        VK_API_1_3,
        false,
    );
    assert_eq!(all.vk11.shader_draw_parameters, ash::vk::TRUE);
    assert_eq!(all.core_features.geometry_shader, ash::vk::TRUE);
    assert_eq!(all.core_features.sample_rate_shading, ash::vk::TRUE);
    assert!(
        all.enabled_features
            .contains(SupportedFeatureMask::SHADER_DRAW_PARAMETERS)
    );
    assert!(
        all.enabled_features
            .contains(SupportedFeatureMask::GEOMETRY_SHADER)
    );
    assert!(
        all.enabled_features
            .contains(SupportedFeatureMask::SAMPLE_RATE_SHADING)
    );
    let flags = map_enabled_feature_flags(all.enabled_features);
    assert!(flags.contains(GpuFeatureFlags::SHADER_DRAW_PARAMETERS));
    assert!(flags.contains(GpuFeatureFlags::GEOMETRY_SHADER));
    assert!(flags.contains(GpuFeatureFlags::SAMPLE_RATE_SHADING));

    let none = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::empty(),
        SupportedFeatureMask::empty(),
        VK_API_1_3,
        false,
    );
    assert_eq!(none.vk11.shader_draw_parameters, ash::vk::FALSE);
    assert_eq!(none.core_features.geometry_shader, ash::vk::FALSE);
    assert_eq!(none.core_features.sample_rate_shading, ash::vk::FALSE);
    let empty_flags = map_enabled_feature_flags(none.enabled_features);
    assert!(!empty_flags.contains(GpuFeatureFlags::SHADER_DRAW_PARAMETERS));
    assert!(!empty_flags.contains(GpuFeatureFlags::GEOMETRY_SHADER));
    assert!(!empty_flags.contains(GpuFeatureFlags::SAMPLE_RATE_SHADING));
}

#[test]
fn enables_and_reports_dynamic_rendering_unused_attachments_when_supported() {
    let with_all = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
        SupportedFeatureMask::DYNAMIC_RENDERING
            | SupportedFeatureMask::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
        VK_API_1_3,
        false,
    );
    assert!(
        with_all
            .enabled_extensions
            .contains(DeviceExtensionSet::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS)
    );
    assert!(
        with_all
            .enabled_features
            .contains(SupportedFeatureMask::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS)
    );
    assert!(
        map_enabled_feature_flags(with_all.enabled_features)
            .contains(GpuFeatureFlags::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS)
    );

    let no_dyn = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
        SupportedFeatureMask::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
        VK_API_1_3,
        false,
    );
    assert!(
        !no_dyn
            .enabled_extensions
            .contains(DeviceExtensionSet::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS)
    );
    assert!(
        !map_enabled_feature_flags(no_dyn.enabled_features)
            .contains(GpuFeatureFlags::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS)
    );
}
