// SPDX-License-Identifier: MIT

use uvr_gfx_core::{Alignment, DeviceLimits, GpuFeatureFlags};

use crate::ext_features::{
    VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME, VK_KHR_MAINTENANCE_9_EXTENSION_NAME,
};
use crate::feature_flags::assemble_feature_flags;
use crate::features::{ResolvedDevicePlan, resolve_device_plan};
use crate::instance::InstanceExtensionSet;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask, VK_API_1_2, VK_API_1_3};
use crate::probe_queries::ExtendedPropertyFlags;

fn default_test_limits() -> DeviceLimits {
    let Ok(align_64) = Alignment::new(64) else {
        panic!("64 is power of two");
    };
    DeviceLimits {
        buffer_image_granularity: align_64,
        non_coherent_atom_size: align_64,
        min_memory_map_alignment: align_64,
        min_uniform_buffer_offset_alignment: align_64,
        min_storage_buffer_offset_alignment: align_64,
        min_texel_buffer_offset_alignment: align_64,
        optimal_buffer_copy_offset_alignment: align_64,
        optimal_buffer_copy_row_pitch_alignment: align_64,
        max_memory_allocation_count: 1024,
        max_memory_allocation_size: 1 << 30,
        max_buffer_size: Some(1 << 30),
        max_compute_shared_memory_size: 32_768,
        max_uniform_buffer_range: 65_536,
        max_storage_buffer_range: 134_217_728,
        max_bound_descriptor_sets: 8,
        max_push_constants_size: 256,
        max_descriptor_set_update_after_bind_samplers: 2048,
        max_per_stage_descriptor_update_after_bind_samplers: 2048,
        max_descriptor_set_update_after_bind_storage_buffers: 1_000_000,
        max_per_stage_descriptor_update_after_bind_storage_buffers: 1_000_000,
        max_descriptor_set_update_after_bind_sampled_images: 1_000_000,
        max_per_stage_descriptor_update_after_bind_sampled_images: 1_000_000,
        max_descriptor_set_update_after_bind_storage_images: 1_000_000,
        max_per_stage_descriptor_update_after_bind_storage_images: 1_000_000,
        max_per_stage_update_after_bind_resources: 4_000_000,
        max_update_after_bind_descriptors_in_all_pools: 4_000_000,
        max_viewports: 16,
        max_framebuffer_width: 16_384,
        max_framebuffer_height: 16_384,
        timestamp_period_ns_bits: 1.0f32.to_bits(),
    }
}

fn assemble_flags(plan: &ResolvedDevicePlan) -> GpuFeatureFlags {
    let limits = default_test_limits();
    assemble_feature_flags(
        InstanceExtensionSet::empty(),
        plan,
        ExtendedPropertyFlags::empty(),
        &limits,
        false,
        &[],
        &[],
    )
}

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

#[test]
fn enables_maintenance9_and_vertex_attribute_robustness_only_when_ext_and_feature_supported() {
    let both = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::MAINTENANCE9 | DeviceExtensionSet::VERTEX_ATTRIBUTE_ROBUSTNESS,
        SupportedFeatureMask::MAINTENANCE9 | SupportedFeatureMask::VERTEX_ATTRIBUTE_ROBUSTNESS,
        VK_API_1_2,
        false,
    );
    assert!(
        both.enabled_extensions
            .contains(DeviceExtensionSet::MAINTENANCE9)
    );
    assert!(
        both.enabled_features
            .contains(SupportedFeatureMask::MAINTENANCE9)
    );
    assert!(
        both.extension_names
            .contains(&VK_KHR_MAINTENANCE_9_EXTENSION_NAME)
    );
    assert!(
        both.enabled_extensions
            .contains(DeviceExtensionSet::VERTEX_ATTRIBUTE_ROBUSTNESS)
    );
    assert!(
        both.enabled_features
            .contains(SupportedFeatureMask::VERTEX_ATTRIBUTE_ROBUSTNESS)
    );
    assert!(
        both.extension_names
            .contains(&VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME)
    );

    let ext_without_feat = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::MAINTENANCE9 | DeviceExtensionSet::VERTEX_ATTRIBUTE_ROBUSTNESS,
        SupportedFeatureMask::empty(),
        VK_API_1_3,
        false,
    );
    assert!(
        !ext_without_feat
            .enabled_extensions
            .contains(DeviceExtensionSet::MAINTENANCE9)
    );
    assert!(
        !ext_without_feat
            .enabled_features
            .contains(SupportedFeatureMask::MAINTENANCE9)
    );
    assert!(
        !ext_without_feat
            .enabled_extensions
            .contains(DeviceExtensionSet::VERTEX_ATTRIBUTE_ROBUSTNESS)
    );
    assert!(
        !ext_without_feat
            .enabled_features
            .contains(SupportedFeatureMask::VERTEX_ATTRIBUTE_ROBUSTNESS)
    );

    let feat_without_ext = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::empty(),
        SupportedFeatureMask::MAINTENANCE9 | SupportedFeatureMask::VERTEX_ATTRIBUTE_ROBUSTNESS,
        VK_API_1_3,
        false,
    );
    assert!(
        !feat_without_ext
            .enabled_extensions
            .contains(DeviceExtensionSet::MAINTENANCE9)
    );
    assert!(
        !feat_without_ext
            .enabled_features
            .contains(SupportedFeatureMask::MAINTENANCE9)
    );
    assert!(
        !feat_without_ext
            .enabled_extensions
            .contains(DeviceExtensionSet::VERTEX_ATTRIBUTE_ROBUSTNESS)
    );
    assert!(
        !feat_without_ext
            .enabled_features
            .contains(SupportedFeatureMask::VERTEX_ATTRIBUTE_ROBUSTNESS)
    );
}

#[test]
fn enables_null_descriptor_with_robustness2_only_when_ext_and_feature_supported() {
    let null_only = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::ROBUSTNESS2,
        SupportedFeatureMask::NULL_DESCRIPTOR,
        VK_API_1_2,
        false,
    );
    assert!(
        null_only
            .enabled_extensions
            .contains(DeviceExtensionSet::ROBUSTNESS2)
    );
    assert!(
        null_only
            .extension_names
            .contains(&ash::ext::robustness2::NAME)
    );
    assert!(
        null_only
            .enabled_features
            .contains(SupportedFeatureMask::NULL_DESCRIPTOR)
    );
    assert!(
        !null_only
            .enabled_features
            .contains(SupportedFeatureMask::ROBUST_BUFFER_ACCESS2)
    );
    assert!(
        !null_only
            .enabled_features
            .contains(SupportedFeatureMask::ROBUST_IMAGE_ACCESS2)
    );

    let ext_without_feat = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::ROBUSTNESS2,
        SupportedFeatureMask::empty(),
        VK_API_1_3,
        false,
    );
    assert!(
        !ext_without_feat
            .enabled_extensions
            .contains(DeviceExtensionSet::ROBUSTNESS2)
    );
    assert!(
        !ext_without_feat
            .enabled_features
            .contains(SupportedFeatureMask::NULL_DESCRIPTOR)
    );

    let feat_without_ext = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::empty(),
        SupportedFeatureMask::NULL_DESCRIPTOR,
        VK_API_1_3,
        false,
    );
    assert!(
        !feat_without_ext
            .enabled_extensions
            .contains(DeviceExtensionSet::ROBUSTNESS2)
    );
    assert!(
        !feat_without_ext
            .enabled_features
            .contains(SupportedFeatureMask::NULL_DESCRIPTOR)
    );
}

fn resolve_core(sup: SupportedFeatureMask) -> ResolvedDevicePlan {
    resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::empty(),
        sup,
        VK_API_1_2,
        false,
    )
}

#[test]
fn exposes_storage_image_formatless_only_when_both_read_and_write_are_supported() {
    let both = resolve_core(
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT
            | SupportedFeatureMask::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
    );
    assert_eq!(
        both.core_features.shader_storage_image_read_without_format,
        ash::vk::TRUE
    );
    assert_eq!(
        both.core_features.shader_storage_image_write_without_format,
        ash::vk::TRUE
    );
    assert!(assemble_flags(&both).contains(GpuFeatureFlags::STORAGE_IMAGE_FORMATLESS));

    for partial_mask in [
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT,
        SupportedFeatureMask::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
    ] {
        let partial = resolve_core(partial_mask);
        assert!(!assemble_flags(&partial).contains(GpuFeatureFlags::STORAGE_IMAGE_FORMATLESS));
    }
}

#[test]
fn exposes_storage_image_multisample_and_min_lod_only_when_supported() {
    let mask = SupportedFeatureMask::SHADER_STORAGE_IMAGE_MULTISAMPLE
        | SupportedFeatureMask::SHADER_RESOURCE_MIN_LOD;
    let want =
        GpuFeatureFlags::STORAGE_IMAGE_MULTISAMPLE | GpuFeatureFlags::SHADER_RESOURCE_MIN_LOD;
    let supported = resolve_core(mask);
    assert_eq!(
        supported.core_features.shader_storage_image_multisample,
        ash::vk::TRUE
    );
    assert_eq!(
        supported.core_features.shader_resource_min_lod,
        ash::vk::TRUE
    );
    assert!(assemble_flags(&supported).contains(want));

    let unsupported = resolve_core(SupportedFeatureMask::empty());
    assert_eq!(
        unsupported.core_features.shader_storage_image_multisample,
        ash::vk::FALSE
    );
    assert_eq!(
        unsupported.core_features.shader_resource_min_lod,
        ash::vk::FALSE
    );
    assert!(!assemble_flags(&unsupported).intersects(want));
}

#[test]
fn enables_fragment_and_vertex_pipeline_stores_and_atomics_when_supported() {
    let store_mask = SupportedFeatureMask::FRAGMENT_STORES_AND_ATOMICS
        | SupportedFeatureMask::VERTEX_PIPELINE_STORES_AND_ATOMICS;
    let store_gpu_flags = GpuFeatureFlags::FRAGMENT_STORES_AND_ATOMICS
        | GpuFeatureFlags::VERTEX_PIPELINE_STORES_AND_ATOMICS;
    let supported = resolve_core(store_mask);
    assert!(supported.enabled_features.contains(store_mask));
    assert_eq!(
        supported.core_features.fragment_stores_and_atomics,
        ash::vk::TRUE
    );
    assert_eq!(
        supported.core_features.vertex_pipeline_stores_and_atomics,
        ash::vk::TRUE
    );
    assert!(assemble_flags(&supported).contains(store_gpu_flags));

    let unsupported = resolve_core(SupportedFeatureMask::empty());
    assert!(!unsupported.enabled_features.intersects(store_mask));
    assert_eq!(
        unsupported.core_features.fragment_stores_and_atomics,
        ash::vk::FALSE
    );
    assert_eq!(
        unsupported.core_features.vertex_pipeline_stores_and_atomics,
        ash::vk::FALSE
    );
    assert!(!assemble_flags(&unsupported).intersects(store_gpu_flags));
}
