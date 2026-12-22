// SPDX-License-Identifier: MIT

use uvr_gfx_core::{Alignment, BufferUsageFlags, DeviceLimits, GfxError, GpuFeatureFlags};

use crate::command_indirect::{
    IndirectDrawDispatch, IndirectDrawParams, plan_indirect_draw, validate_dispatch_indirect,
};
use crate::feature_flags::assemble_feature_flags;
use crate::features::resolve_device_plan;
use crate::instance::InstanceExtensionSet;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask, VK_API_1_2};
use crate::probe_queries::ExtendedPropertyFlags;

fn test_limits() -> DeviceLimits {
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

#[test]
fn enables_and_exposes_multi_draw_indirect_and_draw_indirect_count() {
    let both = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::empty(),
        SupportedFeatureMask::MULTI_DRAW_INDIRECT | SupportedFeatureMask::DRAW_INDIRECT_COUNT,
        VK_API_1_2,
        false,
    );
    assert_eq!(both.core_features.multi_draw_indirect, ash::vk::TRUE);
    assert_eq!(both.vk12.draw_indirect_count, ash::vk::TRUE);
    let flags = assemble_feature_flags(
        InstanceExtensionSet::empty(),
        &both,
        ExtendedPropertyFlags::empty(),
        &test_limits(),
        false,
        &[],
        &[],
    );
    assert!(flags.contains(GpuFeatureFlags::MULTI_DRAW_INDIRECT));
    assert!(flags.contains(GpuFeatureFlags::DRAW_INDIRECT_COUNT));

    let none = resolve_device_plan(
        InstanceExtensionSet::empty(),
        DeviceExtensionSet::empty(),
        SupportedFeatureMask::empty(),
        VK_API_1_2,
        false,
    );
    assert_eq!(none.core_features.multi_draw_indirect, ash::vk::FALSE);
    assert_eq!(none.vk12.draw_indirect_count, ash::vk::FALSE);
    let none_flags = assemble_feature_flags(
        InstanceExtensionSet::empty(),
        &none,
        ExtendedPropertyFlags::empty(),
        &test_limits(),
        false,
        &[],
        &[],
    );
    assert!(!none_flags.contains(GpuFeatureFlags::MULTI_DRAW_INDIRECT));
    assert!(!none_flags.contains(GpuFeatureFlags::DRAW_INDIRECT_COUNT));
}

#[test]
fn plan_indirect_draw_handles_zero_single_multi_split_and_counted_modes() {
    let base = IndirectDrawParams {
        buffer_usage: BufferUsageFlags::INDIRECT,
        buffer_size: 128,
        offset: 16,
        draw_count: 0,
        stride: 16,
        cmd_size: 16,
        count_buffer: None,
    };
    assert_eq!(plan_indirect_draw(base, GpuFeatureFlags::empty()), Ok(None));

    let single = IndirectDrawParams {
        draw_count: 1,
        ..base
    };
    assert_eq!(
        plan_indirect_draw(single, GpuFeatureFlags::empty()),
        Ok(Some(IndirectDrawDispatch::Single { offset: 16 }))
    );

    let multi = IndirectDrawParams {
        draw_count: 4,
        ..base
    };
    assert_eq!(
        plan_indirect_draw(multi, GpuFeatureFlags::MULTI_DRAW_INDIRECT),
        Ok(Some(IndirectDrawDispatch::Multi {
            offset: 16,
            draw_count: 4,
            stride: 16,
        }))
    );
    assert_eq!(
        plan_indirect_draw(multi, GpuFeatureFlags::empty()),
        Ok(Some(IndirectDrawDispatch::SplitLoop {
            offset: 16,
            draw_count: 4,
            stride: 16,
        }))
    );

    let counted = IndirectDrawParams {
        draw_count: 4,
        count_buffer: Some((BufferUsageFlags::INDIRECT, 16, 4)),
        ..base
    };
    assert_eq!(
        plan_indirect_draw(counted, GpuFeatureFlags::empty()),
        Err(GfxError::UnsupportedFeature {
            missing: GpuFeatureFlags::DRAW_INDIRECT_COUNT,
        })
    );
    assert_eq!(
        plan_indirect_draw(counted, GpuFeatureFlags::DRAW_INDIRECT_COUNT),
        Ok(Some(IndirectDrawDispatch::Counted {
            offset: 16,
            max_draw_count: 4,
            stride: 16,
            count_offset: 4,
        }))
    );
}

#[test]
fn plan_indirect_draw_and_dispatch_reject_usage_alignment_stride_and_bounds_errors() {
    let valid = IndirectDrawParams {
        buffer_usage: BufferUsageFlags::INDIRECT,
        buffer_size: 64,
        offset: 0,
        draw_count: 2,
        stride: 20,
        cmd_size: 20,
        count_buffer: None,
    };
    assert_eq!(
        plan_indirect_draw(
            IndirectDrawParams {
                buffer_usage: BufferUsageFlags::STORAGE,
                ..valid
            },
            GpuFeatureFlags::MULTI_DRAW_INDIRECT
        ),
        Err(GfxError::InvalidBufferUsage)
    );
    assert_eq!(
        plan_indirect_draw(
            IndirectDrawParams { offset: 2, ..valid },
            GpuFeatureFlags::MULTI_DRAW_INDIRECT
        ),
        Err(GfxError::InvalidAlignment { value: 2 })
    );
    assert_eq!(
        plan_indirect_draw(
            IndirectDrawParams {
                stride: 22,
                ..valid
            },
            GpuFeatureFlags::MULTI_DRAW_INDIRECT
        ),
        Err(GfxError::InvalidAlignment { value: 22 })
    );
    assert_eq!(
        plan_indirect_draw(
            IndirectDrawParams {
                stride: 16,
                ..valid
            },
            GpuFeatureFlags::MULTI_DRAW_INDIRECT
        ),
        Err(GfxError::UploadOutOfBounds {
            offset: 0,
            len: 20,
            buffer_size: 16,
        })
    );
    assert_eq!(
        plan_indirect_draw(
            IndirectDrawParams {
                offset: 40,
                ..valid
            },
            GpuFeatureFlags::MULTI_DRAW_INDIRECT
        ),
        Err(GfxError::UploadOutOfBounds {
            offset: 40,
            len: 40,
            buffer_size: 64,
        })
    );
    assert_eq!(
        plan_indirect_draw(
            IndirectDrawParams {
                count_buffer: Some((BufferUsageFlags::STORAGE, 16, 0)),
                ..valid
            },
            GpuFeatureFlags::DRAW_INDIRECT_COUNT
        ),
        Err(GfxError::InvalidBufferUsage)
    );
    assert_eq!(
        plan_indirect_draw(
            IndirectDrawParams {
                count_buffer: Some((BufferUsageFlags::INDIRECT, 16, 6)),
                ..valid
            },
            GpuFeatureFlags::DRAW_INDIRECT_COUNT
        ),
        Err(GfxError::InvalidAlignment { value: 6 })
    );
    assert_eq!(
        plan_indirect_draw(
            IndirectDrawParams {
                count_buffer: Some((BufferUsageFlags::INDIRECT, 16, 16)),
                ..valid
            },
            GpuFeatureFlags::DRAW_INDIRECT_COUNT
        ),
        Err(GfxError::UploadOutOfBounds {
            offset: 16,
            len: 4,
            buffer_size: 16,
        })
    );
}

#[test]
fn validate_dispatch_indirect_checks_usage_alignment_and_bounds() {
    assert_eq!(
        validate_dispatch_indirect(BufferUsageFlags::INDIRECT, 12, 0),
        Ok(())
    );
    assert_eq!(
        validate_dispatch_indirect(BufferUsageFlags::STORAGE, 16, 0),
        Err(GfxError::InvalidBufferUsage)
    );
    assert_eq!(
        validate_dispatch_indirect(BufferUsageFlags::INDIRECT, 16, 2),
        Err(GfxError::InvalidAlignment { value: 2 })
    );
    assert_eq!(
        validate_dispatch_indirect(BufferUsageFlags::INDIRECT, 16, 8),
        Err(GfxError::UploadOutOfBounds {
            offset: 8,
            len: 12,
            buffer_size: 16,
        })
    );
}
