// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{Alignment, DeviceLimits, GpuFeatureFlags, ScissorOp, ViewportOp};

use crate::command_viewport::{to_vk_scissors, to_vk_viewports, viewport_limit};
use crate::feature_flags::assemble_feature_flags;
use crate::features::resolve_device_plan;
use crate::instance::InstanceExtensionSet;
use crate::mapping::{DeviceExtensionSet, SupportedFeatureMask, VK_API_1_2, VK_API_1_3};
use crate::pipeline_state::{
    PRE_RASTER_DYNAMIC_STATES, PRE_RASTER_DYNAMIC_STATES_WITH_COUNT, pre_raster_dynamic_states,
    viewport_and_scissor_state,
};
use crate::probe_queries::ExtendedPropertyFlags;

fn test_limits(max_viewports: u32) -> DeviceLimits {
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
        max_viewports,
        max_framebuffer_width: 16_384,
        max_framebuffer_height: 16_384,
        timestamp_period_ns_bits: 1.0f32.to_bits(),
    }
}

#[test]
fn multi_viewport_feature_enables_and_assembles_when_supported() {
    for version in [VK_API_1_2, VK_API_1_3] {
        let supported = resolve_device_plan(
            InstanceExtensionSet::empty(),
            DeviceExtensionSet::empty(),
            SupportedFeatureMask::MULTI_VIEWPORT,
            version,
            false,
        );
        assert!(
            supported
                .enabled_features
                .contains(SupportedFeatureMask::MULTI_VIEWPORT)
        );
        assert_eq!(supported.core_features.multi_viewport, vk::TRUE);
        let flags = assemble_feature_flags(
            InstanceExtensionSet::empty(),
            &supported,
            ExtendedPropertyFlags::empty(),
            &test_limits(16),
            false,
            &[],
            &[],
        );
        assert!(flags.contains(GpuFeatureFlags::MULTI_VIEWPORT));

        let unsupported = resolve_device_plan(
            InstanceExtensionSet::empty(),
            DeviceExtensionSet::empty(),
            SupportedFeatureMask::empty(),
            version,
            false,
        );
        assert!(
            !unsupported
                .enabled_features
                .contains(SupportedFeatureMask::MULTI_VIEWPORT)
        );
        assert_eq!(unsupported.core_features.multi_viewport, vk::FALSE);
        let flags_off = assemble_feature_flags(
            InstanceExtensionSet::empty(),
            &unsupported,
            ExtendedPropertyFlags::empty(),
            &test_limits(1),
            false,
            &[],
            &[],
        );
        assert!(!flags_off.contains(GpuFeatureFlags::MULTI_VIEWPORT));
    }
}

#[test]
fn dynamic_viewport_and_scissor_states_match_with_count_mode() {
    let static_state = viewport_and_scissor_state(false);
    assert_eq!(static_state.viewport_count, 1);
    assert_eq!(static_state.scissor_count, 1);
    assert_eq!(pre_raster_dynamic_states(false), &PRE_RASTER_DYNAMIC_STATES);

    let with_count_state = viewport_and_scissor_state(true);
    assert_eq!(with_count_state.viewport_count, 0);
    assert_eq!(with_count_state.scissor_count, 0);
    assert_eq!(
        pre_raster_dynamic_states(true),
        &PRE_RASTER_DYNAMIC_STATES_WITH_COUNT
    );
}

#[test]
fn viewport_limit_and_conversion_handle_zero_one_four_sixteen_and_negative_scissors() {
    assert_eq!(viewport_limit(0, true), 1);
    assert_eq!(viewport_limit(1, true), 1);
    assert_eq!(viewport_limit(4, true), 4);
    assert_eq!(viewport_limit(16, true), 16);
    assert_eq!(viewport_limit(16, false), 1);

    for count in [0usize, 1, 4, 16] {
        let vps: Vec<ViewportOp> = (0..count)
            .map(|idx| {
                let offset = f32::from(u8::try_from(idx).unwrap_or(0));
                ViewportOp {
                    x: offset * 10.0,
                    y: offset * 5.0,
                    width: 100.0 + offset,
                    height: 50.0 + offset,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }
            })
            .collect();
        let converted = to_vk_viewports(&vps, viewport_limit(16, true));
        assert_eq!(converted.len(), count);
        for (idx, vp) in converted.iter().enumerate() {
            let offset = f32::from(u8::try_from(idx).unwrap_or(0));
            let expected_h = 50.0 + offset;
            assert_eq!(vp.x.to_bits(), (offset * 10.0).to_bits());
            assert_eq!(vp.y.to_bits(), (offset * 5.0 + expected_h).to_bits());
            assert_eq!(vp.width.to_bits(), (100.0 + offset).to_bits());
            assert_eq!(vp.height.to_bits(), (-expected_h).to_bits());
        }
        let capped = to_vk_viewports(&vps, viewport_limit(16, false));
        assert_eq!(capped.len(), count.min(1));
    }

    let scissors = [
        ScissorOp {
            x: -10,
            y: -25,
            width: 80,
            height: 60,
        },
        ScissorOp {
            x: 10,
            y: 20,
            width: 30,
            height: 40,
        },
        ScissorOp {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        },
        ScissorOp {
            x: 5,
            y: 15,
            width: 25,
            height: 35,
        },
    ];
    assert_eq!(to_vk_scissors(&[], 16), [] as [vk::Rect2D; 0]);
    let single = to_vk_scissors(&scissors[..1], 16);
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].offset, vk::Offset2D { x: 0, y: 0 });
    assert_eq!(
        single[0].extent,
        vk::Extent2D {
            width: 70,
            height: 35,
        }
    );
    let four = to_vk_scissors(&scissors, 16);
    assert_eq!(four.len(), 4);
    assert_eq!(four[0].offset, vk::Offset2D { x: 0, y: 0 });
    assert_eq!(four[1].offset, vk::Offset2D { x: 10, y: 20 });
    assert_eq!(to_vk_scissors(&scissors, 1).len(), 1);

    let sixteen: Vec<ScissorOp> = (0..16)
        .map(|i| ScissorOp {
            x: i - 4,
            y: i * 2,
            width: 16,
            height: 8,
        })
        .collect();
    let converted_16 = to_vk_scissors(&sixteen, 16);
    assert_eq!(converted_16.len(), 16);
    assert_eq!(converted_16[0].offset, vk::Offset2D { x: 0, y: 0 });
    assert_eq!(converted_16[15].offset, vk::Offset2D { x: 11, y: 30 });
}
