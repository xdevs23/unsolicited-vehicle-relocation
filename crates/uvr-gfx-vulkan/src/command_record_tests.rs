// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxOperation, ViewportOp};

use crate::command_record::{finish_or_reset_timestamps, reject_if_transfer_only};
use crate::command_render::prepare_push_constant_payload;
use crate::command_timestamps::{RecordedTimestampSpan, SlotTimestamps};
use crate::command_transfer::validate_transfer_queue_copy_aspect;
use crate::command_viewport::{sanitize_depth_bounds, to_vk_viewport};
use crate::error::VulkanError;

#[test]
fn prepare_push_constant_payload_zero_pads_empty_and_partial_data() {
    assert_eq!(prepare_push_constant_payload(0, 0, &[1, 2, 3, 4]), None);
    assert_eq!(prepare_push_constant_payload(16, 16, &[]), None);
    assert_eq!(prepare_push_constant_payload(16, 2, &[1, 2, 3, 4]), None);

    assert_eq!(
        prepare_push_constant_payload(16, 0, &[]).as_deref(),
        Some([0u8; 16].as_slice())
    );
    assert_eq!(
        prepare_push_constant_payload(16, 0, &[1, 2, 3, 4]).as_deref(),
        Some([1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0].as_slice())
    );
    assert_eq!(
        prepare_push_constant_payload(16, 4, &[9, 8, 7, 6]).as_deref(),
        Some([9, 8, 7, 6, 0, 0, 0, 0, 0, 0, 0, 0].as_slice())
    );
    let full = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    assert_eq!(
        prepare_push_constant_payload(8, 0, &full).as_deref(),
        Some(&full[..8])
    );
}

#[test]
fn transfer_only_rejects_pipeline_operations() {
    assert!(reject_if_transfer_only(false).is_ok());
    assert!(matches!(
        reject_if_transfer_only(true),
        Err(VulkanError::Driver {
            operation: GfxOperation::RecordCommands,
            result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
        })
    ));
}

#[test]
fn transfer_only_copy_aspect_allows_color_and_rejects_depth_stencil() {
    assert!(validate_transfer_queue_copy_aspect(true, vk::ImageAspectFlags::COLOR).is_ok());
    assert!(validate_transfer_queue_copy_aspect(false, vk::ImageAspectFlags::DEPTH).is_ok());
    assert!(
        validate_transfer_queue_copy_aspect(
            false,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        )
        .is_ok()
    );
    for aspect in [
        vk::ImageAspectFlags::DEPTH,
        vk::ImageAspectFlags::STENCIL,
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
    ] {
        assert!(matches!(
            validate_transfer_queue_copy_aspect(true, aspect),
            Err(VulkanError::Driver {
                operation: GfxOperation::RecordCommands,
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            })
        ));
    }
}

#[test]
fn viewport_flips_y_with_negative_height() {
    let vp = to_vk_viewport(ViewportOp {
        x: 10.0,
        y: 20.0,
        width: 1920.0,
        height: 1080.0,
        min_depth: 0.0,
        max_depth: 1.0,
    });
    assert_eq!(vp.x.to_bits(), 10.0f32.to_bits());
    assert_eq!(vp.y.to_bits(), 1100.0f32.to_bits());
    assert_eq!(vp.width.to_bits(), 1920.0f32.to_bits());
    assert_eq!(vp.height.to_bits(), (-1080.0f32).to_bits());
    assert_eq!(vp.min_depth.to_bits(), 0.0f32.to_bits());
    assert_eq!(vp.max_depth.to_bits(), 1.0f32.to_bits());
}

#[test]
fn sanitize_depth_bounds_clamps_independently_and_maps_nan_to_zero() {
    let assert_bits = |input: (f32, f32), expected: (f32, f32)| {
        let (min_bound, max_bound) = sanitize_depth_bounds(input.0, input.1);
        assert_eq!(
            (min_bound.to_bits(), max_bound.to_bits()),
            (expected.0.to_bits(), expected.1.to_bits())
        );
    };
    assert_bits((0.25, 0.75), (0.25, 0.75));
    assert_bits((f32::NAN, 0.75), (0.0, 0.75));
    assert_bits((0.25, f32::NAN), (0.25, 0.0));
    assert_bits((f32::NAN, f32::NAN), (0.0, 0.0));
    assert_bits((-1.0, 2.0), (0.0, 1.0));
    assert_bits((0.8, 0.2), (0.8, 0.2));
    assert_bits((1.5, -0.5), (1.0, 0.0));
    assert_bits((-0.0, -0.0), (0.0, 0.0));
    assert_bits((f32::NEG_INFINITY, f32::INFINITY), (0.0, 1.0));
    assert_bits((f32::INFINITY, f32::NEG_INFINITY), (1.0, 0.0));
}

#[test]
fn finish_or_reset_timestamps_clears_recorded_spans_only_on_error() {
    let mut slot = SlotTimestamps::new();
    let sample_span = RecordedTimestampSpan {
        handle: uvr_gfx_core::PipelineHandle::new(std::num::NonZeroU64::MIN),
        invocations: 1,
        start_query: 0,
        end_query: 1,
    };
    slot.spans.push(sample_span);
    assert!(finish_or_reset_timestamps(&mut slot, Ok(7u32)).is_ok());
    assert!(slot.has_recorded_spans());

    let err = VulkanError::driver(GfxOperation::RecordCommands, vk::Result::ERROR_DEVICE_LOST);
    assert!(finish_or_reset_timestamps::<()>(&mut slot, Err(err)).is_err());
    assert!(!slot.has_recorded_spans());
}
