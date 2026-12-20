// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxOperation, ViewportOp};

use crate::command_record::{reject_if_transfer_only, to_vk_viewport};
use crate::command_render::prepare_push_constant_payload;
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
