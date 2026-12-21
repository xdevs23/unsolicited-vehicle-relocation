// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxOperation, GpuFeatureFlags, RecordedGpuOp, ScissorOp, ViewportOp};

use crate::command_record::{RecordState, reject_if_transfer_only};
use crate::error::VulkanError;

pub(crate) fn viewport_limit(max_viewports: u32, use_viewport_with_count: bool) -> usize {
    if use_viewport_with_count {
        usize::try_from(max_viewports.max(1)).unwrap_or(1)
    } else {
        1
    }
}

pub(crate) fn to_vk_viewport(vp: ViewportOp) -> vk::Viewport {
    let height = vp.height.max(1.0);
    vk::Viewport {
        x: vp.x,
        y: vp.y + height,
        width: vp.width.max(1.0),
        height: -height,
        min_depth: vp.min_depth,
        max_depth: vp.max_depth,
    }
}

pub(crate) fn to_vk_scissor(sc: ScissorOp) -> vk::Rect2D {
    let trim_x = sc.x.min(0).unsigned_abs();
    let trim_y = sc.y.min(0).unsigned_abs();
    vk::Rect2D {
        offset: vk::Offset2D {
            x: sc.x.max(0),
            y: sc.y.max(0),
        },
        extent: vk::Extent2D {
            width: sc.width.saturating_sub(trim_x),
            height: sc.height.saturating_sub(trim_y),
        },
    }
}

pub(crate) fn to_vk_viewports(vps: &[ViewportOp], limit: usize) -> Vec<vk::Viewport> {
    vps.iter()
        .take(limit)
        .copied()
        .map(to_vk_viewport)
        .collect()
}

pub(crate) fn to_vk_scissors(scissors: &[ScissorOp], limit: usize) -> Vec<vk::Rect2D> {
    scissors
        .iter()
        .take(limit)
        .copied()
        .map(to_vk_scissor)
        .collect()
}

pub(crate) fn record_viewports(
    rec: &RecordState<'_>,
    vps: &[ViewportOp],
) -> Result<(), VulkanError> {
    reject_if_transfer_only(rec.transfer_only)?;
    let use_with_count = rec.viewport_mode.is_dynamic();
    let limit = viewport_limit(rec.capabilities.limits.max_viewports, use_with_count);
    let viewports = to_vk_viewports(vps, limit);
    if viewports.is_empty() {
        return Err(VulkanError::driver(
            GfxOperation::RecordCommands,
            vk::Result::ERROR_UNKNOWN,
        ));
    }
    if use_with_count {
        // SAFETY: `rec.cmd_buf` is recording, graphics pipelines declare `VIEWPORT_WITH_COUNT`,
        // `viewports` is non-empty and capped at `max_viewports`, and each entry uses Vulkan 1.1+
        // negative height with positive width and shifted `y + height`.
        unsafe {
            rec.device
                .cmd_set_viewport_with_count(rec.cmd_buf, &viewports);
        }
    } else {
        // SAFETY: `rec.cmd_buf` is recording, `viewports` has length 1 matching pipeline
        // viewport count, and the entry uses Vulkan 1.1+ negative height with shifted `y + height`.
        unsafe { rec.device.cmd_set_viewport(rec.cmd_buf, 0, &viewports) };
    }
    Ok(())
}

pub(crate) fn record_scissors(
    rec: &RecordState<'_>,
    scissors: &[ScissorOp],
) -> Result<(), VulkanError> {
    reject_if_transfer_only(rec.transfer_only)?;
    let use_with_count = rec.viewport_mode.is_dynamic();
    let limit = viewport_limit(rec.capabilities.limits.max_viewports, use_with_count);
    let rects = to_vk_scissors(scissors, limit);
    if rects.is_empty() {
        return Err(VulkanError::driver(
            GfxOperation::RecordCommands,
            vk::Result::ERROR_UNKNOWN,
        ));
    }
    if use_with_count {
        // SAFETY: `rec.cmd_buf` is recording, graphics pipelines declare `SCISSOR_WITH_COUNT`,
        // `rects` is non-empty and capped at `max_viewports`, and every offset is non-negative.
        unsafe { rec.device.cmd_set_scissor_with_count(rec.cmd_buf, &rects) };
    } else {
        // SAFETY: `rec.cmd_buf` is recording, `rects` has length 1 matching pipeline scissor
        // count, and the offset is non-negative.
        unsafe { rec.device.cmd_set_scissor(rec.cmd_buf, 0, &rects) };
    }
    Ok(())
}

fn clamp_depth_bound(val: f32) -> f32 {
    if val.is_nan() || val <= 0.0 {
        0.0
    } else {
        val.min(1.0)
    }
}

pub(crate) fn sanitize_depth_bounds(min: f32, max: f32) -> (f32, f32) {
    (clamp_depth_bound(min), clamp_depth_bound(max))
}

pub(crate) fn record_dynamic_state_op(
    rec: &RecordState<'_>,
    op: &RecordedGpuOp,
) -> Result<(), VulkanError> {
    match op {
        RecordedGpuOp::SetViewport(vp) => record_viewports(rec, std::slice::from_ref(vp)),
        RecordedGpuOp::SetViewports(vps) => record_viewports(rec, vps),
        RecordedGpuOp::SetScissor(sc) => record_scissors(rec, std::slice::from_ref(sc)),
        RecordedGpuOp::SetScissors(scissors) => record_scissors(rec, scissors),
        RecordedGpuOp::SetStencilReference(reference) => {
            reject_if_transfer_only(rec.transfer_only)?;
            // SAFETY: `rec.cmd_buf` is recording and graphics pipelines declare `STENCIL_REFERENCE` dynamic.
            unsafe {
                rec.device.cmd_set_stencil_reference(
                    rec.cmd_buf,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    *reference,
                );
            }
            Ok(())
        }
        RecordedGpuOp::SetBlendConstants(constants) => {
            reject_if_transfer_only(rec.transfer_only)?;
            // SAFETY: `rec.cmd_buf` is recording and graphics pipelines declare `BLEND_CONSTANTS` dynamic.
            unsafe { rec.device.cmd_set_blend_constants(rec.cmd_buf, constants) };
            Ok(())
        }
        RecordedGpuOp::SetDepthBounds { min, max } => {
            reject_if_transfer_only(rec.transfer_only)?;
            if rec
                .capabilities
                .features
                .contains(GpuFeatureFlags::DEPTH_BOUNDS)
            {
                let (min_bound, max_bound) = sanitize_depth_bounds(*min, *max);
                // SAFETY: `rec.cmd_buf` is recording, `DEPTH_BOUNDS` is enabled with dynamic state, and both bounds are clamped to `[0.0, 1.0]`.
                unsafe {
                    rec.device
                        .cmd_set_depth_bounds(rec.cmd_buf, min_bound, max_bound);
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
