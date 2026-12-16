// SPDX-License-Identifier: MIT

use std::slice;

use ash::vk;
use uvr_gfx_core::{
    ClearColorOp, ClearDepthStencilOp, GfxError, ImageHandle, ImageSubresourceRange, PixelFormat,
    ScissorOp,
};

use crate::command_record::RecordState;
use crate::error::VulkanError;
use crate::image_views::mip_extent_2d;
use crate::image_views_custom::resolve_subresource_range;

const DEFAULT_CLEAR_SUBRESOURCE: ImageSubresourceRange = ImageSubresourceRange {
    base_mip: 0,
    mip_count: 1,
    base_layer: 0,
    layer_count: 0,
};

fn clamp_axis(start: i32, len: u32, limit: u32) -> Option<(i32, u32)> {
    let x0 = i64::from(start);
    let x1 = x0 + i64::from(len);
    let clamped_start = x0.max(0);
    let clamped_end = x1.min(i64::from(limit));
    if clamped_end <= clamped_start {
        return None;
    }
    let offset = i32::try_from(clamped_start).ok()?;
    let extent = u32::try_from(clamped_end - clamped_start).ok()?;
    Some((offset, extent))
}

fn clamp_clear_rects(
    rects: &[ScissorOp],
    extent: vk::Extent2D,
    base_array_layer: u32,
    layer_count: u32,
) -> Vec<vk::ClearRect> {
    rects
        .iter()
        .filter_map(|r| {
            let (x, width) = clamp_axis(r.x, r.width, extent.width)?;
            let (y, height) = clamp_axis(r.y, r.height, extent.height)?;
            Some(vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D { x, y },
                    extent: vk::Extent2D { width, height },
                },
                base_array_layer,
                layer_count,
            })
        })
        .collect()
}

fn build_clear_subresource_range(
    handle: ImageHandle,
    aspect: vk::ImageAspectFlags,
    mip_levels: u32,
    array_layers: u32,
    subresource: ImageSubresourceRange,
) -> Result<(ImageSubresourceRange, vk::ImageSubresourceRange), GfxError> {
    let resolved = resolve_subresource_range(handle, mip_levels, array_layers, subresource)?;
    let vk_range = vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .base_mip_level(resolved.base_mip)
        .level_count(resolved.mip_count)
        .base_array_layer(resolved.base_layer)
        .layer_count(resolved.layer_count);
    Ok((resolved, vk_range))
}

fn sanitize_clear_depth(depth: Option<f32>) -> f32 {
    depth.map_or(1.0, |d| {
        if d.is_finite() {
            d.clamp(0.0, 1.0)
        } else {
            1.0
        }
    })
}

pub fn record_clear_color(
    rec: &mut RecordState<'_>,
    clear: &ClearColorOp,
) -> Result<(), VulkanError> {
    record_clear_color_subresource(rec, clear, DEFAULT_CLEAR_SUBRESOURCE)
}

pub fn record_clear_color_subresource(
    rec: &mut RecordState<'_>,
    clear: &ClearColorOp,
    subresource: ImageSubresourceRange,
) -> Result<(), VulkanError> {
    rec.close_render_pass();
    let img = rec.images.get(clear.image)?;
    let vk_img = img.image;
    let (_, needs_alt_view) = img.resolve_color_attachment_view(clear.view_format)?;
    let usage = img.usage;
    let extent = img.extent;
    let mip_levels = img.mip_levels;
    let array_layers = img.array_layers;
    let ticket = img.last_ticket;
    let (resolved, vk_range) = build_clear_subresource_range(
        clear.image,
        vk::ImageAspectFlags::COLOR,
        mip_levels,
        array_layers,
        subresource,
    )?;
    rec.note_ticket(ticket)?;
    rec.touched_images.push(clear.image);

    let value = vk::ClearColorValue {
        float32: clear.color,
    };
    if !clear.rects.is_empty() || needs_alt_view {
        if !usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
            return Err(VulkanError::from(GfxError::InvalidImageUsage {
                handle: clear.image,
            }));
        }
        rec.transition_image(clear.image, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
        let clear_att = vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment: 0,
            clear_value: vk::ClearValue { color: value },
        };
        for mip in resolved.base_mip..resolved.base_mip + resolved.mip_count {
            let mip_ext = mip_extent_2d(extent, mip);
            let clear_rects = if clear.rects.is_empty() {
                vec![vk::ClearRect {
                    rect: vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: mip_ext,
                    },
                    base_array_layer: 0,
                    layer_count: resolved.layer_count,
                }]
            } else {
                let rects = clamp_clear_rects(&clear.rects, mip_ext, 0, resolved.layer_count);
                if rects.is_empty() {
                    continue;
                }
                rects
            };
            let mip_sub = ImageSubresourceRange {
                base_mip: mip,
                mip_count: 1,
                base_layer: resolved.base_layer,
                layer_count: resolved.layer_count,
            };
            let (view, _, layer_count) = rec
                .images
                .get_mut(clear.image)?
                .get_or_create_color_attachment_view(
                    rec.device,
                    clear.image,
                    clear.view_format,
                    mip_sub,
                )?;
            let attachment = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            let rendering = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: mip_ext,
                })
                .layer_count(layer_count)
                .color_attachments(slice::from_ref(&attachment));
            // SAFETY: `rec.cmd_buf` is recording outside any render pass, `view` covers `mip` and `layer_count` layers in `COLOR_ATTACHMENT_OPTIMAL`, and `clear_rects` lie within `mip_ext`.
            unsafe {
                rec.device.cmd_begin_rendering(rec.cmd_buf, &rendering);
                rec.device
                    .cmd_clear_attachments(rec.cmd_buf, &[clear_att], &clear_rects);
                rec.device.cmd_end_rendering(rec.cmd_buf);
            }
        }
        return Ok(());
    }

    rec.transition_image(clear.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
    // SAFETY: `rec.cmd_buf` is recording outside any render pass and `vk_img` is in `TRANSFER_DST_OPTIMAL`.
    unsafe {
        rec.device.cmd_clear_color_image(
            rec.cmd_buf,
            vk_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &value,
            &[vk_range],
        );
    }
    Ok(())
}

pub fn record_clear_depth_stencil(
    rec: &mut RecordState<'_>,
    clear: &ClearDepthStencilOp,
) -> Result<(), VulkanError> {
    record_clear_depth_stencil_subresource(rec, clear, DEFAULT_CLEAR_SUBRESOURCE)
}

fn record_depth_stencil_rect_clears(
    rec: &mut RecordState<'_>,
    clear: &ClearDepthStencilOp,
    extent: vk::Extent3D,
    img_aspect: vk::ImageAspectFlags,
    clear_aspect: vk::ImageAspectFlags,
    value: vk::ClearDepthStencilValue,
    resolved: ImageSubresourceRange,
) -> Result<(), VulkanError> {
    rec.transition_image(
        clear.image,
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    )?;
    let clear_att = vk::ClearAttachment {
        aspect_mask: clear_aspect,
        color_attachment: 0,
        clear_value: vk::ClearValue {
            depth_stencil: value,
        },
    };
    for mip in resolved.base_mip..resolved.base_mip + resolved.mip_count {
        let mip_ext = mip_extent_2d(extent, mip);
        let clear_rects = clamp_clear_rects(&clear.rects, mip_ext, 0, resolved.layer_count);
        if clear_rects.is_empty() {
            continue;
        }
        let mip_sub = ImageSubresourceRange {
            base_mip: mip,
            mip_count: 1,
            base_layer: resolved.base_layer,
            layer_count: resolved.layer_count,
        };
        let (view, layer_count) = rec
            .images
            .get_mut(clear.image)?
            .get_or_create_depth_attachment_view(
                rec.device,
                clear.image,
                PixelFormat::Unknown,
                mip_sub,
            )?;
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let mut rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: mip_ext,
            })
            .layer_count(layer_count);
        if img_aspect.contains(vk::ImageAspectFlags::DEPTH) {
            rendering = rendering.depth_attachment(&attachment);
        }
        if img_aspect.contains(vk::ImageAspectFlags::STENCIL) {
            rendering = rendering.stencil_attachment(&attachment);
        }
        // SAFETY: `rec.cmd_buf` is recording outside any render pass, `view` covers `mip` and `layer_count` layers in `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`, and `clear_rects` lie within `mip_ext`.
        unsafe {
            rec.device.cmd_begin_rendering(rec.cmd_buf, &rendering);
            rec.device
                .cmd_clear_attachments(rec.cmd_buf, &[clear_att], &clear_rects);
            rec.device.cmd_end_rendering(rec.cmd_buf);
        }
    }
    Ok(())
}

pub fn record_clear_depth_stencil_subresource(
    rec: &mut RecordState<'_>,
    clear: &ClearDepthStencilOp,
    subresource: ImageSubresourceRange,
) -> Result<(), VulkanError> {
    rec.close_render_pass();
    let img = rec.images.get(clear.image)?;
    let vk_img = img.image;
    let usage = img.usage;
    let extent = img.extent;
    let img_aspect = img.aspect;
    let mip_levels = img.mip_levels;
    let array_layers = img.array_layers;
    let ticket = img.last_ticket;
    let mut clear_aspect = vk::ImageAspectFlags::empty();
    if clear.depth.is_some() && img_aspect.contains(vk::ImageAspectFlags::DEPTH) {
        clear_aspect |= vk::ImageAspectFlags::DEPTH;
    }
    if clear.stencil.is_some() && img_aspect.contains(vk::ImageAspectFlags::STENCIL) {
        clear_aspect |= vk::ImageAspectFlags::STENCIL;
    }
    let (resolved, vk_range) = build_clear_subresource_range(
        clear.image,
        clear_aspect,
        mip_levels,
        array_layers,
        subresource,
    )?;
    rec.note_ticket(ticket)?;
    rec.touched_images.push(clear.image);
    if clear_aspect.is_empty() {
        return Ok(());
    }

    let value = vk::ClearDepthStencilValue {
        depth: sanitize_clear_depth(clear.depth),
        stencil: u32::from(clear.stencil.unwrap_or(0)),
    };
    if !clear.rects.is_empty() {
        if !usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT) {
            return Err(VulkanError::from(GfxError::InvalidImageUsage {
                handle: clear.image,
            }));
        }
        return record_depth_stencil_rect_clears(
            rec,
            clear,
            extent,
            img_aspect,
            clear_aspect,
            value,
            resolved,
        );
    }

    rec.transition_image(clear.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
    // SAFETY: `rec.cmd_buf` is recording outside any render pass and `vk_img` is in `TRANSFER_DST_OPTIMAL`.
    unsafe {
        rec.device.cmd_clear_depth_stencil_image(
            rec.cmd_buf,
            vk_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &value,
            &[vk_range],
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use ash::vk;
    use uvr_gfx_core::{GfxError, ImageHandle, ImageSubresourceRange, ScissorOp};

    use crate::command_clear::{
        build_clear_subresource_range, clamp_clear_rects, sanitize_clear_depth,
    };
    use crate::image_views::mip_extent_2d;

    #[test]
    fn sanitizes_non_finite_and_out_of_range_depth_clear_values() {
        assert_eq!(sanitize_clear_depth(None).to_bits(), 1.0f32.to_bits());
        assert_eq!(
            sanitize_clear_depth(Some(f32::NAN)).to_bits(),
            1.0f32.to_bits()
        );
        assert_eq!(
            sanitize_clear_depth(Some(f32::INFINITY)).to_bits(),
            1.0f32.to_bits()
        );
        assert_eq!(
            sanitize_clear_depth(Some(f32::NEG_INFINITY)).to_bits(),
            1.0f32.to_bits()
        );
        assert_eq!(sanitize_clear_depth(Some(-0.5)).to_bits(), 0.0f32.to_bits());
        assert_eq!(sanitize_clear_depth(Some(2.5)).to_bits(), 1.0f32.to_bits());
        assert_eq!(
            sanitize_clear_depth(Some(0.25)).to_bits(),
            0.25f32.to_bits()
        );
    }

    #[test]
    fn clamps_clear_rects_to_mip_bounds_with_target_layers() {
        let extent = mip_extent_2d(
            vk::Extent3D {
                width: 200,
                height: 160,
                depth: 1,
            },
            1,
        );
        assert_eq!(
            extent,
            vk::Extent2D {
                width: 100,
                height: 80,
            }
        );
        let rects = [
            ScissorOp {
                x: -10,
                y: 20,
                width: 30,
                height: 100,
            },
            ScissorOp {
                x: 100,
                y: 0,
                width: 10,
                height: 10,
            },
            ScissorOp {
                x: -20,
                y: 0,
                width: 10,
                height: 10,
            },
            ScissorOp {
                x: 10,
                y: 10,
                width: 0,
                height: 10,
            },
        ];
        let clamped = clamp_clear_rects(&rects, extent, 2, 3);
        assert_eq!(clamped.len(), 1);
        assert_eq!(clamped[0].rect.offset, vk::Offset2D { x: 0, y: 20 });
        assert_eq!(
            clamped[0].rect.extent,
            vk::Extent2D {
                width: 20,
                height: 60
            }
        );
        assert_eq!(clamped[0].base_array_layer, 2);
        assert_eq!(clamped[0].layer_count, 3);
    }

    #[test]
    fn builds_subresource_clear_range_and_rejects_out_of_bounds() {
        let handle = ImageHandle::new(NonZeroU64::MIN);
        let sub = ImageSubresourceRange {
            base_mip: 2,
            mip_count: 1,
            base_layer: 1,
            layer_count: 3,
        };
        let Ok((resolved, vk_range)) =
            build_clear_subresource_range(handle, vk::ImageAspectFlags::COLOR, 5, 6, sub)
        else {
            panic!("expected valid clear subresource range");
        };
        assert_eq!(resolved, sub);
        assert_eq!(vk_range.base_mip_level, 2);
        assert_eq!(vk_range.level_count, 1);
        assert_eq!(vk_range.base_array_layer, 1);
        assert_eq!(vk_range.layer_count, 3);

        let oob = ImageSubresourceRange {
            base_mip: 5,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        };
        assert_eq!(
            build_clear_subresource_range(handle, vk::ImageAspectFlags::COLOR, 5, 6, oob).err(),
            Some(GfxError::InvalidImageSubresource {
                handle,
                base_mip: 5,
                mip_count: 1,
                base_layer: 0,
                layer_count: 1,
            })
        );
    }
}
