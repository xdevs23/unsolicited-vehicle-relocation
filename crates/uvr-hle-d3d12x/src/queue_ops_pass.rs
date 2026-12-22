// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    DescriptorBindingWrite, DescriptorResourceRef, ImageSubresourceRange, PixelFormat,
    RecordedGpuOp, RenderingAttachment, RenderingPassOp, RenderingPassSubresourceOp, ScissorOp,
    ViewportOp,
};

use crate::cmdlist_com::float_to_u32_clamped;
use crate::state::{ObjectTables, RecordedDrawState};

const DEFAULT_MAX_FRAMEBUFFER_DIM: u32 = 16_384;

const DEFAULT_ATTACHMENT_SUBRESOURCE: ImageSubresourceRange = ImageSubresourceRange {
    base_mip: 0,
    mip_count: 1,
    base_layer: 0,
    layer_count: 0,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ActiveRenderPass {
    Whole(RenderingPassOp),
    Subresource(RenderingPassSubresourceOp),
}

impl ActiveRenderPass {
    pub(crate) const fn extent(&self) -> (u32, u32) {
        match self {
            Self::Whole(pass) => (pass.width, pass.height),
            Self::Subresource(pass) => (pass.width, pass.height),
        }
    }

    pub(crate) fn overlaps_descriptors(&self, writes: &[DescriptorBindingWrite]) -> bool {
        writes.iter().any(|write| {
            let DescriptorResourceRef::Image { image, .. } = write.resource else {
                return false;
            };
            match self {
                Self::Whole(pass) => {
                    pass.color_attachments.contains(&Some(image))
                        || pass.depth_stencil == Some(image)
                }
                Self::Subresource(pass) => {
                    pass.color_attachments
                        .iter()
                        .flatten()
                        .any(|att| att.image == image)
                        || pass.depth_stencil.is_some_and(|att| att.image == image)
                }
            }
        })
    }

    pub(crate) fn into_begin_op(self) -> RecordedGpuOp {
        match self {
            Self::Whole(pass) => RecordedGpuOp::BeginRendering(pass),
            Self::Subresource(pass) => RecordedGpuOp::BeginRenderingSubresource(pass),
        }
    }
}

fn mip_scaled_extent(width: u64, height: u32, base_mip: u32) -> (u32, u32) {
    let w = width
        .max(1)
        .checked_shr(base_mip)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(1)
        .max(1);
    let h = height.max(1).checked_shr(base_mip).unwrap_or(1).max(1);
    (w, h)
}

fn scissor_extent(scissors: &[ScissorOp]) -> Option<(u32, u32)> {
    let mut max_w = 0u32;
    let mut max_h = 0u32;
    for sc in scissors {
        if sc.width == 0 || sc.height == 0 {
            continue;
        }
        let right = i64::from(sc.x).saturating_add(i64::from(sc.width));
        let bottom = i64::from(sc.y).saturating_add(i64::from(sc.height));
        if right > 0 && bottom > 0 {
            let w = u32::try_from(right).unwrap_or(u32::MAX);
            let h = u32::try_from(bottom).unwrap_or(u32::MAX);
            max_w = max_w.max(w);
            max_h = max_h.max(h);
        }
    }
    (max_w > 0 && max_h > 0).then_some((max_w, max_h))
}

fn viewport_extent(viewports: &[ViewportOp]) -> Option<(u32, u32)> {
    let mut found = false;
    let mut max_w = 0u32;
    let mut max_h = 0u32;
    for vp in viewports {
        if !vp.x.is_finite()
            || !vp.y.is_finite()
            || !vp.width.is_finite()
            || !vp.height.is_finite()
            || vp.width <= 0.0
            || vp.height <= 0.0
        {
            continue;
        }
        found = true;
        let w = float_to_u32_clamped((vp.x + vp.width).ceil()).max(1);
        let h = float_to_u32_clamped((vp.y + vp.height).ceil()).max(1);
        max_w = max_w.max(w);
        max_h = max_h.max(h);
    }
    found.then_some((max_w, max_h))
}

fn max_framebuffer_extent(tables: &ObjectTables, dev_handle: u64) -> (u32, u32) {
    tables
        .devices
        .get(&dev_handle)
        .and_then(|dev| dev.gpu_device.as_ref())
        .map_or(
            (DEFAULT_MAX_FRAMEBUFFER_DIM, DEFAULT_MAX_FRAMEBUFFER_DIM),
            |gpu| {
                let limits = gpu.capabilities().limits;
                (
                    limits.max_framebuffer_width.max(1),
                    limits.max_framebuffer_height.max(1),
                )
            },
        )
}

fn attachmentless_extent(
    viewports: &[ViewportOp],
    scissors: &[ScissorOp],
    max_fb: (u32, u32),
) -> Option<(u32, u32)> {
    let (w, h) = viewport_extent(viewports).or_else(|| scissor_extent(scissors))?;
    Some((w.clamp(1, max_fb.0), h.clamp(1, max_fb.1)))
}

pub(crate) fn build_rendering_pass(
    tables: &ObjectTables,
    dev_handle: u64,
    state: &RecordedDrawState,
) -> Option<ActiveRenderPass> {
    let pso_rt_count = state.pso_descriptor.color_formats.len();
    let mut color_attachments = Vec::with_capacity(pso_rt_count);
    let mut color_attachment_formats = Vec::with_capacity(pso_rt_count);
    let mut color_subresources = Vec::with_capacity(pso_rt_count);
    let mut extent: Option<(u32, u32)> = None;
    let mut has_subresource = false;
    for idx in 0..pso_rt_count {
        if let Some(res_h) = state.rtv_resources.get(idx).copied().flatten()
            && let Some(res) = tables.resources.get(&res_h)
            && let Some(img) = res.gpu_image
        {
            let fmt = state
                .pso_descriptor
                .color_formats
                .get(idx)
                .copied()
                .filter(|&f| f != PixelFormat::Unknown)
                .or_else(|| state.variant.bound_rtv_formats.get(idx).copied())
                .unwrap_or(PixelFormat::Unknown);
            let sub = state.rtv_subresources.get(idx).copied().flatten();
            has_subresource |= sub.is_some();
            let base_mip = sub.map_or(0, |s| s.base_mip);
            let att_extent = mip_scaled_extent(res.desc.width, res.desc.height, base_mip);
            extent = Some(extent.map_or(att_extent, |(ew, eh)| {
                (ew.min(att_extent.0), eh.min(att_extent.1))
            }));
            color_attachments.push(Some(img));
            color_attachment_formats.push(fmt);
            color_subresources.push(Some(sub.unwrap_or(DEFAULT_ATTACHMENT_SUBRESOURCE)));
        } else {
            color_attachments.push(None);
            color_attachment_formats.push(PixelFormat::Unknown);
            color_subresources.push(None);
        }
    }

    let depth_stencil = state
        .dsv_resource
        .and_then(|res_h| tables.resources.get(&res_h))
        .and_then(|res| {
            let img = res.gpu_image?;
            let sub = state.dsv_subresource;
            has_subresource |= sub.is_some();
            let base_mip = sub.map_or(0, |s| s.base_mip);
            let att_extent = mip_scaled_extent(res.desc.width, res.desc.height, base_mip);
            extent = Some(extent.map_or(att_extent, |(ew, eh)| {
                (ew.min(att_extent.0), eh.min(att_extent.1))
            }));
            Some((img, sub.unwrap_or(DEFAULT_ATTACHMENT_SUBRESOURCE)))
        });
    let (width, height) = match extent {
        Some(ext) => ext,
        None => attachmentless_extent(
            &state.viewports,
            &state.scissors,
            max_framebuffer_extent(tables, dev_handle),
        )?,
    };
    if has_subresource {
        let color_atts = color_attachments
            .into_iter()
            .zip(color_attachment_formats)
            .zip(color_subresources)
            .map(|((image, format), subresource)| {
                image.map(|image| RenderingAttachment {
                    image,
                    format,
                    subresource: subresource.unwrap_or(DEFAULT_ATTACHMENT_SUBRESOURCE),
                })
            })
            .collect();
        let ds_att = depth_stencil.map(|(image, subresource)| RenderingAttachment {
            image,
            format: state.variant.bound_dsv_format,
            subresource,
        });
        Some(ActiveRenderPass::Subresource(RenderingPassSubresourceOp {
            color_attachments: color_atts,
            depth_stencil: ds_att,
            width,
            height,
        }))
    } else {
        Some(ActiveRenderPass::Whole(RenderingPassOp {
            color_attachments,
            color_attachment_formats,
            depth_stencil: depth_stencil.map(|(image, _)| image),
            width,
            height,
        }))
    }
}
