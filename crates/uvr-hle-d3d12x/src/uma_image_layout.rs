// SPDX-License-Identifier: MIT

use uvr_gfx_core::ImageHandle;
use uvr_runtime_core::{SurfaceDesc, SurfaceLayoutCalculator};

use crate::abi::{D3D12ResourceDesc, format_block_extent, format_bytes_per_element};
use crate::error::D3D12XError;
use crate::parallel_work::run_indexed_parallel;
use crate::resource_alloc::{is_linear_texture_layout, resolve_surface_desc_for_resource};
use crate::resource_subresource::{
    LinearSubresourceLayout, compute_linear_mip_layouts, linear_image_array_layers, mip_dimensions,
};
use crate::uma_image_sync::{ImageSourceInput, PendingImageUpload, UmaImageCandidate};

#[derive(Clone, Copy)]
pub(crate) struct TightLinearCopy {
    pub raw_row: usize,
    pub row_pitch: usize,
    pub slice_pitch: usize,
    pub elem_rows: usize,
    pub depth: usize,
}

pub(crate) struct LinearSubresourcePlan {
    pub src_off: usize,
    pub src_len: usize,
    pub dst_off: usize,
    pub dst_len: usize,
    pub tight: Option<TightLinearCopy>,
    pub upload: PendingImageUpload,
}

pub(crate) struct LinearImagePlan {
    pub subresources: Vec<LinearSubresourcePlan>,
    pub min_src_len: usize,
    pub packed_bytes: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct TiledSubresourceJob {
    pub subresource: u32,
    pub row_pitch: u64,
    pub slice_pitch: u64,
    pub dst_start: usize,
    pub dst_len: usize,
}

pub(crate) struct TiledImagePlan {
    pub surface_desc: SurfaceDesc,
    pub jobs: Vec<TiledSubresourceJob>,
    pub uploads: Vec<PendingImageUpload>,
    pub packed_bytes: usize,
    pub total_detile_bytes: usize,
    pub max_sub_bytes: usize,
}

pub(crate) enum ImagePackPlan {
    Linear(LinearImagePlan),
    Tiled(TiledImagePlan),
}

impl ImagePackPlan {
    #[must_use]
    pub(crate) const fn packed_bytes(&self) -> usize {
        match self {
            Self::Linear(plan) => plan.packed_bytes,
            Self::Tiled(plan) => plan.packed_bytes,
        }
    }
}

pub(crate) struct PreparedImageLayout {
    pub estimated_bytes: u64,
    pub live_source: Option<(u64, u64)>,
    pub staging_align: Option<usize>,
    pub pack_plan: Option<ImagePackPlan>,
}

#[must_use]
pub(crate) const fn image_staging_align(bpe: usize) -> Option<usize> {
    if bpe == 0 {
        return None;
    }
    let mut x = 4usize;
    let mut y = bpe;
    while y != 0 {
        let rem = x % y;
        x = y;
        y = rem;
    }
    (4 / x).checked_mul(bpe)
}

#[must_use]
pub(crate) fn required_image_source_bytes(
    desc: &D3D12ResourceDesc,
    gpu_va: u64,
    byte_size: u64,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> Option<(u64, u64)> {
    if is_linear_texture_layout(desc) {
        let layers = linear_image_array_layers(desc);
        let (_, per_layer) = compute_linear_mip_layouts(desc)?;
        let total = u64::from(layers).checked_mul(per_layer)?;
        return Some((total.min(byte_size), gpu_va));
    }
    let (surface_desc, aligned_read_va) =
        resolve_surface_desc_for_resource(desc, gpu_va, layout_calc)?;
    let layout = layout_calc?.compute_layout(&surface_desc).ok()?;
    Some((layout.total_bytes.min(byte_size), aligned_read_va))
}

fn build_linear_image_plan(
    desc: &D3D12ResourceDesc,
    gpu_image: ImageHandle,
    align: usize,
    mip_layouts: &[LinearSubresourceLayout],
    per_layer_bytes: u64,
) -> Option<LinearImagePlan> {
    let array_layers = linear_image_array_layers(desc);
    let mips = u32::try_from(mip_layouts.len()).ok()?;
    let total_subs = array_layers
        .checked_mul(mips)
        .and_then(|v| usize::try_from(v).ok())?;
    let mut subresources = Vec::with_capacity(total_subs);
    let mut cursor = 0usize;
    let mut min_src_len = 0usize;

    for array_layer in 0..array_layers {
        let layer_base = u64::from(array_layer).checked_mul(per_layer_bytes)?;
        for (mip_idx, sub) in mip_layouts.iter().enumerate() {
            let mip = u32::try_from(mip_idx).ok()?;
            let src_off_u64 = layer_base.checked_add(sub.offset_bytes)?;
            let src_off = usize::try_from(src_off_u64).ok()?;
            let src_len = usize::try_from(sub.size_bytes).ok()?;
            let src_end = src_off.checked_add(src_len)?;
            min_src_len = min_src_len.max(src_end);

            let dst_off = cursor.checked_next_multiple_of(align)?;
            let buffer_offset = u64::try_from(dst_off).ok()?;
            let (dst_len, row_length_texels, image_height_texels, tight) =
                if sub.row_pitch.is_multiple_of(sub.bpe) {
                    let row_len =
                        u32::try_from((sub.row_pitch / sub.bpe).checked_mul(sub.block_w)?).ok()?;
                    let img_h = u32::try_from(sub.elem_rows.checked_mul(sub.block_h)?).ok()?;
                    (src_len, row_len, img_h, None)
                } else {
                    let raw_row = usize::try_from(sub.elem_cols.checked_mul(sub.bpe)?).ok()?;
                    let row_pitch = usize::try_from(sub.row_pitch).ok()?;
                    let slice_pitch = usize::try_from(sub.slice_pitch).ok()?;
                    let elem_rows = usize::try_from(sub.elem_rows).ok()?;
                    let depth = usize::try_from(sub.mip_d).ok()?;
                    if depth > 0 && elem_rows > 0 {
                        let last_row_start = (depth - 1)
                            .checked_mul(slice_pitch)?
                            .checked_add((elem_rows - 1).checked_mul(row_pitch)?)?;
                        if last_row_start.checked_add(raw_row)? > src_len {
                            return None;
                        }
                    }
                    let tight_len = raw_row.checked_mul(elem_rows)?.checked_mul(depth)?;
                    (
                        tight_len,
                        0,
                        0,
                        Some(TightLinearCopy {
                            raw_row,
                            row_pitch,
                            slice_pitch,
                            elem_rows,
                            depth,
                        }),
                    )
                };
            cursor = dst_off.checked_add(dst_len)?;
            subresources.push(LinearSubresourcePlan {
                src_off,
                src_len,
                dst_off,
                dst_len,
                tight,
                upload: PendingImageUpload {
                    buffer_offset,
                    row_length_texels,
                    image_height_texels,
                    image: gpu_image,
                    mip_level: mip,
                    array_layer,
                    image_offset: [0, 0, 0],
                    image_extent: [sub.mip_w, sub.mip_h, sub.mip_d],
                },
            });
        }
    }
    Some(LinearImagePlan {
        subresources,
        min_src_len,
        packed_bytes: cursor,
    })
}

fn build_tiled_image_plan(
    desc: &D3D12ResourceDesc,
    gpu_image: ImageHandle,
    surface_desc: SurfaceDesc,
    align: usize,
) -> Option<TiledImagePlan> {
    let (block_w, block_h) = format_block_extent(desc.format);
    let bpe = format_bytes_per_element(desc.format);
    let mips = surface_desc.mip_levels.max(1);
    let array_layers = surface_desc.array_layers.max(1);
    let total_subs = array_layers
        .checked_mul(mips)
        .and_then(|v| usize::try_from(v).ok())?;
    let mut cursor = 0usize;
    let mut total_detile_bytes = 0usize;
    let mut max_sub_bytes = 0usize;
    let mut jobs = Vec::with_capacity(total_subs);
    let mut uploads = Vec::with_capacity(total_subs);

    for array_layer in 0..array_layers {
        for mip in 0..mips {
            let subresource = array_layer.checked_mul(mips)?.checked_add(mip)?;
            let (mip_w, mip_h, mip_d) = mip_dimensions(desc, mip)?;
            let row_pitch = u64::from(mip_w).div_ceil(block_w).checked_mul(bpe)?;
            let slice_pitch = row_pitch.checked_mul(u64::from(mip_h).div_ceil(block_h))?;
            let total_len = usize::try_from(slice_pitch.checked_mul(u64::from(mip_d))?).ok()?;
            let aligned = cursor.checked_next_multiple_of(align)?;
            let buffer_offset = u64::try_from(aligned).ok()?;
            let end = aligned.checked_add(total_len)?;
            total_detile_bytes = total_detile_bytes.checked_add(total_len)?;
            max_sub_bytes = max_sub_bytes.max(total_len);
            cursor = end;
            jobs.push(TiledSubresourceJob {
                subresource,
                row_pitch,
                slice_pitch,
                dst_start: aligned,
                dst_len: total_len,
            });
            uploads.push(PendingImageUpload {
                buffer_offset,
                row_length_texels: 0,
                image_height_texels: 0,
                image: gpu_image,
                mip_level: mip,
                array_layer,
                image_offset: [0, 0, 0],
                image_extent: [mip_w, mip_h, mip_d],
            });
        }
    }

    Some(TiledImagePlan {
        surface_desc,
        jobs,
        uploads,
        packed_bytes: cursor,
        total_detile_bytes,
        max_sub_bytes,
    })
}

#[must_use]
pub(crate) fn prepare_single_image_layout(
    cand: &UmaImageCandidate,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> PreparedImageLayout {
    let staging_align = usize::try_from(format_bytes_per_element(cand.desc.format))
        .ok()
        .filter(|&v| v > 0)
        .and_then(image_staging_align);

    if is_linear_texture_layout(&cand.desc) {
        let linear = compute_linear_mip_layouts(&cand.desc);
        let live_source = linear.as_ref().and_then(|(_, per_layer)| {
            let total = u64::from(linear_image_array_layers(&cand.desc)).checked_mul(*per_layer)?;
            Some((total.min(cand.byte_size), cand.gpu_va))
        });
        let estimated_bytes = match &cand.source {
            ImageSourceInput::PreRead(pre) => u64::try_from(pre.len()).unwrap_or(cand.byte_size),
            ImageSourceInput::LiveUma => live_source.map_or(cand.byte_size, |(req, _)| req),
        };
        let pack_plan = staging_align.and_then(|align| {
            let (mip_layouts, per_layer) = linear.as_ref()?;
            build_linear_image_plan(&cand.desc, cand.gpu_image, align, mip_layouts, *per_layer)
                .map(ImagePackPlan::Linear)
        });
        return PreparedImageLayout {
            estimated_bytes,
            live_source,
            staging_align,
            pack_plan,
        };
    }

    let resolved = resolve_surface_desc_for_resource(&cand.desc, cand.gpu_va, layout_calc);
    let live_source = match (&cand.source, resolved, layout_calc) {
        (ImageSourceInput::LiveUma, Some((surface_desc, aligned_va)), Some(calc)) => calc
            .compute_layout(&surface_desc)
            .ok()
            .map(|layout| (layout.total_bytes.min(cand.byte_size), aligned_va)),
        _ => None,
    };
    let estimated_bytes = match &cand.source {
        ImageSourceInput::PreRead(pre) => u64::try_from(pre.len()).unwrap_or(cand.byte_size),
        ImageSourceInput::LiveUma => live_source.map_or(cand.byte_size, |(req, _)| req),
    };
    let pack_plan = match (staging_align, resolved, layout_calc) {
        (Some(align), Some((surface_desc, _)), Some(_)) => {
            build_tiled_image_plan(&cand.desc, cand.gpu_image, surface_desc, align)
                .map(ImagePackPlan::Tiled)
        }
        _ => None,
    };
    PreparedImageLayout {
        estimated_bytes,
        live_source,
        staging_align,
        pack_plan,
    }
}

pub(crate) fn prepare_image_layouts(
    candidates: &[UmaImageCandidate],
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> Result<Vec<PreparedImageLayout>, D3D12XError> {
    run_indexed_parallel(candidates, |cand| {
        Ok(prepare_single_image_layout(cand, layout_calc))
    })
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "tests_uma_image_layout.rs"]
mod tests;
