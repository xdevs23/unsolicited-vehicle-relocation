// SPDX-License-Identifier: MIT

use std::borrow::Cow;

use uvr_gfx_core::ImageHandle;
use uvr_runtime_core::{PhysicalPageStore, SurfaceLayoutCalculator};

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12ResourceDesc, effective_mip_levels,
    format_block_extent, format_bytes_per_element,
};
use crate::error::D3D12XError;
use crate::parallel_work::run_indexed_parallel;
use crate::resource_alloc::{is_linear_texture_layout, resolve_surface_desc_for_resource};
use crate::resource_subresource::{
    append_tight_linear_rows, compute_linear_subresource_layout, mip_dimensions,
};
use crate::uma_image_sync::{ImageDigestCommit, PackedUmaImages, PendingImageUpload};
use crate::uma_read::read_live_uma_bytes;

pub(crate) enum ImageSourceInput {
    PreRead(Vec<u8>),
    LiveUma,
}

pub(crate) struct UmaImageCandidate {
    pub gpu_image: ImageHandle,
    pub desc: D3D12ResourceDesc,
    pub gpu_va: u64,
    pub byte_size: u64,
    pub cpu_image_dirty: bool,
    pub dirty_generation: u64,
    pub last_digest: Option<[u8; 32]>,
    pub source: ImageSourceInput,
}

struct PackedSingleImage {
    align: usize,
    bytes: Vec<u8>,
    uploads: Vec<PendingImageUpload>,
    digest_commit: ImageDigestCommit,
}

const fn image_staging_align(bpe: usize) -> Option<usize> {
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

fn image_array_layers(desc: &D3D12ResourceDesc) -> u32 {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.depth_or_array_size.max(1))
    }
}

pub(crate) fn required_image_source_bytes(
    desc: &D3D12ResourceDesc,
    gpu_va: u64,
    byte_size: u64,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> Option<(u64, u64)> {
    if is_linear_texture_layout(desc) {
        let mips = effective_mip_levels(desc).max(1);
        let layers = image_array_layers(desc);
        let last = compute_linear_subresource_layout(desc, mips - 1, layers - 1)?;
        return Some((
            last.offset_bytes
                .checked_add(last.size_bytes)?
                .min(byte_size),
            gpu_va,
        ));
    }
    let (surface_desc, aligned_read_va) =
        resolve_surface_desc_for_resource(desc, gpu_va, layout_calc)?;
    let layout = layout_calc?.compute_layout(&surface_desc).ok()?;
    Some((layout.total_bytes.min(byte_size), aligned_read_va))
}

fn align_staging_offset(bytes: &[u8], align: usize) -> Option<(usize, u64)> {
    let aligned = bytes.len().checked_next_multiple_of(align)?;
    let offset = u64::try_from(aligned).ok()?;
    Some((aligned, offset))
}

fn pack_linear_image(
    desc: &D3D12ResourceDesc,
    gpu_image: ImageHandle,
    src_bytes: &[u8],
    align: usize,
    bytes: &mut Vec<u8>,
    uploads: &mut Vec<PendingImageUpload>,
) -> Option<()> {
    let mips = effective_mip_levels(desc).max(1);
    let array_layers = image_array_layers(desc);

    for array_layer in 0..array_layers {
        for mip in 0..mips {
            let sub = compute_linear_subresource_layout(desc, mip, array_layer)?;
            let src_off = usize::try_from(sub.offset_bytes).ok()?;
            let sub_len = usize::try_from(sub.size_bytes).ok()?;
            let slice = src_bytes.get(src_off..src_off.checked_add(sub_len)?)?;
            let (aligned, buffer_offset) = align_staging_offset(bytes, align)?;
            bytes.resize(aligned, 0);
            let (row_length_texels, image_height_texels) = if sub.row_pitch.is_multiple_of(sub.bpe)
            {
                let row_len =
                    u32::try_from((sub.row_pitch / sub.bpe).checked_mul(sub.block_w)?).ok()?;
                let img_h = u32::try_from(sub.elem_rows.checked_mul(sub.block_h)?).ok()?;
                bytes.extend_from_slice(slice);
                (row_len, img_h)
            } else {
                append_tight_linear_rows(&sub, slice, bytes).then_some((0, 0))?
            };
            uploads.push(PendingImageUpload {
                buffer_offset,
                row_length_texels,
                image_height_texels,
                image: gpu_image,
                mip_level: mip,
                array_layer,
                image_offset: [0, 0, 0],
                image_extent: [sub.mip_w, sub.mip_h, sub.mip_d],
            });
        }
    }
    Some(())
}

fn pack_tiled_image(
    cand: &UmaImageCandidate,
    src_bytes: &[u8],
    calc: &dyn SurfaceLayoutCalculator,
    align: usize,
    bytes: &mut Vec<u8>,
    uploads: &mut Vec<PendingImageUpload>,
) -> Option<()> {
    let desc = &cand.desc;
    let (surface_desc, _) = resolve_surface_desc_for_resource(desc, cand.gpu_va, Some(calc))?;
    let (block_w, block_h) = format_block_extent(desc.format);
    let bpe = format_bytes_per_element(desc.format);
    let mips = surface_desc.mip_levels.max(1);
    let array_layers = surface_desc.array_layers.max(1);

    for array_layer in 0..array_layers {
        for mip in 0..mips {
            let subresource = array_layer.checked_mul(mips)?.checked_add(mip)?;
            let (mip_w, mip_h, mip_d) = mip_dimensions(desc, mip)?;
            let row_pitch = u64::from(mip_w).div_ceil(block_w).checked_mul(bpe)?;
            let slice_pitch = row_pitch.checked_mul(u64::from(mip_h).div_ceil(block_h))?;
            let total_len = usize::try_from(slice_pitch.checked_mul(u64::from(mip_d))?).ok()?;
            let (aligned, buffer_offset) = align_staging_offset(bytes, align)?;
            let end = aligned.checked_add(total_len)?;
            bytes.try_reserve(end - bytes.len()).ok()?;
            bytes.resize(end, 0);
            calc.detile_subresource(
                &surface_desc,
                subresource,
                src_bytes,
                &mut bytes[aligned..end],
                row_pitch,
                slice_pitch,
            )
            .ok()?;
            uploads.push(PendingImageUpload {
                buffer_offset,
                row_length_texels: 0,
                image_height_texels: 0,
                image: cand.gpu_image,
                mip_level: mip,
                array_layer,
                image_offset: [0, 0, 0],
                image_extent: [mip_w, mip_h, mip_d],
            });
        }
    }
    Some(())
}

fn pack_single_image_candidate(
    cand: &UmaImageCandidate,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Option<PackedSingleImage>, D3D12XError> {
    let src_bytes: Cow<'_, [u8]> = match &cand.source {
        ImageSourceInput::PreRead(pre) => Cow::Borrowed(pre.as_slice()),
        ImageSourceInput::LiveUma => {
            let Some((required, read_va)) =
                required_image_source_bytes(&cand.desc, cand.gpu_va, cand.byte_size, layout_calc)
            else {
                return Ok(None);
            };
            let len = usize::try_from(required).map_err(|_| D3D12XError::OutOfMemory)?;
            if len == 0 || read_va == 0 {
                return Ok(None);
            }
            let Some(live) = read_live_uma_bytes(read_va, len, page_store)? else {
                return Ok(None);
            };
            Cow::Owned(live)
        }
    };
    let digest = *blake3::hash(src_bytes.as_ref()).as_bytes();
    if !cand.cpu_image_dirty && cand.last_digest == Some(digest) {
        return Ok(None);
    }
    let Some(bpe) = usize::try_from(format_bytes_per_element(cand.desc.format))
        .ok()
        .filter(|&v| v > 0)
    else {
        return Ok(None);
    };
    let Some(align) = image_staging_align(bpe) else {
        return Ok(None);
    };
    let mut local_bytes = Vec::new();
    let mut local_uploads = Vec::new();
    let packed = if is_linear_texture_layout(&cand.desc) {
        pack_linear_image(
            &cand.desc,
            cand.gpu_image,
            src_bytes.as_ref(),
            align,
            &mut local_bytes,
            &mut local_uploads,
        )
    } else {
        layout_calc.and_then(|calc| {
            pack_tiled_image(
                cand,
                src_bytes.as_ref(),
                calc,
                align,
                &mut local_bytes,
                &mut local_uploads,
            )
        })
    };
    if packed.is_none() {
        return Ok(None);
    }
    Ok(Some(PackedSingleImage {
        align,
        bytes: local_bytes,
        uploads: local_uploads,
        digest_commit: ImageDigestCommit {
            image: cand.gpu_image,
            dirty_generation: cand.dirty_generation,
            digest,
        },
    }))
}

pub(crate) fn pack_uma_image_candidates(
    candidates: &[UmaImageCandidate],
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> Result<PackedUmaImages, D3D12XError> {
    if candidates.is_empty() {
        return Ok(PackedUmaImages {
            uploads: Vec::new(),
            digest_commits: Vec::new(),
        });
    }
    let packed_list = run_indexed_parallel(candidates, |cand| {
        pack_single_image_candidate(cand, layout_calc, page_store)
    })?;
    let mut final_len = bytes.len();
    for packed in packed_list.iter().flatten() {
        final_len = final_len
            .checked_next_multiple_of(packed.align)
            .and_then(|aligned| aligned.checked_add(packed.bytes.len()))
            .ok_or(D3D12XError::OutOfMemory)?;
    }
    bytes
        .try_reserve(final_len - bytes.len())
        .map_err(|_| D3D12XError::OutOfMemory)?;
    let mut uploads = Vec::new();
    let mut digest_commits = Vec::new();
    for packed in packed_list.into_iter().flatten() {
        let (aligned, base_offset) =
            align_staging_offset(bytes, packed.align).ok_or(D3D12XError::OutOfMemory)?;
        bytes.resize(aligned, 0);
        bytes.extend_from_slice(&packed.bytes);
        for mut upload in packed.uploads {
            upload.buffer_offset = base_offset
                .checked_add(upload.buffer_offset)
                .ok_or(D3D12XError::OutOfMemory)?;
            uploads.push(upload);
        }
        digest_commits.push(packed.digest_commit);
    }
    Ok(PackedUmaImages {
        uploads,
        digest_commits,
    })
}
