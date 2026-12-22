// SPDX-License-Identifier: MIT

use std::borrow::Cow;
use std::cmp::Reverse;
use std::num::NonZeroUsize;

use uvr_actor::fork_join_all;
use uvr_gfx_core::ImageHandle;
use uvr_runtime_core::{
    LinearSubresourcePitch, PhysicalPageStore, RuntimeError, SurfaceDesc, SurfaceLayoutCalculator,
};

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12ResourceDesc, effective_mip_levels,
    format_block_extent, format_bytes_per_element,
};
use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel_with_workers, worker_count};
use crate::resource_alloc::{is_linear_texture_layout, resolve_surface_desc_for_resource};
use crate::resource_subresource::{
    append_tight_linear_rows, compute_linear_subresource_layout, mip_dimensions,
};
use crate::uma_image_sync::{
    ImageDigestCommit, ImageSourceInput, ImageUnreadableCommit, PackedUmaImages,
    PendingImageUpload, UmaImageCandidate,
};
use crate::uma_read::read_live_uma_bytes;

enum SingleImagePackOutcome {
    Packed(PackedSingleImage),
    Unreadable(ImageUnreadableCommit),
    Skip,
}

struct PackedSingleImage {
    align: usize,
    bytes: Vec<u8>,
    uploads: Vec<PendingImageUpload>,
    digest_commit: ImageDigestCommit,
}

struct TiledSubresourceJob {
    subresource: u32,
    row_pitch: u64,
    slice_pitch: u64,
    dst_start: usize,
    dst_len: usize,
}

struct TiledDetilePlan {
    surface_desc: SurfaceDesc,
    jobs: Vec<TiledSubresourceJob>,
    base_len: usize,
    total_detile_bytes: usize,
    max_sub_bytes: usize,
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

fn try_detile_jobs_parallel(
    calc: &dyn SurfaceLayoutCalculator,
    plan: &TiledDetilePlan,
    src_bytes: &[u8],
    dst_bytes: &mut [u8],
    workers: NonZeroUsize,
) -> Result<Option<()>, RuntimeError> {
    let mut split_cursor = plan.base_len;
    let mut rest = dst_bytes;
    let mut work_items = Vec::with_capacity(plan.jobs.len());
    for job in &plan.jobs {
        let pad = job.dst_start - split_cursor;
        let (_, after_pad) = rest.split_at_mut(pad);
        let (sub_dst, tail) = after_pad.split_at_mut(job.dst_len);
        split_cursor = job.dst_start + job.dst_len;
        rest = tail;
        work_items.push((job, sub_dst));
    }
    work_items.sort_unstable_by_key(|(job, _)| Reverse(job.dst_len));
    let Ok(results) = fork_join_all(work_items, workers, |(job, sub_dst)| {
        calc.detile_subresource_with_workers(
            &plan.surface_desc,
            job.subresource,
            src_bytes,
            sub_dst,
            LinearSubresourcePitch {
                row_pitch: job.row_pitch,
                slice_pitch: job.slice_pitch,
            },
            NonZeroUsize::MIN,
        )
    }) else {
        return Ok(None);
    };
    for result in results {
        result?;
    }
    Ok(Some(()))
}

fn detile_tiled_jobs(
    calc: &dyn SurfaceLayoutCalculator,
    plan: &TiledDetilePlan,
    src_bytes: &[u8],
    dst_bytes: &mut [u8],
    inner_workers: NonZeroUsize,
) -> Result<(), RuntimeError> {
    let sub_workers = if inner_workers.get() > 1
        && plan.jobs.len() > 1
        && plan.max_sub_bytes <= plan.total_detile_bytes / 2
    {
        if try_detile_jobs_parallel(calc, plan, src_bytes, dst_bytes, inner_workers)?.is_some() {
            return Ok(());
        }
        NonZeroUsize::MIN
    } else {
        inner_workers
    };
    for job in &plan.jobs {
        let start = job.dst_start - plan.base_len;
        let end = start + job.dst_len;
        calc.detile_subresource_with_workers(
            &plan.surface_desc,
            job.subresource,
            src_bytes,
            &mut dst_bytes[start..end],
            LinearSubresourcePitch {
                row_pitch: job.row_pitch,
                slice_pitch: job.slice_pitch,
            },
            sub_workers,
        )?;
    }
    Ok(())
}

fn pack_tiled_image(
    cand: &UmaImageCandidate,
    src_bytes: &[u8],
    calc: &dyn SurfaceLayoutCalculator,
    align: usize,
    inner_workers: NonZeroUsize,
    bytes: &mut Vec<u8>,
    uploads: &mut Vec<PendingImageUpload>,
) -> Result<Option<()>, RuntimeError> {
    let desc = &cand.desc;
    let Some((surface_desc, _)) = resolve_surface_desc_for_resource(desc, cand.gpu_va, Some(calc))
    else {
        return Ok(None);
    };
    let (block_w, block_h) = format_block_extent(desc.format);
    let bpe = format_bytes_per_element(desc.format);
    let mips = surface_desc.mip_levels.max(1);
    let array_layers = surface_desc.array_layers.max(1);
    let Some(total_subs) = array_layers
        .checked_mul(mips)
        .and_then(|v| usize::try_from(v).ok())
    else {
        return Ok(None);
    };
    let base_len = bytes.len();
    let mut cursor = base_len;
    let mut total_detile_bytes = 0usize;
    let mut max_sub_bytes = 0usize;
    let mut jobs = Vec::with_capacity(total_subs);

    for array_layer in 0..array_layers {
        for mip in 0..mips {
            let Some(subresource) = array_layer
                .checked_mul(mips)
                .and_then(|v| v.checked_add(mip))
            else {
                return Ok(None);
            };
            let Some((mip_w, mip_h, mip_d)) = mip_dimensions(desc, mip) else {
                return Ok(None);
            };
            let Some(row_pitch) = u64::from(mip_w).div_ceil(block_w).checked_mul(bpe) else {
                return Ok(None);
            };
            let Some(slice_pitch) = row_pitch.checked_mul(u64::from(mip_h).div_ceil(block_h))
            else {
                return Ok(None);
            };
            let Some(total_len) = slice_pitch
                .checked_mul(u64::from(mip_d))
                .and_then(|v| usize::try_from(v).ok())
            else {
                return Ok(None);
            };
            let Some(aligned) = cursor.checked_next_multiple_of(align) else {
                return Ok(None);
            };
            let Ok(buffer_offset) = u64::try_from(aligned) else {
                return Ok(None);
            };
            let Some(end) = aligned.checked_add(total_len) else {
                return Ok(None);
            };
            let Some(next_total) = total_detile_bytes.checked_add(total_len) else {
                return Ok(None);
            };
            cursor = end;
            total_detile_bytes = next_total;
            max_sub_bytes = max_sub_bytes.max(total_len);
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
                image: cand.gpu_image,
                mip_level: mip,
                array_layer,
                image_offset: [0, 0, 0],
                image_extent: [mip_w, mip_h, mip_d],
            });
        }
    }

    if bytes.try_reserve(cursor - base_len).is_err() {
        return Ok(None);
    }
    bytes.resize(cursor, 0);
    let plan = TiledDetilePlan {
        surface_desc,
        jobs,
        base_len,
        total_detile_bytes,
        max_sub_bytes,
    };
    detile_tiled_jobs(
        calc,
        &plan,
        src_bytes,
        &mut bytes[base_len..cursor],
        inner_workers,
    )?;
    Ok(Some(()))
}

const fn skip_or_unreadable(cand: &UmaImageCandidate) -> SingleImagePackOutcome {
    if cand.from_resource_heap_only {
        SingleImagePackOutcome::Unreadable(ImageUnreadableCommit {
            resource_handle: cand.resource_handle,
            image: cand.gpu_image,
            dirty_generation: cand.dirty_generation,
        })
    } else {
        SingleImagePackOutcome::Skip
    }
}

fn pack_single_image_candidate(
    cand: &UmaImageCandidate,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    page_store: Option<&dyn PhysicalPageStore>,
    inner_workers: NonZeroUsize,
) -> Result<SingleImagePackOutcome, D3D12XError> {
    let src_bytes: Cow<'_, [u8]> = match &cand.source {
        ImageSourceInput::PreRead(pre) => Cow::Borrowed(pre.as_slice()),
        ImageSourceInput::LiveUma => {
            let Some((required, read_va)) =
                required_image_source_bytes(&cand.desc, cand.gpu_va, cand.byte_size, layout_calc)
            else {
                return Ok(skip_or_unreadable(cand));
            };
            let len = usize::try_from(required).map_err(|_| D3D12XError::OutOfMemory)?;
            if len == 0 || read_va == 0 {
                return Ok(skip_or_unreadable(cand));
            }
            let Some(live) = read_live_uma_bytes(read_va, len, page_store)? else {
                return Ok(skip_or_unreadable(cand));
            };
            Cow::Owned(live)
        }
    };
    let digest = *blake3::hash(src_bytes.as_ref()).as_bytes();
    if !cand.cpu_image_dirty && cand.last_digest == Some(digest) {
        return Ok(SingleImagePackOutcome::Skip);
    }
    let Some(bpe) = usize::try_from(format_bytes_per_element(cand.desc.format))
        .ok()
        .filter(|&v| v > 0)
    else {
        return Ok(skip_or_unreadable(cand));
    };
    let Some(align) = image_staging_align(bpe) else {
        return Ok(skip_or_unreadable(cand));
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
    } else if let Some(calc) = layout_calc {
        match pack_tiled_image(
            cand,
            src_bytes.as_ref(),
            calc,
            align,
            inner_workers,
            &mut local_bytes,
            &mut local_uploads,
        ) {
            Ok(packed) => packed,
            Err(err) => {
                eprintln!(
                    "uvr-hle-d3d12x: tiled image detile failed for va=0x{:x}: {err}",
                    cand.gpu_va
                );
                None
            }
        }
    } else {
        None
    };
    if packed.is_none() {
        return Ok(skip_or_unreadable(cand));
    }
    Ok(SingleImagePackOutcome::Packed(PackedSingleImage {
        align,
        bytes: local_bytes,
        uploads: local_uploads,
        digest_commit: ImageDigestCommit {
            resource_handle: cand.resource_handle,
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
    let Some(candidate_count) = NonZeroUsize::new(candidates.len()) else {
        return Ok(PackedUmaImages {
            uploads: Vec::new(),
            digest_commits: Vec::new(),
            unreadable_commits: Vec::new(),
        });
    };
    let total_workers = worker_count();
    let outer_workers = total_workers.min(candidate_count);
    let inner_workers = NonZeroUsize::new((total_workers.get() / outer_workers.get()).max(1))
        .ok_or(D3D12XError::RuntimeFault)?;
    let outcomes = run_indexed_parallel_with_workers(candidates, outer_workers, |cand| {
        pack_single_image_candidate(cand, layout_calc, page_store, inner_workers)
    })?;
    let mut final_len = bytes.len();
    for outcome in &outcomes {
        if let SingleImagePackOutcome::Packed(packed) = outcome {
            final_len = final_len
                .checked_next_multiple_of(packed.align)
                .and_then(|aligned| aligned.checked_add(packed.bytes.len()))
                .ok_or(D3D12XError::OutOfMemory)?;
        }
    }
    bytes
        .try_reserve(final_len - bytes.len())
        .map_err(|_| D3D12XError::OutOfMemory)?;
    let (mut uploads, mut digest_commits, mut unreadable_commits) =
        (Vec::new(), Vec::new(), Vec::new());
    for outcome in outcomes {
        match outcome {
            SingleImagePackOutcome::Packed(packed) => {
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
            SingleImagePackOutcome::Unreadable(commit) => unreadable_commits.push(commit),
            SingleImagePackOutcome::Skip => {}
        }
    }
    Ok(PackedUmaImages {
        uploads,
        digest_commits,
        unreadable_commits,
    })
}

#[cfg(test)]
#[path = "tests_uma_image_pack.rs"]
mod tests;
