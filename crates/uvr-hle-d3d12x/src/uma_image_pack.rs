// SPDX-License-Identifier: MIT

use std::borrow::Cow;
use std::cmp::Reverse;
use std::num::NonZeroUsize;

use uvr_actor::fork_join_all;
use uvr_runtime_core::{
    LinearSubresourcePitch, PhysicalPageStore, RuntimeError, SurfaceLayoutCalculator,
};

use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel, worker_count};
use crate::uma_image_layout::{
    ImagePackPlan, LinearImagePlan, PreparedImageLayout, TiledImagePlan, prepare_image_layouts,
};
use crate::uma_image_sync::{
    ImageDigestCommit, ImageSourceInput, ImageUnreadableCommit, PackedUmaImages, UmaImageCandidate,
};
use crate::uma_read::read_live_uma_bytes;

enum Phase1Outcome<'a> {
    Ready(ReadyImage<'a>),
    Unreadable(ImageUnreadableCommit),
    Skip,
}

struct ReadyImage<'a> {
    idx: usize,
    src_bytes: Cow<'a, [u8]>,
    digest: [u8; 32],
}

struct WriteJob<'a> {
    ready: ReadyImage<'a>,
    base_offset: usize,
    end_offset: usize,
}

enum Phase2Outcome {
    Packed {
        idx: usize,
        base_offset: usize,
        digest: [u8; 32],
    },
    Unreadable(ImageUnreadableCommit),
    Skip,
}

const fn skip_or_unreadable_p1<'a>(cand: &UmaImageCandidate) -> Phase1Outcome<'a> {
    if cand.from_resource_heap_only {
        Phase1Outcome::Unreadable(ImageUnreadableCommit {
            resource_handle: cand.resource_handle,
            image: cand.gpu_image,
            dirty_generation: cand.dirty_generation,
        })
    } else {
        Phase1Outcome::Skip
    }
}

const fn skip_or_unreadable_p2(cand: &UmaImageCandidate) -> Phase2Outcome {
    if cand.from_resource_heap_only {
        Phase2Outcome::Unreadable(ImageUnreadableCommit {
            resource_handle: cand.resource_handle,
            image: cand.gpu_image,
            dirty_generation: cand.dirty_generation,
        })
    } else {
        Phase2Outcome::Skip
    }
}

fn prepare_candidate_source<'a>(
    idx: usize,
    cand: &'a UmaImageCandidate,
    layout: &PreparedImageLayout,
    has_layout_calc: bool,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Phase1Outcome<'a>, D3D12XError> {
    let src_bytes: Cow<'a, [u8]> = match &cand.source {
        ImageSourceInput::PreRead(pre) => Cow::Borrowed(pre.as_slice()),
        ImageSourceInput::LiveUma => {
            let Some((required, read_va)) = layout.live_source else {
                return Ok(skip_or_unreadable_p1(cand));
            };
            let len = usize::try_from(required).map_err(|_| D3D12XError::OutOfMemory)?;
            if len == 0 || read_va == 0 {
                return Ok(skip_or_unreadable_p1(cand));
            }
            let Some(live) = read_live_uma_bytes(read_va, len, page_store)? else {
                return Ok(skip_or_unreadable_p1(cand));
            };
            Cow::Owned(live)
        }
    };
    let digest = *blake3::hash(src_bytes.as_ref()).as_bytes();
    if !cand.cpu_image_dirty && cand.last_digest == Some(digest) {
        return Ok(Phase1Outcome::Skip);
    }
    if layout.staging_align.is_none() {
        return Ok(skip_or_unreadable_p1(cand));
    }
    match &layout.pack_plan {
        Some(ImagePackPlan::Linear(plan)) => {
            if src_bytes.len() < plan.min_src_len {
                return Ok(skip_or_unreadable_p1(cand));
            }
        }
        Some(ImagePackPlan::Tiled(_)) => {
            if !has_layout_calc {
                return Ok(skip_or_unreadable_p1(cand));
            }
        }
        None => return Ok(skip_or_unreadable_p1(cand)),
    }
    Ok(Phase1Outcome::Ready(ReadyImage {
        idx,
        src_bytes,
        digest,
    }))
}

fn pack_linear_into_slice(plan: &LinearImagePlan, src_bytes: &[u8], dst_bytes: &mut [u8]) {
    for sub in &plan.subresources {
        let src = &src_bytes[sub.src_off..sub.src_off + sub.src_len];
        let dst = &mut dst_bytes[sub.dst_off..sub.dst_off + sub.dst_len];
        if let Some(tight) = sub.tight {
            let mut dst_cursor = 0usize;
            for z in 0..tight.depth {
                let z_base = z * tight.slice_pitch;
                for y in 0..tight.elem_rows {
                    let row_start = z_base + y * tight.row_pitch;
                    dst[dst_cursor..dst_cursor + tight.raw_row]
                        .copy_from_slice(&src[row_start..row_start + tight.raw_row]);
                    dst_cursor += tight.raw_row;
                }
            }
        } else {
            dst.copy_from_slice(src);
        }
    }
}

fn try_detile_jobs_parallel(
    calc: &dyn SurfaceLayoutCalculator,
    plan: &TiledImagePlan,
    src_bytes: &[u8],
    dst_bytes: &mut [u8],
    workers: NonZeroUsize,
) -> Result<Option<()>, RuntimeError> {
    let mut split_cursor = 0usize;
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
    plan: &TiledImagePlan,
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
        let start = job.dst_start;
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

fn execute_write_job(
    cand: &UmaImageCandidate,
    layout: &PreparedImageLayout,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    job: &WriteJob<'_>,
    dst_slice: &mut [u8],
    inner_workers: NonZeroUsize,
) -> Phase2Outcome {
    match &layout.pack_plan {
        Some(ImagePackPlan::Linear(plan)) => {
            pack_linear_into_slice(plan, job.ready.src_bytes.as_ref(), dst_slice);
            Phase2Outcome::Packed {
                idx: job.ready.idx,
                base_offset: job.base_offset,
                digest: job.ready.digest,
            }
        }
        Some(ImagePackPlan::Tiled(plan)) => {
            let Some(calc) = layout_calc else {
                return skip_or_unreadable_p2(cand);
            };
            match detile_tiled_jobs(
                calc,
                plan,
                job.ready.src_bytes.as_ref(),
                dst_slice,
                inner_workers,
            ) {
                Ok(()) => Phase2Outcome::Packed {
                    idx: job.ready.idx,
                    base_offset: job.base_offset,
                    digest: job.ready.digest,
                },
                Err(err) => {
                    eprintln!(
                        "uvr-hle-d3d12x: tiled image detile failed for va=0x{:x}: {err}",
                        cand.gpu_va
                    );
                    skip_or_unreadable_p2(cand)
                }
            }
        }
        None => skip_or_unreadable_p2(cand),
    }
}

fn collect_write_jobs<'a>(
    phase1: Vec<Phase1Outcome<'a>>,
    layouts: &[PreparedImageLayout],
    initial_len: usize,
) -> Result<(Vec<WriteJob<'a>>, Vec<ImageUnreadableCommit>, usize), D3D12XError> {
    let mut cursor = initial_len;
    let mut write_jobs = Vec::new();
    let mut unreadable_commits = Vec::new();
    for outcome in phase1 {
        match outcome {
            Phase1Outcome::Ready(ready) => {
                let layout = &layouts[ready.idx];
                let (Some(align), Some(plan)) = (layout.staging_align, layout.pack_plan.as_ref())
                else {
                    continue;
                };
                let base_offset = cursor
                    .checked_next_multiple_of(align)
                    .ok_or(D3D12XError::OutOfMemory)?;
                let end_offset = base_offset
                    .checked_add(plan.packed_bytes())
                    .ok_or(D3D12XError::OutOfMemory)?;
                cursor = end_offset;
                write_jobs.push(WriteJob {
                    ready,
                    base_offset,
                    end_offset,
                });
            }
            Phase1Outcome::Unreadable(commit) => unreadable_commits.push(commit),
            Phase1Outcome::Skip => {}
        }
    }
    Ok((write_jobs, unreadable_commits, cursor))
}

fn collect_phase2_packed(
    phase2: Vec<(usize, Phase2Outcome)>,
    candidates: &[UmaImageCandidate],
    layouts: &[PreparedImageLayout],
    unreadable_commits: &mut Vec<ImageUnreadableCommit>,
) -> Result<
    (
        Vec<crate::uma_image_sync::PendingImageUpload>,
        Vec<ImageDigestCommit>,
    ),
    D3D12XError,
> {
    let mut uploads = Vec::new();
    let mut digest_commits = Vec::new();
    for (_, outcome) in phase2 {
        match outcome {
            Phase2Outcome::Packed {
                idx,
                base_offset,
                digest,
            } => {
                let base_u64 = u64::try_from(base_offset).map_err(|_| D3D12XError::OutOfMemory)?;
                let cand = &candidates[idx];
                match &layouts[idx].pack_plan {
                    Some(ImagePackPlan::Linear(plan)) => {
                        for sub in &plan.subresources {
                            let mut upload = sub.upload;
                            upload.buffer_offset = base_u64
                                .checked_add(upload.buffer_offset)
                                .ok_or(D3D12XError::OutOfMemory)?;
                            uploads.push(upload);
                        }
                    }
                    Some(ImagePackPlan::Tiled(plan)) => {
                        for &sub_upload in &plan.uploads {
                            let mut upload = sub_upload;
                            upload.buffer_offset = base_u64
                                .checked_add(upload.buffer_offset)
                                .ok_or(D3D12XError::OutOfMemory)?;
                            uploads.push(upload);
                        }
                    }
                    None => continue,
                }
                digest_commits.push(ImageDigestCommit {
                    resource_handle: cand.resource_handle,
                    image: cand.gpu_image,
                    dirty_generation: cand.dirty_generation,
                    digest,
                });
            }
            Phase2Outcome::Unreadable(commit) => unreadable_commits.push(commit),
            Phase2Outcome::Skip => {}
        }
    }
    Ok((uploads, digest_commits))
}

pub(crate) fn pack_uma_image_candidates_prepared(
    candidates: &[UmaImageCandidate],
    layouts: &[PreparedImageLayout],
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> Result<PackedUmaImages, D3D12XError> {
    if candidates.is_empty() {
        return Ok(PackedUmaImages {
            uploads: Vec::new(),
            digest_commits: Vec::new(),
            unreadable_commits: Vec::new(),
        });
    }
    let indexed: Vec<usize> = (0..candidates.len()).collect();
    let has_calc = layout_calc.is_some();
    let phase1 = run_indexed_parallel(&indexed, |&idx| {
        prepare_candidate_source(idx, &candidates[idx], &layouts[idx], has_calc, page_store)
    })?;
    let initial_len = bytes.len();
    let (write_jobs, mut unreadable_commits, final_len) =
        collect_write_jobs(phase1, layouts, initial_len)?;
    let Some(job_count) = NonZeroUsize::new(write_jobs.len()) else {
        return Ok(PackedUmaImages {
            uploads: Vec::new(),
            digest_commits: Vec::new(),
            unreadable_commits,
        });
    };

    let added = final_len - initial_len;
    if initial_len == 0 {
        bytes
            .try_reserve_exact(added)
            .map_err(|_| D3D12XError::OutOfMemory)?;
    } else {
        bytes
            .try_reserve(added)
            .map_err(|_| D3D12XError::OutOfMemory)?;
    }
    bytes.resize(final_len, 0);

    let mut split_cursor = initial_len;
    let mut rest = &mut bytes[initial_len..final_len];
    let mut dispatch_jobs = Vec::with_capacity(write_jobs.len());
    for (order, job) in write_jobs.into_iter().enumerate() {
        let pad = job.base_offset - split_cursor;
        let (_, after_pad) = rest.split_at_mut(pad);
        let (dst_slice, tail) = after_pad.split_at_mut(job.end_offset - job.base_offset);
        split_cursor = job.end_offset;
        rest = tail;
        dispatch_jobs.push((order, job, dst_slice));
    }

    let total_workers = worker_count();
    let outer_workers = total_workers.min(job_count);
    let inner_workers = NonZeroUsize::new((total_workers.get() / outer_workers.get()).max(1))
        .ok_or(D3D12XError::RuntimeFault)?;
    let run_job = |(order, job, dst_slice): (usize, WriteJob<'_>, &mut [u8])| {
        let outcome = execute_write_job(
            &candidates[job.ready.idx],
            &layouts[job.ready.idx],
            layout_calc,
            &job,
            dst_slice,
            inner_workers,
        );
        (order, outcome)
    };
    let mut phase2 = if outer_workers.get() > 1 {
        dispatch_jobs.sort_unstable_by_key(|(_, job, _)| Reverse(job.end_offset - job.base_offset));
        fork_join_all(dispatch_jobs, outer_workers, run_job)
            .map_err(|_| D3D12XError::RuntimeFault)?
    } else {
        dispatch_jobs.into_iter().map(run_job).collect()
    };
    phase2.sort_unstable_by_key(|(order, _)| *order);

    let (uploads, digest_commits) =
        collect_phase2_packed(phase2, candidates, layouts, &mut unreadable_commits)?;
    if uploads.is_empty() {
        bytes.truncate(initial_len);
    }
    Ok(PackedUmaImages {
        uploads,
        digest_commits,
        unreadable_commits,
    })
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
            unreadable_commits: Vec::new(),
        });
    }
    let layouts = prepare_image_layouts(candidates, layout_calc)?;
    pack_uma_image_candidates_prepared(candidates, &layouts, layout_calc, page_store, bytes)
}

#[cfg(test)]
#[path = "tests_uma_image_pack.rs"]
mod tests;
