// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::num::NonZeroUsize;
use std::time::Instant;

use uvr_actor::fork_join_all;

use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel, worker_count};
use crate::uma_image_detile::{detile_tiled_jobs, pack_linear_into_slice};
use crate::uma_image_layout::{ImagePackPlan, PreparedImageLayout, prepare_image_layouts};
use crate::uma_image_source_read::{
    CandidateSource, ImagePackContext, ReadyImage, prepare_candidate_source,
};
use crate::uma_image_subresources::{
    PackedSubresource, SubresourceScan, compact_changed_subresources,
};
use crate::uma_image_sync::{
    ImageDigestCommit, ImageSourceInput, ImageUnreadableCommit, PackedUmaImages, UmaImageCandidate,
};
use crate::uma_readable_run::has_any_readable_uma_page;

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
        scan: SubresourceScan,
    },
    Unreadable(ImageUnreadableCommit),
    Skip,
}

const fn skip_or_unreadable(cand: &UmaImageCandidate) -> Phase2Outcome {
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

fn execute_write_job(
    cand: &UmaImageCandidate,
    layout: &PreparedImageLayout,
    ctx: &ImagePackContext<'_>,
    job: &WriteJob<'_>,
    dst_slice: &mut [u8],
    inner_workers: NonZeroUsize,
) -> Phase2Outcome {
    let Some(plan) = &layout.pack_plan else {
        return skip_or_unreadable(cand);
    };
    match plan {
        _ if job.ready.is_zero => {}
        ImagePackPlan::Linear(linear) => {
            pack_linear_into_slice(linear, job.ready.src_bytes.as_ref(), dst_slice);
        }
        ImagePackPlan::Tiled(tiled) => {
            let Some(calc) = ctx.layout_calc else {
                return skip_or_unreadable(cand);
            };
            if let Err(err) = detile_tiled_jobs(
                calc,
                tiled,
                job.ready.src_bytes.as_ref(),
                dst_slice,
                inner_workers,
            ) {
                eprintln!(
                    "uvr-hle-d3d12x: tiled image detile failed for va=0x{:x}: {err}",
                    cand.gpu_va
                );
                return skip_or_unreadable(cand);
            }
        }
    }
    Phase2Outcome::Packed {
        idx: job.ready.idx,
        base_offset: job.base_offset,
        digest: job.ready.digest,
        scan: plan.scan_packed_subresources(dst_slice),
    }
}

struct CollectedWriteJobs<'a> {
    write_jobs: Vec<WriteJob<'a>>,
    unchanged_commits: Vec<ImageDigestCommit>,
    unreadable_commits: Vec<ImageUnreadableCommit>,
    hashed_unchanged: u64,
    end_offset: usize,
}

fn collect_write_jobs<'a>(
    phase1: Vec<CandidateSource<'a>>,
    layouts: &[PreparedImageLayout],
    initial_len: usize,
) -> Result<CollectedWriteJobs<'a>, D3D12XError> {
    let mut cursor = initial_len;
    let mut write_jobs = Vec::new();
    let mut unchanged_commits = Vec::new();
    let mut unreadable_commits = Vec::new();
    let mut hashed_unchanged = 0u64;
    for outcome in phase1 {
        match outcome {
            CandidateSource::Ready(ready) => {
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
            CandidateSource::Unchanged(commit) => {
                hashed_unchanged += 1;
                unchanged_commits.extend(commit);
            }
            CandidateSource::Unreadable(commit) => unreadable_commits.push(commit),
            CandidateSource::Skip => {}
        }
    }
    Ok(CollectedWriteJobs {
        write_jobs,
        unchanged_commits,
        unreadable_commits,
        hashed_unchanged,
        end_offset: cursor,
    })
}

fn collect_changed_subresources(
    phase2: Vec<(usize, Phase2Outcome)>,
    candidates: &[UmaImageCandidate],
    layouts: &[PreparedImageLayout],
    digest_commits: &mut Vec<ImageDigestCommit>,
    unreadable_commits: &mut Vec<ImageUnreadableCommit>,
) -> Vec<PackedSubresource> {
    let mut changed = Vec::new();
    for (_, outcome) in phase2 {
        match outcome {
            Phase2Outcome::Packed {
                idx,
                base_offset,
                digest,
                scan,
            } => {
                let cand = &candidates[idx];
                let layout = &layouts[idx];
                let (Some(align), Some(plan)) = (layout.staging_align, layout.pack_plan.as_ref())
                else {
                    continue;
                };
                let previous = cand.last_subresource_digests.as_deref().unwrap_or_default();
                let changed_before = changed.len();
                for (sub_idx, (offset, byte_len, upload)) in plan.packed_subresources().enumerate()
                {
                    if previous.get(sub_idx) != Some(&scan.digests[sub_idx]) {
                        changed.push(PackedSubresource {
                            upload,
                            byte_offset: base_offset + offset,
                            byte_len,
                            align,
                            is_zero: scan.zero_flags[sub_idx],
                        });
                    }
                }
                digest_commits.push(ImageDigestCommit {
                    resource_handle: cand.resource_handle,
                    image: cand.gpu_image,
                    dirty_generation: cand.dirty_generation,
                    digest,
                    subresource_digests: Some(scan.digests),
                    uploaded: changed.len() > changed_before,
                });
            }
            Phase2Outcome::Unreadable(commit) => unreadable_commits.push(commit),
            Phase2Outcome::Skip => {}
        }
    }
    changed
}

fn pack_admitted_group(
    admitted: &[(usize, Option<u64>)],
    candidates: &[UmaImageCandidate],
    layouts: &[PreparedImageLayout],
    ctx: &ImagePackContext<'_>,
    bytes: &mut Vec<u8>,
) -> Result<PackedUmaImages, D3D12XError> {
    if admitted.is_empty() {
        return Ok(PackedUmaImages::default());
    }
    let phase1 = run_indexed_parallel(admitted, |&(idx, admitted_bytes)| {
        prepare_candidate_source(idx, &candidates[idx], &layouts[idx], ctx, admitted_bytes)
    })?;
    let initial_len = bytes.len();
    let CollectedWriteJobs {
        write_jobs,
        unchanged_commits: mut digest_commits,
        mut unreadable_commits,
        hashed_unchanged,
        end_offset: final_len,
    } = collect_write_jobs(phase1, layouts, initial_len)?;
    let Some(job_count) = NonZeroUsize::new(write_jobs.len()) else {
        return Ok(PackedUmaImages {
            digest_commits,
            unreadable_commits,
            hashed_unchanged,
            ..PackedUmaImages::default()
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
            ctx,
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

    let changed = collect_changed_subresources(
        phase2,
        candidates,
        layouts,
        &mut digest_commits,
        &mut unreadable_commits,
    );
    let uploads = compact_changed_subresources(bytes, initial_len, changed)?;
    Ok(PackedUmaImages {
        uploads,
        digest_commits,
        unreadable_commits,
        hashed_unchanged,
        background_staged_bytes: 0,
    })
}

pub(crate) fn pack_uma_image_candidates_prepared(
    candidates: &[UmaImageCandidate],
    layouts: &[PreparedImageLayout],
    ctx: &ImagePackContext<'_>,
    bytes: &mut Vec<u8>,
) -> Result<PackedUmaImages, D3D12XError> {
    if candidates.is_empty() {
        return Ok(PackedUmaImages::default());
    }
    let mut direct = Vec::new();
    let mut background = Vec::new();
    let mut unreadable_precheck = Vec::new();
    for (idx, (cand, layout)) in candidates.iter().zip(layouts).enumerate() {
        if !cand.from_resource_heap_only {
            direct.push((idx, None));
            continue;
        }
        if let Some(admitted) = cand.budget_admitted {
            background.push((idx, Some(admitted)));
            continue;
        }
        if ctx.background.is_full() {
            ctx.background.note_deferred();
            continue;
        }
        if matches!(cand.source, ImageSourceInput::LiveUma) {
            let has_readable = match layout.live_source {
                Some((required, read_va)) if required > 0 && read_va != 0 => {
                    let len = usize::try_from(required).map_err(|_| D3D12XError::OutOfMemory)?;
                    has_any_readable_uma_page(read_va, len, ctx.readability)?
                }
                _ => false,
            };
            if !has_readable {
                unreadable_precheck.push(ImageUnreadableCommit {
                    resource_handle: cand.resource_handle,
                    image: cand.gpu_image,
                    dirty_generation: cand.dirty_generation,
                });
                continue;
            }
        }
        if ctx.background.try_admit(layout.estimated_bytes) {
            background.push((idx, Some(layout.estimated_bytes)));
        }
    }
    let mut combined = pack_admitted_group(&direct, candidates, layouts, ctx, bytes)?;
    combined.unreadable_commits.extend(unreadable_precheck);
    if !background.is_empty() {
        let bg_start_len = bytes.len();
        let bg_started = Instant::now();
        let bg = pack_admitted_group(&background, candidates, layouts, ctx, bytes)?;
        ctx.background.add_elapsed(bg_started.elapsed());
        let bg_staged = u64::try_from(bytes.len().saturating_sub(bg_start_len)).unwrap_or(u64::MAX);
        combined.uploads.extend(bg.uploads);
        combined.digest_commits.extend(bg.digest_commits);
        combined.unreadable_commits.extend(bg.unreadable_commits);
        combined.hashed_unchanged += bg.hashed_unchanged;
        combined.background_staged_bytes = bg_staged;
    }
    Ok(combined)
}

pub(crate) fn pack_uma_image_candidates(
    candidates: &[UmaImageCandidate],
    ctx: &ImagePackContext<'_>,
    bytes: &mut Vec<u8>,
) -> Result<PackedUmaImages, D3D12XError> {
    if candidates.is_empty() {
        return Ok(PackedUmaImages::default());
    }
    let layouts = prepare_image_layouts(candidates, ctx.layout_calc)?;
    pack_uma_image_candidates_prepared(candidates, &layouts, ctx, bytes)
}

#[cfg(test)]
#[path = "tests_uma_image_pack.rs"]
mod tests;
