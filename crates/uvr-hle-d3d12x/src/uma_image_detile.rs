// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::num::NonZeroUsize;

use uvr_actor::fork_join_all;
use uvr_runtime_core::{LinearSubresourcePitch, RuntimeError, SurfaceLayoutCalculator};

use crate::uma_image_layout::{LinearImagePlan, TiledImagePlan};

pub(crate) fn pack_linear_into_slice(
    plan: &LinearImagePlan,
    src_bytes: &[u8],
    dst_bytes: &mut [u8],
) {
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

pub(crate) fn detile_tiled_jobs(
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
