// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::num::NonZeroUsize;

use uvr_actor::fork_join_all;

use crate::error::XgError;
use crate::layout::ComputedTextureLayout;
use crate::swizzle::SubresourceCopyPlan;
use crate::swizzle_lut::{RowTileSegment, TiledSubresourceLut};

#[derive(Clone, Copy)]
struct LinearRowLayout {
    width_elements: u32,
    row_pitch: usize,
    row_bytes: usize,
}

struct DetileBand<'a> {
    dz: u32,
    y_start: u32,
    y_end: u32,
    dst: &'a mut [u8],
}

#[inline]
fn copy_tile_spans_fixed<const SPAN: usize>(
    tile_slice: &[u8],
    dst_row: &mut [u8],
    x_offsets: &[u16],
    tile_yz_off: u16,
) -> Result<(), XgError> {
    let (dst_chunks, _) = dst_row.as_chunks_mut::<SPAN>();
    for (dst_chunk, &x_off) in dst_chunks.iter_mut().zip(x_offsets.iter()) {
        let intra = usize::from(x_off ^ tile_yz_off);
        let end = intra.checked_add(SPAN).ok_or(XgError::Overflow)?;
        let src_chunk = tile_slice.get(intra..end).ok_or(XgError::OutOfBounds)?;
        dst_chunk.copy_from_slice(src_chunk);
    }
    Ok(())
}

#[inline]
fn copy_tile_spans(
    tile_slice: &[u8],
    dst_row: &mut [u8],
    x_offsets: &[u16],
    tile_yz_off: u16,
    span_bytes: usize,
) -> Result<(), XgError> {
    match span_bytes {
        32 => copy_tile_spans_fixed::<32>(tile_slice, dst_row, x_offsets, tile_yz_off),
        16 => copy_tile_spans_fixed::<16>(tile_slice, dst_row, x_offsets, tile_yz_off),
        8 => copy_tile_spans_fixed::<8>(tile_slice, dst_row, x_offsets, tile_yz_off),
        4 => copy_tile_spans_fixed::<4>(tile_slice, dst_row, x_offsets, tile_yz_off),
        2 => copy_tile_spans_fixed::<2>(tile_slice, dst_row, x_offsets, tile_yz_off),
        1 => copy_tile_spans_fixed::<1>(tile_slice, dst_row, x_offsets, tile_yz_off),
        _ => {
            for (dst_chunk, &x_off) in dst_row.chunks_exact_mut(span_bytes).zip(x_offsets.iter()) {
                let intra = usize::from(x_off ^ tile_yz_off);
                let end = intra.checked_add(span_bytes).ok_or(XgError::Overflow)?;
                let src_chunk = tile_slice.get(intra..end).ok_or(XgError::OutOfBounds)?;
                dst_chunk.copy_from_slice(src_chunk);
            }
            Ok(())
        }
    }
}

fn detile_row_band(
    lut: &TiledSubresourceLut,
    tiled_src: &[u8],
    row_layout: LinearRowLayout,
    band: &mut DetileBand<'_>,
) -> Result<(), XgError> {
    let z_off = lut.z_offset(band.dz)?;
    let slice_tile_base = lut.slice_tile_base(band.dz)?;
    for (local_y, y) in (band.y_start..band.y_end).enumerate() {
        let row_start = local_y
            .checked_mul(row_layout.row_pitch)
            .ok_or(XgError::Overflow)?;
        let row_end = row_start
            .checked_add(row_layout.row_bytes)
            .ok_or(XgError::Overflow)?;
        let lin_row = band
            .dst
            .get_mut(row_start..row_end)
            .ok_or(XgError::OutOfBounds)?;
        lut.for_each_row_segment(
            row_layout.width_elements,
            y,
            slice_tile_base,
            z_off,
            |seg| match seg {
                RowTileSegment::TailSpan {
                    tile_base,
                    intra_offset,
                    lin_offset,
                    span_bytes,
                } => {
                    let src_start = tile_base
                        .checked_add(intra_offset)
                        .ok_or(XgError::Overflow)?;
                    let src_end = src_start.checked_add(span_bytes).ok_or(XgError::Overflow)?;
                    let src_span = tiled_src
                        .get(src_start..src_end)
                        .ok_or(XgError::OutOfBounds)?;
                    let dst_end = lin_offset
                        .checked_add(span_bytes)
                        .ok_or(XgError::Overflow)?;
                    let dst_span = lin_row
                        .get_mut(lin_offset..dst_end)
                        .ok_or(XgError::OutOfBounds)?;
                    dst_span.copy_from_slice(src_span);
                    Ok(())
                }
                RowTileSegment::FullTile {
                    tile_base,
                    lin_offset,
                    tile_yz_off,
                    full_x_offsets,
                    rem_x_offset,
                    rem_bytes,
                } => {
                    let tile_end = tile_base
                        .checked_add(lut.sample_tile_bytes)
                        .ok_or(XgError::Overflow)?;
                    let tile_slice = tiled_src
                        .get(tile_base..tile_end)
                        .ok_or(XgError::OutOfBounds)?;
                    let full_bytes = full_x_offsets
                        .len()
                        .checked_mul(lut.run_bytes)
                        .ok_or(XgError::Overflow)?;
                    let full_end = lin_offset
                        .checked_add(full_bytes)
                        .ok_or(XgError::Overflow)?;
                    let dst_full = lin_row
                        .get_mut(lin_offset..full_end)
                        .ok_or(XgError::OutOfBounds)?;
                    copy_tile_spans(
                        tile_slice,
                        dst_full,
                        full_x_offsets,
                        tile_yz_off,
                        lut.run_bytes,
                    )?;
                    if rem_bytes > 0 {
                        let intra = usize::from(rem_x_offset ^ tile_yz_off);
                        let src_end = intra.checked_add(rem_bytes).ok_or(XgError::Overflow)?;
                        let src_rem = tile_slice.get(intra..src_end).ok_or(XgError::OutOfBounds)?;
                        let rem_end = full_end.checked_add(rem_bytes).ok_or(XgError::Overflow)?;
                        let dst_rem = lin_row
                            .get_mut(full_end..rem_end)
                            .ok_or(XgError::OutOfBounds)?;
                        dst_rem.copy_from_slice(src_rem);
                    }
                    Ok(())
                }
            },
        )?;
    }
    Ok(())
}

fn detile_sequential(
    lut: &TiledSubresourceLut,
    tiled_src: &[u8],
    row_layout: LinearRowLayout,
    plan: &SubresourceCopyPlan<'_>,
    linear_active: &mut [u8],
) -> Result<(), XgError> {
    let height = plan.mip_layout.height_elements;
    for (dz_usize, slice_buf) in linear_active.chunks_mut(plan.slice_pitch).enumerate() {
        let dz = u32::try_from(dz_usize).map_err(|_| XgError::Overflow)?;
        detile_row_band(
            lut,
            tiled_src,
            row_layout,
            &mut DetileBand {
                dz,
                y_start: 0,
                y_end: height,
                dst: slice_buf,
            },
        )?;
    }
    Ok(())
}

fn build_detile_bands<'a>(
    lut: &TiledSubresourceLut,
    plan: &SubresourceCopyPlan<'_>,
    linear_active: &'a mut [u8],
    workers: usize,
) -> Result<Vec<DetileBand<'a>>, XgError> {
    let height = plan.mip_layout.height_elements;
    let depth = plan.mip_layout.depth;
    let depth_usize = usize::try_from(depth).map_err(|_| XgError::Overflow)?;
    let height_usize = usize::try_from(height).map_err(|_| XgError::Overflow)?;
    let mut tasks = Vec::new();
    if depth_usize >= workers || lut.in_tail {
        for (dz_usize, slice_buf) in linear_active.chunks_mut(plan.slice_pitch).enumerate() {
            let dz = u32::try_from(dz_usize).map_err(|_| XgError::Overflow)?;
            tasks.push(DetileBand {
                dz,
                y_start: 0,
                y_end: height,
                dst: slice_buf,
            });
        }
        return Ok(tasks);
    }

    let bands_per_slice = workers.div_ceil(depth_usize);
    let tile_rows_total = height.div_ceil(lut.tile_height);
    let bands_u32 = u32::try_from(bands_per_slice.min(height_usize))
        .map_err(|_| XgError::Overflow)?
        .max(1);
    let band_rows = if tile_rows_total >= 2 {
        tile_rows_total
            .div_ceil(bands_u32)
            .max(1)
            .saturating_mul(lut.tile_height)
            .min(height)
    } else {
        height.div_ceil(bands_u32).max(1)
    };
    let band_bytes = usize::try_from(band_rows)
        .map_err(|_| XgError::Overflow)?
        .checked_mul(plan.row_pitch)
        .ok_or(XgError::Overflow)?;
    let active_slice_bytes = usize::try_from(height - 1)
        .map_err(|_| XgError::Overflow)?
        .checked_mul(plan.row_pitch)
        .and_then(|v| v.checked_add(plan.row_bytes))
        .ok_or(XgError::Overflow)?;
    for (dz_usize, slice_buf) in linear_active.chunks_mut(plan.slice_pitch).enumerate() {
        let dz = u32::try_from(dz_usize).map_err(|_| XgError::Overflow)?;
        let slice_active = slice_buf
            .get_mut(..active_slice_bytes)
            .ok_or(XgError::OutOfBounds)?;
        let mut y = 0u32;
        for band_buf in slice_active.chunks_mut(band_bytes) {
            let y_end = y.saturating_add(band_rows).min(height);
            tasks.push(DetileBand {
                dz,
                y_start: y,
                y_end,
                dst: band_buf,
            });
            y = y_end;
        }
    }
    Ok(tasks)
}

fn try_detile_parallel(
    lut: &TiledSubresourceLut,
    tiled_src: &[u8],
    row_layout: LinearRowLayout,
    plan: &SubresourceCopyPlan<'_>,
    linear_active: &mut [u8],
    worker_count: NonZeroUsize,
) -> Result<Option<()>, XgError> {
    let tasks = build_detile_bands(lut, plan, linear_active, worker_count.get())?;
    let Ok(results) = fork_join_all(tasks, worker_count, |mut band| {
        detile_row_band(lut, tiled_src, row_layout, &mut band)
    }) else {
        return Ok(None);
    };
    for result in results {
        result?;
    }
    Ok(Some(()))
}

pub(crate) fn detile_tiled_subresource_slices(
    layout: &ComputedTextureLayout,
    plane: u32,
    plan: &SubresourceCopyPlan<'_>,
    tiled_src: &[u8],
    linear_dst: &mut [u8],
    max_workers: NonZeroUsize,
) -> Result<(), XgError> {
    let lut = TiledSubresourceLut::build(layout, plane, plan)?;
    let row_layout = LinearRowLayout {
        width_elements: plan.mip_layout.width_elements,
        row_pitch: plan.row_pitch,
        row_bytes: plan.row_bytes,
    };
    let height = plan.mip_layout.height_elements;
    let depth = plan.mip_layout.depth;
    let depth_usize = usize::try_from(depth).map_err(|_| XgError::Overflow)?;
    let height_usize = usize::try_from(height).map_err(|_| XgError::Overflow)?;
    let total_payload_bytes = depth_usize
        .checked_mul(height_usize)
        .and_then(|rows| rows.checked_mul(plan.row_bytes))
        .ok_or(XgError::Overflow)?;
    let size_workers = (total_payload_bytes / lut.sample_tile_bytes).max(1);
    let workers = max_workers.get().min(size_workers);
    let linear_active = linear_dst
        .get_mut(..plan.required_linear_bytes)
        .ok_or(XgError::OutOfBounds)?;

    if let Some(worker_count) = NonZeroUsize::new(workers)
        && worker_count.get() > 1
        && !(lut.in_tail && depth <= 1)
        && try_detile_parallel(
            &lut,
            tiled_src,
            row_layout,
            plan,
            linear_active,
            worker_count,
        )?
        .is_some()
    {
        return Ok(());
    }
    detile_sequential(&lut, tiled_src, row_layout, plan, linear_active)
}
