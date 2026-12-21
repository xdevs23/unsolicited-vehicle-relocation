// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::num::NonZeroUsize;

use crate::error::XgError;
use crate::layout::{ComputedTextureLayout, MipLayout};
use crate::swizzle_detile::detile_tiled_subresource_slices;
use crate::swizzle_eq::{SwizzleEvalParams, eval_swizzle_offset};
use crate::swizzle_lut::{RowTileSegment, TiledSubresourceLut};
use crate::tile_mode::TileMode;

fn tiled_intra_offset_bytes(
    layout: &ComputedTextureLayout,
    mip_layout: &MipLayout,
    bytes_per_element: u32,
    in_tail: bool,
    coord: [u32; 3],
    array_slice: u32,
    sample: u32,
) -> Result<u64, XgError> {
    let [x, y, z_elem] = coord;
    let tile = mip_layout.sub_tile;
    let tx = if in_tail {
        0
    } else {
        u64::from(x / tile.width)
    };
    let ty = if in_tail {
        0
    } else {
        u64::from(y / tile.height)
    };
    let tz = u64::from(z_elem / tile.depth);
    let tiles_x = if in_tail {
        1
    } else {
        u64::from(mip_layout.padded_width_elements.div_ceil(tile.width).max(1))
    };
    let tiles_y = if in_tail {
        1
    } else {
        u64::from(
            mip_layout
                .padded_height_elements
                .div_ceil(tile.height)
                .max(1),
        )
    };
    let tile_index = tz
        .checked_mul(tiles_y)
        .and_then(|v| v.checked_add(ty))
        .and_then(|v| v.checked_mul(tiles_x))
        .and_then(|v| v.checked_add(tx))
        .ok_or(XgError::Overflow)?;
    let sample_tile_bytes = tile.tile_bytes(bytes_per_element)?;
    let tile_bytes = sample_tile_bytes
        .checked_mul(u64::from(layout.sample_count))
        .ok_or(XgError::Overflow)?;
    let sample_base = u64::from(sample)
        .checked_mul(sample_tile_bytes)
        .ok_or(XgError::Overflow)?;
    let tile_base = tile_index
        .checked_mul(tile_bytes)
        .and_then(|v| v.checked_add(sample_base))
        .ok_or(XgError::Overflow)?;
    let sx = x
        .checked_add(mip_layout.mip_tail_coord[0])
        .ok_or(XgError::Overflow)?;
    let sy = y
        .checked_add(mip_layout.mip_tail_coord[1])
        .ok_or(XgError::Overflow)?;
    let sz = if layout.is_3d {
        z_elem
            .checked_add(mip_layout.mip_tail_coord[2])
            .ok_or(XgError::Overflow)?
    } else {
        array_slice
    };
    let intra_tile = eval_swizzle_offset(
        SwizzleEvalParams {
            mode: layout.swizzle,
            tile,
            bytes_per_element,
            is_3d: layout.is_3d,
            sample_count: layout.sample_count,
            pipe_bank_xor: layout.pipe_bank_xor,
        },
        [sx, sy, sz],
    )?;
    tile_base.checked_add(intra_tile).ok_or(XgError::Overflow)
}

pub fn texel_element_offset_bytes(
    layout: &ComputedTextureLayout,
    plane: u32,
    mip: u32,
    x: u32,
    y: u32,
    z: u32,
    sample: u32,
) -> Result<u64, XgError> {
    let plane_idx = usize::try_from(plane).map_err(|_| XgError::OutOfBounds)?;
    let mip_idx = usize::try_from(mip).map_err(|_| XgError::OutOfBounds)?;
    let plane_layout = layout.planes.get(plane_idx).ok_or(XgError::OutOfBounds)?;
    let mip_layout = plane_layout.mips.get(mip_idx).ok_or(XgError::OutOfBounds)?;

    if x >= mip_layout.width_elements
        || y >= mip_layout.height_elements
        || sample >= layout.sample_count
    {
        return Err(XgError::OutOfBounds);
    }

    let (array_slice, z_elem) = if layout.is_3d {
        if z >= mip_layout.depth {
            return Err(XgError::OutOfBounds);
        }
        (0u32, z)
    } else {
        if z >= layout.array_layers {
            return Err(XgError::OutOfBounds);
        }
        (z, 0u32)
    };

    let slice_index = if layout.swizzle == TileMode::Linear {
        u64::from(array_slice)
            .checked_mul(u64::from(layout.sample_count))
            .and_then(|v| v.checked_add(u64::from(sample)))
            .ok_or(XgError::Overflow)?
    } else {
        u64::from(array_slice)
    };
    let slice_base = plane_layout
        .base_offset_bytes
        .checked_add(
            slice_index
                .checked_mul(plane_layout.slice_stride_bytes)
                .ok_or(XgError::Overflow)?,
        )
        .ok_or(XgError::Overflow)?;
    let mip_base = slice_base
        .checked_add(mip_layout.macro_block_offset_bytes)
        .ok_or(XgError::Overflow)?;

    let intra = if layout.swizzle == TileMode::Linear {
        let z_off = u64::from(z_elem)
            .checked_mul(mip_layout.slice_2d_bytes)
            .ok_or(XgError::Overflow)?;
        let y_off = u64::from(y)
            .checked_mul(mip_layout.row_pitch_bytes)
            .ok_or(XgError::Overflow)?;
        let x_off = u64::from(x)
            .checked_mul(u64::from(plane_layout.bytes_per_element))
            .ok_or(XgError::Overflow)?;
        z_off
            .checked_add(y_off)
            .and_then(|v| v.checked_add(x_off))
            .ok_or(XgError::Overflow)?
    } else {
        tiled_intra_offset_bytes(
            layout,
            mip_layout,
            plane_layout.bytes_per_element,
            mip >= plane_layout.mip_tail_first_level,
            [x, y, z_elem],
            array_slice,
            sample,
        )?
    };

    mip_base.checked_add(intra).ok_or(XgError::Overflow)
}

pub struct SubresourceCopyPlan<'a> {
    pub mip_layout: &'a MipLayout,
    pub mip: u32,
    pub array_slice: u32,
    pub bpe: usize,
    pub row_bytes: usize,
    pub row_pitch: usize,
    pub slice_pitch: usize,
    pub required_linear_bytes: usize,
    pub required_tiled_bytes: usize,
}

pub fn prepare_subresource_copy(
    layout: &ComputedTextureLayout,
    plane: u32,
    subresource: u32,
    row_pitch: u64,
    slice_pitch: u64,
) -> Result<SubresourceCopyPlan<'_>, XgError> {
    let plane_idx = usize::try_from(plane).map_err(|_| XgError::OutOfBounds)?;
    let plane_layout = layout.planes.get(plane_idx).ok_or(XgError::OutOfBounds)?;
    if layout.mip_levels == 0 {
        return Err(XgError::OutOfBounds);
    }
    let mip = subresource % layout.mip_levels;
    let array_slice = subresource / layout.mip_levels;
    if array_slice >= layout.array_layers {
        return Err(XgError::OutOfBounds);
    }
    let mip_idx = usize::try_from(mip).map_err(|_| XgError::OutOfBounds)?;
    let mip_layout = plane_layout.mips.get(mip_idx).ok_or(XgError::OutOfBounds)?;

    let bpe_u64 = u64::from(plane_layout.bytes_per_element);
    let min_row_bytes_u64 = u64::from(mip_layout.width_elements)
        .checked_mul(bpe_u64)
        .ok_or(XgError::Overflow)?;
    let row_bytes = usize::try_from(min_row_bytes_u64).map_err(|_| XgError::Overflow)?;
    let row_pitch_usize = usize::try_from(row_pitch).map_err(|_| XgError::Overflow)?;
    if row_pitch < min_row_bytes_u64 {
        return Err(XgError::BufferTooSmall {
            required: row_bytes,
            provided: row_pitch_usize,
        });
    }

    let min_slice_bytes_u64 = row_pitch
        .checked_mul(u64::from(mip_layout.height_elements))
        .ok_or(XgError::Overflow)?;
    let effective_slice_pitch_u64 = if mip_layout.depth == 1 && slice_pitch == 0 {
        min_slice_bytes_u64
    } else if slice_pitch < min_slice_bytes_u64 {
        let required = usize::try_from(min_slice_bytes_u64).map_err(|_| XgError::Overflow)?;
        let provided = usize::try_from(slice_pitch).map_err(|_| XgError::Overflow)?;
        return Err(XgError::BufferTooSmall { required, provided });
    } else {
        slice_pitch
    };

    let last_slice_off = u64::from(mip_layout.depth - 1)
        .checked_mul(effective_slice_pitch_u64)
        .ok_or(XgError::Overflow)?;
    let last_row_off = u64::from(mip_layout.height_elements - 1)
        .checked_mul(row_pitch)
        .ok_or(XgError::Overflow)?;
    let required_linear_u64 = last_slice_off
        .checked_add(last_row_off)
        .and_then(|v| v.checked_add(min_row_bytes_u64))
        .ok_or(XgError::Overflow)?;

    let required_linear_bytes =
        usize::try_from(required_linear_u64).map_err(|_| XgError::Overflow)?;
    let required_tiled_bytes =
        usize::try_from(layout.total_bytes).map_err(|_| XgError::Overflow)?;
    let slice_pitch_usize =
        usize::try_from(effective_slice_pitch_u64).map_err(|_| XgError::Overflow)?;
    let bpe = usize::try_from(plane_layout.bytes_per_element).map_err(|_| XgError::Overflow)?;

    Ok(SubresourceCopyPlan {
        mip_layout,
        mip,
        array_slice,
        bpe,
        row_bytes,
        row_pitch: row_pitch_usize,
        slice_pitch: slice_pitch_usize,
        required_linear_bytes,
        required_tiled_bytes,
    })
}

pub fn for_each_subresource_copy_span(
    layout: &ComputedTextureLayout,
    plane: u32,
    plan: &SubresourceCopyPlan<'_>,
    mut copy_span: impl FnMut(usize, usize, usize) -> Result<(), XgError>,
) -> Result<(), XgError> {
    if layout.swizzle == TileMode::Linear {
        for dz in 0..plan.mip_layout.depth {
            let z_coord = if layout.is_3d { dz } else { plan.array_slice };
            let dz_usize = usize::try_from(dz).map_err(|_| XgError::Overflow)?;
            let linear_slice_base = dz_usize
                .checked_mul(plan.slice_pitch)
                .ok_or(XgError::Overflow)?;
            for y in 0..plan.mip_layout.height_elements {
                let y_usize = usize::try_from(y).map_err(|_| XgError::Overflow)?;
                let lin_off = linear_slice_base
                    .checked_add(
                        y_usize
                            .checked_mul(plan.row_pitch)
                            .ok_or(XgError::Overflow)?,
                    )
                    .ok_or(XgError::Overflow)?;
                let tiled_off_u64 =
                    texel_element_offset_bytes(layout, plane, plan.mip, 0, y, z_coord, 0)?;
                let tiled_off = usize::try_from(tiled_off_u64).map_err(|_| XgError::Overflow)?;
                copy_span(lin_off, tiled_off, plan.row_bytes)?;
            }
        }
        return Ok(());
    }

    let lut = TiledSubresourceLut::build(layout, plane, plan)?;
    for dz in 0..plan.mip_layout.depth {
        let dz_usize = usize::try_from(dz).map_err(|_| XgError::Overflow)?;
        let linear_slice_base = dz_usize
            .checked_mul(plan.slice_pitch)
            .ok_or(XgError::Overflow)?;
        let z_off = lut.z_offset(dz)?;
        let slice_tile_base = lut.slice_tile_base(dz)?;
        for y in 0..plan.mip_layout.height_elements {
            let y_usize = usize::try_from(y).map_err(|_| XgError::Overflow)?;
            let lin_row_base = linear_slice_base
                .checked_add(
                    y_usize
                        .checked_mul(plan.row_pitch)
                        .ok_or(XgError::Overflow)?,
                )
                .ok_or(XgError::Overflow)?;
            lut.for_each_row_segment(
                plan.mip_layout.width_elements,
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
                        let lin_off = lin_row_base
                            .checked_add(lin_offset)
                            .ok_or(XgError::Overflow)?;
                        let tiled_off = tile_base
                            .checked_add(intra_offset)
                            .ok_or(XgError::Overflow)?;
                        copy_span(lin_off, tiled_off, span_bytes)
                    }
                    RowTileSegment::FullTile {
                        tile_base,
                        lin_offset,
                        tile_yz_off,
                        full_x_offsets,
                        rem_x_offset,
                        rem_bytes,
                    } => {
                        let mut lin_off = lin_row_base
                            .checked_add(lin_offset)
                            .ok_or(XgError::Overflow)?;
                        for &x_off in full_x_offsets {
                            let tiled_off = tile_base
                                .checked_add(usize::from(x_off ^ tile_yz_off))
                                .ok_or(XgError::Overflow)?;
                            copy_span(lin_off, tiled_off, lut.run_bytes)?;
                            lin_off = lin_off
                                .checked_add(lut.run_bytes)
                                .ok_or(XgError::Overflow)?;
                        }
                        if rem_bytes > 0 {
                            let tiled_off = tile_base
                                .checked_add(usize::from(rem_x_offset ^ tile_yz_off))
                                .ok_or(XgError::Overflow)?;
                            copy_span(lin_off, tiled_off, rem_bytes)?;
                        }
                        Ok(())
                    }
                },
            )?;
        }
    }
    Ok(())
}

pub(crate) fn detile_subresource_slices(
    layout: &ComputedTextureLayout,
    plane: u32,
    plan: &SubresourceCopyPlan<'_>,
    tiled_src: &[u8],
    linear_dst: &mut [u8],
    max_workers: NonZeroUsize,
) -> Result<(), XgError> {
    if plan.row_bytes == 0 {
        return Ok(());
    }
    if layout.swizzle == TileMode::Linear {
        return for_each_subresource_copy_span(layout, plane, plan, |lin_off, tiled_off, len| {
            let tiled_end = tiled_off.checked_add(len).ok_or(XgError::Overflow)?;
            let lin_end = lin_off.checked_add(len).ok_or(XgError::Overflow)?;
            let src_span = tiled_src
                .get(tiled_off..tiled_end)
                .ok_or(XgError::OutOfBounds)?;
            let dst_span = linear_dst
                .get_mut(lin_off..lin_end)
                .ok_or(XgError::OutOfBounds)?;
            dst_span.copy_from_slice(src_span);
            Ok(())
        });
    }
    detile_tiled_subresource_slices(layout, plane, plan, tiled_src, linear_dst, max_workers)
}
