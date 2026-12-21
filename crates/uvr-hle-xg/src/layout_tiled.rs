// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::error::XgError;
use crate::format::PlaneFormat;
use crate::layout::{
    MIP_TAIL_SUB_ALIGNMENT, MipLayout, PlaneLayout, TextureLayoutParams, align_up_u32, align_up_u64,
};
use crate::tile_mode::{TILE_4K_BYTES, TileBlockSize, TileExtent};

const BLOCK_256_2D: [(u32, u32); 5] = [(16, 16), (16, 8), (8, 8), (8, 4), (4, 4)];
const BLOCK_256_3D: [(u32, u32); 5] = [(8, 4), (4, 4), (4, 4), (4, 2), (2, 2)];

#[derive(Clone, Copy)]
struct MipExtent {
    elem_w: u32,
    elem_h: u32,
    depth: u32,
    alloc_depth: u32,
}

#[derive(Clone, Copy)]
struct TailSpec {
    tile: TileExtent,
    dims: (u32, u32),
    blk256: (u32, u32),
    max_mips: u32,
    slabs: u64,
}

const fn block_size_log2(block: TileBlockSize) -> u32 {
    match block {
        TileBlockSize::Bytes256 => 8,
        TileBlockSize::Bytes4K => 12,
        TileBlockSize::Bytes64K => 16,
    }
}

const fn max_mips_in_tail(block: TileBlockSize, use_thick: bool) -> u32 {
    let blk_log2 = block_size_log2(block);
    let effective = if use_thick {
        blk_log2 - (blk_log2 - 8) / 3
    } else {
        blk_log2
    };
    if effective <= 11 {
        1 + (1 << (effective - 9))
    } else {
        effective - 4
    }
}

fn blk256_xy(bpe: u32, use_thick: bool) -> Result<(u32, u32), XgError> {
    let idx = usize::try_from(bpe.trailing_zeros()).map_err(|_| XgError::OutOfBounds)?;
    let table = if use_thick {
        &BLOCK_256_3D
    } else {
        &BLOCK_256_2D
    };
    table.get(idx).copied().ok_or(XgError::OutOfBounds)
}

fn compute_tiled_tail_mip(
    extent: MipExtent,
    bpe: u32,
    tail: TailSpec,
    tail_idx: u32,
) -> Result<MipLayout, XgError> {
    let m = tail
        .max_mips
        .checked_sub(1)
        .and_then(|v| v.checked_sub(tail_idx))
        .ok_or(XgError::Overflow)?;
    let mip_offset = if m > 6 { 16u64 << m } else { u64::from(m) << 8 };
    let mip_x = ((mip_offset >> 9) & 1)
        | ((mip_offset >> 10) & 2)
        | ((mip_offset >> 11) & 4)
        | ((mip_offset >> 12) & 8)
        | ((mip_offset >> 13) & 16)
        | ((mip_offset >> 14) & 32);
    let mip_y = ((mip_offset >> 8) & 1)
        | ((mip_offset >> 9) & 2)
        | ((mip_offset >> 10) & 4)
        | ((mip_offset >> 11) & 8)
        | ((mip_offset >> 12) & 16)
        | ((mip_offset >> 13) & 32);
    let coord_x = u32::try_from(mip_x)
        .map_err(|_| XgError::Overflow)?
        .checked_mul(tail.blk256.0)
        .ok_or(XgError::Overflow)?;
    let coord_y = u32::try_from(mip_y)
        .map_err(|_| XgError::Overflow)?
        .checked_mul(tail.blk256.1)
        .ok_or(XgError::Overflow)?;
    let shift = tail_idx.min(31);
    let padded_w = (tail.dims.0 >> shift).max(tail.blk256.0);
    let padded_h = (tail.dims.1 >> shift).max(tail.blk256.1);
    let padded_d = extent.alloc_depth;
    let row_pitch_bytes = u64::from(padded_w)
        .checked_mul(u64::from(bpe))
        .ok_or(XgError::Overflow)?;
    let slice_2d_bytes = row_pitch_bytes
        .checked_mul(u64::from(padded_h))
        .ok_or(XgError::Overflow)?;
    let size_bytes = slice_2d_bytes
        .checked_mul(u64::from(padded_d))
        .ok_or(XgError::Overflow)?;
    let offset_in_slice_bytes = mip_offset
        .checked_mul(tail.slabs)
        .ok_or(XgError::Overflow)?;
    let alignment_bytes = u32::try_from(MIP_TAIL_SUB_ALIGNMENT).map_err(|_| XgError::Overflow)?;
    Ok(MipLayout {
        width_elements: extent.elem_w,
        height_elements: extent.elem_h,
        depth: extent.depth,
        padded_width_elements: padded_w,
        padded_height_elements: padded_h,
        padded_depth: padded_d,
        row_pitch_bytes,
        slice_2d_bytes,
        size_bytes,
        offset_in_slice_bytes,
        macro_block_offset_bytes: 0,
        mip_tail_coord: [coord_x, coord_y, 0],
        alignment_bytes,
        sub_tile: tail.tile,
    })
}

fn compute_tiled_full_mip(
    extent: MipExtent,
    bpe: u32,
    tile: TileExtent,
    tile_bytes: u64,
    slice_cursor: &mut u64,
) -> Result<MipLayout, XgError> {
    let padded_w = align_up_u32(extent.elem_w, tile.width)?;
    let padded_h = align_up_u32(extent.elem_h, tile.height)?;
    let padded_d = align_up_u32(extent.alloc_depth, tile.depth)?;
    let tile_count = u64::from(padded_w / tile.width)
        .checked_mul(u64::from(padded_h / tile.height))
        .and_then(|v| v.checked_mul(u64::from(padded_d / tile.depth)))
        .ok_or(XgError::Overflow)?;
    let size_bytes = tile_count
        .checked_mul(tile_bytes)
        .ok_or(XgError::Overflow)?;
    let row_pitch_bytes = u64::from(padded_w)
        .checked_mul(u64::from(bpe))
        .ok_or(XgError::Overflow)?;
    let slice_2d_bytes = row_pitch_bytes
        .checked_mul(u64::from(padded_h))
        .ok_or(XgError::Overflow)?;
    let offset_in_slice_bytes = *slice_cursor;
    *slice_cursor = slice_cursor
        .checked_add(size_bytes)
        .ok_or(XgError::Overflow)?;
    let alignment_bytes = u32::try_from(tile_bytes).map_err(|_| XgError::Overflow)?;
    Ok(MipLayout {
        width_elements: extent.elem_w,
        height_elements: extent.elem_h,
        depth: extent.depth,
        padded_width_elements: padded_w,
        padded_height_elements: padded_h,
        padded_depth: padded_d,
        row_pitch_bytes,
        slice_2d_bytes,
        size_bytes,
        offset_in_slice_bytes,
        macro_block_offset_bytes: offset_in_slice_bytes,
        mip_tail_coord: [0, 0, 0],
        alignment_bytes,
        sub_tile: tile,
    })
}

fn collect_mip_extents(
    params: &TextureLayoutParams,
    plane_fmt: PlaneFormat,
    use_thick: bool,
    padded_d_0: u32,
    supports_mip_tail: bool,
    tail_dims: (u32, u32),
    max_tail_mips: u32,
) -> Result<(Vec<MipExtent>, u32), XgError> {
    let mip_cap = usize::try_from(params.mip_levels).map_err(|_| XgError::Overflow)?;
    let mut extents = Vec::with_capacity(mip_cap);
    let mut mip_tail_first_level = params.mip_levels;
    for mip in 0..params.mip_levels {
        let mip_w = (params.width >> mip).max(1);
        let mip_h = (params.height >> mip).max(1);
        let mip_d = if params.is_3d {
            (params.depth >> mip).max(1)
        } else {
            1
        };
        let elem_w = mip_w.div_ceil(plane_fmt.block_width);
        let elem_h = mip_h.div_ceil(plane_fmt.block_height);
        if mip_tail_first_level == params.mip_levels
            && supports_mip_tail
            && elem_w <= tail_dims.0
            && elem_h <= tail_dims.1
            && (params.mip_levels - mip) <= max_tail_mips
        {
            mip_tail_first_level = mip;
        }
        extents.push(MipExtent {
            elem_w,
            elem_h,
            depth: mip_d,
            alloc_depth: if use_thick { padded_d_0 } else { mip_d },
        });
    }
    Ok((extents, mip_tail_first_level))
}

pub(crate) fn compute_tiled_plane(
    params: &TextureLayoutParams,
    usage: u32,
    plane_fmt: PlaneFormat,
    base_offset_bytes: u64,
    block: TileBlockSize,
) -> Result<PlaneLayout, XgError> {
    let bpe = plane_fmt.bytes_per_element;
    let tile_bytes = block.byte_size();
    let tile =
        TileExtent::for_mode_samples(params.swizzle, bpe, params.is_3d, params.sample_count)?;
    let use_thick = params.swizzle.is_thick_3d(params.is_3d);
    let supports_mip_tail =
        params.mip_levels > 1 && tile_bytes >= TILE_4K_BYTES && params.sample_count == 1;
    let tail_dims = if !use_thick || matches!(block, TileBlockSize::Bytes64K) {
        (tile.width / 2, tile.height)
    } else {
        (tile.width, tile.height / 2)
    };
    let max_tail_mips = if supports_mip_tail {
        max_mips_in_tail(block, use_thick)
    } else {
        0
    };
    let padded_d_0 = if use_thick {
        align_up_u32(params.depth, tile.depth)?
    } else {
        params.depth
    };
    let (extents, mip_tail_first_level) = collect_mip_extents(
        params,
        plane_fmt,
        use_thick,
        padded_d_0,
        supports_mip_tail,
        tail_dims,
        max_tail_mips,
    )?;

    let first_tail_usize = usize::try_from(mip_tail_first_level).map_err(|_| XgError::Overflow)?;
    let tail_slabs = if mip_tail_first_level < params.mip_levels {
        if use_thick {
            u64::from(padded_d_0 / tile.depth)
        } else if params.is_3d {
            let first_depth = extents
                .get(first_tail_usize)
                .ok_or(XgError::OutOfBounds)?
                .depth;
            u64::from(first_depth)
        } else {
            1
        }
    } else {
        0
    };

    let mut macro_block_cursor = tile_bytes
        .checked_mul(tail_slabs)
        .ok_or(XgError::Overflow)?;
    let mut mips = vec![None; extents.len()];

    for mip in (0..mip_tail_first_level).rev() {
        let mip_idx = usize::try_from(mip).map_err(|_| XgError::Overflow)?;
        let extent = *extents.get(mip_idx).ok_or(XgError::OutOfBounds)?;
        let layout =
            compute_tiled_full_mip(extent, bpe, tile, tile_bytes, &mut macro_block_cursor)?;
        let slot = mips.get_mut(mip_idx).ok_or(XgError::OutOfBounds)?;
        *slot = Some(layout);
    }

    if mip_tail_first_level < params.mip_levels {
        let tail = TailSpec {
            tile,
            dims: tail_dims,
            blk256: blk256_xy(bpe, use_thick)?,
            max_mips: max_tail_mips,
            slabs: tail_slabs,
        };
        for mip in mip_tail_first_level..params.mip_levels {
            let mip_idx = usize::try_from(mip).map_err(|_| XgError::Overflow)?;
            let extent = *extents.get(mip_idx).ok_or(XgError::OutOfBounds)?;
            let layout = compute_tiled_tail_mip(extent, bpe, tail, mip - mip_tail_first_level)?;
            let slot = mips.get_mut(mip_idx).ok_or(XgError::OutOfBounds)?;
            *slot = Some(layout);
        }
    }

    let resolved_mips: Vec<MipLayout> = mips
        .into_iter()
        .map(|entry| entry.ok_or(XgError::OutOfBounds))
        .collect::<Result<_, _>>()?;
    let slice_stride_bytes = align_up_u64(macro_block_cursor, tile_bytes)?;
    let size_bytes = slice_stride_bytes
        .checked_mul(u64::from(params.array_layers))
        .ok_or(XgError::Overflow)?;

    Ok(PlaneLayout {
        usage,
        base_offset_bytes,
        size_bytes,
        slice_stride_bytes,
        base_alignment_bytes: tile_bytes,
        bytes_per_element: bpe,
        plane_format: plane_fmt,
        mip_tail_first_level,
        mips: resolved_mips,
    })
}
