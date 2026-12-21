// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::error::XgError;
use crate::layout::{ComputedTextureLayout, MipLayout, PlaneLayout};
use crate::swizzle::SubresourceCopyPlan;
use crate::swizzle_eq::{
    SWIZZLE_X_BITS, SWIZZLE_Y_BITS, SWIZZLE_Z_BITS, SwizzleEvalParams, eval_swizzle_offset,
};

const X_LUT_LEN: usize = 1 << SWIZZLE_X_BITS;
const X_LUT_MASK: u32 = (1 << SWIZZLE_X_BITS) - 1;
const MAX_SPANS_PER_TILE: usize = X_LUT_LEN;

struct SubresourceTileBounds {
    mip_base: usize,
    tile_stride_bytes: usize,
    sample_tile_bytes: usize,
    sample_tile_bytes_u64: u64,
    tiles_x: usize,
    tiles_y: usize,
    in_tail: bool,
    array_slice: u32,
}

struct SwizzleBasis {
    xor_const: u16,
    basis_x: [u16; SWIZZLE_X_BITS],
    basis_y: [u16; SWIZZLE_Y_BITS],
    basis_z: [u16; SWIZZLE_Z_BITS],
}

pub(crate) enum RowTileSegment<'a> {
    FullTile {
        tile_base: usize,
        lin_offset: usize,
        tile_yz_off: u16,
        full_x_offsets: &'a [u16],
        rem_x_offset: u16,
        rem_bytes: usize,
    },
    TailSpan {
        tile_base: usize,
        intra_offset: usize,
        lin_offset: usize,
        span_bytes: usize,
    },
}

pub(crate) struct TiledSubresourceLut {
    mip_base: usize,
    tile_stride_bytes: usize,
    pub(crate) sample_tile_bytes: usize,
    tile_width: u32,
    pub(crate) tile_height: u32,
    tile_depth: u32,
    tiles_x: usize,
    tiles_y: usize,
    pub(crate) in_tail: bool,
    is_3d: bool,
    tail_coord: [u32; 3],
    array_slice: u32,
    bpe: usize,
    run_elems: u32,
    pub(crate) run_bytes: usize,
    xor_const: u16,
    basis_y: [u16; SWIZZLE_Y_BITS],
    basis_z: [u16; SWIZZLE_Z_BITS],
    g_x_lut: [u16; X_LUT_LEN],
    intra_x_offsets: [u16; MAX_SPANS_PER_TILE],
}

fn eval_u16_offset(
    params: SwizzleEvalParams,
    coord: [u32; 3],
    sample_tile_bytes: u64,
) -> Result<u16, XgError> {
    let val = eval_swizzle_offset(params, coord)?;
    if val >= sample_tile_bytes {
        return Err(XgError::OutOfBounds);
    }
    u16::try_from(val).map_err(|_| XgError::Overflow)
}

fn eval_basis<const N: usize>(basis: &[u16; N], coord: u32) -> u16 {
    let mut acc = 0u16;
    let mut bits = coord;
    for &entry in basis {
        if (bits & 1) != 0 {
            acc ^= entry;
        }
        bits >>= 1;
        if bits == 0 {
            break;
        }
    }
    acc
}

fn to_usize(v: u32) -> Result<usize, XgError> {
    usize::try_from(v).map_err(|_| XgError::Overflow)
}

fn add_usize(lhs: usize, rhs: usize) -> Result<usize, XgError> {
    lhs.checked_add(rhs).ok_or(XgError::Overflow)
}

fn mul_usize(lhs: usize, rhs: usize) -> Result<usize, XgError> {
    lhs.checked_mul(rhs).ok_or(XgError::Overflow)
}

fn check_u32_add(lhs: u32, rhs: u32) -> Result<(), XgError> {
    lhs.checked_add(rhs).map(|_| ()).ok_or(XgError::Overflow)
}

fn check_subresource_extents(
    layout: &ComputedTextureLayout,
    mip_layout: &MipLayout,
    plan: &SubresourceCopyPlan<'_>,
) -> Result<(), XgError> {
    let tile = mip_layout.sub_tile;
    if layout.sample_count == 0
        || plan.mip_layout.width_elements == 0
        || plan.mip_layout.height_elements == 0
        || plan.mip_layout.depth == 0
        || plan.mip_layout.width_elements > mip_layout.width_elements
        || plan.mip_layout.height_elements > mip_layout.height_elements
        || plan.mip_layout.depth > mip_layout.depth
        || (!layout.is_3d && plan.array_slice >= layout.array_layers)
        || tile.width == 0
        || tile.height == 0
        || tile.depth == 0
        || !tile.width.is_power_of_two()
        || tile.width > (1u32 << SWIZZLE_X_BITS)
        || tile.height > (1u32 << SWIZZLE_Y_BITS)
    {
        return Err(XgError::OutOfBounds);
    }
    check_u32_add(
        plan.mip_layout.width_elements - 1,
        mip_layout.mip_tail_coord[0],
    )?;
    check_u32_add(
        plan.mip_layout.height_elements - 1,
        mip_layout.mip_tail_coord[1],
    )?;
    if layout.is_3d {
        check_u32_add(plan.mip_layout.depth - 1, mip_layout.mip_tail_coord[2])?;
    }
    Ok(())
}

fn validate_tile_bounds(
    layout: &ComputedTextureLayout,
    plane_layout: &PlaneLayout,
    mip_layout: &MipLayout,
    plan: &SubresourceCopyPlan<'_>,
) -> Result<SubresourceTileBounds, XgError> {
    check_subresource_extents(layout, mip_layout, plan)?;
    let tile = mip_layout.sub_tile;

    let array_slice = if layout.is_3d { 0 } else { plan.array_slice };
    let mip_base_u64 = plane_layout
        .base_offset_bytes
        .checked_add(
            u64::from(array_slice)
                .checked_mul(plane_layout.slice_stride_bytes)
                .ok_or(XgError::Overflow)?,
        )
        .and_then(|v| v.checked_add(mip_layout.macro_block_offset_bytes))
        .ok_or(XgError::Overflow)?;
    let in_tail = plan.mip >= plane_layout.mip_tail_first_level;
    let col_tiles_u64 = if in_tail {
        1
    } else {
        u64::from(mip_layout.padded_width_elements.div_ceil(tile.width).max(1))
    };
    let row_tiles_u64 = if in_tail {
        1
    } else {
        u64::from(
            mip_layout
                .padded_height_elements
                .div_ceil(tile.height)
                .max(1),
        )
    };
    let sample_tile_bytes_u64 = tile.tile_bytes(plane_layout.bytes_per_element)?;
    if sample_tile_bytes_u64 == 0 {
        return Err(XgError::OutOfBounds);
    }
    let tile_stride_u64 = sample_tile_bytes_u64
        .checked_mul(u64::from(layout.sample_count))
        .ok_or(XgError::Overflow)?;
    let last_col = if in_tail {
        0
    } else {
        u64::from((plan.mip_layout.width_elements - 1) / tile.width)
    };
    let last_row = if in_tail {
        0
    } else {
        u64::from((plan.mip_layout.height_elements - 1) / tile.height)
    };
    let last_slice = if layout.is_3d {
        u64::from((plan.mip_layout.depth - 1) / tile.depth)
    } else {
        0
    };
    let max_end_u64 = last_slice
        .checked_mul(row_tiles_u64)
        .and_then(|v| v.checked_add(last_row))
        .and_then(|v| v.checked_mul(col_tiles_u64))
        .and_then(|v| v.checked_add(last_col))
        .and_then(|idx| idx.checked_mul(tile_stride_u64))
        .and_then(|v| v.checked_add(mip_base_u64))
        .and_then(|v| v.checked_add(sample_tile_bytes_u64))
        .ok_or(XgError::Overflow)?;
    if usize::try_from(max_end_u64).is_err() {
        return Err(XgError::Overflow);
    }

    Ok(SubresourceTileBounds {
        mip_base: usize::try_from(mip_base_u64).map_err(|_| XgError::Overflow)?,
        tile_stride_bytes: usize::try_from(tile_stride_u64).map_err(|_| XgError::Overflow)?,
        sample_tile_bytes: usize::try_from(sample_tile_bytes_u64).map_err(|_| XgError::Overflow)?,
        sample_tile_bytes_u64,
        tiles_x: usize::try_from(col_tiles_u64).map_err(|_| XgError::Overflow)?,
        tiles_y: usize::try_from(row_tiles_u64).map_err(|_| XgError::Overflow)?,
        in_tail,
        array_slice,
    })
}

fn build_swizzle_basis(
    params: SwizzleEvalParams,
    sample_tile_bytes_u64: u64,
) -> Result<SwizzleBasis, XgError> {
    let xor_const = eval_u16_offset(params, [0, 0, 0], sample_tile_bytes_u64)?;
    let mut basis_x = [0u16; SWIZZLE_X_BITS];
    for (bit, slot) in basis_x.iter_mut().enumerate() {
        *slot = eval_u16_offset(params, [1u32 << bit, 0, 0], sample_tile_bytes_u64)? ^ xor_const;
    }
    let mut basis_y = [0u16; SWIZZLE_Y_BITS];
    for (bit, slot) in basis_y.iter_mut().enumerate() {
        *slot = eval_u16_offset(params, [0, 1u32 << bit, 0], sample_tile_bytes_u64)? ^ xor_const;
    }
    let mut basis_z = [0u16; SWIZZLE_Z_BITS];
    for (bit, slot) in basis_z.iter_mut().enumerate() {
        *slot = eval_u16_offset(params, [0, 0, 1u32 << bit], sample_tile_bytes_u64)? ^ xor_const;
    }
    Ok(SwizzleBasis {
        xor_const,
        basis_x,
        basis_y,
        basis_z,
    })
}

fn compute_x_run_elems(
    basis: &SwizzleBasis,
    log2_bpe: u32,
    tile_width: u32,
) -> Result<u32, XgError> {
    let max_x_bits = u32::try_from(SWIZZLE_X_BITS).map_err(|_| XgError::Overflow)?;
    let max_k = tile_width
        .trailing_zeros()
        .min(max_x_bits)
        .min(16u32.saturating_sub(log2_bpe));
    let mut run_k = 0u32;
    for k in 1..=max_k {
        let prev_idx = usize::try_from(k - 1).map_err(|_| XgError::Overflow)?;
        let Some(&bx) = basis.basis_x.get(prev_idx) else {
            break;
        };
        let expected_x = 1u32 << (log2_bpe + (k - 1));
        if u32::from(bx) != expected_x {
            break;
        }
        let Ok(mask) = u16::try_from(((1u32 << k) - 1) << log2_bpe) else {
            break;
        };
        let rest_idx = usize::try_from(k).map_err(|_| XgError::Overflow)?;
        let clean_x = basis.basis_x[rest_idx..].iter().all(|&v| (v & mask) == 0);
        let clean_y = basis.basis_y.iter().all(|&v| (v & mask) == 0);
        let clean_z = basis.basis_z.iter().all(|&v| (v & mask) == 0);
        if clean_x && clean_y && clean_z && (basis.xor_const & mask) == 0 {
            run_k = k;
        } else {
            break;
        }
    }
    Ok(1u32 << run_k)
}

impl TiledSubresourceLut {
    pub(crate) fn build(
        layout: &ComputedTextureLayout,
        plane: u32,
        plan: &SubresourceCopyPlan<'_>,
    ) -> Result<Self, XgError> {
        let plane_idx = usize::try_from(plane).map_err(|_| XgError::OutOfBounds)?;
        let mip_idx = usize::try_from(plan.mip).map_err(|_| XgError::OutOfBounds)?;
        let plane_layout = layout.planes.get(plane_idx).ok_or(XgError::OutOfBounds)?;
        let mip_layout = plane_layout.mips.get(mip_idx).ok_or(XgError::OutOfBounds)?;
        let bounds = validate_tile_bounds(layout, plane_layout, mip_layout, plan)?;
        let tile = mip_layout.sub_tile;

        let params = SwizzleEvalParams {
            mode: layout.swizzle,
            tile,
            bytes_per_element: plane_layout.bytes_per_element,
            is_3d: layout.is_3d,
            sample_count: layout.sample_count,
            pipe_bank_xor: layout.pipe_bank_xor,
        };
        let basis = build_swizzle_basis(params, bounds.sample_tile_bytes_u64)?;
        let log2_bpe = plane_layout.bytes_per_element.trailing_zeros();
        let run_elems = compute_x_run_elems(&basis, log2_bpe, tile.width)?;
        let run_elems_usize = usize::try_from(run_elems).map_err(|_| XgError::Overflow)?;
        let run_bytes = run_elems_usize
            .checked_mul(plan.bpe)
            .ok_or(XgError::Overflow)?;
        let spans_per_tile =
            usize::try_from(tile.width / run_elems).map_err(|_| XgError::Overflow)?;
        if spans_per_tile > MAX_SPANS_PER_TILE {
            return Err(XgError::OutOfBounds);
        }

        let mut g_x_lut = [0u16; X_LUT_LEN];
        for (bit, &entry) in basis.basis_x.iter().enumerate() {
            let stride = 1usize << bit;
            for i in 0..stride {
                g_x_lut[i + stride] = g_x_lut[i] ^ entry;
            }
        }
        let mut intra_x_offsets = [0u16; MAX_SPANS_PER_TILE];
        for (idx, slot) in intra_x_offsets.iter_mut().take(spans_per_tile).enumerate() {
            let lut_idx = idx.checked_mul(run_elems_usize).ok_or(XgError::Overflow)?;
            *slot = *g_x_lut.get(lut_idx).ok_or(XgError::OutOfBounds)?;
        }

        Ok(Self {
            mip_base: bounds.mip_base,
            tile_stride_bytes: bounds.tile_stride_bytes,
            sample_tile_bytes: bounds.sample_tile_bytes,
            tile_width: tile.width,
            tile_height: tile.height,
            tile_depth: tile.depth,
            tiles_x: bounds.tiles_x,
            tiles_y: bounds.tiles_y,
            in_tail: bounds.in_tail,
            is_3d: layout.is_3d,
            tail_coord: mip_layout.mip_tail_coord,
            array_slice: bounds.array_slice,
            bpe: plan.bpe,
            run_elems,
            run_bytes,
            xor_const: basis.xor_const,
            basis_y: basis.basis_y,
            basis_z: basis.basis_z,
            g_x_lut,
            intra_x_offsets,
        })
    }

    #[inline]
    pub(crate) fn z_offset(&self, dz: u32) -> Result<u16, XgError> {
        let sz = if self.is_3d {
            dz.checked_add(self.tail_coord[2])
                .ok_or(XgError::Overflow)?
        } else {
            self.array_slice
        };
        Ok(eval_basis(&self.basis_z, sz) ^ self.xor_const)
    }

    #[inline]
    pub(crate) fn slice_tile_base(&self, dz: u32) -> Result<usize, XgError> {
        let tz = if self.is_3d {
            to_usize(dz / self.tile_depth)?
        } else {
            0
        };
        let slice_stride = mul_usize(
            mul_usize(self.tiles_y, self.tiles_x)?,
            self.tile_stride_bytes,
        )?;
        add_usize(self.mip_base, mul_usize(tz, slice_stride)?)
    }

    #[inline]
    fn yz_offset(&self, y: u32, z_off: u16) -> Result<u16, XgError> {
        let sy = y.checked_add(self.tail_coord[1]).ok_or(XgError::Overflow)?;
        Ok(eval_basis(&self.basis_y, sy) ^ z_off)
    }

    #[inline]
    fn gx(&self, sx: u32) -> Result<u16, XgError> {
        let idx = to_usize(sx & X_LUT_MASK)?;
        self.g_x_lut.get(idx).copied().ok_or(XgError::OutOfBounds)
    }

    pub(crate) fn for_each_row_segment(
        &self,
        width_elements: u32,
        y: u32,
        slice_tile_base: usize,
        z_off: u16,
        mut visit: impl FnMut(RowTileSegment<'_>) -> Result<(), XgError>,
    ) -> Result<(), XgError> {
        let yz_off = self.yz_offset(y, z_off)?;
        if self.in_tail {
            let mut x = 0u32;
            let mut lin_offset = 0usize;
            let run_mask = self.run_elems - 1;
            while x < width_elements {
                let sx = x.checked_add(self.tail_coord[0]).ok_or(XgError::Overflow)?;
                let step = (self.run_elems - (sx & run_mask)).min(width_elements - x);
                let span_bytes = mul_usize(to_usize(step)?, self.bpe)?;
                let intra_offset = usize::from(self.gx(sx)? ^ yz_off);
                visit(RowTileSegment::TailSpan {
                    tile_base: slice_tile_base,
                    intra_offset,
                    lin_offset,
                    span_bytes,
                })?;
                x += step;
                lin_offset = add_usize(lin_offset, span_bytes)?;
            }
            return Ok(());
        }

        let ty = to_usize(y / self.tile_height)?;
        let row_stride = mul_usize(self.tiles_x, self.tile_stride_bytes)?;
        let row_tile_base = add_usize(slice_tile_base, mul_usize(ty, row_stride)?)?;
        let tile_w_usize = to_usize(self.tile_width)?;
        let run_elems_usize = to_usize(self.run_elems)?;
        let width_usize = to_usize(width_elements)?;
        let tiles_used = width_usize.div_ceil(tile_w_usize);
        let tile_row_bytes = mul_usize(tile_w_usize, self.bpe)?;

        for tx in 0..tiles_used {
            let x_start_u32 = u32::try_from(tx)
                .map_err(|_| XgError::Overflow)?
                .checked_mul(self.tile_width)
                .ok_or(XgError::Overflow)?;
            let tile_base = add_usize(row_tile_base, mul_usize(tx, self.tile_stride_bytes)?)?;
            let tile_yz_off = yz_off ^ self.gx(x_start_u32)?;
            let tile_elems = (width_usize - tx * tile_w_usize).min(tile_w_usize);
            let full_spans = tile_elems / run_elems_usize;
            let rem_bytes = mul_usize(tile_elems % run_elems_usize, self.bpe)?;
            let full_x_offsets = self
                .intra_x_offsets
                .get(..full_spans)
                .ok_or(XgError::OutOfBounds)?;
            let rem_x_offset = if rem_bytes > 0 {
                *self
                    .intra_x_offsets
                    .get(full_spans)
                    .ok_or(XgError::OutOfBounds)?
            } else {
                0
            };
            let lin_offset = mul_usize(tx, tile_row_bytes)?;
            visit(RowTileSegment::FullTile {
                tile_base,
                lin_offset,
                tile_yz_off,
                full_x_offsets,
                rem_x_offset,
                rem_bytes,
            })?;
        }
        Ok(())
    }
}
