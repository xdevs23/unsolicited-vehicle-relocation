// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::abi::{
    XG_DIM_TEXTURE2D, XG_DIM_TEXTURE3D, XG_MAX_MIP_LEVELS, XG_PLANE_USAGE_DEFAULT,
    XG_PLANE_USAGE_DEPTH, XG_PLANE_USAGE_STENCIL,
};
use crate::error::XgError;
use crate::format::{FormatInfo, PlaneFormat};
use crate::layout_tiled::compute_tiled_plane;
use crate::tile_mode::{TileBlockSize, TileExtent, TileMode};

pub const LINEAR_ROW_PITCH_ALIGNMENT: u64 = 256;
pub const LINEAR_BASE_ALIGNMENT: u64 = 256;
pub const MIP_TAIL_SUB_ALIGNMENT: u64 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MipLayout {
    pub width_elements: u32,
    pub height_elements: u32,
    pub depth: u32,
    pub padded_width_elements: u32,
    pub padded_height_elements: u32,
    pub padded_depth: u32,
    pub row_pitch_bytes: u64,
    pub slice_2d_bytes: u64,
    pub size_bytes: u64,
    pub offset_in_slice_bytes: u64,
    pub macro_block_offset_bytes: u64,
    pub mip_tail_coord: [u32; 3],
    pub alignment_bytes: u32,
    pub sub_tile: TileExtent,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaneLayout {
    pub usage: u32,
    pub base_offset_bytes: u64,
    pub size_bytes: u64,
    pub slice_stride_bytes: u64,
    pub base_alignment_bytes: u64,
    pub bytes_per_element: u32,
    pub plane_format: PlaneFormat,
    pub mip_tail_first_level: u32,
    pub mips: Vec<MipLayout>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputedTextureLayout {
    pub dimension: u32,
    pub is_3d: bool,
    pub block_width: u32,
    pub block_height: u32,
    pub array_layers: u32,
    pub mip_levels: u32,
    pub sample_count: u32,
    pub swizzle: TileMode,
    pub pipe_bank_xor: u32,
    pub total_bytes: u64,
    pub base_alignment_bytes: u64,
    pub planes: Vec<PlaneLayout>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureLayoutParams {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub is_3d: bool,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub sample_count: u32,
    pub format: FormatInfo,
    pub swizzle: TileMode,
    pub pipe_bank_xor: u32,
}

pub const fn align_up_u64(value: u64, alignment: u64) -> Result<u64, XgError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(XgError::InvalidAlignment { alignment });
    }
    let mask = alignment - 1;
    match value.checked_add(mask) {
        Some(added) => Ok(added & !mask),
        None => Err(XgError::Overflow),
    }
}

pub const fn align_up_u32(value: u32, alignment: u32) -> Result<u32, XgError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(XgError::InvalidAlignment {
            alignment: alignment as u64,
        });
    }
    let mask = alignment - 1;
    match value.checked_add(mask) {
        Some(added) => Ok(added & !mask),
        None => Err(XgError::Overflow),
    }
}

fn validate_params(params: &TextureLayoutParams) -> Result<(), XgError> {
    let invalid = || XgError::InvalidDimensions {
        width: params.width,
        height: params.height,
        depth: params.depth,
    };
    if params.width == 0
        || params.height == 0
        || params.depth == 0
        || params.mip_levels == 0
        || params.array_layers == 0
        || params.format.block_width == 0
        || params.format.block_height == 0
        || !params.format.block_width.is_power_of_two()
        || !params.format.block_height.is_power_of_two()
    {
        return Err(invalid());
    }
    if let Some(chroma) = params.format.chroma_plane()
        && (chroma.block_width == 0
            || chroma.block_height == 0
            || !chroma.block_width.is_power_of_two()
            || !chroma.block_height.is_power_of_two()
            || params.is_3d
            || params.mip_levels > 1
            || !params.width.is_multiple_of(chroma.block_width)
            || !params.height.is_multiple_of(chroma.block_height))
    {
        return Err(invalid());
    }
    if !matches!(params.sample_count, 1 | 2 | 4 | 8) {
        return Err(invalid());
    }
    if params.sample_count > 1
        && (params.is_3d
            || params.mip_levels > 1
            || params.format.is_block_compressed()
            || params.format.is_planar_yuv())
    {
        return Err(invalid());
    }
    if params.is_3d && params.swizzle.block_size() == Some(TileBlockSize::Bytes256) {
        return Err(XgError::UnsupportedTileMode {
            mode: params.swizzle.to_wire(),
        });
    }
    if params.is_3d && params.array_layers != 1 {
        return Err(invalid());
    }
    if !params.is_3d && params.depth != 1 {
        return Err(invalid());
    }
    let max_dim = if params.is_3d {
        params.width.max(params.height).max(params.depth)
    } else {
        params.width.max(params.height)
    };
    let max_mips = 32 - max_dim.leading_zeros();
    let mip_count = usize::try_from(params.mip_levels).map_err(|_| XgError::Overflow)?;
    if params.mip_levels > max_mips || mip_count > XG_MAX_MIP_LEVELS {
        return Err(invalid());
    }
    Ok(())
}

fn compute_linear_plane(
    params: &TextureLayoutParams,
    usage: u32,
    plane_fmt: PlaneFormat,
    base_offset_bytes: u64,
) -> Result<PlaneLayout, XgError> {
    let bpe = plane_fmt.bytes_per_element;
    if !matches!(bpe, 1 | 2 | 4 | 8 | 16) {
        return Err(XgError::InvalidDimensions {
            width: params.width,
            height: params.height,
            depth: params.depth,
        });
    }
    let bpe_u64 = u64::from(bpe);
    let alignment_bytes = u32::try_from(LINEAR_BASE_ALIGNMENT).map_err(|_| XgError::Overflow)?;
    let mut mips = Vec::with_capacity(usize::try_from(params.mip_levels).unwrap_or(0));
    let mut slice_cursor: u64 = 0;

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
        let raw_row = u64::from(elem_w)
            .checked_mul(bpe_u64)
            .ok_or(XgError::Overflow)?;
        let row_pitch_bytes = align_up_u64(raw_row, LINEAR_ROW_PITCH_ALIGNMENT)?;
        let padded_width_elements =
            u32::try_from(row_pitch_bytes / bpe_u64).map_err(|_| XgError::Overflow)?;
        let slice_2d_bytes = row_pitch_bytes
            .checked_mul(u64::from(elem_h))
            .ok_or(XgError::Overflow)?;
        let size_bytes = slice_2d_bytes
            .checked_mul(u64::from(mip_d))
            .ok_or(XgError::Overflow)?;
        let offset_in_slice_bytes = align_up_u64(slice_cursor, LINEAR_BASE_ALIGNMENT)?;
        slice_cursor = offset_in_slice_bytes
            .checked_add(size_bytes)
            .ok_or(XgError::Overflow)?;
        mips.push(MipLayout {
            width_elements: elem_w,
            height_elements: elem_h,
            depth: mip_d,
            padded_width_elements,
            padded_height_elements: elem_h,
            padded_depth: mip_d,
            row_pitch_bytes,
            slice_2d_bytes,
            size_bytes,
            offset_in_slice_bytes,
            macro_block_offset_bytes: offset_in_slice_bytes,
            mip_tail_coord: [0, 0, 0],
            alignment_bytes,
            sub_tile: TileExtent {
                width: 1,
                height: 1,
                depth: 1,
            },
        });
    }

    let slice_stride_bytes = align_up_u64(slice_cursor, LINEAR_BASE_ALIGNMENT)?;
    let total_slices = u64::from(params.array_layers)
        .checked_mul(u64::from(params.sample_count))
        .ok_or(XgError::Overflow)?;
    let size_bytes = slice_stride_bytes
        .checked_mul(total_slices)
        .ok_or(XgError::Overflow)?;

    Ok(PlaneLayout {
        usage,
        base_offset_bytes,
        size_bytes,
        slice_stride_bytes,
        base_alignment_bytes: LINEAR_BASE_ALIGNMENT,
        bytes_per_element: bpe,
        plane_format: plane_fmt,
        mip_tail_first_level: params.mip_levels,
        mips,
    })
}

const fn plane_usage(format: FormatInfo, plane_idx: u32) -> u32 {
    if format.is_depth {
        if plane_idx == 0 {
            XG_PLANE_USAGE_DEPTH
        } else {
            XG_PLANE_USAGE_STENCIL
        }
    } else {
        XG_PLANE_USAGE_DEFAULT
    }
}

pub fn compute_texture_layout(
    params: &TextureLayoutParams,
) -> Result<ComputedTextureLayout, XgError> {
    validate_params(params)?;
    let base_alignment_bytes = match params.swizzle.block_size() {
        None => LINEAR_BASE_ALIGNMENT,
        Some(block) => block.byte_size(),
    };

    let plane_count = params.format.plane_count();
    let plane_cap = usize::try_from(plane_count).map_err(|_| XgError::Overflow)?;
    let mut planes = Vec::with_capacity(plane_cap);
    let mut resource_cursor: u64 = 0;

    for plane_idx in 0..plane_count {
        let usage = plane_usage(params.format, plane_idx);
        let plane_fmt = params.format.plane_format(plane_idx)?;
        let aligned_base = align_up_u64(resource_cursor, base_alignment_bytes)?;
        let plane = match params.swizzle.block_size() {
            None => compute_linear_plane(params, usage, plane_fmt, aligned_base)?,
            Some(block) => compute_tiled_plane(params, usage, plane_fmt, aligned_base, block)?,
        };
        resource_cursor = plane
            .base_offset_bytes
            .checked_add(plane.size_bytes)
            .ok_or(XgError::Overflow)?;
        planes.push(plane);
    }

    let total_bytes = align_up_u64(resource_cursor, base_alignment_bytes)?;
    Ok(ComputedTextureLayout {
        dimension: if params.is_3d {
            XG_DIM_TEXTURE3D
        } else {
            XG_DIM_TEXTURE2D
        },
        is_3d: params.is_3d,
        block_width: params.format.block_width,
        block_height: params.format.block_height,
        array_layers: params.array_layers,
        mip_levels: params.mip_levels,
        sample_count: params.sample_count,
        swizzle: params.swizzle,
        pipe_bank_xor: params.pipe_bank_xor,
        total_bytes,
        base_alignment_bytes,
        planes,
    })
}

impl ComputedTextureLayout {
    pub fn mip_level_offset_bytes(&self, plane: u32, mip: u32) -> Result<u64, XgError> {
        let plane_idx = usize::try_from(plane).map_err(|_| XgError::OutOfBounds)?;
        let mip_idx = usize::try_from(mip).map_err(|_| XgError::OutOfBounds)?;
        let plane_layout = self.planes.get(plane_idx).ok_or(XgError::OutOfBounds)?;
        let mip_layout = plane_layout.mips.get(mip_idx).ok_or(XgError::OutOfBounds)?;
        plane_layout
            .base_offset_bytes
            .checked_add(mip_layout.offset_in_slice_bytes)
            .ok_or(XgError::Overflow)
    }
}
