// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::num::NonZeroUsize;

use uvr_actor::default_parallelism;
use uvr_runtime_core::{RuntimeError, SurfaceDesc, SurfaceLayout, SwizzleMode};

use crate::abi::{
    XG_DIM_BUFFER, XG_DIM_TEXTURE1D, XG_DIM_TEXTURE2D, XG_DIM_TEXTURE3D, XG_DLL_NAME,
    XG_MAX_MIP_LEVELS, XG_MAX_PLANES, XG_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET, XG_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
    XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, XG_TEXTURE_LAYOUT_ROW_MAJOR,
    XG_TEXTURE_LAYOUT_SWIZZLE_BASE, XG_TEXTURE_LAYOUT_UNKNOWN, XgMipLevelLayout, XgPackedMipInfo,
    XgPlaneLayout, XgResourceLayout, XgSubresourceTiling, XgTextureDesc, XgTileShape,
};
use crate::error::XgError;
use crate::format::{FormatInfo, SecondaryPlane};
use crate::layout::{ComputedTextureLayout, TextureLayoutParams, compute_texture_layout};
use crate::swizzle::{detile_subresource_slices, prepare_subresource_copy};
use crate::tile_mode::{TILE_64K_BYTES, TileExtent, TileMode};

fn resolve_layout_swizzle(desc: &XgTextureDesc) -> Result<TileMode, XgError> {
    match desc.layout {
        XG_TEXTURE_LAYOUT_UNKNOWN => suggest_swizzle_mode(desc).map(TileMode::from),
        XG_TEXTURE_LAYOUT_ROW_MAJOR => Ok(TileMode::Linear),
        XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE => {
            if desc.dimension == XG_DIM_BUFFER || desc.dimension == XG_DIM_TEXTURE1D {
                return Err(XgError::UnsupportedTileMode { mode: desc.layout });
            }
            suggest_swizzle_mode(desc).map(TileMode::from)
        }
        XG_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE => Ok(TileMode::Sw64KbS),
        layout if (layout & !0xFF) == XG_TEXTURE_LAYOUT_SWIZZLE_BASE => {
            TileMode::from_wire(layout & 0xFF)
        }
        other => Err(XgError::UnsupportedTileMode { mode: other }),
    }
}

pub fn params_from_xg_desc(desc: &XgTextureDesc) -> Result<TextureLayoutParams, XgError> {
    let format = FormatInfo::from_dxgi(desc.dxgi_format)?;
    let swizzle = resolve_layout_swizzle(desc)?;
    let width = u32::try_from(desc.width).map_err(|_| XgError::Overflow)?;
    let depth_or_array = u32::from(desc.depth_or_array_size);
    let (is_3d, depth, array_layers) = match desc.dimension {
        XG_DIM_BUFFER | XG_DIM_TEXTURE1D | XG_DIM_TEXTURE2D => (false, 1, depth_or_array),
        XG_DIM_TEXTURE3D => (true, depth_or_array, 1),
        _ => {
            return Err(XgError::InvalidDimensions {
                width,
                height: desc.height,
                depth: depth_or_array,
            });
        }
    };
    let height = if desc.dimension == XG_DIM_BUFFER || desc.dimension == XG_DIM_TEXTURE1D {
        1
    } else {
        desc.height
    };
    let sample_count = if desc.sample_count == 0 {
        1
    } else {
        desc.sample_count
    };
    let mip_levels = if desc.mip_levels == 0 {
        if desc.dimension == XG_DIM_BUFFER || sample_count > 1 {
            1
        } else {
            let max_dim = if is_3d {
                width.max(height).max(depth)
            } else {
                width.max(height)
            };
            if max_dim == 0 {
                return Err(XgError::InvalidDimensions {
                    width,
                    height,
                    depth,
                });
            }
            let max_allowed = u32::try_from(XG_MAX_MIP_LEVELS).map_err(|_| XgError::Overflow)?;
            (32 - max_dim.leading_zeros()).clamp(1, max_allowed)
        }
    } else {
        u32::from(desc.mip_levels)
    };
    Ok(TextureLayoutParams {
        width,
        height,
        depth,
        is_3d,
        mip_levels,
        array_layers,
        sample_count,
        format,
        swizzle,
        pipe_bank_xor: 0,
    })
}

const fn params_from_surface_desc(desc: &SurfaceDesc) -> TextureLayoutParams {
    TextureLayoutParams {
        width: desc.width,
        height: desc.height,
        depth: desc.depth,
        is_3d: desc.is_3d,
        mip_levels: desc.mip_levels,
        array_layers: desc.array_layers,
        sample_count: if desc.sample_count == 0 {
            1
        } else {
            desc.sample_count
        },
        format: FormatInfo {
            bytes_per_element: desc.bytes_per_element,
            block_width: desc.block_width,
            block_height: desc.block_height,
            is_depth: desc.has_stencil_plane,
            secondary_plane: if desc.has_stencil_plane {
                SecondaryPlane::Stencil
            } else {
                SecondaryPlane::None
            },
        },
        swizzle: TileMode::from_swizzle_mode(desc.swizzle),
        pipe_bank_xor: desc.pipe_bank_xor,
    }
}

pub(crate) const fn map_xg_runtime_error(err: XgError) -> RuntimeError {
    match err {
        XgError::InvalidDimensions {
            width,
            height,
            depth,
        } => RuntimeError::InvalidSurface {
            width,
            height,
            depth,
        },
        other => RuntimeError::Api {
            module: XG_DLL_NAME,
            status: other.api_status(),
        },
    }
}

pub fn compute_surface_layout(desc: &SurfaceDesc) -> Result<SurfaceLayout, XgError> {
    let params = params_from_surface_desc(desc);
    let computed = compute_texture_layout(&params)?;
    let first_plane = computed.planes.first().ok_or(XgError::OutOfBounds)?;
    let first_mip = first_plane.mips.first().ok_or(XgError::OutOfBounds)?;
    Ok(SurfaceLayout {
        total_bytes: computed.total_bytes,
        alignment: computed.base_alignment_bytes,
        row_pitch: first_mip.row_pitch_bytes,
        slice_pitch: first_mip.slice_2d_bytes,
    })
}

pub fn detile_surface_subresource(
    desc: &SurfaceDesc,
    subresource: u32,
    tiled_src: &[u8],
    linear_dst: &mut [u8],
    linear_row_pitch: u64,
    linear_slice_pitch: u64,
) -> Result<(), XgError> {
    detile_surface_subresource_with_workers(
        desc,
        subresource,
        tiled_src,
        linear_dst,
        linear_row_pitch,
        linear_slice_pitch,
        default_parallelism(),
    )
}

pub fn detile_surface_subresource_with_workers(
    desc: &SurfaceDesc,
    subresource: u32,
    tiled_src: &[u8],
    linear_dst: &mut [u8],
    linear_row_pitch: u64,
    linear_slice_pitch: u64,
    max_workers: NonZeroUsize,
) -> Result<(), XgError> {
    let params = params_from_surface_desc(desc);
    let layout = compute_texture_layout(&params)?;
    let per_plane = layout
        .mip_levels
        .checked_mul(layout.array_layers)
        .ok_or(XgError::Overflow)?;
    if per_plane == 0 {
        return Err(XgError::OutOfBounds);
    }
    let plane = subresource / per_plane;
    let plane_subresource = subresource % per_plane;
    let plan = prepare_subresource_copy(
        &layout,
        plane,
        plane_subresource,
        linear_row_pitch,
        linear_slice_pitch,
    )?;
    if tiled_src.len() < plan.required_tiled_bytes {
        return Err(XgError::BufferTooSmall {
            required: plan.required_tiled_bytes,
            provided: tiled_src.len(),
        });
    }
    if linear_dst.len() < plan.required_linear_bytes {
        return Err(XgError::BufferTooSmall {
            required: plan.required_linear_bytes,
            provided: linear_dst.len(),
        });
    }
    detile_subresource_slices(&layout, plane, &plan, tiled_src, linear_dst, max_workers)
}

pub fn suggest_swizzle_mode(desc: &XgTextureDesc) -> Result<SwizzleMode, XgError> {
    let format = FormatInfo::from_dxgi(desc.dxgi_format)?;
    let width = u32::try_from(desc.width).map_err(|_| XgError::InvalidDimensions {
        width: 0,
        height: desc.height,
        depth: u32::from(desc.depth_or_array_size),
    })?;
    if !matches!(
        desc.dimension,
        XG_DIM_BUFFER | XG_DIM_TEXTURE1D | XG_DIM_TEXTURE2D | XG_DIM_TEXTURE3D
    ) {
        return Err(XgError::InvalidDimensions {
            width,
            height: desc.height,
            depth: u32::from(desc.depth_or_array_size),
        });
    }
    if desc.dimension == XG_DIM_BUFFER
        || desc.dimension == XG_DIM_TEXTURE1D
        || desc.layout == XG_TEXTURE_LAYOUT_ROW_MAJOR
    {
        return Ok(SwizzleMode::Linear);
    }
    if format.is_depth || (desc.flags & XG_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0 {
        return Ok(SwizzleMode::Rotated64KXor);
    }
    if (desc.flags & XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0
        && desc.dimension == XG_DIM_TEXTURE2D
        && !format.is_block_compressed()
        && !format.is_planar_yuv()
    {
        return Ok(SwizzleMode::Display64KXor);
    }
    Ok(SwizzleMode::Standard64KXor)
}

pub fn to_abi_layout(layout: &ComputedTextureLayout) -> Result<XgResourceLayout, XgError> {
    let tile_mode = layout.swizzle.to_wire();
    let mut out = XgResourceLayout {
        size_bytes: layout.total_bytes,
        base_alignment_bytes: layout.base_alignment_bytes,
        planes: u32::try_from(layout.planes.len()).map_err(|_| XgError::Overflow)?,
        dimension: layout.dimension,
        plane: [XgPlaneLayout::default(); XG_MAX_PLANES],
    };
    for (p_idx, plane) in layout.planes.iter().enumerate() {
        let Some(dst_plane) = out.plane.get_mut(p_idx) else {
            return Err(XgError::OutOfBounds);
        };
        dst_plane.usage = plane.usage;
        dst_plane.pad0 = 0;
        dst_plane.size_bytes = plane.size_bytes;
        dst_plane.slice_stride_bytes = plane.slice_stride_bytes;
        dst_plane.base_offset_bytes = plane.base_offset_bytes;
        dst_plane.base_alignment_bytes = plane.base_alignment_bytes;
        dst_plane.bytes_per_element = plane.bytes_per_element;
        dst_plane.mip_tail_first_level = plane.mip_tail_first_level;
        dst_plane.reserved = 0;
        for (m_idx, mip) in plane.mips.iter().enumerate() {
            let Some(dst_mip) = dst_plane.mip_levels.get_mut(m_idx) else {
                return Err(XgError::OutOfBounds);
            };
            let offset_bytes = plane
                .base_offset_bytes
                .checked_add(mip.offset_in_slice_bytes)
                .ok_or(XgError::Overflow)?;
            let pitch_pixels = mip
                .padded_width_elements
                .checked_mul(plane.plane_format.block_width)
                .ok_or(XgError::Overflow)?;
            *dst_mip = XgMipLevelLayout {
                size_bytes: mip.size_bytes,
                offset_bytes,
                slice_2d_bytes: mip.slice_2d_bytes,
                pitch_pixels,
                pitch_bytes: u32::try_from(mip.row_pitch_bytes).map_err(|_| XgError::Overflow)?,
                alignment_bytes: mip.alignment_bytes,
                padded_width_elements: mip.padded_width_elements,
                padded_height_elements: mip.padded_height_elements,
                padded_depth_or_array_size: if layout.is_3d {
                    mip.padded_depth
                } else {
                    layout.array_layers
                },
                width_elements: mip.width_elements,
                height_elements: mip.height_elements,
                depth_or_array_size: if layout.is_3d {
                    mip.depth
                } else {
                    layout.array_layers
                },
                sample_count: layout.sample_count,
                tile_mode,
                reserved: [0; 11],
            };
        }
    }
    Ok(out)
}

const fn tiling_unit_bytes(layout: &ComputedTextureLayout) -> u64 {
    match layout.swizzle.block_size() {
        Some(block) => block.byte_size(),
        None => TILE_64K_BYTES,
    }
}

pub fn compute_tiling_summary(
    layout: &ComputedTextureLayout,
) -> Result<(u32, XgPackedMipInfo, XgTileShape), XgError> {
    let tile_bytes = tiling_unit_bytes(layout);
    let total_tiles =
        u32::try_from(layout.total_bytes.div_ceil(tile_bytes)).map_err(|_| XgError::Overflow)?;
    let plane = layout.planes.first().ok_or(XgError::OutOfBounds)?;
    let standard_count = plane.mip_tail_first_level.min(layout.mip_levels);
    let packed_count = layout.mip_levels.saturating_sub(standard_count);
    let num_standard_mips = u8::try_from(standard_count).map_err(|_| XgError::Overflow)?;
    let num_packed_mips = u8::try_from(packed_count).map_err(|_| XgError::Overflow)?;
    let (num_tiles_for_packed_mips, start_tile_index_in_overall_resource) = if packed_count > 0 {
        let tail_bytes = if standard_count > 0 {
            let last_std = usize::try_from(standard_count - 1).map_err(|_| XgError::OutOfBounds)?;
            plane
                .mips
                .get(last_std)
                .map_or(plane.slice_stride_bytes, |mip| mip.macro_block_offset_bytes)
        } else {
            plane.slice_stride_bytes
        };
        let tail_tiles =
            u32::try_from(tail_bytes.div_ceil(tile_bytes).max(1)).map_err(|_| XgError::Overflow)?;
        (tail_tiles, 0)
    } else {
        (0, 0)
    };
    let packed_mip = XgPackedMipInfo {
        num_standard_mips,
        num_packed_mips,
        pad0: 0,
        num_tiles_for_packed_mips,
        start_tile_index_in_overall_resource,
    };
    let tile_shape = if layout.swizzle == TileMode::Linear {
        XgTileShape {
            width_in_texels: 1,
            height_in_texels: 1,
            depth_in_texels: 1,
        }
    } else {
        let extent = TileExtent::for_mode_samples(
            layout.swizzle,
            plane.bytes_per_element,
            layout.is_3d,
            layout.sample_count,
        )?;
        XgTileShape {
            width_in_texels: extent.width.saturating_mul(layout.block_width),
            height_in_texels: extent.height.saturating_mul(layout.block_height),
            depth_in_texels: extent.depth,
        }
    };
    Ok((total_tiles, packed_mip, tile_shape))
}

pub fn compute_subresource_tiling(
    layout: &ComputedTextureLayout,
    subresource: u32,
) -> Result<XgSubresourceTiling, XgError> {
    if layout.mip_levels == 0 || layout.array_layers == 0 {
        return Err(XgError::OutOfBounds);
    }
    let per_plane = layout
        .mip_levels
        .checked_mul(layout.array_layers)
        .ok_or(XgError::Overflow)?;
    let plane_idx = usize::try_from(subresource / per_plane).map_err(|_| XgError::OutOfBounds)?;
    let plane = layout.planes.get(plane_idx).ok_or(XgError::OutOfBounds)?;
    let rem = subresource % per_plane;
    let mip = rem % layout.mip_levels;
    let array_slice = rem / layout.mip_levels;
    let mip_idx = usize::try_from(mip).map_err(|_| XgError::OutOfBounds)?;
    let mip_layout = plane.mips.get(mip_idx).ok_or(XgError::OutOfBounds)?;
    if mip >= plane.mip_tail_first_level {
        return Ok(XgSubresourceTiling {
            width_in_tiles: 0,
            height_in_tiles: 0,
            depth_in_tiles: 0,
            start_tile_index_in_overall_resource: 0xFFFF_FFFF,
        });
    }
    let tile_bytes = tiling_unit_bytes(layout);
    let prior_plane_tiles = layout
        .planes
        .get(..plane_idx)
        .ok_or(XgError::OutOfBounds)?
        .iter()
        .try_fold(0u32, |acc, p| {
            let tiles =
                u32::try_from(p.size_bytes.div_ceil(tile_bytes)).map_err(|_| XgError::Overflow)?;
            acc.checked_add(tiles).ok_or(XgError::Overflow)
        })?;
    let width_in_tiles = mip_layout
        .padded_width_elements
        .div_ceil(mip_layout.sub_tile.width.max(1));
    let height_in_tiles = u16::try_from(
        mip_layout
            .padded_height_elements
            .div_ceil(mip_layout.sub_tile.height.max(1)),
    )
    .map_err(|_| XgError::Overflow)?;
    let depth_in_tiles = u16::try_from(
        mip_layout
            .padded_depth
            .div_ceil(mip_layout.sub_tile.depth.max(1)),
    )
    .map_err(|_| XgError::Overflow)?;
    let tiles_per_slice = u32::try_from(plane.slice_stride_bytes.div_ceil(tile_bytes))
        .map_err(|_| XgError::Overflow)?;
    let slice_base_tile = array_slice
        .checked_mul(tiles_per_slice)
        .and_then(|v| prior_plane_tiles.checked_add(v))
        .ok_or(XgError::Overflow)?;
    let mip_start_tile = u32::try_from(mip_layout.macro_block_offset_bytes / tile_bytes)
        .map_err(|_| XgError::Overflow)?;
    let start_tile = slice_base_tile
        .checked_add(mip_start_tile)
        .ok_or(XgError::Overflow)?;
    Ok(XgSubresourceTiling {
        width_in_tiles,
        height_in_tiles,
        depth_in_tiles,
        start_tile_index_in_overall_resource: start_tile,
    })
}
