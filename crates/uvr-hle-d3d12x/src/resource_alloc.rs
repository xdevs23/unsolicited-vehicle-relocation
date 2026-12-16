// SPDX-License-Identifier: MIT

use uvr_runtime_core::{
    SurfaceDesc, SurfaceLayout, SurfaceLayoutCalculator, SwizzleMode, TEXTURE_LAYOUT_SWIZZLE_BASE,
};

use crate::abi::{
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    D3D12ResourceAllocationInfo, D3D12ResourceDesc, align_up_u64, effective_mip_levels,
    format_block_extent, format_bytes_per_element, format_has_stencil_plane,
};

const D3D12_TEXTURE_LAYOUT_UNKNOWN: u32 = 0;
const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
const D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE: u32 = 2;
const D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE: u32 = 3;
const SMALL_RESOURCE_DISALLOWED_FLAGS: u32 =
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
const MAX_SMALL_RESOURCE_4K_TILES: u64 = 16;

#[must_use]
pub(crate) const fn swizzle_mode_for_layout(desc: &D3D12ResourceDesc) -> Option<SwizzleMode> {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        return Some(SwizzleMode::Linear);
    }
    match desc.layout {
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR => Some(SwizzleMode::Linear),
        D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE => Some(SwizzleMode::Standard64K),
        D3D12_TEXTURE_LAYOUT_UNKNOWN | D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE => {
            Some(SwizzleMode::Standard64KXor)
        }
        layout if (layout & !0xFF) == TEXTURE_LAYOUT_SWIZZLE_BASE => {
            SwizzleMode::from_wire(layout & 0xFF)
        }
        _ => None,
    }
}

#[must_use]
pub(crate) const fn is_linear_texture_layout(desc: &D3D12ResourceDesc) -> bool {
    matches!(swizzle_mode_for_layout(desc), Some(SwizzleMode::Linear))
}

#[must_use]
fn surface_desc_from_d3d12(desc: &D3D12ResourceDesc) -> Option<SurfaceDesc> {
    let block_extent = format_block_extent(desc.format);
    let block_width = u32::try_from(block_extent.0).ok()?;
    let block_height = u32::try_from(block_extent.1).ok()?;
    let bpe = u32::try_from(format_bytes_per_element(desc.format)).ok()?;
    let mip_levels = effective_mip_levels(desc);
    let is_3d = desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let depth = if is_3d {
        u32::from(desc.depth_or_array_size.max(1))
    } else {
        1
    };
    let samples = desc.sample_desc.count.max(1);
    let array_layers = if is_3d {
        1
    } else {
        u32::from(desc.depth_or_array_size.max(1))
    };
    let width = u32::try_from(desc.width.max(1)).ok()?;
    let height = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        desc.height.max(1)
    };
    Some(SurfaceDesc {
        width,
        height,
        depth,
        is_3d,
        mip_levels,
        array_layers,
        sample_count: samples,
        bytes_per_element: bpe,
        block_width,
        block_height,
        has_stencil_plane: format_has_stencil_plane(desc.format),
        swizzle: swizzle_mode_for_layout(desc)?,
        pipe_bank_xor: 0,
    })
}

const fn resolve_default_alignment(requested: u64) -> u64 {
    if requested.is_power_of_two() && requested >= D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT {
        requested
    } else {
        D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
    }
}

const fn standard_4k_tile_extent(bpe: u64, is_3d: bool) -> Option<(u64, u64, u64)> {
    if is_3d {
        match bpe {
            1 => Some((16, 16, 16)),
            2 => Some((8, 16, 16)),
            4 => Some((8, 16, 8)),
            8 => Some((8, 8, 8)),
            16 => Some((4, 8, 8)),
            _ => None,
        }
    } else {
        match bpe {
            1 => Some((64, 64, 1)),
            2 => Some((64, 32, 1)),
            4 => Some((32, 32, 1)),
            8 => Some((32, 16, 1)),
            16 => Some((16, 16, 1)),
            _ => None,
        }
    }
}

fn mip0_standard_4k_tiles(desc: &D3D12ResourceDesc) -> Option<u64> {
    let is_3d = desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let (block_w, block_h) = format_block_extent(desc.format);
    let bpe = format_bytes_per_element(desc.format);
    let (tw, th, td) = standard_4k_tile_extent(bpe, is_3d)?;
    let w = desc.width.max(1);
    let h = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        u64::from(desc.height.max(1))
    };
    let d = if is_3d {
        u64::from(desc.depth_or_array_size.max(1))
    } else {
        1
    };
    let slices = if is_3d {
        1
    } else {
        u64::from(desc.depth_or_array_size.max(1))
    };
    let elems_w = w.div_ceil(block_w);
    let elems_h = h.div_ceil(block_h);
    let plane0 = elems_w
        .div_ceil(tw)
        .checked_mul(elems_h.div_ceil(th))?
        .checked_mul(d.div_ceil(td))?
        .checked_mul(slices)?;
    if format_has_stencil_plane(desc.format) {
        let (stw, sth, std) = standard_4k_tile_extent(1, is_3d)?;
        let plane1 = elems_w
            .div_ceil(stw)
            .checked_mul(elems_h.div_ceil(sth))?
            .checked_mul(d.div_ceil(std))?
            .checked_mul(slices)?;
        plane0.checked_add(plane1)
    } else {
        Some(plane0)
    }
}

fn linear_plane_bytes(
    desc: &D3D12ResourceDesc,
    bpe: u64,
    block_w: u64,
    block_h: u64,
    mips: u32,
    slices: u64,
) -> Option<u64> {
    let is_1d = desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let mut per_slice = 0u64;
    for mip in 0..mips {
        let w = (desc.width.max(1) >> mip.min(63)).max(1);
        let h = if is_1d {
            1u64
        } else {
            u64::from((desc.height.max(1) >> mip.min(31)).max(1))
        };
        let d = if is_3d {
            u64::from((desc.depth_or_array_size.max(1) >> mip.min(15)).max(1))
        } else {
            1u64
        };
        let elem_cols = w.div_ceil(block_w);
        let elem_rows = h.div_ceil(block_h);
        let unaligned_row = elem_cols.checked_mul(bpe)?;
        let row_pitch = align_up_u64(unaligned_row, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)?;
        let mip_bytes = row_pitch.checked_mul(elem_rows)?.checked_mul(d)?;
        per_slice = per_slice.checked_add(mip_bytes)?;
    }
    per_slice.checked_mul(slices)
}

#[must_use]
pub fn compute_resource_allocation_info(
    desc: &D3D12ResourceDesc,
) -> Option<D3D12ResourceAllocationInfo> {
    let raw_bytes = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.width.max(1)
    } else {
        let (block_w, block_h) = format_block_extent(desc.format);
        let bpe = format_bytes_per_element(desc.format);
        let mips = effective_mip_levels(desc);
        let samples = u64::from(desc.sample_desc.count.max(1));
        let slices = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1u64
        } else {
            u64::from(desc.depth_or_array_size.max(1)).checked_mul(samples)?
        };
        let plane0 = linear_plane_bytes(desc, bpe, block_w, block_h, mips, slices)?;
        if format_has_stencil_plane(desc.format) {
            let plane1 = linear_plane_bytes(desc, 1, block_w, block_h, mips, slices)?;
            plane0.checked_add(plane1)?
        } else {
            plane0
        }
    };
    let allows_small = desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        && desc.layout == D3D12_TEXTURE_LAYOUT_UNKNOWN
        && (desc.flags & SMALL_RESOURCE_DISALLOWED_FLAGS) == 0
        && desc.sample_desc.count <= 1
        && mip0_standard_4k_tiles(desc).is_some_and(|tiles| tiles <= MAX_SMALL_RESOURCE_4K_TILES);
    let alignment = if desc.alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT && allows_small {
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT
    } else {
        resolve_default_alignment(desc.alignment)
    };
    let size_in_bytes = align_up_u64(raw_bytes, alignment)?;
    Some(D3D12ResourceAllocationInfo {
        size_in_bytes,
        alignment,
    })
}

fn resolve_surface_and_small_mip0(
    desc: &D3D12ResourceDesc,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> Option<(SurfaceDesc, Option<SurfaceLayout>)> {
    let base_desc = surface_desc_from_d3d12(desc)?;
    let small_candidate = desc.alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT
        && desc.layout == D3D12_TEXTURE_LAYOUT_UNKNOWN
        && (desc.flags & SMALL_RESOURCE_DISALLOWED_FLAGS) == 0
        && base_desc.sample_count <= 1;
    if small_candidate {
        match layout_calc {
            Some(calc) => {
                if let Ok(mip0_layout) = calc.compute_layout(&SurfaceDesc {
                    mip_levels: 1,
                    swizzle: SwizzleMode::Standard4K,
                    ..base_desc
                }) && mip0_layout.total_bytes <= D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
                {
                    return Some((
                        SurfaceDesc {
                            swizzle: SwizzleMode::Standard4K,
                            ..base_desc
                        },
                        Some(mip0_layout),
                    ));
                }
            }
            None => {
                if mip0_standard_4k_tiles(desc)
                    .is_some_and(|tiles| tiles <= MAX_SMALL_RESOURCE_4K_TILES)
                {
                    return Some((
                        SurfaceDesc {
                            swizzle: SwizzleMode::Standard4K,
                            ..base_desc
                        },
                        None,
                    ));
                }
            }
        }
    }
    Some((base_desc, None))
}

#[must_use]
pub(crate) fn resolve_surface_desc_for_resource(
    desc: &D3D12ResourceDesc,
    gpu_va: u64,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> Option<(SurfaceDesc, u64)> {
    let (mut surface_desc, _) = resolve_surface_and_small_mip0(desc, layout_calc)?;
    let aligned_read_va = if let Some(block_bytes) = surface_desc.swizzle.xor_block_bytes() {
        let low_mask = block_bytes - 1;
        surface_desc.pipe_bank_xor = u32::try_from((gpu_va & low_mask) >> 8).ok()?;
        gpu_va & !low_mask
    } else {
        surface_desc.pipe_bank_xor = 0;
        gpu_va
    };
    Some((surface_desc, aligned_read_va))
}

fn try_compute_tiled_allocation_info(
    desc: &D3D12ResourceDesc,
    calc: &dyn SurfaceLayoutCalculator,
) -> Option<D3D12ResourceAllocationInfo> {
    let (surface_desc, small_mip0_layout) = resolve_surface_and_small_mip0(desc, Some(calc))?;
    if let Some(mip0_layout) = small_mip0_layout {
        let layout = if surface_desc.mip_levels == 1 {
            mip0_layout
        } else {
            calc.compute_layout(&surface_desc).ok()?
        };
        return Some(D3D12ResourceAllocationInfo {
            size_in_bytes: layout.total_bytes,
            alignment: D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
        });
    }

    let layout = calc.compute_layout(&surface_desc).ok()?;
    let alignment = resolve_default_alignment(desc.alignment);
    let size_in_bytes = align_up_u64(layout.total_bytes, alignment)?;
    Some(D3D12ResourceAllocationInfo {
        size_in_bytes,
        alignment,
    })
}

#[must_use]
pub fn compute_resource_allocation_info_with_layout(
    desc: &D3D12ResourceDesc,
    layout_calc: Option<&dyn SurfaceLayoutCalculator>,
) -> Option<D3D12ResourceAllocationInfo> {
    if desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        && let Some(calc) = layout_calc
        && let Some(info) = try_compute_tiled_allocation_info(desc, calc)
    {
        return Some(info);
    }
    compute_resource_allocation_info(desc)
}
