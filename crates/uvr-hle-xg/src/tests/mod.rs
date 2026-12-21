// SPDX-License-Identifier: MIT

mod com_api;
mod copy_abi;
mod detile_diff;
mod formats;
mod swizzle_eq;
mod tile_modes;
mod tiling;

use std::collections::BTreeSet;

use uvr_runtime_core::SwizzleMode;

use crate::abi::{
    XG_DIM_BUFFER, XG_DIM_TEXTURE1D, XG_DIM_TEXTURE2D, XG_DIM_TEXTURE3D,
    XG_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    XG_TEXTURE_LAYOUT_ROW_MAJOR, XG_TEXTURE_LAYOUT_SWIZZLE_BASE, XgTextureDesc,
};
use crate::error::XgError;
use crate::format::FormatInfo;
use crate::layout::{
    ComputedTextureLayout, LINEAR_BASE_ALIGNMENT, TextureLayoutParams, align_up_u32, align_up_u64,
    compute_texture_layout,
};
use crate::layout_abi::{params_from_xg_desc, suggest_swizzle_mode};
use crate::swizzle::{
    for_each_subresource_copy_span, prepare_subresource_copy, texel_element_offset_bytes,
};
use crate::tile_mode::{TILE_64K_BYTES, TileMode, XG_SWIZZLE_64KB_S_X};

fn check_len(required: usize, provided: usize) -> Result<(), XgError> {
    if provided < required {
        return Err(XgError::BufferTooSmall { required, provided });
    }
    Ok(())
}

pub(super) fn copy_into_subresource(
    layout: &ComputedTextureLayout,
    dst_tiled: &mut [u8],
    plane: u32,
    subresource: u32,
    src_linear: &[u8],
    row_pitch: u64,
    slice_pitch: u64,
) -> Result<(), XgError> {
    let plan = prepare_subresource_copy(layout, plane, subresource, row_pitch, slice_pitch)?;
    check_len(plan.required_linear_bytes, src_linear.len())?;
    check_len(plan.required_tiled_bytes, dst_tiled.len())?;
    for_each_subresource_copy_span(layout, plane, &plan, |lin_off, tiled_off, len| {
        let src = src_linear
            .get(lin_off..lin_off + len)
            .ok_or(XgError::OutOfBounds)?;
        let dst = dst_tiled
            .get_mut(tiled_off..tiled_off + len)
            .ok_or(XgError::OutOfBounds)?;
        dst.copy_from_slice(src);
        Ok(())
    })
}

pub(super) fn copy_from_subresource(
    layout: &ComputedTextureLayout,
    dst_linear: &mut [u8],
    plane: u32,
    subresource: u32,
    src_tiled: &[u8],
    row_pitch: u64,
    slice_pitch: u64,
) -> Result<(), XgError> {
    let plan = prepare_subresource_copy(layout, plane, subresource, row_pitch, slice_pitch)?;
    check_len(plan.required_linear_bytes, dst_linear.len())?;
    check_len(plan.required_tiled_bytes, src_tiled.len())?;
    for_each_subresource_copy_span(layout, plane, &plan, |lin_off, tiled_off, len| {
        let src = src_tiled
            .get(tiled_off..tiled_off + len)
            .ok_or(XgError::OutOfBounds)?;
        let dst = dst_linear
            .get_mut(lin_off..lin_off + len)
            .ok_or(XgError::OutOfBounds)?;
        dst.copy_from_slice(src);
        Ok(())
    })
}

pub(super) const DXGI_R32G32B32A32_FLOAT: u32 = 2;
pub(super) const DXGI_R16G16B16A16_FLOAT: u32 = 10;
pub(super) const DXGI_D32_FLOAT_S8X24_UINT: u32 = 20;
pub(super) const DXGI_R8G8B8A8_UNORM: u32 = 28;
pub(super) const DXGI_D32_FLOAT: u32 = 40;
pub(super) const DXGI_R16_FLOAT: u32 = 54;
pub(super) const DXGI_R8_UNORM: u32 = 61;
pub(super) const DXGI_BC1_UNORM: u32 = 71;
pub(super) const DXGI_BC3_UNORM: u32 = 77;
pub(super) const DXGI_BC7_UNORM: u32 = 98;

pub(super) fn fill_pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let low = u8::try_from(i & 0xFF).unwrap_or(0);
            let high = u8::try_from((i >> 8) & 0xFF).unwrap_or(0);
            low.wrapping_mul(37).wrapping_add(high) ^ seed
        })
        .collect()
}

pub(super) fn make_2d_desc(
    width: u32,
    height: u32,
    mip_levels: u16,
    array_size: u16,
    dxgi_format: u32,
    swizzle: SwizzleMode,
) -> XgTextureDesc {
    XgTextureDesc {
        dimension: XG_DIM_TEXTURE2D,
        pad0: 0,
        alignment: 0,
        width: u64::from(width),
        height,
        depth_or_array_size: array_size,
        mip_levels,
        dxgi_format,
        sample_count: 1,
        sample_quality: 0,
        layout: XG_TEXTURE_LAYOUT_SWIZZLE_BASE | TileMode::from(swizzle).to_wire(),
        flags: 0,
        pad1: 0,
    }
}

#[test]
fn texel_offsets_are_bijective_and_aligned_across_all_element_sizes_and_bc_formats() {
    let cases = [
        (DXGI_R8_UNORM, 256u32, 256u32, 1u32),
        (DXGI_R16_FLOAT, 256, 128, 2),
        (DXGI_R8G8B8A8_UNORM, 128, 128, 4),
        (DXGI_R16G16B16A16_FLOAT, 128, 64, 8),
        (DXGI_R32G32B32A32_FLOAT, 64, 64, 16),
        (DXGI_BC1_UNORM, 512, 256, 8),
        (DXGI_BC3_UNORM, 256, 256, 16),
        (DXGI_BC7_UNORM, 256, 256, 16),
    ];
    let modes = [
        SwizzleMode::Standard64K,
        SwizzleMode::Display64K,
        SwizzleMode::Rotated64K,
        SwizzleMode::Standard64KXor,
        SwizzleMode::Display64KXor,
        SwizzleMode::Rotated64KXor,
    ];

    for (fmt, w, h, expected_bpe) in cases {
        let info = match FormatInfo::from_dxgi(fmt) {
            Ok(info) => info,
            Err(err) => panic!("expected supported format {fmt}: {err:?}"),
        };
        assert_eq!(info.bytes_per_element, expected_bpe);
        for mode in modes {
            let desc = make_2d_desc(w, h, 1, 1, fmt, mode);
            let layout = match params_from_xg_desc(&desc).and_then(|mut p| {
                p.pipe_bank_xor = 0x5A;
                compute_texture_layout(&p)
            }) {
                Ok(l) => l,
                Err(err) => panic!("layout failed: {err:?}"),
            };
            assert_eq!(layout.base_alignment_bytes, TILE_64K_BYTES);
            assert_eq!(layout.total_bytes, TILE_64K_BYTES);

            let mip0 = layout.planes[0].mips[0];
            let expected_count =
                usize::try_from(mip0.width_elements * mip0.height_elements).unwrap_or(0);
            let bpe_u64 = u64::from(expected_bpe);
            let mut seen = BTreeSet::new();
            for y in 0..mip0.height_elements {
                for x in 0..mip0.width_elements {
                    let off = match texel_element_offset_bytes(&layout, 0, 0, x, y, 0, 0) {
                        Ok(o) => o,
                        Err(err) => panic!("offset failed at ({x},{y}): {err:?}"),
                    };
                    assert!(off < mip0.slice_2d_bytes);
                    assert_eq!(off % bpe_u64, 0);
                    assert!(seen.insert(off));
                }
            }
            assert_eq!(seen.len(), expected_count);
        }
    }
}

#[test]
fn texel_offsets_are_bijective_for_3d_volume_tile_and_distinct_by_xor() {
    let desc_a = XgTextureDesc {
        dimension: XG_DIM_TEXTURE3D,
        pad0: 0,
        alignment: 0,
        width: 32,
        height: 32,
        depth_or_array_size: 16,
        mip_levels: 1,
        dxgi_format: DXGI_R8G8B8A8_UNORM,
        sample_count: 1,
        sample_quality: 0,
        layout: XG_TEXTURE_LAYOUT_SWIZZLE_BASE | XG_SWIZZLE_64KB_S_X,
        flags: 0,
        pad1: 0,
    };

    let layout_a = match params_from_xg_desc(&desc_a).and_then(|mut p| {
        p.pipe_bank_xor = 0x13;
        compute_texture_layout(&p)
    }) {
        Ok(l) => l,
        Err(err) => panic!("3d layout A failed: {err:?}"),
    };
    let layout_b = match params_from_xg_desc(&desc_a).and_then(|mut p| {
        p.pipe_bank_xor = 0x7C;
        compute_texture_layout(&p)
    }) {
        Ok(l) => l,
        Err(err) => panic!("3d layout B failed: {err:?}"),
    };
    assert_eq!(layout_a.total_bytes, TILE_64K_BYTES);

    let mut seen = BTreeSet::new();
    let mut differences = 0usize;
    for z in 0..16 {
        for y in 0..32 {
            for x in 0..32 {
                let off_a = match texel_element_offset_bytes(&layout_a, 0, 0, x, y, z, 0) {
                    Ok(o) => o,
                    Err(err) => panic!("3d offset A failed: {err:?}"),
                };
                let off_b = match texel_element_offset_bytes(&layout_b, 0, 0, x, y, z, 0) {
                    Ok(o) => o,
                    Err(err) => panic!("3d offset B failed: {err:?}"),
                };
                assert!(off_a < TILE_64K_BYTES);
                assert_eq!(off_a % 4, 0);
                assert!(seen.insert(off_a));
                if off_a != off_b {
                    differences += 1;
                }
            }
        }
    }
    assert_eq!(seen.len(), 32 * 32 * 16);
    assert_eq!(differences, 32 * 32 * 16);
}

#[test]
fn round_trip_copy_all_swizzle_modes_non_pow2_mips_and_arrays() {
    let modes = [
        (SwizzleMode::Linear, 0u32),
        (SwizzleMode::Standard64K, 0),
        (SwizzleMode::Display64K, 0),
        (SwizzleMode::Rotated64K, 0),
        (SwizzleMode::Standard64KXor, 0x3D),
        (SwizzleMode::Display64KXor, 0xA7),
        (SwizzleMode::Rotated64KXor, 0xE5),
    ];

    for (mode, xor) in modes {
        let desc = make_2d_desc(300, 173, 9, 3, DXGI_R8G8B8A8_UNORM, mode);
        let layout = match params_from_xg_desc(&desc).and_then(|mut p| {
            p.pipe_bank_xor = xor;
            compute_texture_layout(&p)
        }) {
            Ok(l) => l,
            Err(err) => panic!("layout failed for {mode:?}: {err:?}"),
        };
        if mode == SwizzleMode::Linear {
            assert_eq!(layout.base_alignment_bytes, LINEAR_BASE_ALIGNMENT);
            assert_eq!(layout.planes[0].mip_tail_first_level, 9);
        } else {
            assert_eq!(layout.base_alignment_bytes, TILE_64K_BYTES);
            assert!(layout.planes[0].mip_tail_first_level < 9);
        }

        let tiled_len = usize::try_from(layout.total_bytes).unwrap_or(0);
        let mut tiled = vec![0xCCu8; tiled_len];
        let mut expected_sources: Vec<(u32, u64, Vec<u8>)> = Vec::new();

        for slice in 0..3u32 {
            for mip in 0..9u32 {
                let subresource = slice * 9 + mip;
                let mip_layout = layout.planes[0].mips[usize::try_from(mip).unwrap_or(0)];
                let row_bytes = u64::from(mip_layout.width_elements) * 4;
                let row_pitch = row_bytes + 16;
                let lin_len =
                    usize::try_from(row_pitch * u64::from(mip_layout.height_elements)).unwrap_or(0);
                let seed = u8::try_from((subresource * 19 + 7) & 0xFF).unwrap_or(0);
                let src = fill_pattern(lin_len, seed);
                if let Err(err) =
                    copy_into_subresource(&layout, &mut tiled, 0, subresource, &src, row_pitch, 0)
                {
                    panic!("copy_into failed for {mode:?} sub={subresource}: {err:?}");
                }
                expected_sources.push((subresource, row_pitch, src));
            }
        }

        for (subresource, row_pitch, expected) in expected_sources {
            let mip = usize::try_from(subresource % 9).unwrap_or(0);
            let mip_layout = layout.planes[0].mips[mip];
            let row_bytes = usize::try_from(mip_layout.width_elements * 4).unwrap_or(0);
            let row_pitch_usize = usize::try_from(row_pitch).unwrap_or(0);
            let mut out = vec![0u8; expected.len()];
            if let Err(err) =
                copy_from_subresource(&layout, &mut out, 0, subresource, &tiled, row_pitch, 0)
            {
                panic!("copy_from failed for {mode:?} sub={subresource}: {err:?}");
            }
            for y in 0..usize::try_from(mip_layout.height_elements).unwrap_or(0) {
                let start = y * row_pitch_usize;
                assert_eq!(
                    &out[start..start + row_bytes],
                    &expected[start..start + row_bytes]
                );
            }
        }
    }
}

#[test]
fn round_trip_copy_1920x1080_and_bc7_and_depth_stencil_planes() {
    let desc_hd = make_2d_desc(
        1920,
        1080,
        1,
        1,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Display64KXor,
    );
    let layout_hd = match params_from_xg_desc(&desc_hd).and_then(|p| compute_texture_layout(&p)) {
        Ok(l) => l,
        Err(err) => panic!("1080p layout failed: {err:?}"),
    };
    assert_eq!(layout_hd.total_bytes, 15 * 9 * TILE_64K_BYTES);
    let src_hd = fill_pattern(1920 * 1080 * 4, 0x33);
    let mut tiled_hd = vec![0u8; usize::try_from(layout_hd.total_bytes).unwrap_or(0)];
    let mut dst_hd = vec![0u8; src_hd.len()];
    assert!(copy_into_subresource(&layout_hd, &mut tiled_hd, 0, 0, &src_hd, 1920 * 4, 0).is_ok());
    assert!(copy_from_subresource(&layout_hd, &mut dst_hd, 0, 0, &tiled_hd, 1920 * 4, 0).is_ok());
    assert_eq!(dst_hd, src_hd);

    let desc_bc7 = make_2d_desc(300, 173, 6, 2, DXGI_BC7_UNORM, SwizzleMode::Standard64KXor);
    let layout_bc7 = match params_from_xg_desc(&desc_bc7).and_then(|p| compute_texture_layout(&p)) {
        Ok(l) => l,
        Err(err) => panic!("bc7 layout failed: {err:?}"),
    };
    let mut tiled_bc7 = vec![0u8; usize::try_from(layout_bc7.total_bytes).unwrap_or(0)];
    let mip0 = layout_bc7.planes[0].mips[0];
    assert_eq!(mip0.width_elements, 75);
    assert_eq!(mip0.height_elements, 44);
    let src_bc7 = fill_pattern(75 * 44 * 16, 0x77);
    let mut dst_bc7 = vec![0u8; src_bc7.len()];
    assert!(copy_into_subresource(&layout_bc7, &mut tiled_bc7, 0, 6, &src_bc7, 75 * 16, 0).is_ok());
    assert!(copy_from_subresource(&layout_bc7, &mut dst_bc7, 0, 6, &tiled_bc7, 75 * 16, 0).is_ok());
    assert_eq!(dst_bc7, src_bc7);

    let desc_ds = make_2d_desc(
        96,
        64,
        1,
        1,
        DXGI_D32_FLOAT_S8X24_UINT,
        SwizzleMode::Rotated64KXor,
    );
    let layout_ds = match params_from_xg_desc(&desc_ds).and_then(|p| compute_texture_layout(&p)) {
        Ok(l) => l,
        Err(err) => panic!("depth-stencil layout failed: {err:?}"),
    };
    assert_eq!(layout_ds.planes.len(), 2);
    let mut tiled_ds = vec![0u8; usize::try_from(layout_ds.total_bytes).unwrap_or(0)];
    let src_depth = fill_pattern(96 * 64 * 4, 0x11);
    let src_stencil = fill_pattern(96 * 64, 0x88);
    let mut out_depth = vec![0u8; src_depth.len()];
    let mut out_stencil = vec![0u8; src_stencil.len()];
    assert!(copy_into_subresource(&layout_ds, &mut tiled_ds, 0, 0, &src_depth, 96 * 4, 0).is_ok());
    assert!(copy_into_subresource(&layout_ds, &mut tiled_ds, 1, 0, &src_stencil, 96, 0).is_ok());
    assert!(copy_from_subresource(&layout_ds, &mut out_depth, 0, 0, &tiled_ds, 96 * 4, 0).is_ok());
    assert!(copy_from_subresource(&layout_ds, &mut out_stencil, 1, 0, &tiled_ds, 96, 0).is_ok());
    assert_eq!(out_depth, src_depth);
    assert_eq!(out_stencil, src_stencil);
}

#[test]
fn suggest_swizzle_mode_selects_linear_display_rotated_and_standard() {
    let mut desc = make_2d_desc(256, 256, 1, 1, DXGI_R8G8B8A8_UNORM, SwizzleMode::Linear);
    desc.layout = 0;
    assert_eq!(suggest_swizzle_mode(&desc), Ok(SwizzleMode::Standard64KXor));

    desc.flags = XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    assert_eq!(suggest_swizzle_mode(&desc), Ok(SwizzleMode::Display64KXor));

    desc.dxgi_format = DXGI_BC7_UNORM;
    assert_eq!(suggest_swizzle_mode(&desc), Ok(SwizzleMode::Standard64KXor));

    desc.dxgi_format = DXGI_D32_FLOAT;
    desc.flags = XG_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    assert_eq!(suggest_swizzle_mode(&desc), Ok(SwizzleMode::Rotated64KXor));

    desc.layout = XG_TEXTURE_LAYOUT_ROW_MAJOR;
    assert_eq!(suggest_swizzle_mode(&desc), Ok(SwizzleMode::Linear));

    desc.layout = 0;
    desc.dimension = XG_DIM_BUFFER;
    assert_eq!(suggest_swizzle_mode(&desc), Ok(SwizzleMode::Linear));

    desc.dimension = XG_DIM_TEXTURE1D;
    assert_eq!(suggest_swizzle_mode(&desc), Ok(SwizzleMode::Linear));
}

#[test]
fn errors_reject_invalid_formats_dimensions_alignment_bounds_and_overflow() {
    assert_eq!(
        FormatInfo::from_dxgi(9999),
        Err(XgError::UnsupportedFormat { dxgi_format: 9999 })
    );
    assert_eq!(
        align_up_u64(10, 3),
        Err(XgError::InvalidAlignment { alignment: 3 })
    );
    assert_eq!(
        align_up_u32(10, 0),
        Err(XgError::InvalidAlignment { alignment: 0 })
    );
    assert_eq!(align_up_u64(u64::MAX, 256), Err(XgError::Overflow));

    let bad_dims = TextureLayoutParams {
        width: 0,
        height: 64,
        depth: 1,
        is_3d: false,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw64KbSX,
        pipe_bank_xor: 0,
    };
    assert_eq!(
        compute_texture_layout(&bad_dims),
        Err(XgError::InvalidDimensions {
            width: 0,
            height: 64,
            depth: 1,
        })
    );

    let desc = make_2d_desc(
        64,
        64,
        1,
        1,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Standard64KXor,
    );
    let layout = match params_from_xg_desc(&desc).and_then(|p| compute_texture_layout(&p)) {
        Ok(l) => l,
        Err(err) => panic!("layout failed: {err}"),
    };
    assert_eq!(
        texel_element_offset_bytes(&layout, 0, 0, 64, 0, 0, 0),
        Err(XgError::OutOfBounds)
    );
    assert_eq!(
        texel_element_offset_bytes(&layout, 1, 0, 0, 0, 0, 0),
        Err(XgError::OutOfBounds)
    );
    let mut small_tiled = vec![0u8; 128];
    let src = vec![0u8; 64 * 64 * 4];
    assert!(matches!(
        copy_into_subresource(&layout, &mut small_tiled, 0, 0, &src, 64 * 4, 0),
        Err(XgError::BufferTooSmall { .. })
    ));
    let mut full_tiled = vec![0u8; usize::try_from(layout.total_bytes).unwrap_or(0)];
    assert!(matches!(
        copy_into_subresource(&layout, &mut full_tiled, 0, 0, &src, 16, 0),
        Err(XgError::BufferTooSmall { .. })
    ));
}
