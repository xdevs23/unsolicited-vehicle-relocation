// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;

use uvr_runtime_core::{SurfaceDesc, SwizzleMode};

use crate::error::XgError;
use crate::format::{FormatInfo, SecondaryPlane};
use crate::layout::{ComputedTextureLayout, TextureLayoutParams, compute_texture_layout};
use crate::layout_abi::{detile_surface_subresource, detile_surface_subresource_with_workers};
use crate::swizzle::{
    detile_subresource_slices, prepare_subresource_copy, texel_element_offset_bytes,
};
use crate::tests::copy_from_subresource;
use crate::tile_mode::TileMode;

fn all_swizzle_modes() -> Vec<SwizzleMode> {
    (0..32u32).filter_map(SwizzleMode::from_wire).collect()
}

fn must_usize(value: u64) -> usize {
    match usize::try_from(value) {
        Ok(v) => v,
        Err(err) => panic!("u64 {value} does not fit in usize: {err}"),
    }
}

fn must_u64(value: usize) -> u64 {
    match u64::try_from(value) {
        Ok(v) => v,
        Err(err) => panic!("usize {value} does not fit in u64: {err}"),
    }
}

fn must_u32(value: usize) -> u32 {
    match u32::try_from(value) {
        Ok(v) => v,
        Err(err) => panic!("usize {value} does not fit in u32: {err}"),
    }
}

fn must_nz(value: usize) -> NonZeroUsize {
    match NonZeroUsize::new(value) {
        Some(v) => v,
        None => panic!("expected non-zero worker count"),
    }
}

fn high_entropy_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mixed = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let chunk = (mixed ^ (mixed >> 27)).to_le_bytes();
        let take = (len - out.len()).min(chunk.len());
        out.extend_from_slice(&chunk[..take]);
    }
    out
}

fn xor_for(swizzle: SwizzleMode, value: u32) -> u32 {
    if TileMode::from_swizzle_mode(swizzle).uses_xor() {
        value & 0xFF
    } else {
        0
    }
}

const fn desc_2d(
    w: u32,
    h: u32,
    mips: u32,
    layers: u32,
    bpe: u32,
    swizzle: SwizzleMode,
    xor: u32,
) -> SurfaceDesc {
    SurfaceDesc {
        width: w,
        height: h,
        depth: 1,
        is_3d: false,
        mip_levels: mips,
        array_layers: layers,
        sample_count: 1,
        bytes_per_element: bpe,
        block_width: 1,
        block_height: 1,
        has_stencil_plane: false,
        swizzle,
        pipe_bank_xor: xor,
    }
}

const fn desc_3d(
    w: u32,
    h: u32,
    d: u32,
    mips: u32,
    bpe: u32,
    swizzle: SwizzleMode,
    xor: u32,
) -> SurfaceDesc {
    SurfaceDesc {
        is_3d: true,
        depth: d,
        ..desc_2d(w, h, mips, 1, bpe, swizzle, xor)
    }
}

fn layout_for_surface(desc: &SurfaceDesc) -> Result<ComputedTextureLayout, XgError> {
    compute_texture_layout(&TextureLayoutParams {
        width: desc.width,
        height: desc.height,
        depth: desc.depth,
        is_3d: desc.is_3d,
        mip_levels: desc.mip_levels,
        array_layers: desc.array_layers,
        sample_count: desc.sample_count.max(1),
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
    })
}

fn scalar_reference_detile(
    layout: &ComputedTextureLayout,
    plane: u32,
    plane_subresource: u32,
    tiled_src: &[u8],
    linear_dst: &mut [u8],
    row_pitch: u64,
    slice_pitch: u64,
) -> Result<(), XgError> {
    let plan = prepare_subresource_copy(layout, plane, plane_subresource, row_pitch, slice_pitch)?;
    for dz in 0..plan.mip_layout.depth {
        let z_coord = if layout.is_3d { dz } else { plan.array_slice };
        let lin_slice_base = usize::try_from(dz).map_err(|_| XgError::Overflow)? * plan.slice_pitch;
        for y in 0..plan.mip_layout.height_elements {
            let lin_row_base = lin_slice_base
                + usize::try_from(y).map_err(|_| XgError::Overflow)? * plan.row_pitch;
            for x in 0..plan.mip_layout.width_elements {
                let lin_off =
                    lin_row_base + usize::try_from(x).map_err(|_| XgError::Overflow)? * plan.bpe;
                let tiled_off = usize::try_from(texel_element_offset_bytes(
                    layout, plane, plan.mip, x, y, z_coord, 0,
                )?)
                .map_err(|_| XgError::Overflow)?;
                linear_dst[lin_off..lin_off + plan.bpe]
                    .copy_from_slice(&tiled_src[tiled_off..tiled_off + plan.bpe]);
            }
        }
    }
    Ok(())
}

fn verify_surface_subresources(
    desc: &SurfaceDesc,
    subresources: &[u32],
    row_pitch_pad: u64,
    slice_pitch_pad: u64,
    seed: u64,
    worker_counts: &[NonZeroUsize],
) {
    let layout = match layout_for_surface(desc) {
        Ok(l) => l,
        Err(err) => panic!("layout failed for {desc:?}: {err:?}"),
    };
    let tiled_src = high_entropy_bytes(must_usize(layout.total_bytes), seed);
    let per_plane = layout.mip_levels * layout.array_layers;
    let sentinel = 0xA5u8;

    for &sub in subresources {
        let (plane, plane_sub) = (sub / per_plane, sub % per_plane);
        let mip = plane_sub % layout.mip_levels;
        let plane_layout = &layout.planes[must_usize(u64::from(plane))];
        let mip_layout = plane_layout.mips[must_usize(u64::from(mip))];
        let row_pitch = u64::from(mip_layout.width_elements)
            * u64::from(plane_layout.bytes_per_element)
            + row_pitch_pad;
        let slice_pitch = if mip_layout.depth > 1 || slice_pitch_pad > 0 {
            row_pitch * u64::from(mip_layout.height_elements) + slice_pitch_pad
        } else {
            0
        };
        let plan = match prepare_subresource_copy(&layout, plane, plane_sub, row_pitch, slice_pitch)
        {
            Ok(p) => p,
            Err(err) => panic!("prepare failed for {desc:?} sub={sub}: {err:?}"),
        };
        let buf_len = plan.required_linear_bytes + 37;
        let mut expected = vec![sentinel; buf_len];
        let mut span_out = vec![sentinel; buf_len];
        let mut default_out = vec![sentinel; buf_len];
        assert_eq!(
            scalar_reference_detile(
                &layout,
                plane,
                plane_sub,
                &tiled_src,
                &mut expected,
                row_pitch,
                slice_pitch,
            ),
            Ok(())
        );
        assert_eq!(
            copy_from_subresource(
                &layout,
                &mut span_out,
                plane,
                plane_sub,
                &tiled_src,
                row_pitch,
                slice_pitch,
            ),
            Ok(())
        );
        assert_eq!(span_out, expected);
        assert_eq!(
            detile_surface_subresource(
                desc,
                sub,
                &tiled_src,
                &mut default_out,
                row_pitch,
                slice_pitch,
            ),
            Ok(())
        );
        assert_eq!(default_out, expected);

        for &workers in worker_counts {
            let mut fast_out = vec![sentinel; buf_len];
            assert_eq!(
                detile_surface_subresource_with_workers(
                    desc,
                    sub,
                    &tiled_src,
                    &mut fast_out,
                    row_pitch,
                    slice_pitch,
                    workers,
                ),
                Ok(())
            );
            assert_eq!(fast_out, expected);
        }
    }
}

#[test]
fn detile_matches_scalar_reference_across_all_2d_modes_bpes_arrays_and_xors() {
    let format_cases = [
        (1u32, 1u32, 1u32, 73u32, 55u32),
        (2, 1, 1, 69, 43),
        (4, 1, 1, 53, 39),
        (8, 1, 1, 41, 29),
        (16, 1, 1, 35, 23),
        (8, 4, 4, 137, 93),
        (16, 4, 4, 137, 93),
    ];
    for (mode_idx, swizzle) in all_swizzle_modes().into_iter().enumerate() {
        let xor = xor_for(swizzle, must_u32(mode_idx * 17 + 0x35));
        for &(bpe, bw, bh, width, height) in &format_cases {
            let mut desc = desc_2d(width, height, 5, 3, bpe, swizzle, xor);
            desc.block_width = bw;
            desc.block_height = bh;
            verify_surface_subresources(
                &desc,
                &[0, 1, 3, 4, 5, 9, 10, 14],
                13,
                0,
                must_u64(mode_idx) ^ (u64::from(bpe) << 16),
                &[NonZeroUsize::MIN],
            );
        }
    }
}

#[test]
fn detile_matches_scalar_reference_across_all_3d_modes_bpes_and_mip_tails() {
    for (mode_idx, swizzle) in all_swizzle_modes().into_iter().enumerate() {
        if matches!(
            swizzle,
            SwizzleMode::Standard256B | SwizzleMode::Display256B | SwizzleMode::Rotated256B
        ) {
            continue;
        }
        let xor = xor_for(swizzle, must_u32(mode_idx * 23 + 0x6B));
        for bpe in [1u32, 2, 4, 8, 16] {
            let desc = desc_3d(37, 29, 19, 4, bpe, swizzle, xor);
            verify_surface_subresources(
                &desc,
                &[0, 1, 2, 3],
                11,
                29,
                (must_u64(mode_idx) << 8) ^ u64::from(bpe),
                &[NonZeroUsize::MIN],
            );
        }
    }
}

#[test]
fn detile_large_coords_deep_3d_arrays_and_64k_1bpe_match_scalar_reference() {
    let workers = [NonZeroUsize::MIN, must_nz(4)];
    for (idx, swizzle) in [
        SwizzleMode::Standard64KXor,
        SwizzleMode::Display64KXor,
        SwizzleMode::Rotated64KXor,
    ]
    .into_iter()
    .enumerate()
    {
        let desc = desc_2d(1037, 1041, 1, 1, 1, swizzle, 0x5A);
        verify_surface_subresources(&desc, &[0], 17, 0, 0x100 + must_u64(idx), &workers);
    }

    for (idx, (swizzle, bpe)) in [
        (SwizzleMode::Standard64KXor, 1u32),
        (SwizzleMode::Standard64K, 1),
        (SwizzleMode::Display64KXor, 4),
        (SwizzleMode::Standard4KXor, 1),
    ]
    .into_iter()
    .enumerate()
    {
        let desc = desc_3d(35, 33, 37, 2, bpe, swizzle, xor_for(swizzle, 0xA7));
        verify_surface_subresources(&desc, &[0, 1], 13, 31, 0x200 + must_u64(idx), &workers);
    }

    let array_subs: [u32; 14] = core::array::from_fn(must_u32);
    for (idx, swizzle) in [
        SwizzleMode::Standard64KXor,
        SwizzleMode::Rotated64KXor,
        SwizzleMode::Standard4KXor,
    ]
    .into_iter()
    .enumerate()
    {
        let desc = desc_2d(67, 53, 2, 7, 4, swizzle, 0x3D);
        verify_surface_subresources(&desc, &array_subs, 9, 0, 0x300 + must_u64(idx), &workers);
    }

    for (idx, swizzle) in [
        SwizzleMode::Standard64K,
        SwizzleMode::Display64K,
        SwizzleMode::Rotated64K,
        SwizzleMode::ZOrder64K,
        SwizzleMode::Standard64KThin,
        SwizzleMode::Standard64KXor,
        SwizzleMode::Display64KXor,
        SwizzleMode::Rotated64KXor,
        SwizzleMode::ZOrder64KXor,
    ]
    .into_iter()
    .enumerate()
    {
        let desc = desc_2d(263, 259, 1, 1, 1, swizzle, xor_for(swizzle, 0xE3));
        verify_surface_subresources(&desc, &[0], 11, 0, 0x400 + must_u64(idx), &workers);
    }
}

#[test]
fn detile_msaa_2x_4x_8x_and_depth_stencil_planes_match_scalar_reference() {
    let workers = [NonZeroUsize::MIN, must_nz(4)];
    for sample_count in [2u32, 4, 8] {
        let mut msaa_desc = desc_2d(97, 73, 1, 2, 4, SwizzleMode::Display64KXor, 0x4E);
        msaa_desc.sample_count = sample_count;
        verify_surface_subresources(
            &msaa_desc,
            &[0, 1],
            8,
            0,
            0x500 + u64::from(sample_count),
            &workers,
        );
    }

    let mut ds_desc = desc_2d(113, 85, 3, 2, 4, SwizzleMode::Rotated64KXor, 0xA2);
    ds_desc.has_stencil_plane = true;
    let ds_subs: [u32; 12] = core::array::from_fn(must_u32);
    verify_surface_subresources(&ds_desc, &ds_subs, 7, 0, 0x600, &workers);
}

#[test]
fn detile_deterministic_single_and_multi_worker_2d_bands_and_3d_slices() {
    let workers = [NonZeroUsize::MIN, must_nz(4)];
    let mut bc7_desc = desc_2d(513, 513, 1, 1, 16, SwizzleMode::Rotated64KXor, 0x91);
    bc7_desc.block_width = 4;
    bc7_desc.block_height = 4;
    let cases = [
        desc_2d(517, 389, 1, 1, 4, SwizzleMode::Standard64KXor, 0x5A),
        desc_2d(1029, 67, 1, 1, 4, SwizzleMode::Display64KXor, 0xC3),
        bc7_desc,
        desc_3d(65, 53, 21, 1, 4, SwizzleMode::Standard64KXor, 0x2F),
        desc_3d(131, 97, 5, 1, 4, SwizzleMode::Display64KXor, 0x77),
    ];
    for (idx, desc) in cases.iter().enumerate() {
        let slice_pad = if desc.is_3d { 43 } else { 0 };
        verify_surface_subresources(desc, &[0], 19, slice_pad, 0x700 + must_u64(idx), &workers);
    }
}

#[test]
fn detile_rejects_short_buffers_invalid_dimensions_and_oob_subresources() {
    let valid_desc = desc_2d(256, 256, 4, 1, 4, SwizzleMode::Standard64KXor, 0x5A);
    let layout = match layout_for_surface(&valid_desc) {
        Ok(l) => l,
        Err(err) => panic!("valid layout failed: {err:?}"),
    };
    let full_tiled = vec![0u8; must_usize(layout.total_bytes)];
    let mut full_linear = vec![0u8; 256 * 256 * 4];
    let row_pitch = 256u64 * 4;
    let four = must_nz(4);
    let call = |d: &SurfaceDesc, sub: u32, src: &[u8], dst: &mut [u8]| {
        detile_surface_subresource_with_workers(d, sub, src, dst, row_pitch, 0, four)
    };

    assert!(matches!(
        call(
            &valid_desc,
            0,
            &full_tiled[..full_tiled.len() - 1],
            &mut full_linear
        ),
        Err(XgError::BufferTooSmall { .. })
    ));
    assert!(matches!(
        call(&valid_desc, 0, &full_tiled, &mut full_linear[..128]),
        Err(XgError::BufferTooSmall { .. })
    ));
    assert_eq!(
        call(&valid_desc, 4, &full_tiled, &mut full_linear),
        Err(XgError::OutOfBounds)
    );
    for bad_desc in [
        SurfaceDesc {
            width: 0,
            ..valid_desc
        },
        SurfaceDesc {
            height: 0,
            ..valid_desc
        },
        SurfaceDesc {
            depth: 0,
            ..valid_desc
        },
    ] {
        assert!(matches!(
            call(&bad_desc, 0, &full_tiled, &mut full_linear),
            Err(XgError::InvalidDimensions { .. })
        ));
    }
    for sub in [0u32, 3] {
        let mip_layout = layout.planes[0].mips[must_usize(u64::from(sub))];
        let sub_pitch = u64::from(mip_layout.width_elements) * 4;
        let plan = match prepare_subresource_copy(&layout, 0, sub, sub_pitch, 0) {
            Ok(p) => p,
            Err(err) => panic!("prepare failed for sub={sub}: {err:?}"),
        };
        let mut dst = vec![0u8; plan.required_linear_bytes];
        for workers in [NonZeroUsize::MIN, four] {
            assert_eq!(
                detile_subresource_slices(&layout, 0, &plan, &full_tiled[..64], &mut dst, workers),
                Err(XgError::OutOfBounds)
            );
        }
    }
}
