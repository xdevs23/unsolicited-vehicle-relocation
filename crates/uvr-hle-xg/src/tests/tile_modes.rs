// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_runtime_core::{SurfaceDesc, SurfaceLayoutCalculator, SwizzleMode};

use crate::XgModule;
use crate::abi::{
    XG_DIM_BUFFER, XG_DIM_TEXTURE2D, XG_DIM_TEXTURE3D, XG_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
    XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, XG_TEXTURE_LAYOUT_SWIZZLE_BASE, XgTextureDesc,
};
use crate::error::XgError;
use crate::format::FormatInfo;
use crate::layout::{TextureLayoutParams, compute_texture_layout};
use crate::layout_abi::{params_from_xg_desc, suggest_swizzle_mode, to_abi_layout};
use crate::swizzle::texel_element_offset_bytes;
use crate::tests::{
    DXGI_R8_UNORM, DXGI_R8G8B8A8_UNORM, DXGI_R16_FLOAT, DXGI_R16G16B16A16_FLOAT,
    DXGI_R32G32B32A32_FLOAT, copy_from_subresource, copy_into_subresource, fill_pattern,
    make_2d_desc,
};
use crate::tile_mode::{
    TILE_4K_BYTES, TILE_64K_BYTES, TILE_256B_BYTES, TileBlockSize, TileMode, XG_SWIZZLE_4KB_D,
    XG_SWIZZLE_4KB_D_X, XG_SWIZZLE_4KB_R, XG_SWIZZLE_4KB_R_X, XG_SWIZZLE_4KB_S, XG_SWIZZLE_4KB_S_X,
    XG_SWIZZLE_4KB_Z, XG_SWIZZLE_4KB_Z_X, XG_SWIZZLE_64KB_Z, XG_SWIZZLE_64KB_Z_T,
    XG_SWIZZLE_64KB_Z_X, XG_SWIZZLE_256B_D, XG_SWIZZLE_256B_R, XG_SWIZZLE_256B_S,
    XG_SWIZZLE_VAR_D_X, XG_SWIZZLE_VAR_R_X, XG_SWIZZLE_VAR_S_X, XG_SWIZZLE_VAR_Z_X,
};

fn desc_with_tile_mode(
    width: u32,
    height: u32,
    mip_levels: u16,
    array_size: u16,
    dxgi_format: u32,
    mode: TileMode,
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
        layout: XG_TEXTURE_LAYOUT_SWIZZLE_BASE | mode.to_wire(),
        flags: 0,
        pad1: 0,
    }
}

#[test]
fn wire_tile_modes_are_distinct_bijective_and_reject_reserved_and_invalid_values() {
    let mut seen_modes = BTreeSet::new();
    for raw in (0..=11u32).chain(16..=31u32) {
        let mode = match TileMode::from_wire(raw) {
            Ok(mode) => mode,
            Err(err) => panic!("expected valid wire tile mode {raw}: {err}"),
        };
        assert_eq!(mode.to_wire(), raw);
        assert!(seen_modes.insert(mode.to_wire()));
        if raw == 0 {
            assert_eq!(mode.block_size(), None);
        } else if (1..=3).contains(&raw) {
            assert_eq!(mode.block_size(), Some(TileBlockSize::Bytes256));
        } else if (4..=7).contains(&raw) || (20..=23).contains(&raw) {
            assert_eq!(mode.block_size(), Some(TileBlockSize::Bytes4K));
        } else {
            assert_eq!(mode.block_size(), Some(TileBlockSize::Bytes64K));
        }
    }
    assert_eq!(seen_modes.len(), 28);

    for reserved in 12..=15u32 {
        assert_eq!(
            TileMode::from_wire(reserved),
            Err(XgError::UnsupportedTileMode { mode: reserved })
        );
    }
    for invalid in [32u32, 64, 255, u32::MAX] {
        assert_eq!(
            TileMode::from_wire(invalid),
            Err(XgError::UnsupportedTileMode { mode: invalid })
        );
    }
}

#[test]
fn layout_resolution_rejects_dual_encoding_high_bit_masking_and_invalid_width() {
    let mut desc = make_2d_desc(128, 128, 1, 1, DXGI_R8G8B8A8_UNORM, SwizzleMode::Linear);
    for bad_layout in [
        4u32,
        9,
        25,
        26,
        31,
        0x200 | 0x09,
        0xDEAD_0109,
        0x100 | 0x0C,
        0x120,
    ] {
        desc.layout = bad_layout;
        let expected_mode = if (bad_layout & !0xFF) == XG_TEXTURE_LAYOUT_SWIZZLE_BASE {
            bad_layout & 0xFF
        } else {
            bad_layout
        };
        assert_eq!(
            params_from_xg_desc(&desc),
            Err(XgError::UnsupportedTileMode {
                mode: expected_mode
            })
        );
    }

    desc.layout = XG_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE;
    assert_eq!(
        params_from_xg_desc(&desc).map(|p| p.swizzle),
        Ok(TileMode::Sw64KbS)
    );

    desc.layout = XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    assert_eq!(
        params_from_xg_desc(&desc).map(|p| p.swizzle),
        Ok(TileMode::Sw64KbSX)
    );

    desc.dimension = XG_DIM_BUFFER;
    assert_eq!(
        params_from_xg_desc(&desc),
        Err(XgError::UnsupportedTileMode {
            mode: XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE
        })
    );

    let mut huge_width = make_2d_desc(128, 128, 1, 1, DXGI_R8G8B8A8_UNORM, SwizzleMode::Linear);
    huge_width.width = u64::from(u32::MAX) + 1;
    assert_eq!(
        suggest_swizzle_mode(&huge_width),
        Err(XgError::InvalidDimensions {
            width: 0,
            height: 128,
            depth: 1,
        })
    );
}

#[test]
fn block_256b_modes_use_256b_tiles_and_reject_3d() {
    let cases_256b = [
        (DXGI_R8_UNORM, 16u32, 16u32, 1u32),
        (DXGI_R16_FLOAT, 16, 8, 2),
        (DXGI_R8G8B8A8_UNORM, 8, 8, 4),
        (DXGI_R16G16B16A16_FLOAT, 8, 4, 8),
        (DXGI_R32G32B32A32_FLOAT, 4, 4, 16),
    ];
    for raw in [XG_SWIZZLE_256B_S, XG_SWIZZLE_256B_D, XG_SWIZZLE_256B_R] {
        let mode = match TileMode::from_wire(raw) {
            Ok(mode) => mode,
            Err(err) => panic!("invalid 256B mode {raw}: {err}"),
        };
        for (fmt, w, h, bpe) in cases_256b {
            let desc = desc_with_tile_mode(w, h, 1, 1, fmt, mode);
            let layout = match params_from_xg_desc(&desc).and_then(|p| compute_texture_layout(&p)) {
                Ok(l) => l,
                Err(err) => panic!("256B layout failed: {err}"),
            };
            assert_eq!(layout.base_alignment_bytes, TILE_256B_BYTES);
            assert_eq!(layout.total_bytes, TILE_256B_BYTES);
            let abi = match to_abi_layout(&layout) {
                Ok(a) => a,
                Err(err) => panic!("to_abi_layout failed: {err}"),
            };
            assert_eq!(abi.plane[0].mip_levels[0].tile_mode, raw);
            let mut seen = BTreeSet::new();
            for y in 0..h {
                for x in 0..w {
                    let off = match texel_element_offset_bytes(&layout, 0, 0, x, y, 0, 0) {
                        Ok(o) => o,
                        Err(err) => panic!("256B offset failed: {err}"),
                    };
                    assert!(off < TILE_256B_BYTES);
                    assert_eq!(off % u64::from(bpe), 0);
                    assert!(seen.insert(off));
                }
            }
            let Ok(expected_count) = usize::try_from(w * h) else {
                panic!("tile element count overflow");
            };
            assert_eq!(seen.len(), expected_count);
        }
    }

    let desc_3d_256b = XgTextureDesc {
        dimension: XG_DIM_TEXTURE3D,
        pad0: 0,
        alignment: 0,
        width: 8,
        height: 8,
        depth_or_array_size: 4,
        mip_levels: 1,
        dxgi_format: DXGI_R8G8B8A8_UNORM,
        sample_count: 1,
        sample_quality: 0,
        layout: XG_TEXTURE_LAYOUT_SWIZZLE_BASE | XG_SWIZZLE_256B_S,
        flags: 0,
        pad1: 0,
    };
    assert_eq!(
        params_from_xg_desc(&desc_3d_256b).and_then(|p| compute_texture_layout(&p)),
        Err(XgError::UnsupportedTileMode {
            mode: XG_SWIZZLE_256B_S
        })
    );
}

#[test]
fn block_4kb_modes_use_4kb_tiles_with_mips_and_3d() {
    let modes_4kb = [
        XG_SWIZZLE_4KB_Z,
        XG_SWIZZLE_4KB_S,
        XG_SWIZZLE_4KB_D,
        XG_SWIZZLE_4KB_R,
        XG_SWIZZLE_4KB_Z_X,
        XG_SWIZZLE_4KB_S_X,
        XG_SWIZZLE_4KB_D_X,
        XG_SWIZZLE_4KB_R_X,
    ];
    for raw in modes_4kb {
        let mode = match TileMode::from_wire(raw) {
            Ok(mode) => mode,
            Err(err) => panic!("invalid 4KB mode {raw}: {err}"),
        };
        let desc = desc_with_tile_mode(32, 32, 1, 1, DXGI_R8G8B8A8_UNORM, mode);
        let layout = match params_from_xg_desc(&desc).and_then(|mut p| {
            p.pipe_bank_xor = 0x0B;
            compute_texture_layout(&p)
        }) {
            Ok(l) => l,
            Err(err) => panic!("4KB layout failed for {raw}: {err}"),
        };
        assert_eq!(layout.base_alignment_bytes, TILE_4K_BYTES);
        assert_eq!(layout.total_bytes, TILE_4K_BYTES);

        let desc_mips = desc_with_tile_mode(70, 50, 6, 2, DXGI_R8G8B8A8_UNORM, mode);
        let mip_layout = match params_from_xg_desc(&desc_mips).and_then(|mut p| {
            p.pipe_bank_xor = 0x07;
            compute_texture_layout(&p)
        }) {
            Ok(l) => l,
            Err(err) => panic!("4KB mip layout failed for {raw}: {err}"),
        };
        assert_eq!(mip_layout.base_alignment_bytes, TILE_4K_BYTES);
        assert!(mip_layout.planes[0].mip_tail_first_level < 6);
        let Ok(tiled_len) = usize::try_from(mip_layout.total_bytes) else {
            panic!("tiled_len overflow");
        };
        let mut tiled = vec![0u8; tiled_len];
        let src = fill_pattern(70 * 50 * 4, 0x42);
        let mut dst = vec![0u8; src.len()];
        assert!(copy_into_subresource(&mip_layout, &mut tiled, 0, 6, &src, 70 * 4, 0).is_ok());
        assert!(copy_from_subresource(&mip_layout, &mut dst, 0, 6, &tiled, 70 * 4, 0).is_ok());
        assert_eq!(dst, src);
    }

    let desc_3d_4kb = XgTextureDesc {
        dimension: XG_DIM_TEXTURE3D,
        pad0: 0,
        alignment: 0,
        width: 8,
        height: 16,
        depth_or_array_size: 8,
        mip_levels: 1,
        dxgi_format: DXGI_R8G8B8A8_UNORM,
        sample_count: 1,
        sample_quality: 0,
        layout: XG_TEXTURE_LAYOUT_SWIZZLE_BASE | XG_SWIZZLE_4KB_S_X,
        flags: 0,
        pad1: 0,
    };
    let layout_3d_4kb = match params_from_xg_desc(&desc_3d_4kb).and_then(|mut p| {
        p.pipe_bank_xor = 0x05;
        compute_texture_layout(&p)
    }) {
        Ok(l) => l,
        Err(err) => panic!("3D 4KB layout failed: {err}"),
    };
    assert_eq!(layout_3d_4kb.base_alignment_bytes, TILE_4K_BYTES);
    assert_eq!(layout_3d_4kb.total_bytes, TILE_4K_BYTES);
}

#[test]
fn z_order_t_and_var_64kb_modes_preserve_wire_identity_and_round_trip() {
    for raw in [
        XG_SWIZZLE_64KB_Z,
        XG_SWIZZLE_64KB_Z_T,
        XG_SWIZZLE_64KB_Z_X,
        XG_SWIZZLE_VAR_Z_X,
        XG_SWIZZLE_VAR_S_X,
        XG_SWIZZLE_VAR_D_X,
        XG_SWIZZLE_VAR_R_X,
    ] {
        let mode = match TileMode::from_wire(raw) {
            Ok(mode) => mode,
            Err(err) => panic!("invalid 64KB mode {raw}: {err}"),
        };
        let desc = desc_with_tile_mode(130, 70, 4, 1, DXGI_R8G8B8A8_UNORM, mode);
        let layout = match params_from_xg_desc(&desc).and_then(|mut p| {
            p.pipe_bank_xor = 0x39;
            compute_texture_layout(&p)
        }) {
            Ok(l) => l,
            Err(err) => panic!("64KB layout failed for {raw}: {err}"),
        };
        assert_eq!(layout.base_alignment_bytes, TILE_64K_BYTES);
        let abi = match to_abi_layout(&layout) {
            Ok(a) => a,
            Err(err) => panic!("to_abi_layout failed: {err}"),
        };
        assert_eq!(abi.plane[0].mip_levels[0].tile_mode, raw);
        let Ok(tiled_len) = usize::try_from(layout.total_bytes) else {
            panic!("tiled_len overflow");
        };
        let mut tiled = vec![0u8; tiled_len];
        let src = fill_pattern(130 * 70 * 4, 0x91);
        let mut dst = vec![0u8; src.len()];
        assert!(copy_into_subresource(&layout, &mut tiled, 0, 0, &src, 130 * 4, 0).is_ok());
        assert!(copy_from_subresource(&layout, &mut dst, 0, 0, &tiled, 130 * 4, 0).is_ok());
        assert_eq!(dst, src);
    }
}

#[test]
fn surface_layout_calculator_supports_standard4k_and_single_depth_3d() {
    assert_eq!(
        TileMode::from_swizzle_mode(SwizzleMode::Standard4K),
        TileMode::Sw4KbS
    );
    let module = XgModule::new();
    let bc1_small = SurfaceDesc {
        width: 16,
        height: 16,
        depth: 1,
        is_3d: false,
        mip_levels: 5,
        array_layers: 4,
        sample_count: 1,
        bytes_per_element: 8,
        block_width: 4,
        block_height: 4,
        has_stencil_plane: false,
        swizzle: SwizzleMode::Standard4K,
        pipe_bank_xor: 0,
    };
    let bc1_layout = match module.compute_layout(&bc1_small) {
        Ok(layout) => layout,
        Err(err) => panic!("expected 4K BC1 surface layout: {err}"),
    };
    assert_eq!(bc1_layout.alignment, TILE_4K_BYTES);
    assert_eq!(bc1_layout.total_bytes, 4 * TILE_4K_BYTES);

    let vol_depth_one = SurfaceDesc {
        width: 16,
        height: 16,
        depth: 1,
        is_3d: true,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        bytes_per_element: 4,
        block_width: 1,
        block_height: 1,
        has_stencil_plane: false,
        swizzle: SwizzleMode::Standard4K,
        pipe_bank_xor: 0,
    };
    let vol_layout = match module.compute_layout(&vol_depth_one) {
        Ok(layout) => layout,
        Err(err) => panic!("expected 3D depth=1 surface layout: {err}"),
    };
    assert_eq!(vol_layout.alignment, TILE_4K_BYTES);
    assert_eq!(vol_layout.total_bytes, 2 * TILE_4K_BYTES);
}

#[test]
fn detile_subresource_recovers_linear_bytes_from_swizzled_surface() {
    let module = XgModule::new();
    let desc = SurfaceDesc {
        width: 16,
        height: 8,
        depth: 1,
        is_3d: false,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        bytes_per_element: 4,
        block_width: 1,
        block_height: 1,
        has_stencil_plane: false,
        swizzle: SwizzleMode::Standard64KXor,
        pipe_bank_xor: 0,
    };
    let layout = compute_texture_layout(&TextureLayoutParams {
        width: 16,
        height: 8,
        depth: 1,
        is_3d: false,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw64KbSX,
        pipe_bank_xor: 0,
    });
    let Ok(layout) = layout else {
        panic!("expected valid tiled layout");
    };
    let row_pitch = 16u64 * 4;
    let src: Vec<u8> = (0..(16 * 8 * 4))
        .map(|i| u8::try_from((i * 19 + 7) & 0xFF).unwrap_or(0))
        .collect();
    let tiled_len = usize::try_from(layout.total_bytes).unwrap_or(0);
    let mut tiled = vec![0u8; tiled_len];
    assert!(copy_into_subresource(&layout, &mut tiled, 0, 0, &src, row_pitch, 0).is_ok());

    let mut detiled = vec![0u8; src.len()];
    let res = module.detile_subresource(&desc, 0, &tiled, &mut detiled, row_pitch, 0);
    assert!(res.is_ok(), "detile_subresource failed: {res:?}");
    assert_eq!(detiled, src);

    let mut short_dst = vec![0u8; src.len() - 4];
    assert!(
        module
            .detile_subresource(&desc, 0, &tiled, &mut short_dst, row_pitch, 0)
            .is_err()
    );
}
