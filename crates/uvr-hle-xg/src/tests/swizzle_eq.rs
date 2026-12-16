// SPDX-License-Identifier: MIT

use crate::format::FormatInfo;
use crate::layout::{TextureLayoutParams, compute_texture_layout};
use crate::swizzle::texel_element_offset_bytes;
use crate::tile_mode::{TILE_64K_BYTES, TileBlockSize, TileExtent, TileMode};

const ALL_TILED_MODES: [TileMode; 27] = [
    TileMode::Sw256BS,
    TileMode::Sw256BD,
    TileMode::Sw256BR,
    TileMode::Sw4KbZ,
    TileMode::Sw4KbS,
    TileMode::Sw4KbD,
    TileMode::Sw4KbR,
    TileMode::Sw64KbZ,
    TileMode::Sw64KbS,
    TileMode::Sw64KbD,
    TileMode::Sw64KbR,
    TileMode::Sw64KbZT,
    TileMode::Sw64KbST,
    TileMode::Sw64KbDT,
    TileMode::Sw64KbRT,
    TileMode::Sw4KbZX,
    TileMode::Sw4KbSX,
    TileMode::Sw4KbDX,
    TileMode::Sw4KbRX,
    TileMode::Sw64KbZX,
    TileMode::Sw64KbSX,
    TileMode::Sw64KbDX,
    TileMode::Sw64KbRX,
    TileMode::SwVarZX,
    TileMode::SwVarSX,
    TileMode::SwVarDX,
    TileMode::SwVarRX,
];

fn deposit_bits(value: u32, mask: u64) -> u64 {
    let mut out = 0u64;
    let mut src_bit = 0u32;
    for dst_bit in 0..16u32 {
        if ((mask >> dst_bit) & 1) != 0 {
            out |= u64::from((value >> src_bit) & 1) << dst_bit;
            src_bit += 1;
        }
    }
    out
}

fn assert_all_mips_disjoint(params: &TextureLayoutParams) {
    let layout = match compute_texture_layout(params) {
        Ok(l) => l,
        Err(err) => panic!("layout failed for {:?}: {err}", params.swizzle),
    };
    let plane = &layout.planes[0];
    let bpe = u64::from(plane.bytes_per_element);
    let total_slots = usize::try_from(layout.total_bytes / bpe).unwrap_or(0);
    let mut occupied = vec![false; total_slots];

    let slices = if layout.is_3d { 1 } else { layout.array_layers };
    for slice in 0..slices {
        for (mip_idx, mip_layout) in plane.mips.iter().enumerate() {
            let mip = u32::try_from(mip_idx).unwrap_or(0);
            let z_count = if layout.is_3d { mip_layout.depth } else { 1 };
            for z_off in 0..z_count {
                let z = if layout.is_3d { z_off } else { slice };
                for y in 0..mip_layout.height_elements {
                    for x in 0..mip_layout.width_elements {
                        let off = match texel_element_offset_bytes(&layout, 0, mip, x, y, z, 0) {
                            Ok(o) => o,
                            Err(err) => panic!("offset failed mip={mip} ({x},{y},{z}): {err}"),
                        };
                        assert!(off + bpe <= layout.total_bytes);
                        assert_eq!(off % bpe, 0);
                        let slot = usize::try_from(off / bpe).unwrap_or(usize::MAX);
                        assert!(
                            !occupied[slot],
                            "collision at offset {off} for {:?} mip={mip} ({x},{y},{z})",
                            params.swizzle
                        );
                        occupied[slot] = true;
                    }
                }
            }
        }
    }
}

#[test]
fn all_2d_modes_and_bpes_are_bijective_on_single_and_multi_tile_slices() {
    for mode in ALL_TILED_MODES {
        let Some(block) = mode.block_size() else {
            panic!("expected tiled block size");
        };
        let tile_bytes = block.byte_size();
        for bpe in [1u32, 2, 4, 8, 16] {
            let tile = match TileExtent::for_mode_samples(mode, bpe, false, 1) {
                Ok(t) => t,
                Err(err) => panic!("tile extent failed for {mode:?} bpe={bpe}: {err}"),
            };
            let params = TextureLayoutParams {
                width: tile.width * 2,
                height: tile.height * 2,
                depth: 1,
                is_3d: false,
                mip_levels: 1,
                array_layers: 4,
                sample_count: 1,
                format: FormatInfo::uncompressed(bpe),
                swizzle: mode,
                pipe_bank_xor: 0xA5,
            };
            let layout = match compute_texture_layout(&params) {
                Ok(l) => l,
                Err(err) => panic!("2D layout failed for {mode:?} bpe={bpe}: {err}"),
            };
            let bpe_u64 = u64::from(bpe);
            let slots_per_tile = usize::try_from(tile_bytes / bpe_u64).unwrap_or(0);
            for (slice, tx, ty) in [(0u32, 0u32, 0u32), (3, 1, 1)] {
                let mut seen = vec![false; slots_per_tile];
                let tile_idx = u64::from(ty * 2 + tx);
                let expected_base = u64::from(slice) * (4 * tile_bytes) + tile_idx * tile_bytes;
                for ly in 0..tile.height {
                    for lx in 0..tile.width {
                        let x = tx * tile.width + lx;
                        let y = ty * tile.height + ly;
                        let off = match texel_element_offset_bytes(&layout, 0, 0, x, y, slice, 0) {
                            Ok(o) => o,
                            Err(err) => panic!("2D offset failed {mode:?} bpe={bpe}: {err}"),
                        };
                        assert!(off >= expected_base && off < expected_base + tile_bytes);
                        assert_eq!(off % bpe_u64, 0);
                        let slot = usize::try_from((off - expected_base) / bpe_u64).unwrap_or(0);
                        assert!(
                            !seen[slot],
                            "2D collision for {mode:?} bpe={bpe} slice={slice} ({x},{y})"
                        );
                        seen[slot] = true;
                    }
                }
                assert!(seen.iter().all(|&v| v));
            }
        }
    }
}

#[test]
fn all_3d_modes_and_bpes_are_bijective_across_multi_tile_volumes() {
    for mode in ALL_TILED_MODES {
        let Some(block) = mode.block_size() else {
            panic!("expected tiled block size");
        };
        if matches!(block, TileBlockSize::Bytes256) {
            continue;
        }
        let tile_bytes = block.byte_size();
        for bpe in [1u32, 2, 4, 8, 16] {
            let tile = match TileExtent::for_mode_samples(mode, bpe, true, 1) {
                Ok(t) => t,
                Err(err) => panic!("3D tile extent failed for {mode:?} bpe={bpe}: {err}"),
            };
            let params = TextureLayoutParams {
                width: tile.width * 2,
                height: tile.height * 2,
                depth: tile.depth * 2,
                is_3d: true,
                mip_levels: 1,
                array_layers: 1,
                sample_count: 1,
                format: FormatInfo::uncompressed(bpe),
                swizzle: mode,
                pipe_bank_xor: 0x6B,
            };
            let layout = match compute_texture_layout(&params) {
                Ok(l) => l,
                Err(err) => panic!("3D layout failed for {mode:?} bpe={bpe}: {err}"),
            };
            let bpe_u64 = u64::from(bpe);
            let slots_per_tile = usize::try_from(tile_bytes / bpe_u64).unwrap_or(0);
            for (tx, ty, tz) in [(0u32, 0u32, 0u32), (1, 1, 1)] {
                let mut seen = vec![false; slots_per_tile];
                let tile_idx = u64::from((tz * 2 + ty) * 2 + tx);
                let expected_base = tile_idx * tile_bytes;
                for lz in 0..tile.depth {
                    for ly in 0..tile.height {
                        for lx in 0..tile.width {
                            let x = tx * tile.width + lx;
                            let y = ty * tile.height + ly;
                            let z = tz * tile.depth + lz;
                            let off = match texel_element_offset_bytes(&layout, 0, 0, x, y, z, 0) {
                                Ok(o) => o,
                                Err(err) => panic!("3D offset failed {mode:?} bpe={bpe}: {err}"),
                            };
                            assert!(off >= expected_base && off < expected_base + tile_bytes);
                            assert_eq!(off % bpe_u64, 0);
                            let slot =
                                usize::try_from((off - expected_base) / bpe_u64).unwrap_or(0);
                            assert!(
                                !seen[slot],
                                "3D collision for {mode:?} bpe={bpe} ({x},{y},{z})"
                            );
                            seen[slot] = true;
                        }
                    }
                }
                assert!(seen.iter().all(|&v| v));
            }
        }
    }
}

#[test]
fn spot_checks_gfx10_3_standard_display_and_bc7_xor_equations() {
    let std_params = TextureLayoutParams {
        width: 128,
        height: 128,
        depth: 1,
        is_3d: false,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw64KbS,
        pipe_bank_xor: 0,
    };
    let std_layout = match compute_texture_layout(&std_params) {
        Ok(l) => l,
        Err(err) => panic!("64KB_S layout failed: {err}"),
    };
    for y in 0..128u32 {
        for x in 0..128u32 {
            let expected = deposit_bits(x, 0xAA8C) | deposit_bits(y, 0x5570);
            assert_eq!(
                texel_element_offset_bytes(&std_layout, 0, 0, x, y, 0, 0),
                Ok(expected)
            );
        }
    }

    let bc7_params = TextureLayoutParams {
        width: 512,
        height: 512,
        depth: 1,
        is_3d: false,
        mip_levels: 1,
        array_layers: 4,
        sample_count: 1,
        format: FormatInfo::block_4x4(16),
        swizzle: TileMode::Sw64KbSX,
        pipe_bank_xor: 0x3A,
    };
    let bc7_layout = match compute_texture_layout(&bc7_params) {
        Ok(l) => l,
        Err(err) => panic!("BC7 64KB_S_X layout failed: {err}"),
    };
    let (bx, by, slice) = (0b101_0101u32, 0b110_1010u32, 3u32);
    let expected_bc7_intra = ((u64::from(by & 1) << 4)
        | (u64::from((by >> 1) & 1) << 5)
        | (u64::from(bx & 1) << 6)
        | (u64::from((bx >> 1) & 1) << 7)
        | (u64::from(((by >> 2) ^ (bx >> 6)) & 1) << 8)
        | (u64::from(((bx >> 2) ^ (by >> 6)) & 1) << 9)
        | (u64::from(((slice >> 2) ^ (by >> 3) ^ (bx >> 5)) & 1) << 10)
        | (u64::from(((slice >> 1) ^ (bx >> 3) ^ (by >> 5)) & 1) << 11)
        | (u64::from((slice ^ (bx >> 4) ^ (by >> 4)) & 1) << 12)
        | (u64::from((bx >> 4) & 1) << 13)
        | (u64::from((by >> 5) & 1) << 14)
        | (u64::from((bx >> 5) & 1) << 15))
        ^ (0x3Au64 << 8);
    let expected_bc7_tile = u64::from(slice) * (4 * TILE_64K_BYTES) + 3 * TILE_64K_BYTES;
    assert_eq!(
        texel_element_offset_bytes(&bc7_layout, 0, 0, bx, by, slice, 0),
        Ok(expected_bc7_tile + expected_bc7_intra)
    );

    let disp_params = TextureLayoutParams {
        width: 256,
        height: 256,
        depth: 1,
        is_3d: false,
        mip_levels: 1,
        array_layers: 4,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw64KbDX,
        pipe_bank_xor: 0x17,
    };
    let disp_layout = match compute_texture_layout(&disp_params) {
        Ok(l) => l,
        Err(err) => panic!("64KB_D_X layout failed: {err}"),
    };
    let (dx, dy, dslice) = (0b1010_1101u32, 0b1101_0011u32, 2u32);
    let expected_disp_intra = ((u64::from(dx & 1) << 2)
        | (u64::from((dx >> 1) & 1) << 3)
        | (u64::from(dy & 1) << 4)
        | (u64::from((dy >> 1) & 1) << 5)
        | (u64::from((dx >> 2) & 1) << 6)
        | (u64::from((dy >> 2) & 1) << 7)
        | (u64::from(((dy >> 3) ^ (dx >> 7)) & 1) << 8)
        | (u64::from(((dx >> 3) ^ (dy >> 7)) & 1) << 9)
        | (u64::from(((dslice >> 2) ^ (dy >> 4) ^ (dx >> 6)) & 1) << 10)
        | (u64::from(((dslice >> 1) ^ (dx >> 4) ^ (dy >> 6)) & 1) << 11)
        | (u64::from((dslice ^ (dx >> 5) ^ (dy >> 5)) & 1) << 12)
        | (u64::from((dx >> 5) & 1) << 13)
        | (u64::from((dy >> 6) & 1) << 14)
        | (u64::from((dx >> 6) & 1) << 15))
        ^ (0x17u64 << 8);
    let expected_disp_tile = u64::from(dslice) * (4 * TILE_64K_BYTES) + 3 * TILE_64K_BYTES;
    assert_eq!(
        texel_element_offset_bytes(&disp_layout, 0, 0, dx, dy, dslice, 0),
        Ok(expected_disp_tile + expected_disp_intra)
    );
}

#[test]
fn gfx10_reverse_mip_order_and_mip_tail_coordinates_match_spec() {
    let params_2d = TextureLayoutParams {
        width: 256,
        height: 256,
        depth: 1,
        is_3d: false,
        mip_levels: 9,
        array_layers: 1,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw64KbSX,
        pipe_bank_xor: 0x4E,
    };
    let layout = match compute_texture_layout(&params_2d) {
        Ok(l) => l,
        Err(err) => panic!("256x256 mip chain failed: {err}"),
    };
    let plane = &layout.planes[0];
    assert_eq!(plane.mip_tail_first_level, 2);
    assert_eq!(plane.mips[0].offset_in_slice_bytes, 2 * TILE_64K_BYTES);
    assert_eq!(plane.mips[0].macro_block_offset_bytes, 2 * TILE_64K_BYTES);
    assert_eq!(plane.mips[1].offset_in_slice_bytes, TILE_64K_BYTES);
    assert_eq!(plane.mips[1].macro_block_offset_bytes, TILE_64K_BYTES);
    let expected_tail_coords = [
        [64, 0, 0],
        [0, 64, 0],
        [32, 0, 0],
        [0, 32, 0],
        [16, 0, 0],
        [8, 16, 0],
        [0, 24, 0],
    ];
    for (idx, expected_coord) in expected_tail_coords.into_iter().enumerate() {
        let mip = &plane.mips[2 + idx];
        assert_eq!(mip.macro_block_offset_bytes, 0);
        assert_eq!(mip.mip_tail_coord, expected_coord);
    }
    assert_all_mips_disjoint(&params_2d);

    let single_mip = TextureLayoutParams {
        width: 32,
        height: 32,
        depth: 1,
        is_3d: false,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw64KbSX,
        pipe_bank_xor: 0,
    };
    let single_layout = match compute_texture_layout(&single_mip) {
        Ok(l) => l,
        Err(err) => panic!("single mip failed: {err}"),
    };
    assert_eq!(single_layout.planes[0].mip_tail_first_level, 1);
    assert_eq!(single_layout.planes[0].mips[0].offset_in_slice_bytes, 0);
    assert_eq!(single_layout.planes[0].mips[0].macro_block_offset_bytes, 0);
    assert_eq!(single_layout.planes[0].mips[0].mip_tail_coord, [0, 0, 0]);
}

#[test]
fn gfx10_multi_mip_chains_are_disjoint_across_formats_and_dimensions() {
    let bc7_chain = TextureLayoutParams {
        width: 512,
        height: 256,
        depth: 1,
        is_3d: false,
        mip_levels: 10,
        array_layers: 2,
        sample_count: 1,
        format: FormatInfo::block_4x4(16),
        swizzle: TileMode::Sw64KbSX,
        pipe_bank_xor: 0x5C,
    };
    assert_all_mips_disjoint(&bc7_chain);

    let four_kb_chain = TextureLayoutParams {
        width: 64,
        height: 64,
        depth: 1,
        is_3d: false,
        mip_levels: 7,
        array_layers: 2,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw4KbSX,
        pipe_bank_xor: 0x09,
    };
    assert_all_mips_disjoint(&four_kb_chain);

    let tall_4kb_chain = TextureLayoutParams {
        width: 16,
        height: 32,
        depth: 1,
        is_3d: false,
        mip_levels: 6,
        array_layers: 1,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw4KbDX,
        pipe_bank_xor: 0x0D,
    };
    assert_all_mips_disjoint(&tall_4kb_chain);

    let volume_64k = TextureLayoutParams {
        width: 64,
        height: 64,
        depth: 32,
        is_3d: true,
        mip_levels: 7,
        array_layers: 1,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw64KbSX,
        pipe_bank_xor: 0x2B,
    };
    assert_all_mips_disjoint(&volume_64k);

    let small_volume_4k = TextureLayoutParams {
        width: 16,
        height: 16,
        depth: 16,
        is_3d: true,
        mip_levels: 5,
        array_layers: 1,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw4KbSX,
        pipe_bank_xor: 0x07,
    };
    assert_all_mips_disjoint(&small_volume_4k);

    let rev_256b = TextureLayoutParams {
        width: 64,
        height: 64,
        depth: 1,
        is_3d: false,
        mip_levels: 7,
        array_layers: 1,
        sample_count: 1,
        format: FormatInfo::uncompressed(4),
        swizzle: TileMode::Sw256BS,
        pipe_bank_xor: 0,
    };
    let rev_layout = match compute_texture_layout(&rev_256b) {
        Ok(l) => l,
        Err(err) => panic!("256B mip chain failed: {err}"),
    };
    assert_eq!(rev_layout.planes[0].mip_tail_first_level, 7);
    assert_eq!(rev_layout.planes[0].mips[6].offset_in_slice_bytes, 0);
    assert!(
        rev_layout.planes[0].mips[0].offset_in_slice_bytes
            > rev_layout.planes[0].mips[1].offset_in_slice_bytes
    );
    assert_all_mips_disjoint(&rev_256b);
}
