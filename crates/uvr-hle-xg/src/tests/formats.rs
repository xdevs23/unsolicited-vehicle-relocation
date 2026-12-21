// SPDX-License-Identifier: MIT

use uvr_runtime_core::{ApiStatus, ComDispatcher, SwizzleMode};

use crate::XgModule;
use crate::abi::{
    XG_PLANE_USAGE_DEFAULT, XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET, XG_TEXTURE_LAYOUT_UNKNOWN,
    XgPackedMipInfo, XgResourceLayout, XgSubresourceTiling, XgTileShape,
};
use crate::error::{HRESULT_E_NOTIMPL, HRESULT_S_OK, XgError};
use crate::format::{FormatInfo, PlaneFormat};
use crate::layout::{TextureLayoutParams, compute_texture_layout};
use crate::layout_abi::{
    compute_subresource_tiling, params_from_xg_desc, suggest_swizzle_mode, to_abi_layout,
};
use crate::tests::com_api::{create_computer, ptr_mut_u64, ptr_u64};
use crate::tests::{
    DXGI_R8G8B8A8_UNORM, copy_from_subresource, copy_into_subresource, fill_pattern, make_2d_desc,
};
use crate::tile_mode::{TILE_64K_BYTES, TileMode};

const DXGI_NV12: u32 = 103;
const DXGI_P010: u32 = 104;
const DXGI_P016: u32 = 105;
const DXGI_Y210: u32 = 108;
const DXGI_Y216: u32 = 109;
const DXGI_NV11: u32 = 110;
const DXGI_P208: u32 = 130;

fn must_usize(value: u64) -> usize {
    match usize::try_from(value) {
        Ok(n) => n,
        Err(err) => panic!("expected usize-representable value {value}: {err}"),
    }
}

fn must_layout(
    w: u32,
    h: u32,
    mips: u16,
    dxgi_format: u32,
    swizzle: SwizzleMode,
) -> crate::ComputedTextureLayout {
    let desc = make_2d_desc(w, h, mips, 1, dxgi_format, swizzle);
    match params_from_xg_desc(&desc).and_then(|params| compute_texture_layout(&params)) {
        Ok(layout) => layout,
        Err(err) => panic!("layout failed for fmt={dxgi_format} {w}x{h} {swizzle:?}: {err}"),
    }
}

fn assert_planes_disjoint_and_round_trip(
    layout: &crate::ComputedTextureLayout,
    expected_dims: &[(u32, u32)],
) {
    assert_eq!(layout.planes.len(), expected_dims.len());
    let mut prev_end = 0u64;
    for (idx, &(exp_w, exp_h)) in expected_dims.iter().enumerate() {
        let plane = &layout.planes[idx];
        assert!(plane.base_offset_bytes >= prev_end);
        assert_eq!(plane.mips[0].width_elements, exp_w);
        assert_eq!(plane.mips[0].height_elements, exp_h);
        prev_end = plane.base_offset_bytes + plane.size_bytes;
    }
    assert!(prev_end <= layout.total_bytes);

    let mut tiled = vec![0xAAu8; must_usize(layout.total_bytes)];
    let mut expected_payloads = Vec::new();
    for (idx, &(exp_w, exp_h)) in expected_dims.iter().enumerate() {
        let plane_u32 = u32::try_from(idx).unwrap_or_else(|_| panic!("plane idx overflow"));
        let bpe = u64::from(layout.planes[idx].bytes_per_element);
        let row_bytes = u64::from(exp_w) * bpe;
        let payload = fill_pattern(
            must_usize(row_bytes * u64::from(exp_h)),
            0x13u8.wrapping_add(u8::try_from(idx).unwrap_or(0) * 0x61),
        );
        assert_eq!(
            copy_into_subresource(layout, &mut tiled, plane_u32, 0, &payload, row_bytes, 0),
            Ok(())
        );
        expected_payloads.push((plane_u32, row_bytes, payload));
    }
    for (plane_u32, row_bytes, payload) in expected_payloads {
        let mut dst = vec![0u8; payload.len()];
        assert_eq!(
            copy_from_subresource(layout, &mut dst, plane_u32, 0, &tiled, row_bytes, 0),
            Ok(())
        );
        assert_eq!(dst, payload);
    }
}

#[test]
fn planar_and_packed_yuv_format_metadata_matches_dxgi() {
    let cases = [
        (DXGI_NV12, (1, 1, 1), (2, 2, 2)),
        (DXGI_P010, (2, 1, 1), (4, 2, 2)),
        (DXGI_P016, (2, 1, 1), (4, 2, 2)),
        (DXGI_NV11, (1, 1, 1), (2, 4, 1)),
        (DXGI_P208, (1, 1, 1), (2, 2, 1)),
    ];
    for (fmt, (y_bpe, y_bw, y_bh), (uv_bpe, uv_bw, uv_bh)) in cases {
        let info = match FormatInfo::from_dxgi(fmt) {
            Ok(info) => info,
            Err(err) => panic!("expected planar format {fmt}: {err}"),
        };
        assert_eq!(info.plane_count(), 2);
        assert_eq!(
            info.plane_format(0),
            Ok(PlaneFormat {
                bytes_per_element: y_bpe,
                block_width: y_bw,
                block_height: y_bh,
            })
        );
        assert_eq!(
            info.plane_format(1),
            Ok(PlaneFormat {
                bytes_per_element: uv_bpe,
                block_width: uv_bw,
                block_height: uv_bh,
            })
        );
        assert_eq!(info.plane_format(2), Err(XgError::OutOfBounds));
    }

    for fmt in [DXGI_Y210, DXGI_Y216] {
        let info = match FormatInfo::from_dxgi(fmt) {
            Ok(info) => info,
            Err(err) => panic!("expected packed YUV format {fmt}: {err}"),
        };
        assert_eq!(info.plane_count(), 1);
        assert_eq!(info.bytes_per_element, 8);
        assert_eq!(info.block_width, 2);
        assert_eq!(info.block_height, 1);
    }

    for unsupported in [0, 5, 6, 7, 8, 66, 106] {
        assert_eq!(
            FormatInfo::from_dxgi(unsupported),
            Err(XgError::UnsupportedFormat {
                dxgi_format: unsupported,
            })
        );
    }
    let rgba = match FormatInfo::from_dxgi(DXGI_R8G8B8A8_UNORM) {
        Ok(info) => info,
        Err(err) => panic!("expected RGBA8 format: {err}"),
    };
    assert_eq!(rgba.plane_format(1), Err(XgError::OutOfBounds));
}

#[test]
fn nv12_linear_and_tiled_1080p_layout_tiling_and_abi() {
    let linear = must_layout(1920, 1080, 1, DXGI_NV12, SwizzleMode::Linear);
    assert_eq!(linear.planes.len(), 2);
    assert_eq!(linear.planes[0].mips[0].width_elements, 1920);
    assert_eq!(linear.planes[0].mips[0].height_elements, 1080);
    assert_eq!(linear.planes[0].mips[0].row_pitch_bytes, 2048);
    assert_eq!(linear.planes[0].size_bytes, 2_211_840);
    assert_eq!(linear.planes[1].base_offset_bytes, 2_211_840);
    assert_eq!(linear.planes[1].mips[0].width_elements, 960);
    assert_eq!(linear.planes[1].mips[0].height_elements, 540);
    assert_eq!(linear.planes[1].mips[0].row_pitch_bytes, 2048);
    assert_eq!(linear.planes[1].size_bytes, 1_105_920);
    assert_eq!(linear.total_bytes, 3_317_760);

    let tiled = must_layout(1920, 1080, 1, DXGI_NV12, SwizzleMode::Standard64KXor);
    assert_eq!(tiled.planes[0].base_offset_bytes, 0);
    assert_eq!(tiled.planes[0].size_bytes, 40 * TILE_64K_BYTES);
    assert_eq!(tiled.planes[1].base_offset_bytes, 40 * TILE_64K_BYTES);
    assert_eq!(tiled.planes[1].size_bytes, 20 * TILE_64K_BYTES);
    assert_eq!(tiled.total_bytes, 60 * TILE_64K_BYTES);

    let abi = match to_abi_layout(&tiled) {
        Ok(abi) => abi,
        Err(err) => panic!("to_abi_layout failed: {err}"),
    };
    assert_eq!(abi.planes, 2);
    assert_eq!(abi.plane[0].usage, XG_PLANE_USAGE_DEFAULT);
    assert_eq!(abi.plane[1].usage, XG_PLANE_USAGE_DEFAULT);
    assert_eq!(abi.plane[0].bytes_per_element, 1);
    assert_eq!(abi.plane[1].bytes_per_element, 2);

    assert_eq!(
        compute_subresource_tiling(&tiled, 0),
        Ok(XgSubresourceTiling {
            width_in_tiles: 8,
            height_in_tiles: 5,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 0,
        })
    );
    assert_eq!(
        compute_subresource_tiling(&tiled, 1),
        Ok(XgSubresourceTiling {
            width_in_tiles: 4,
            height_in_tiles: 5,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 40,
        })
    );

    let mut desc = make_2d_desc(128, 128, 1, 1, DXGI_NV12, SwizzleMode::Linear);
    desc.layout = XG_TEXTURE_LAYOUT_UNKNOWN;
    desc.flags = XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    assert_eq!(suggest_swizzle_mode(&desc), Ok(SwizzleMode::Standard64KXor));
}

#[test]
fn planar_and_packed_yuv_round_trip_with_disjoint_planes_across_tile_modes() {
    let modes = [
        SwizzleMode::Linear,
        SwizzleMode::Standard256B,
        SwizzleMode::Standard4K,
        SwizzleMode::Standard64KXor,
        SwizzleMode::StandardVarXor,
    ];
    let cases = [
        (DXGI_NV12, 132, 72, [(132, 72), (66, 36)]),
        (DXGI_P010, 132, 72, [(132, 72), (66, 36)]),
        (DXGI_P016, 132, 72, [(132, 72), (66, 36)]),
        (DXGI_NV11, 132, 65, [(132, 65), (33, 65)]),
        (DXGI_P208, 130, 70, [(130, 70), (65, 70)]),
    ];
    for (fmt, w, h, dims) in cases {
        for mode in modes {
            let layout = must_layout(w, h, 1, fmt, mode);
            assert_planes_disjoint_and_round_trip(&layout, &dims);
        }
    }

    for fmt in [DXGI_Y210, DXGI_Y216] {
        let layout = must_layout(256, 64, 1, fmt, SwizzleMode::Standard64K);
        assert_eq!(layout.total_bytes, TILE_64K_BYTES);
        assert_planes_disjoint_and_round_trip(&layout, &[(128, 64)]);
    }
}

#[test]
fn planar_yuv_rejects_3d_msaa_mips_indivisible_dims_and_bad_chroma_factors() {
    let nv12 = match FormatInfo::from_dxgi(DXGI_NV12) {
        Ok(info) => info,
        Err(err) => panic!("expected NV12 format: {err}"),
    };
    let base = TextureLayoutParams {
        width: 64,
        height: 64,
        depth: 1,
        is_3d: false,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        format: nv12,
        swizzle: TileMode::Sw64KbSX,
        pipe_bank_xor: 0,
    };
    let invalid_cases = [
        TextureLayoutParams {
            depth: 4,
            is_3d: true,
            ..base
        },
        TextureLayoutParams {
            sample_count: 4,
            ..base
        },
        TextureLayoutParams {
            mip_levels: 2,
            ..base
        },
        TextureLayoutParams { width: 63, ..base },
        TextureLayoutParams { height: 63, ..base },
        TextureLayoutParams {
            format: FormatInfo::planar_yuv(1, 2, 3, 2),
            ..base
        },
        TextureLayoutParams {
            format: FormatInfo::planar_yuv(1, 2, 2, 0),
            ..base
        },
    ];
    for params in invalid_cases {
        assert_eq!(
            compute_texture_layout(&params),
            Err(XgError::InvalidDimensions {
                width: params.width,
                height: params.height,
                depth: params.depth,
            })
        );
    }
    let nv11_bad = TextureLayoutParams {
        width: 130,
        format: match FormatInfo::from_dxgi(DXGI_NV11) {
            Ok(info) => info,
            Err(err) => panic!("expected NV11: {err}"),
        },
        ..base
    };
    assert_eq!(
        compute_texture_layout(&nv11_bad),
        Err(XgError::InvalidDimensions {
            width: 130,
            height: 64,
            depth: 1,
        })
    );
}

fn assert_com_nv12_round_trip(module: &XgModule, iface: u32, handle: u64, size: u64) {
    let mut tiled = vec![0u8; must_usize(size)];
    let y_src = fill_pattern(128 * 64, 0x22);
    let uv_src = fill_pattern(128 * 32, 0x99);
    for (plane, src) in [(0u64, &y_src), (1u64, &uv_src)] {
        assert_eq!(
            module
                .invoke_com(
                    iface,
                    handle,
                    8,
                    &[
                        ptr_mut_u64(tiled.as_mut_ptr()),
                        plane,
                        0,
                        ptr_u64(src.as_ptr()),
                        128,
                        0,
                    ],
                )
                .return_value,
            HRESULT_S_OK
        );
    }
    for (plane, expected) in [(0u64, &y_src), (1u64, &uv_src)] {
        let mut dst = vec![0u8; expected.len()];
        assert_eq!(
            module
                .invoke_com(
                    iface,
                    handle,
                    9,
                    &[
                        ptr_mut_u64(dst.as_mut_ptr()),
                        plane,
                        0,
                        0,
                        ptr_u64(tiled.as_ptr()),
                        128,
                        0,
                    ],
                )
                .return_value,
            HRESULT_S_OK
        );
        assert_eq!(dst, *expected);
    }
}

#[test]
fn com_computer_nv12_covers_layout_offsets_copy_tiling_and_unimplemented_slots() {
    let module = XgModule::new();
    let desc = make_2d_desc(128, 64, 1, 1, DXGI_NV12, SwizzleMode::Standard64KXor);
    let (iface, handle) = create_computer(&module, &desc);

    let size = module.invoke_com(iface, handle, 3, &[]).return_value;
    let align = module.invoke_com(iface, handle, 4, &[]).return_value;
    assert_eq!(align, TILE_64K_BYTES);
    assert_eq!(size, 2 * TILE_64K_BYTES);

    let mut abi = XgResourceLayout::default();
    assert_eq!(
        module
            .invoke_com(iface, handle, 2, &[ptr_mut_u64(&raw mut abi)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(abi.planes, 2);
    assert_eq!(module.invoke_com(iface, handle, 5, &[0, 0]).return_value, 0);
    assert_eq!(
        module.invoke_com(iface, handle, 5, &[1, 0]).return_value,
        TILE_64K_BYTES
    );
    assert_eq!(
        module
            .invoke_com(iface, handle, 7, &[0, 0, 0, 0, 0, 0, 0])
            .return_value,
        HRESULT_E_NOTIMPL
    );
    assert_eq!(
        module.invoke_com(iface, handle, 11, &[0, 0]).return_value,
        HRESULT_E_NOTIMPL
    );

    assert_com_nv12_round_trip(&module, iface, handle, size);

    let mut total_tiles = 0u32;
    let mut packed = XgPackedMipInfo::default();
    let mut shape = XgTileShape::default();
    let mut num_subres = 2u32;
    let mut tilings = [XgSubresourceTiling::default(); 2];
    let res = module.invoke_com(
        iface,
        handle,
        10,
        &[
            ptr_mut_u64(&raw mut total_tiles),
            ptr_mut_u64(&raw mut packed),
            ptr_mut_u64(&raw mut shape),
            ptr_mut_u64(&raw mut num_subres),
            0,
            ptr_mut_u64(tilings.as_mut_ptr()),
        ],
    );
    assert_eq!(res.status, ApiStatus::Ok);
    assert_eq!(res.return_value, 0);
    assert_eq!(total_tiles, 2);
    assert_eq!(num_subres, 2);
    assert_eq!(tilings[0].start_tile_index_in_overall_resource, 0);
    assert_eq!(tilings[1].start_tile_index_in_overall_resource, 1);

    module.release_com(iface, handle);
}
