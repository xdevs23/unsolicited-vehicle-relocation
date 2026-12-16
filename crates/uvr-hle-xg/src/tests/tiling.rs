// SPDX-License-Identifier: MIT

use uvr_runtime_core::{ApiStatus, ComDispatcher, SwizzleMode};

use crate::XgModule;
use crate::abi::{
    XG_DIM_TEXTURE1D, XG_DIM_TEXTURE3D, XG_PLANE_USAGE_DEPTH, XG_PLANE_USAGE_STENCIL,
    XG_TEXTURE_LAYOUT_ROW_MAJOR, XG_TEXTURE_LAYOUT_SWIZZLE_BASE, XgPackedMipInfo, XgResourceLayout,
    XgSubresourceTiling, XgTextureDesc, XgTileShape,
};
use crate::error::{HRESULT_S_OK, XgError};
use crate::layout::compute_texture_layout;
use crate::layout_abi::{
    compute_subresource_tiling, compute_tiling_summary, params_from_xg_desc, to_abi_layout,
};
use crate::tests::com_api::{create_computer, ptr_mut_u64, ptr_u64};
use crate::tests::{
    DXGI_BC1_UNORM, DXGI_BC7_UNORM, DXGI_D32_FLOAT_S8X24_UINT, DXGI_R8G8B8A8_UNORM, DXGI_R16_FLOAT,
    DXGI_R32G32B32A32_FLOAT, make_2d_desc,
};
use crate::tile_mode::{
    TILE_4K_BYTES, TILE_64K_BYTES, TileExtent, TileMode, XG_SWIZZLE_4KB_S, XG_SWIZZLE_64KB_D,
    XG_SWIZZLE_64KB_S, XG_SWIZZLE_64KB_S_X,
};

const DXGI_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_YUY2: u32 = 107;

#[test]
fn com_computer_get_resource_tiling_queries_and_fills_subresources() {
    let module = XgModule::new();
    let desc = make_2d_desc(
        256,
        256,
        2,
        2,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Standard64KXor,
    );
    let (iface, handle) = create_computer(&module, &desc);

    let mut total_tiles: u32 = 0;
    let mut packed_mip = XgPackedMipInfo::default();
    let mut tile_shape = XgTileShape::default();
    let mut num_subres: u32 = 0;
    let query_res = module.invoke_com(
        iface,
        handle,
        10,
        &[
            ptr_mut_u64(&raw mut total_tiles),
            ptr_mut_u64(&raw mut packed_mip),
            ptr_mut_u64(&raw mut tile_shape),
            ptr_mut_u64(&raw mut num_subres),
            0,
            0,
        ],
    );
    assert_eq!(query_res.status, ApiStatus::Ok);
    assert_eq!(query_res.return_value, 0);
    assert_eq!(total_tiles, 10);
    assert_eq!(packed_mip.num_standard_mips, 2);
    assert_eq!(packed_mip.num_packed_mips, 0);
    assert_eq!(packed_mip.num_tiles_for_packed_mips, 0);
    assert_eq!(packed_mip.start_tile_index_in_overall_resource, 0);
    assert_eq!(tile_shape.width_in_texels, 128);
    assert_eq!(tile_shape.height_in_texels, 128);
    assert_eq!(tile_shape.depth_in_texels, 1);
    assert_eq!(num_subres, 4);

    let mut tilings = [XgSubresourceTiling::default(); 2];
    num_subres = 2;
    let fill_res = module.invoke_com(
        iface,
        handle,
        10,
        &[
            0,
            0,
            0,
            ptr_mut_u64(&raw mut num_subres),
            1,
            ptr_mut_u64(tilings.as_mut_ptr()),
        ],
    );
    assert_eq!(fill_res.status, ApiStatus::Ok);
    assert_eq!(fill_res.return_value, 0);
    assert_eq!(num_subres, 2);
    assert_eq!(tilings[0].width_in_tiles, 1);
    assert_eq!(tilings[0].height_in_tiles, 1);
    assert_eq!(tilings[0].depth_in_tiles, 1);
    assert_eq!(tilings[0].start_tile_index_in_overall_resource, 0);
    assert_eq!(tilings[1].width_in_tiles, 2);
    assert_eq!(tilings[1].height_in_tiles, 2);
    assert_eq!(tilings[1].depth_in_tiles, 1);
    assert_eq!(tilings[1].start_tile_index_in_overall_resource, 6);

    assert_eq!(
        module
            .invoke_com(iface, handle, 10, &[0, 0, 0, 0, 0, 0])
            .return_value,
        0
    );

    module.release_com(iface, handle);
}

#[test]
fn com_computer_get_resource_tiling_reports_packed_mip_tail() {
    let module = XgModule::new();
    let full_chain = make_2d_desc(
        2048,
        2048,
        12,
        1,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Standard64KXor,
    );
    let (chain_iface, chain_handle) = create_computer(&module, &full_chain);
    let mut chain_tiles: u32 = 0;
    let mut chain_packed = XgPackedMipInfo::default();
    let mut chain_shape = XgTileShape::default();
    let chain_res = module.invoke_com(
        chain_iface,
        chain_handle,
        10,
        &[
            ptr_mut_u64(&raw mut chain_tiles),
            ptr_mut_u64(&raw mut chain_packed),
            ptr_mut_u64(&raw mut chain_shape),
            0,
            0,
            0,
        ],
    );
    assert_eq!(chain_res.status, ApiStatus::Ok);
    assert_eq!(chain_packed.num_standard_mips, 5);
    assert_eq!(chain_packed.num_packed_mips, 7);
    assert_eq!(chain_packed.num_tiles_for_packed_mips, 1);
    assert_eq!(chain_packed.start_tile_index_in_overall_resource, 0);
    assert_eq!(chain_tiles, 342);
    module.release_com(chain_iface, chain_handle);
}

#[test]
fn abi_layout_populates_dimension_usage_pitch_pixels_and_mip_limit() {
    let ds_desc = make_2d_desc(
        64,
        64,
        1,
        1,
        DXGI_D32_FLOAT_S8X24_UINT,
        SwizzleMode::Rotated64KXor,
    );
    let ds_abi = match params_from_xg_desc(&ds_desc)
        .and_then(|p| compute_texture_layout(&p))
        .and_then(|l| to_abi_layout(&l))
    {
        Ok(abi) => abi,
        Err(err) => panic!("depth-stencil abi layout failed: {err}"),
    };
    assert_eq!(ds_abi.planes, 2);
    assert_eq!(ds_abi.plane[0].usage, XG_PLANE_USAGE_DEPTH);
    assert_eq!(ds_abi.plane[1].usage, XG_PLANE_USAGE_STENCIL);

    let bc7_desc = make_2d_desc(256, 256, 1, 1, DXGI_BC7_UNORM, SwizzleMode::Standard64KXor);
    let bc7_abi = match params_from_xg_desc(&bc7_desc)
        .and_then(|p| compute_texture_layout(&p))
        .and_then(|l| to_abi_layout(&l))
    {
        Ok(abi) => abi,
        Err(err) => panic!("bc7 abi layout failed: {err}"),
    };
    assert_eq!(
        bc7_abi.plane[0].mip_levels[0].pitch_pixels,
        bc7_abi.plane[0].mip_levels[0].padded_width_elements * 4
    );

    let module = XgModule::new();
    let tex1d_desc = XgTextureDesc {
        dimension: XG_DIM_TEXTURE1D,
        pad0: 0,
        alignment: 0,
        width: 128,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        dxgi_format: DXGI_R8G8B8A8_UNORM,
        sample_count: 1,
        sample_quality: 0,
        layout: XG_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
        pad1: 0,
    };
    let (iface, handle) = create_computer(&module, &tex1d_desc);
    let mut abi_1d = XgResourceLayout::default();
    assert_eq!(
        module
            .invoke_com(iface, handle, 2, &[ptr_u64(&raw mut abi_1d)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(abi_1d.dimension, XG_DIM_TEXTURE1D);
    module.release_com(iface, handle);

    let tex3d_desc = XgTextureDesc {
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
    let abi_3d = match params_from_xg_desc(&tex3d_desc)
        .and_then(|p| compute_texture_layout(&p))
        .and_then(|l| to_abi_layout(&l))
    {
        Ok(abi) => abi,
        Err(err) => panic!("3d abi layout failed: {err}"),
    };
    assert_eq!(abi_3d.dimension, XG_DIM_TEXTURE3D);
    assert_eq!(abi_3d.plane[0].mip_levels[0].depth_or_array_size, 16);

    let too_many_mips = make_2d_desc(
        32768,
        32768,
        16,
        1,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Standard64KXor,
    );
    assert_eq!(
        params_from_xg_desc(&too_many_mips).and_then(|p| compute_texture_layout(&p)),
        Err(XgError::InvalidDimensions {
            width: 32768,
            height: 32768,
            depth: 1,
        })
    );
}

fn layout_2d(
    w: u32,
    h: u32,
    mips: u16,
    fmt: u32,
    swizzle: SwizzleMode,
) -> crate::ComputedTextureLayout {
    let desc = make_2d_desc(w, h, mips, 1, fmt, swizzle);
    match params_from_xg_desc(&desc).and_then(|p| compute_texture_layout(&p)) {
        Ok(layout) => layout,
        Err(err) => panic!("2D layout {w}x{h} failed: {err}"),
    }
}

#[test]
fn tall_non_square_textures_enter_mip_tail_with_only_width_halved() {
    let rgba_256x512 = layout_2d(256, 512, 10, DXGI_R8G8B8A8_UNORM, SwizzleMode::Standard64K);
    assert_eq!(rgba_256x512.planes[0].mip_tail_first_level, 2);
    assert_eq!(rgba_256x512.total_bytes, 11 * TILE_64K_BYTES);

    let bc1_512x1024 = layout_2d(512, 1024, 11, DXGI_BC1_UNORM, SwizzleMode::Standard64K);
    assert_eq!(bc1_512x1024.planes[0].mip_tail_first_level, 2);
    assert_eq!(bc1_512x1024.total_bytes, 7 * TILE_64K_BYTES);

    let rgba_64x128 = layout_2d(64, 128, 8, DXGI_R8G8B8A8_UNORM, SwizzleMode::Standard64K);
    assert_eq!(rgba_64x128.planes[0].mip_tail_first_level, 0);
    assert_eq!(rgba_64x128.total_bytes, TILE_64K_BYTES);

    let rgba_16x32_4k = layout_2d(16, 32, 6, DXGI_R8G8B8A8_UNORM, SwizzleMode::Standard4K);
    assert_eq!(rgba_16x32_4k.planes[0].mip_tail_first_level, 0);
    assert_eq!(rgba_16x32_4k.total_bytes, TILE_4K_BYTES);
}

#[test]
fn volume_4kb_thick_extents_and_gfx10_full_depth_3d_mip_chain() {
    assert_eq!(
        TileExtent::for_mode_samples(TileMode::Sw4KbS, 2, true, 1),
        Ok(TileExtent {
            width: 8,
            height: 16,
            depth: 16,
        })
    );
    assert_eq!(
        TileExtent::for_mode_samples(TileMode::Sw4KbS, 4, true, 1),
        Ok(TileExtent {
            width: 8,
            height: 16,
            depth: 8,
        })
    );
    assert_eq!(
        TileExtent::for_mode_samples(TileMode::Sw4KbS, 16, true, 1),
        Ok(TileExtent {
            width: 4,
            height: 8,
            depth: 8,
        })
    );
    assert!(!TileMode::Sw64KbD.is_thick_3d(true));
    assert!(!TileMode::Sw64KbR.is_thick_3d(true));
    assert!(TileMode::Sw64KbS.is_thick_3d(true));
    assert!(TileMode::Sw64KbZ.is_thick_3d(true));

    for (w, h, d, fmt) in [
        (8u64, 16u32, 16u16, DXGI_R16_FLOAT),
        (8, 16, 8, DXGI_R8G8B8A8_UNORM),
        (4, 8, 8, DXGI_R32G32B32A32_FLOAT),
    ] {
        let desc = XgTextureDesc {
            dimension: XG_DIM_TEXTURE3D,
            pad0: 0,
            alignment: 0,
            width: w,
            height: h,
            depth_or_array_size: d,
            mip_levels: 1,
            dxgi_format: fmt,
            sample_count: 1,
            sample_quality: 0,
            layout: XG_TEXTURE_LAYOUT_SWIZZLE_BASE | XG_SWIZZLE_4KB_S,
            flags: 0,
            pad1: 0,
        };
        let layout = match params_from_xg_desc(&desc).and_then(|p| compute_texture_layout(&p)) {
            Ok(l) => l,
            Err(err) => panic!("4KB 3D {w}x{h}x{d} failed: {err}"),
        };
        assert_eq!(layout.total_bytes, TILE_4K_BYTES);
    }

    let vol_256 = XgTextureDesc {
        dimension: XG_DIM_TEXTURE3D,
        pad0: 0,
        alignment: 0,
        width: 256,
        height: 256,
        depth_or_array_size: 256,
        mip_levels: 9,
        dxgi_format: DXGI_R8G8B8A8_UNORM,
        sample_count: 1,
        sample_quality: 0,
        layout: XG_TEXTURE_LAYOUT_SWIZZLE_BASE | XG_SWIZZLE_64KB_S,
        flags: 0,
        pad1: 0,
    };
    let layout_256 = match params_from_xg_desc(&vol_256).and_then(|p| compute_texture_layout(&p)) {
        Ok(l) => l,
        Err(err) => panic!("256^3 3D layout failed: {err}"),
    };
    assert_eq!(layout_256.planes[0].mip_tail_first_level, 4);
    assert_eq!(layout_256.total_bytes, 90_177_536);

    let thin_3d = XgTextureDesc {
        dimension: XG_DIM_TEXTURE3D,
        pad0: 0,
        alignment: 0,
        width: 128,
        height: 128,
        depth_or_array_size: 8,
        mip_levels: 1,
        dxgi_format: DXGI_R8G8B8A8_UNORM,
        sample_count: 1,
        sample_quality: 0,
        layout: XG_TEXTURE_LAYOUT_SWIZZLE_BASE | XG_SWIZZLE_64KB_D,
        flags: 0,
        pad1: 0,
    };
    let thin_layout = match params_from_xg_desc(&thin_3d).and_then(|p| compute_texture_layout(&p)) {
        Ok(l) => l,
        Err(err) => panic!("Display 3D layout failed: {err}"),
    };
    assert_eq!(thin_layout.total_bytes, 8 * TILE_64K_BYTES);
}

#[test]
fn msaa_4x_and_depth_stencil_two_plane_sizes_and_resource_tiling() {
    let mut msaa_desc = make_2d_desc(
        1920,
        1080,
        1,
        1,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Standard64KXor,
    );
    msaa_desc.sample_count = 4;
    let msaa_layout = match params_from_xg_desc(&msaa_desc).and_then(|p| compute_texture_layout(&p))
    {
        Ok(l) => l,
        Err(err) => panic!("MSAA 4x layout failed: {err}"),
    };
    assert_eq!(msaa_layout.total_bytes, 510 * TILE_64K_BYTES);
    assert_eq!(msaa_layout.total_bytes, 33_423_360);

    for fmt in [DXGI_D24_UNORM_S8_UINT, DXGI_D32_FLOAT_S8X24_UINT] {
        let ds_layout = layout_2d(1920, 1080, 1, fmt, SwizzleMode::Rotated64KXor);
        assert_eq!(ds_layout.planes.len(), 2);
        assert_eq!(ds_layout.total_bytes, 175 * TILE_64K_BYTES);
        assert_eq!(ds_layout.total_bytes, 11_468_800);

        let depth_tile = match compute_subresource_tiling(&ds_layout, 0) {
            Ok(t) => t,
            Err(err) => panic!("depth subresource tiling failed: {err}"),
        };
        assert_eq!(depth_tile.width_in_tiles, 15);
        assert_eq!(depth_tile.height_in_tiles, 9);
        assert_eq!(depth_tile.depth_in_tiles, 1);
        assert_eq!(depth_tile.start_tile_index_in_overall_resource, 0);

        let stencil_tile = match compute_subresource_tiling(&ds_layout, 1) {
            Ok(t) => t,
            Err(err) => panic!("stencil subresource tiling failed: {err}"),
        };
        assert_eq!(stencil_tile.width_in_tiles, 8);
        assert_eq!(stencil_tile.height_in_tiles, 5);
        assert_eq!(stencil_tile.depth_in_tiles, 1);
        assert_eq!(stencil_tile.start_tile_index_in_overall_resource, 135);
    }

    let tiny_layout = layout_2d(32, 32, 1, DXGI_R8G8B8A8_UNORM, SwizzleMode::Standard64KXor);
    let (total_tiles, packed_mip, tile_shape) = match compute_tiling_summary(&tiny_layout) {
        Ok(summary) => summary,
        Err(err) => panic!("tiny tiling summary failed: {err}"),
    };
    assert_eq!(total_tiles, 1);
    assert_eq!(packed_mip.num_standard_mips, 1);
    assert_eq!(packed_mip.num_packed_mips, 0);
    assert_eq!(packed_mip.num_tiles_for_packed_mips, 0);
    assert_eq!(packed_mip.start_tile_index_in_overall_resource, 0);
    assert_eq!(
        tile_shape,
        XgTileShape {
            width_in_texels: 128,
            height_in_texels: 128,
            depth_in_texels: 1,
        }
    );
    assert_eq!(
        compute_subresource_tiling(&tiny_layout, 0),
        Ok(XgSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 0,
        })
    );

    let tiny_mips = layout_2d(32, 32, 4, DXGI_R8G8B8A8_UNORM, SwizzleMode::Standard64KXor);
    let (mips_tiles, mips_packed, _) = match compute_tiling_summary(&tiny_mips) {
        Ok(summary) => summary,
        Err(err) => panic!("tiny multi-mip tiling summary failed: {err}"),
    };
    assert_eq!(mips_tiles, 1);
    assert_eq!(mips_packed.num_standard_mips, 0);
    assert_eq!(mips_packed.num_packed_mips, 4);
    assert_eq!(mips_packed.num_tiles_for_packed_mips, 1);
    assert_eq!(mips_packed.start_tile_index_in_overall_resource, 0);
    assert_eq!(
        compute_subresource_tiling(&tiny_mips, 0),
        Ok(XgSubresourceTiling {
            width_in_tiles: 0,
            height_in_tiles: 0,
            depth_in_tiles: 0,
            start_tile_index_in_overall_resource: 0xFFFF_FFFF,
        })
    );

    let yuy2_layout = layout_2d(256, 128, 1, DXGI_YUY2, SwizzleMode::Standard64K);
    let (_, _, yuy2_shape) = match compute_tiling_summary(&yuy2_layout) {
        Ok(summary) => summary,
        Err(err) => panic!("YUY2 tiling summary failed: {err}"),
    };
    assert_eq!(
        yuy2_shape,
        XgTileShape {
            width_in_texels: 256,
            height_in_texels: 128,
            depth_in_texels: 1,
        }
    );
}
