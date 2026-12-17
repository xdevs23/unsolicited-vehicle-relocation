// SPDX-License-Identifier: MIT

use std::thread;

use uvr_bridge_abi::ComInterfaceId;
use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    ApiModule, ApiModuleSlot, ApiStatus, ComDispatcher, ComDispatcherSlot,
    SurfaceLayoutCalculatorSlot, SwizzleMode, SymbolKey,
};

use crate::abi::{
    XG_DIM_TEXTURE2D, XG_PLANE_USAGE_DEFAULT, XG_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET, XG_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
    XG_TEXTURE_LAYOUT_ROW_MAJOR, XG_TEXTURE_LAYOUT_SWIZZLE_BASE, XG_TEXTURE_LAYOUT_UNKNOWN,
    XgResourceLayout, XgTextureDesc,
};
use crate::error::{
    HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_E_POINTER, HRESULT_S_OK,
    XgError,
};
use crate::format::FormatInfo;
use crate::layout_abi::params_from_xg_desc;
use crate::tests::{DXGI_D32_FLOAT, DXGI_R8G8B8A8_UNORM, fill_pattern, make_2d_desc};
use crate::tile_mode::{
    TILE_64K_BYTES, TileMode, XG_SWIZZLE_64KB_D_X, XG_SWIZZLE_64KB_R_X, XG_SWIZZLE_LINEAR,
};
use crate::{XG_DLL_NAME, XgModule, register};

pub(super) fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.expose_provenance()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

pub(super) fn ptr_mut_u64<T>(ptr: *mut T) -> u64 {
    match u64::try_from(ptr.expose_provenance()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

pub(super) fn create_computer(module: &XgModule, desc: &XgTextureDesc) -> (u32, u64) {
    let mut out_ptr: u64 = 0;
    let create_res = module.invoke(
        &SymbolKey::Name(String::from("XGCreateTextureComputer")),
        &[ptr_u64(&raw const *desc), ptr_u64(&raw mut out_ptr)],
    );
    assert_eq!(create_res.status, ApiStatus::Ok);
    assert_eq!(create_res.return_value, HRESULT_S_OK);
    let Some(created) = create_res.created_object else {
        panic!("expected created COM object");
    };
    assert_eq!(created.iface_id, ComInterfaceId::XgTextureComputer.as_u32());
    (created.iface_id, created.handle)
}

#[test]
fn registry_and_swizzle_suggestion_exports_work() {
    let mut store = LayerStore::new();
    register(&mut store);
    assert_eq!(store.all::<ApiModuleSlot>().map(|v| v.len()), Ok(1));
    assert_eq!(store.all::<ComDispatcherSlot>().map(|v| v.len()), Ok(1));
    assert_eq!(
        store.all::<SurfaceLayoutCalculatorSlot>().map(|v| v.len()),
        Ok(1)
    );

    let module = XgModule::new();
    assert_eq!(module.dll_name(), XG_DLL_NAME);
    assert!(module.handles_interface(ComInterfaceId::XgTextureComputer.as_u32()));
    assert!(!module.handles_interface(ComInterfaceId::DStorageFactory.as_u32()));

    let mut desc = make_2d_desc(
        130,
        70,
        3,
        1,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Standard64KXor,
    );
    desc.layout = XG_TEXTURE_LAYOUT_UNKNOWN;
    desc.flags = XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    let mut suggested: u32 = 0;
    let rt_res = module.invoke(
        &SymbolKey::Name(String::from("XGSuggestSwizzleMode")),
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut suggested)],
    );
    assert_eq!(rt_res.status, ApiStatus::Ok);
    assert_eq!(rt_res.return_value, HRESULT_S_OK);
    assert_eq!(
        suggested,
        XG_TEXTURE_LAYOUT_SWIZZLE_BASE | XG_SWIZZLE_64KB_D_X
    );

    desc.dxgi_format = DXGI_D32_FLOAT;
    desc.flags = XG_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    let mut depth_mode: u32 = 0;
    assert_eq!(
        module
            .invoke(
                &SymbolKey::Name(String::from("XGSuggestSwizzleMode")),
                &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut depth_mode)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        depth_mode,
        XG_TEXTURE_LAYOUT_SWIZZLE_BASE | XG_SWIZZLE_64KB_R_X
    );

    desc.layout = XG_TEXTURE_LAYOUT_ROW_MAJOR;
    let mut row_major_mode: u32 = 99;
    assert_eq!(
        module
            .invoke(
                &SymbolKey::Name(String::from("XGSuggestSwizzleMode")),
                &[
                    ptr_u64(&raw const desc),
                    0,
                    ptr_u64(&raw mut row_major_mode)
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        row_major_mode,
        XG_TEXTURE_LAYOUT_SWIZZLE_BASE | XG_SWIZZLE_LINEAR
    );

    assert_eq!(
        module
            .invoke(
                &SymbolKey::Name(String::from("XGSuggestSwizzleMode")),
                &[ptr_u64(&raw const desc), 0, 0],
            )
            .return_value,
        HRESULT_E_POINTER
    );
    assert_eq!(
        module
            .invoke(
                &SymbolKey::Name(String::from("XGSuggestSwizzleMode")),
                &[ptr_u64(&raw const desc), ptr_u64(&raw mut row_major_mode)],
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );
}

#[test]
fn desc_layout_defaults_swizzle_ordinals_and_typeless_formats_work() {
    let mut desc = make_2d_desc(256, 128, 0, 1, DXGI_R8G8B8A8_UNORM, SwizzleMode::Linear);
    desc.layout = XG_TEXTURE_LAYOUT_UNKNOWN;
    desc.sample_count = 0;
    desc.flags = XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    let params = match params_from_xg_desc(&desc) {
        Ok(p) => p,
        Err(err) => panic!("expected valid unknown-layout desc: {err}"),
    };
    assert_eq!(params.swizzle, TileMode::Sw64KbDX);
    assert_eq!(params.mip_levels, 9);
    assert_eq!(params.sample_count, 1);

    desc.layout = XG_TEXTURE_LAYOUT_ROW_MAJOR;
    assert_eq!(
        params_from_xg_desc(&desc).map(|p| p.swizzle),
        Ok(TileMode::Linear)
    );

    desc.layout = XG_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE;
    assert_eq!(
        params_from_xg_desc(&desc).map(|p| p.swizzle),
        Ok(TileMode::Sw64KbS)
    );

    desc.layout = XG_TEXTURE_LAYOUT_SWIZZLE_BASE | XG_SWIZZLE_64KB_D_X;
    assert_eq!(
        params_from_xg_desc(&desc).map(|p| p.swizzle),
        Ok(TileMode::Sw64KbDX)
    );

    desc.layout = 26;
    assert_eq!(
        params_from_xg_desc(&desc),
        Err(XgError::UnsupportedTileMode { mode: 26 })
    );

    for fmt in [
        1, 9, 19, 23, 26, 27, 39, 44, 53, 60, 67, 70, 73, 76, 79, 82, 90, 94, 97,
    ] {
        assert!(FormatInfo::from_dxgi(fmt).is_ok());
    }
}

#[test]
fn com_computer_layout_offsets_and_copy_round_trip() {
    let module = XgModule::new();
    let desc = make_2d_desc(
        130,
        70,
        3,
        1,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Display64KXor,
    );
    let (iface, handle) = create_computer(&module, &desc);

    let size = module.invoke_com(iface, handle, 3, &[]).return_value;
    let align = module.invoke_com(iface, handle, 4, &[]).return_value;
    assert_eq!(align, TILE_64K_BYTES);
    assert!(size >= 2 * TILE_64K_BYTES);

    let mut abi_layout = XgResourceLayout::default();
    let lay_res = module.invoke_com(iface, handle, 2, &[ptr_u64(&raw mut abi_layout)]);
    assert_eq!(lay_res.return_value, HRESULT_S_OK);
    assert_eq!(abi_layout.size_bytes, size);
    assert_eq!(abi_layout.base_alignment_bytes, align);
    assert_eq!(abi_layout.planes, 1);
    assert_eq!(abi_layout.dimension, XG_DIM_TEXTURE2D);
    assert_eq!(abi_layout.plane[0].usage, XG_PLANE_USAGE_DEFAULT);
    assert_eq!(abi_layout.plane[0].mip_levels[0].width_elements, 130);
    assert_eq!(abi_layout.plane[0].mip_levels[0].height_elements, 70);
    assert_eq!(abi_layout.plane[0].mip_levels[0].depth_or_array_size, 1);
    assert_eq!(abi_layout.plane[0].mip_levels[0].sample_count, 1);
    assert_eq!(
        abi_layout.plane[0].mip_levels[0].tile_mode,
        XG_SWIZZLE_64KB_D_X
    );
    assert_eq!(
        abi_layout.plane[0].mip_levels[0].pitch_pixels,
        abi_layout.plane[0].mip_levels[0].padded_width_elements
    );
    assert_eq!(
        abi_layout.plane[0].mip_levels[0].pitch_bytes,
        abi_layout.plane[0].mip_levels[0].padded_width_elements * 4
    );
    assert_eq!(
        u64::from(abi_layout.plane[0].mip_levels[0].alignment_bytes),
        TILE_64K_BYTES
    );

    let dirty_hi = 0xDEAD_BEEF_0000_0000u64;
    let mip1_off = module
        .invoke_com(iface, handle, 5, &[dirty_hi, dirty_hi | 1])
        .return_value;
    assert_eq!(mip1_off, abi_layout.plane[0].mip_levels[1].offset_bytes);

    let elem_off = module
        .invoke_com(
            iface,
            handle,
            6,
            &[dirty_hi, dirty_hi, 5, dirty_hi | 7, dirty_hi, dirty_hi],
        )
        .return_value;
    assert!(elem_off < size);
    assert_eq!(
        module
            .invoke_com(iface, handle, 6, &[0, 0, 1u64 << 32, 0, 0, 0])
            .return_value,
        u64::MAX
    );

    let src = fill_pattern(130 * 70 * 4, 0xA5);
    let mut tiled = vec![0u8; usize::try_from(size).unwrap_or(0)];
    let mut roundtrip = vec![0u8; src.len()];
    let into_res = module.invoke_com(
        iface,
        handle,
        8,
        &[
            ptr_u64(tiled.as_mut_ptr()),
            dirty_hi,
            dirty_hi,
            ptr_u64(src.as_ptr()),
            130 * 4,
            0,
        ],
    );
    assert_eq!(into_res.return_value, HRESULT_S_OK);
    let from_res = module.invoke_com(
        iface,
        handle,
        9,
        &[
            ptr_u64(roundtrip.as_mut_ptr()),
            dirty_hi,
            dirty_hi,
            dirty_hi,
            ptr_u64(tiled.as_ptr()),
            dirty_hi | (130 * 4),
            dirty_hi,
        ],
    );
    assert_eq!(from_res.return_value, HRESULT_S_OK);
    assert_eq!(roundtrip, src);

    module.release_com(iface, handle);
}

#[test]
fn com_computer_notimpl_slots_and_error_paths() {
    let module = XgModule::new();
    let desc = make_2d_desc(
        64,
        64,
        1,
        1,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Standard64KXor,
    );
    let (iface, handle) = create_computer(&module, &desc);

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
    assert_eq!(
        module.invoke_com(iface, handle, 0, &[]).status,
        ApiStatus::NotImplemented
    );
    assert_eq!(
        module.invoke_com(iface, handle, 1, &[]).status,
        ApiStatus::NotImplemented
    );
    assert_eq!(
        module.invoke_com(iface, handle, 2, &[0]).return_value,
        HRESULT_E_POINTER
    );
    assert_eq!(
        module.invoke_com(iface, handle, 2, &[3]).return_value,
        HRESULT_E_INVALIDARG
    );

    module.release_com(iface, handle);
}

#[test]
fn com_computer_invalid_handles_and_poisoned_state_errors() {
    let module = XgModule::new();
    let desc = make_2d_desc(
        64,
        64,
        1,
        1,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Standard64KXor,
    );
    let (iface, handle) = create_computer(&module, &desc);
    module.release_com(iface, handle);

    let size_stale = module.invoke_com(iface, handle, 3, &[]);
    assert_eq!(size_stale.status, ApiStatus::InvalidArgument);
    assert_eq!(size_stale.return_value, 0);
    let align_stale = module.invoke_com(iface, handle, 4, &[]);
    assert_eq!(align_stale.status, ApiStatus::InvalidArgument);
    assert_eq!(align_stale.return_value, 0);
    let tiling_stale = module.invoke_com(iface, handle, 10, &[0, 0, 0, 0, 0, 0]);
    assert_eq!(tiling_stale.status, ApiStatus::InvalidArgument);
    assert_eq!(tiling_stale.return_value, 0);

    let mut abi_layout = XgResourceLayout::default();
    assert_eq!(
        module
            .invoke_com(iface, handle, 2, &[ptr_u64(&raw mut abi_layout)])
            .return_value,
        HRESULT_E_INVALIDARG
    );

    let mut out_ptr: u64 = 0;
    assert_eq!(
        module
            .invoke(
                &SymbolKey::Name(String::from("XGCreateTextureComputer")),
                &[0, ptr_u64(&raw mut out_ptr)],
            )
            .return_value,
        HRESULT_E_POINTER
    );

    assert_eq!(XgError::StatePoisoned.to_hresult(), HRESULT_E_FAIL);
    assert_eq!(XgError::StatePoisoned.api_status(), ApiStatus::Fault);
}

#[test]
fn com_concurrent_disjoint_subresource_copies_round_trip() {
    let module = XgModule::new();
    let desc = make_2d_desc(
        128,
        128,
        1,
        4,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Standard64KXor,
    );
    let (iface, handle) = create_computer(&module, &desc);
    let size = module.invoke_com(iface, handle, 3, &[]).return_value;
    let mut tiled = vec![0u8; usize::try_from(size).unwrap_or(0)];
    let tiled_addr = ptr_mut_u64(tiled.as_mut_ptr());

    let sources: Vec<Vec<u8>> = (0u8..4)
        .map(|slice| fill_pattern(128 * 128 * 4, slice.wrapping_mul(29).wrapping_add(11)))
        .collect();

    thread::scope(|scope| {
        let mut joins = Vec::new();
        for (slice, src) in sources.iter().enumerate() {
            let module = &module;
            let slice_u64 = u64::try_from(slice).unwrap_or(0);
            let src_addr = ptr_u64(src.as_ptr());
            joins.push(scope.spawn(move || {
                let res = module.invoke_com(
                    iface,
                    handle,
                    8,
                    &[tiled_addr, 0, slice_u64, src_addr, 128 * 4, 0],
                );
                assert_eq!(res.status, ApiStatus::Ok);
                assert_eq!(res.return_value, HRESULT_S_OK);
            }));
        }
        for join in joins {
            assert!(join.join().is_ok());
        }
    });

    let mut outputs = vec![vec![0u8; 128 * 128 * 4]; 4];
    thread::scope(|scope| {
        let mut joins = Vec::new();
        for (slice, out) in outputs.iter_mut().enumerate() {
            let module = &module;
            let slice_u64 = u64::try_from(slice).unwrap_or(0);
            let dst_addr = ptr_mut_u64(out.as_mut_ptr());
            joins.push(scope.spawn(move || {
                let res = module.invoke_com(
                    iface,
                    handle,
                    9,
                    &[dst_addr, 0, slice_u64, 0, tiled_addr, 128 * 4, 0],
                );
                assert_eq!(res.status, ApiStatus::Ok);
                assert_eq!(res.return_value, HRESULT_S_OK);
            }));
        }
        for join in joins {
            assert!(join.join().is_ok());
        }
    });

    assert_eq!(outputs, sources);
    module.release_com(iface, handle);
}
