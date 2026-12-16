// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ComDispatcher, SymbolKey};

use crate::state::RuntimeState;
use crate::tests::addr_u64;

#[repr(C)]
#[derive(Default)]
struct ResourceDescRaw {
    dimension: u32,
    pad0: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Default)]
struct AllocationInfoRaw {
    size_in_bytes: u64,
    alignment: u64,
}

fn query_alloc_info(
    dispatcher: &dyn ComDispatcher,
    iface_id: u32,
    handle: u64,
    desc: &ResourceDescRaw,
) -> AllocationInfoRaw {
    let mut info = AllocationInfoRaw::default();
    let ret = addr_u64((&raw mut info).cast::<u8>());
    let out = dispatcher.invoke_com(
        iface_id,
        handle,
        25,
        &[ret, 0, 1, addr_u64((&raw const *desc).cast::<u8>())],
    );
    assert_eq!(out.return_value, ret);
    info
}

fn surface_alloc_cases() -> [(ResourceDescRaw, u64, u64); 6] {
    [
        (
            ResourceDescRaw {
                dimension: 3,
                alignment: 4_096,
                width: 16,
                height: 16,
                depth_or_array_size: 4,
                mip_levels: 0,
                format: 71,
                sample_count: 1,
                ..ResourceDescRaw::default()
            },
            4_096,
            16_384,
        ),
        (
            ResourceDescRaw {
                dimension: 3,
                alignment: 4_096,
                width: 512,
                height: 512,
                depth_or_array_size: 1,
                mip_levels: 0,
                format: 98,
                sample_count: 1,
                ..ResourceDescRaw::default()
            },
            65_536,
            393_216,
        ),
        (
            ResourceDescRaw {
                dimension: 3,
                alignment: 0,
                width: 1920,
                height: 1080,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28,
                sample_count: 4,
                ..ResourceDescRaw::default()
            },
            65_536,
            33_423_360,
        ),
        (
            ResourceDescRaw {
                dimension: 3,
                alignment: 0,
                width: 1920,
                height: 1080,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 45,
                sample_count: 1,
                ..ResourceDescRaw::default()
            },
            65_536,
            11_468_800,
        ),
        (
            ResourceDescRaw {
                dimension: 3,
                alignment: 0,
                width: 1920,
                height: 1080,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 20,
                sample_count: 1,
                ..ResourceDescRaw::default()
            },
            65_536,
            11_468_800,
        ),
        (
            ResourceDescRaw {
                dimension: 2,
                alignment: 4_096,
                width: 512,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28,
                sample_count: 1,
                ..ResourceDescRaw::default()
            },
            4_096,
            65_536,
        ),
    ]
}

#[test]
fn runtime_wires_xg_surface_layout_calculator_into_d3d12x_allocation_info() {
    let state = match RuntimeState::initialize() {
        Ok(state) => state,
        Err(err) => panic!("RuntimeState::initialize failed: {err}"),
    };
    let Some(d3d12) = state
        .hle_modules
        .iter()
        .find(|m| m.dll_name() == "d3d12_xs.dll")
    else {
        panic!("missing d3d12_xs.dll module");
    };
    let Some(dispatcher) = state
        .com_dispatchers
        .iter()
        .find(|d| d.handles_interface(ComInterfaceId::D3D12Device.as_u32()))
    else {
        panic!("missing D3D12Device COM dispatcher");
    };

    let iid_device: [u8; 16] = [
        0x71, 0xFB, 0x98, 0x18, 0xD6, 0xC1, 0xAE, 0x4C, 0x87, 0xCA, 0xC8, 0xCF, 0x5B, 0x8C, 0x2D,
        0x05,
    ];
    let dev_params = [1u32, 0, 0, 0];
    let mut dev_out = 0u64;
    let create = d3d12.invoke(
        &SymbolKey::Name(String::from("D3D12XboxCreateDevice")),
        &[
            0,
            addr_u64(dev_params.as_ptr().cast::<u8>()),
            addr_u64(iid_device.as_ptr()),
            addr_u64((&raw mut dev_out).cast::<u8>()),
        ],
    );
    assert_eq!(create.return_value, 0);
    let Some(dev) = create.created_object else {
        panic!("expected created D3D12Device");
    };

    for (desc, expected_align, expected_size) in surface_alloc_cases() {
        let info = query_alloc_info(dispatcher.as_ref(), dev.iface_id, dev.handle, &desc);
        assert_eq!(info.alignment, expected_align);
        assert_eq!(info.size_in_bytes, expected_size);
    }

    dispatcher.release_com(dev.iface_id, dev.handle);
    for d in &state.com_dispatchers {
        d.shutdown();
    }
}
