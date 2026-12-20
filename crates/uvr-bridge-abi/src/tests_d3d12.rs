// SPDX-License-Identifier: MIT

use crate::{COM_INTERFACE_SPECS, ComInterfaceId, ComMethodSpec};

#[test]
fn d3d12_graphics_command_list_slots_match_console_abi() {
    let Some(spec) = COM_INTERFACE_SPECS
        .iter()
        .find(|s| s.id == ComInterfaceId::D3D12GraphicsCommandList)
    else {
        panic!("missing ID3D12GraphicsCommandList interface spec");
    };
    assert_eq!(spec.slot_count, 160);
    assert_eq!(spec.methods[28], ComMethodSpec::int_args(3));
    assert_eq!(spec.methods[29], ComMethodSpec::int_args(3));
    assert_eq!(spec.methods[30], ComMethodSpec::int_args(6));
    assert_eq!(spec.methods[31], ComMethodSpec::int_args(3));
    assert_eq!(spec.methods[32], ComMethodSpec::int_args(2));
    assert_eq!(spec.methods[33], ComMethodSpec::int_args(1));
    assert_eq!(spec.methods[34], ComMethodSpec::int_args(1));
    assert_eq!(spec.methods[35], ComMethodSpec::int_args(2));
    assert_eq!(spec.methods[36], ComMethodSpec::int_args(2));
    assert_eq!(spec.methods[37], ComMethodSpec::int_args(3));
    assert_eq!(spec.methods[38], ComMethodSpec::int_args(3));
    assert_eq!(spec.methods[39], ComMethodSpec::int_args(4));
    assert_eq!(spec.methods[40], ComMethodSpec::int_args(4));
    for slot in 41..=46 {
        assert_eq!(spec.methods[slot], ComMethodSpec::int_args(2));
    }
    assert_eq!(spec.methods[47], ComMethodSpec::int_args(1));
    assert_eq!(spec.methods[48], ComMethodSpec::int_args(3));
    assert_eq!(spec.methods[49], ComMethodSpec::int_args(3));
    assert_eq!(spec.methods[50], ComMethodSpec::int_args(4));
    assert_eq!(spec.methods[51], ComMethodSpec::with_float_args(6, 1 << 2));
    assert_eq!(spec.methods[52], ComMethodSpec::int_args(4));
    assert_eq!(spec.methods[58], ComMethodSpec::int_args(0));
    assert_eq!(spec.methods[61], ComMethodSpec::int_args(6));
    assert_eq!(spec.methods[62], ComMethodSpec::int_args(6));
    assert_eq!(spec.methods[66], ComMethodSpec::with_float_args(2, 0b11));
    assert_eq!(spec.methods[70], ComMethodSpec::with_float_args(2, 0b11));
    assert_eq!(spec.methods[71], ComMethodSpec::int_args(6));
    assert_eq!(spec.methods[72], ComMethodSpec::int_args(6));
    assert_eq!(spec.methods[80], ComMethodSpec::int_args(6));
    assert_eq!(spec.methods[85], ComMethodSpec::int_args(7));
}
