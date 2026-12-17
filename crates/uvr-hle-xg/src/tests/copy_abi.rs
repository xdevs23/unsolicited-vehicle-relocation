// SPDX-License-Identifier: MIT

use uvr_runtime_core::{ComDispatcher, SwizzleMode};

use crate::XgModule;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::tests::com_api::{create_computer, ptr_mut_u64, ptr_u64};
use crate::tests::{DXGI_R8G8B8A8_UNORM, fill_pattern, make_2d_desc};

#[test]
fn com_copy_from_subresource_decodes_seven_args_with_stale_upper_bits() {
    let module = XgModule::new();
    let desc = make_2d_desc(
        128,
        64,
        1,
        1,
        DXGI_R8G8B8A8_UNORM,
        SwizzleMode::Standard64KXor,
    );
    let (iface, handle) = create_computer(&module, &desc);
    let size = module.invoke_com(iface, handle, 3, &[]).return_value;
    let src = fill_pattern(128 * 64 * 4, 0x3C);
    let mut tiled = vec![0u8; usize::try_from(size).unwrap_or(0)];
    let mut dst = vec![0u8; src.len()];
    let row = 128 * 4u64;
    let slice = 128 * 64 * 4u64;
    let into_args = [
        ptr_mut_u64(tiled.as_mut_ptr()),
        0,
        0,
        ptr_u64(src.as_ptr()),
        row,
        slice,
    ];
    assert_eq!(
        module.invoke_com(iface, handle, 8, &into_args).return_value,
        HRESULT_S_OK
    );
    let from_args = [
        ptr_mut_u64(dst.as_mut_ptr()),
        0,
        0,
        0x7147_0000_0000,
        ptr_u64(tiled.as_ptr()),
        0x7FFF_0000_0000 | row,
        0x7152_0000_0000 | slice,
    ];
    assert_eq!(
        module
            .invoke_com(iface, handle, 9, &from_args[..6])
            .return_value,
        HRESULT_E_INVALIDARG
    );
    let mut bad_flags = from_args;
    bad_flags[3] = 0x7147_0000_0001;
    assert_eq!(
        module.invoke_com(iface, handle, 9, &bad_flags).return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        module.invoke_com(iface, handle, 9, &from_args).return_value,
        HRESULT_S_OK
    );
    assert_eq!(dst, src);
    module.release_com(iface, handle);
}
