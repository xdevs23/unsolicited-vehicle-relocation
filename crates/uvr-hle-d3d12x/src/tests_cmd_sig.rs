// SPDX-License-Identifier: MIT

use uvr_bridge_abi::clear_com_vtables;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12CommandSignatureDesc, D3D12IndirectArgumentDescRaw,
    D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::HRESULT_E_INVALIDARG;
use crate::guids::IID_ID3D12DEVICE;
use crate::state::{IndirectActionKind, IndirectArgumentDesc};
use crate::tests::direct::DirectTables;
use crate::tests::{create_com_obj, create_device_with_iid, ptr_u64};

pub(crate) fn indirect_buffer_desc(width: u64) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    }
}

pub(crate) fn create_action_cmd_sig(
    module: &D3D12XModule,
    dev: CreatedComObject,
    arg_type: u32,
    stride: u32,
) -> CreatedComObject {
    let arg = D3D12IndirectArgumentDescRaw {
        arg_type,
        data: [0; 3],
    };
    let desc = D3D12CommandSignatureDesc {
        byte_stride: stride,
        num_argument_descs: 1,
        argument_descs_ptr: ptr_u64(&raw const arg),
        node_mask: 1,
    };
    let mut slot = 0u64;
    create_com_obj(
        module,
        dev,
        41,
        &[ptr_u64(&raw const desc), 0, 0, ptr_u64(&raw mut slot)],
    )
}

#[test]
fn create_command_signature_parses_and_validates_argument_descriptors() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let draw_arg = D3D12IndirectArgumentDescRaw {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        data: [0; 3],
    };
    let const_arg = D3D12IndirectArgumentDescRaw {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
        data: [1, 2, 3],
    };
    let unknown_arg = D3D12IndirectArgumentDescRaw {
        arg_type: 99,
        data: [0; 3],
    };
    let non_final_action = [draw_arg, const_arg];
    let duplicate_action = [draw_arg, draw_arg];
    let no_action = [const_arg];
    let invalid_cases = [
        D3D12CommandSignatureDesc {
            byte_stride: 16,
            num_argument_descs: 0,
            argument_descs_ptr: ptr_u64(&raw const draw_arg),
            node_mask: 1,
        },
        D3D12CommandSignatureDesc {
            byte_stride: 16,
            num_argument_descs: 1,
            argument_descs_ptr: 0,
            node_mask: 1,
        },
        D3D12CommandSignatureDesc {
            byte_stride: 18,
            num_argument_descs: 1,
            argument_descs_ptr: ptr_u64(&raw const draw_arg),
            node_mask: 1,
        },
        D3D12CommandSignatureDesc {
            byte_stride: 12,
            num_argument_descs: 1,
            argument_descs_ptr: ptr_u64(&raw const draw_arg),
            node_mask: 1,
        },
        D3D12CommandSignatureDesc {
            byte_stride: 16,
            num_argument_descs: 1,
            argument_descs_ptr: ptr_u64(&raw const unknown_arg),
            node_mask: 1,
        },
        D3D12CommandSignatureDesc {
            byte_stride: 32,
            num_argument_descs: 2,
            argument_descs_ptr: ptr_u64(non_final_action.as_ptr()),
            node_mask: 1,
        },
        D3D12CommandSignatureDesc {
            byte_stride: 32,
            num_argument_descs: 2,
            argument_descs_ptr: ptr_u64(duplicate_action.as_ptr()),
            node_mask: 1,
        },
        D3D12CommandSignatureDesc {
            byte_stride: 16,
            num_argument_descs: 1,
            argument_descs_ptr: ptr_u64(no_action.as_ptr()),
            node_mask: 1,
        },
    ];
    let mut out = 0u64;
    for desc in invalid_cases {
        let res = module.invoke_com(
            dev.iface_id,
            dev.handle,
            41,
            &[ptr_u64(&raw const desc), 0, 0, ptr_u64(&raw mut out)],
        );
        assert_eq!(res.return_value, HRESULT_E_INVALIDARG);
    }
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn create_command_signature_stores_prefix_and_action_arguments() {
    clear_com_vtables();
    let mut dt = DirectTables::new();
    let dev = dt.create_device(None, None);
    let draw_arg = D3D12IndirectArgumentDescRaw {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        data: [0; 3],
    };
    let const_arg = D3D12IndirectArgumentDescRaw {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
        data: [1, 2, 3],
    };
    let mut out = 0u64;
    let prefix_args = [const_arg, draw_arg];
    let desc = D3D12CommandSignatureDesc {
        byte_stride: 32,
        num_argument_descs: 2,
        argument_descs_ptr: ptr_u64(prefix_args.as_ptr()),
        node_mask: 1,
    };
    let sig = dt.create_com_obj(
        dev,
        41,
        &[ptr_u64(&raw const desc), 0, 0, ptr_u64(&raw mut out)],
    );
    let Some(state) = dt.tables.command_signatures.get(&sig.handle) else {
        panic!("expected signature");
    };
    assert_eq!(state.byte_stride, 32);
    assert_eq!(state.action_kind, IndirectActionKind::Draw);
    assert_eq!(
        state.arguments,
        vec![
            IndirectArgumentDesc::Constant {
                root_parameter_index: 1,
                dest_offset_in_32bit_values: 2,
                num_32bit_values_to_set: 3,
            },
            IndirectArgumentDesc::Draw,
        ]
    );
    dt.release_com(sig.iface_id, sig.handle);

    let mut create_direct_action = |arg_type: u32, stride: u32| {
        let arg = D3D12IndirectArgumentDescRaw {
            arg_type,
            data: [0; 3],
        };
        let d = D3D12CommandSignatureDesc {
            byte_stride: stride,
            num_argument_descs: 1,
            argument_descs_ptr: ptr_u64(&raw const arg),
            node_mask: 1,
        };
        let mut s = 0u64;
        dt.create_com_obj(dev, 41, &[ptr_u64(&raw const d), 0, 0, ptr_u64(&raw mut s)])
    };
    let dispatch_single_sig = create_direct_action(0x69, 12);
    let console_sig = create_direct_action(0x6A, 12);
    let Some(ds_state) = dt
        .tables
        .command_signatures
        .get(&dispatch_single_sig.handle)
    else {
        panic!("expected dispatch-single signature");
    };
    assert_eq!(ds_state.byte_stride, 12);
    assert_eq!(ds_state.action_kind, IndirectActionKind::Dispatch);
    let Some(state) = dt.tables.command_signatures.get(&console_sig.handle) else {
        panic!("expected console signature");
    };
    assert_eq!(state.byte_stride, 12);
    assert_eq!(
        state.action_kind,
        IndirectActionKind::ConsoleExtended { arg_type: 0x6A }
    );
    dt.release_com(dispatch_single_sig.iface_id, dispatch_single_sig.handle);
    dt.release_com(console_sig.iface_id, console_sig.handle);
    dt.release_com(dev.iface_id, dev.handle);
}
