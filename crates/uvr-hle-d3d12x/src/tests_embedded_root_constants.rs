// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{GraphicsBackendConsumer, PipelineResolverFactoryConsumer, RecordedGpuOp};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use super::{multi_param_root_sig_model, release_draw};
use crate::D3D12XModule;
use crate::abi::D3D12_COMMAND_LIST_TYPE_BUNDLE;
use crate::error::HRESULT_E_INVALIDARG;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::{D3D12ComputePipelineStateDescRaw, D3D12GraphicsPipelineStateDescRaw};
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::pso_tests::bytecode_ref;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_samplers::{build_draw_fixture, ok_live};

fn create_bundle(
    module: &D3D12XModule,
    dev: CreatedComObject,
    pso: CreatedComObject,
) -> (CreatedComObject, CreatedComObject) {
    let mut out = 0u64;
    let alloc = create_com_obj(
        module,
        dev,
        9,
        &[
            u64::from(D3D12_COMMAND_LIST_TYPE_BUNDLE),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let bundle = create_com_obj(
        module,
        dev,
        12,
        &[
            0,
            u64::from(D3D12_COMMAND_LIST_TYPE_BUNDLE),
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    (alloc, bundle)
}

fn build_embedded_graphics_pso(module: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let Ok(vs) = multi_param_root_sig_model().serialize_dxbc() else {
        panic!("embedded root sig DXBC serialization must succeed");
    };
    let ps = vs.clone();
    let mut desc = D3D12GraphicsPipelineStateDescRaw {
        root_signature_ptr: 0,
        vs: bytecode_ref(&vs),
        ps: bytecode_ref(&ps),
        num_render_targets: 1,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    desc.rtv_formats[0] = 87;
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        10,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    )
}

fn build_embedded_compute_pso(module: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let Ok(cs) = multi_param_root_sig_model().serialize_dxbc() else {
        panic!("embedded root sig DXBC serialization must succeed");
    };
    let desc = D3D12ComputePipelineStateDescRaw {
        root_signature_ptr: 0,
        cs: bytecode_ref(&cs),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        11,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    )
}

fn collect_push_constant_dwords(mock: &MockGpuHandle) -> Vec<Vec<u32>> {
    mock.snapshot()
        .submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::PushConstants(pc) => Some(
                pc.data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&chunk| u32::from_le_bytes(chunk))
                    .collect(),
            ),
            _ => None,
        })
        .collect()
}

#[test]
fn direct_draw_and_dispatch_resolve_deferred_root_constants_against_embedded_pso_layout() {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let draw = build_draw_fixture(&module, dev);
    let gfx_pso = build_embedded_graphics_pso(&module, dev);
    let comp_pso = build_embedded_compute_pso(&module, dev);
    let gfx_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_pso.handle);
    let comp_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, comp_pso.handle);

    ok_slot(
        &module,
        draw.cmd,
        50,
        &[1, ptr_u64(&raw const draw.rtv_cpu), 1, 0],
    );
    ok_slot(&module, draw.cmd, 20, &[4]);

    let gfx_p2 = [0xAA00_0001u32, 0xAA00_0002];
    ok_slot(&module, draw.cmd, 38, &[0, 0x1111_0007, 1]);
    ok_slot(&module, draw.cmd, 40, &[2, 2, ptr_u64(gfx_p2.as_ptr()), 1]);
    ok_slot(&module, draw.cmd, 25, &[ptr_u64(&raw const gfx_pso_proxy)]);
    ok_slot(&module, draw.cmd, 12, &[3, 1, 0, 0]);

    ok_slot(&module, draw.cmd, 38, &[0, 0x1111_0009, 0]);
    ok_slot(&module, draw.cmd, 12, &[3, 1, 0, 0]);

    let comp_p2 = [0xBB00_0001u32, 0xBB00_0002];
    ok_slot(&module, draw.cmd, 25, &[ptr_u64(&raw const comp_pso_proxy)]);
    ok_slot(&module, draw.cmd, 37, &[0, 0x2222_0003, 0]);
    ok_slot(&module, draw.cmd, 39, &[2, 2, ptr_u64(comp_p2.as_ptr()), 2]);
    ok_slot(&module, draw.cmd, 14, &[1, 1, 1]);

    ok_slot(&module, draw.cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, draw.cmd.handle);
    let cmd_list_ptr = ptr_u64(&raw const cmd_proxy);
    ok_live(
        &module,
        draw.queue,
        10,
        &[1, ptr_u64(&raw const cmd_list_ptr)],
    );

    let pushes = collect_push_constant_dwords(&mock);
    assert_eq!(
        pushes,
        vec![
            vec![0, 0x1111_0007, 0, 0xAA00_0001, 0xAA00_0002, 0],
            vec![0x1111_0009, 0x1111_0007, 0, 0xAA00_0001, 0xAA00_0002, 0],
            vec![0x2222_0003, 0, 0, 0, 0xBB00_0001, 0xBB00_0002],
        ]
    );

    release_draw(&module, &draw, &[comp_pso, gfx_pso, dev]);
}

#[test]
fn direct_and_bundle_deferred_root_constants_merge_without_explicit_root_signature() {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let draw = build_draw_fixture(&module, dev);
    let gfx_pso = build_embedded_graphics_pso(&module, dev);
    let (bundle_alloc, bundle) = create_bundle(&module, dev, gfx_pso);

    let gfx_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_pso.handle);
    ok_slot(&module, bundle, 25, &[ptr_u64(&raw const gfx_pso_proxy)]);
    ok_slot(&module, bundle, 38, &[2, 0xCAFE_0002, 2]);
    ok_slot(&module, bundle, 12, &[3, 1, 0, 0]);
    ok_slot(&module, bundle, 9, &[]);

    ok_slot(
        &module,
        draw.cmd,
        50,
        &[1, ptr_u64(&raw const draw.rtv_cpu), 1, 0],
    );
    ok_slot(&module, draw.cmd, 20, &[4]);
    ok_slot(&module, draw.cmd, 38, &[0, 0xFACE_0001, 0]);
    let bundle_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, bundle.handle);
    ok_slot(&module, draw.cmd, 27, &[ptr_u64(&raw const bundle_proxy)]);
    ok_slot(&module, draw.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&module, draw.cmd, 9, &[]);

    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, draw.cmd.handle);
    let cmd_list_ptr = ptr_u64(&raw const cmd_proxy);
    ok_live(
        &module,
        draw.queue,
        10,
        &[1, ptr_u64(&raw const cmd_list_ptr)],
    );

    let expected = vec![0xFACE_0001, 0, 0, 0, 0xCAFE_0002, 0];
    assert_eq!(
        collect_push_constant_dwords(&mock),
        vec![expected.clone(), expected]
    );

    release_draw(&module, &draw, &[bundle, bundle_alloc, gfx_pso, dev]);
}

#[test]
fn set_root_32bit_constant_rejects_missing_arguments() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let draw = build_draw_fixture(&module, dev);

    for slot in [37u16, 38] {
        for bad_args in [&[][..], &[0][..], &[0, 42][..]] {
            assert_eq!(
                module
                    .invoke_com(draw.cmd.iface_id, draw.cmd.handle, slot, bad_args)
                    .return_value,
                HRESULT_E_INVALIDARG
            );
        }
    }
    for slot in [39u16, 40] {
        assert_eq!(
            module
                .invoke_com(draw.cmd.iface_id, draw.cmd.handle, slot, &[0, 0])
                .return_value,
            HRESULT_E_INVALIDARG
        );
    }

    release_draw(&module, &draw, &[dev]);
}

#[test]
fn set_root_signature_clears_prior_deferred_root_constants_on_direct_list() {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let draw = build_draw_fixture(&module, dev);
    let comp_pso = build_embedded_compute_pso(&module, dev);
    let rs = super::create_root_sig(&module, dev);
    let comp_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, comp_pso.handle);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);

    ok_slot(&module, draw.cmd, 25, &[ptr_u64(&raw const comp_pso_proxy)]);
    ok_slot(&module, draw.cmd, 37, &[0, 0xDEAD_BEEF, 0]);
    ok_slot(&module, draw.cmd, 33, &[ptr_u64(&raw const rs_proxy)]);
    ok_slot(&module, draw.cmd, 37, &[2, 0x0000_0077, 1]);
    ok_slot(&module, draw.cmd, 14, &[1, 1, 1]);
    ok_slot(&module, draw.cmd, 9, &[]);

    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, draw.cmd.handle);
    let cmd_list_ptr = ptr_u64(&raw const cmd_proxy);
    ok_live(
        &module,
        draw.queue,
        10,
        &[1, ptr_u64(&raw const cmd_list_ptr)],
    );

    assert_eq!(
        collect_push_constant_dwords(&mock),
        vec![vec![0, 0, 0, 0x0000_0077, 0, 0]]
    );

    release_draw(&module, &draw, &[rs, comp_pso, dev]);
}
