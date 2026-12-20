// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE, GraphicsBackendConsumer,
    PipelineResolverFactoryConsumer, RecordedGpuOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12DescriptorHeapDesc,
};
use crate::error::HRESULT_E_INVALIDARG;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12ComputePipelineStateDescRaw;
use crate::rootsig::{
    DescriptorRangeModel, RootParameterKind, RootParameterModel, RootSignatureModel,
    RootSignatureVersion,
};
use crate::state::{BoundRootView, RecordedCmdOp, RootViewSource};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_samplers::{DrawFixture, build_draw_fixture, ok_live};

fn release_all(module: &D3D12XModule, objs: &[CreatedComObject]) {
    for &obj in objs {
        module.release_com(obj.iface_id, obj.handle);
    }
}

fn release_draw(module: &D3D12XModule, draw: &DrawFixture, extra: &[CreatedComObject]) {
    release_all(module, extra);
    release_all(
        module,
        &[
            draw.cmd,
            draw.alloc,
            draw.queue,
            draw.pso,
            draw.rtv_heap,
            draw.rt,
        ],
    );
}

fn multi_param_root_sig_model() -> RootSignatureModel {
    let table_range = |range_type, num_descriptors| DescriptorRangeModel {
        range_type,
        num_descriptors,
        base_shader_register: 0,
        register_space: 0,
        flags: 0,
        offset_in_descriptors_from_table_start: 0,
    };
    let param = |kind| RootParameterModel {
        shader_visibility: 0,
        kind,
    };
    RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            param(RootParameterKind::Constants {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 2,
            }),
            param(RootParameterKind::DescriptorTable(vec![table_range(0, 4)])),
            param(RootParameterKind::Constants {
                shader_register: 1,
                register_space: 0,
                num_32bit_values: 4,
            }),
            param(RootParameterKind::Cbv {
                shader_register: 2,
                register_space: 0,
                flags: 0,
            }),
            param(RootParameterKind::DescriptorTable(vec![table_range(1, 2)])),
            param(RootParameterKind::Srv {
                shader_register: 3,
                register_space: 0,
                flags: 0,
            }),
        ],
        static_samplers: Vec::new(),
        flags: 0,
    }
}

fn create_root_sig(module: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let Ok(blob) = multi_param_root_sig_model().serialize_dxbc() else {
        panic!("root signature must serialize");
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        16,
        &[
            0,
            ptr_u64(blob.as_ptr()),
            u64::try_from(blob.len()).unwrap_or(0),
            0,
            ptr_u64(&raw mut out),
        ],
    )
}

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

fn create_compute_pso(module: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let cs_bc = make_dummy_dxbc(&[(b"SHEX", b"bundle_compute_cs")]);
    let desc = D3D12ComputePipelineStateDescRaw {
        root_signature_ptr: 0,
        cs: bytecode_ref(&cs_bc),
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

#[test]
fn create_descriptor_heap_rejects_oversized_shader_visible_sampler_heap() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let mut out = 0u64;

    let too_large = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        num_descriptors: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 1,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let res = module.invoke_com(
        dev.iface_id,
        dev.handle,
        14,
        &[ptr_u64(&raw const too_large), 0, ptr_u64(&raw mut out)],
    );
    assert_eq!(res.return_value, HRESULT_E_INVALIDARG);
    assert!(res.created_object.is_none());

    let exact_max = D3D12DescriptorHeapDesc {
        num_descriptors: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        ..too_large
    };
    let ok_max = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const exact_max), 0, ptr_u64(&raw mut out)],
    );

    let cpu_only_large = D3D12DescriptorHeapDesc {
        flags: 0,
        ..too_large
    };
    let ok_cpu = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const cpu_only_large), 0, ptr_u64(&raw mut out)],
    );

    release_all(&module, &[ok_cpu, ok_max, dev]);
}

#[test]
fn root_constants_validate_count_before_reading_guest_memory() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rs = create_root_sig(&module, dev);
    let draw = build_draw_fixture(&module, dev);
    let (bundle_alloc, bundle) = create_bundle(&module, dev, draw.pso);

    let dummy = 0u32;
    let huge_count = 0x2000_0000u64;
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    ok_slot(&module, draw.cmd, 34, &[ptr_u64(&raw const rs_proxy)]);
    assert_eq!(
        module
            .invoke_com(
                draw.cmd.iface_id,
                draw.cmd.handle,
                40,
                &[0, huge_count, ptr_u64(&raw const dummy), 0],
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        module
            .invoke_com(
                bundle.iface_id,
                bundle.handle,
                40,
                &[0, huge_count, ptr_u64(&raw const dummy), 0],
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        module
            .invoke_com(
                bundle.iface_id,
                bundle.handle,
                39,
                &[0, huge_count, ptr_u64(&raw const dummy), 0],
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );

    release_draw(&module, &draw, &[bundle, bundle_alloc, rs, dev]);
}

#[test]
fn draw_emits_zero_padded_push_constants_for_unset_and_trailing_root_constant_dwords() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rs = create_root_sig(&module, dev);
    let draw = build_draw_fixture(&module, dev);

    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    ok_slot(
        &module,
        draw.cmd,
        50,
        &[1, ptr_u64(&raw const draw.rtv_cpu), 1, 0],
    );
    ok_slot(&module, draw.cmd, 20, &[4]);
    ok_slot(&module, draw.cmd, 34, &[ptr_u64(&raw const rs_proxy)]);
    ok_slot(&module, draw.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&module, draw.cmd, 38, &[0, 0x1234_5678, 0]);
    ok_slot(&module, draw.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&module, draw.cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, draw.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&module, draw.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let pushes: Vec<Vec<u8>> = {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        guard
            .submitted_ops
            .iter()
            .filter_map(|op| match op {
                RecordedGpuOp::PushConstants(p) => Some(p.data.clone()),
                _ => None,
            })
            .collect()
    };
    let mut expected_second = vec![0u8; 24];
    expected_second[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    assert_eq!(pushes, vec![vec![0u8; 24], expected_second]);

    release_draw(&module, &draw, &[rs, dev]);
}

#[test]
fn bundle_deferred_and_overlay_graphics_root_constants_tables_and_views_merge_with_caller() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rs = create_root_sig(&module, dev);
    let draw = build_draw_fixture(&module, dev);

    let (b1_alloc, b1) = create_bundle(&module, dev, draw.pso);
    let b1_vals = [0x2222_0001u32, 0x2222_0002];
    ok_slot(&module, b1, 40, &[2, 2, ptr_u64(b1_vals.as_ptr()), 1]);
    ok_slot(&module, b1, 36, &[4, 0x4000]);
    ok_slot(&module, b1, 44, &[5, 0x5000]);
    ok_slot(&module, b1, 12, &[3, 1, 0, 0]);
    ok_slot(&module, b1, 9, &[]);

    let (b2_alloc, b2) = create_bundle(&module, dev, draw.pso);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    ok_slot(&module, b2, 34, &[ptr_u64(&raw const rs_proxy)]);
    ok_slot(&module, b2, 38, &[2, 0x3333_0003, 3]);
    ok_slot(&module, b2, 12, &[3, 1, 0, 0]);
    ok_slot(&module, b2, 9, &[]);

    ok_slot(
        &module,
        draw.cmd,
        50,
        &[1, ptr_u64(&raw const draw.rtv_cpu), 1, 0],
    );
    ok_slot(&module, draw.cmd, 20, &[4]);
    ok_slot(&module, draw.cmd, 34, &[ptr_u64(&raw const rs_proxy)]);
    let caller_p0 = [0x1111_0000u32, 0x1111_0001];
    ok_slot(
        &module,
        draw.cmd,
        40,
        &[0, 2, ptr_u64(caller_p0.as_ptr()), 0],
    );
    ok_slot(&module, draw.cmd, 38, &[2, 0x2222_0000, 0]);
    ok_slot(&module, draw.cmd, 36, &[1, 0x1000]);
    ok_slot(&module, draw.cmd, 42, &[3, 0x3000]);

    let b1_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, b1.handle);
    let b2_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, b2.handle);
    ok_slot(&module, draw.cmd, 27, &[ptr_u64(&raw const b1_proxy)]);
    ok_slot(&module, draw.cmd, 27, &[ptr_u64(&raw const b2_proxy)]);
    ok_slot(&module, draw.cmd, 12, &[3, 1, 0, 0]);

    {
        let Ok(tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(cmd_state) = tables.command_lists.get(&draw.cmd.handle) else {
            panic!("missing direct cmd state");
        };
        let draws: Vec<_> = cmd_state
            .recorded_ops
            .iter()
            .filter_map(|op| match op {
                RecordedCmdOp::Draw { state, .. } => Some(state),
                _ => None,
            })
            .collect();
        assert_eq!(draws.len(), 3);
        assert_eq!(draws[0].root_signature, Some(rs.handle));
        assert_eq!(
            draws[0].root_constants,
            vec![
                0x1111_0000,
                0x1111_0001,
                0x2222_0000,
                0x2222_0001,
                0x2222_0002
            ]
        );
        assert_eq!(draws[0].root_tables, vec![(1, 0x1000), (4, 0x4000)]);
        assert_eq!(
            draws[0].root_views,
            vec![
                BoundRootView {
                    param_index: 3,
                    source: RootViewSource::RawUma { gpu_va: 0x3000 },
                },
                BoundRootView {
                    param_index: 5,
                    source: RootViewSource::RawUma { gpu_va: 0x5000 },
                },
            ]
        );

        let expected_after_b2 = vec![
            0x1111_0000,
            0x1111_0001,
            0x2222_0000,
            0x2222_0001,
            0x2222_0002,
            0x3333_0003,
        ];
        assert_eq!(draws[1].root_constants, expected_after_b2);
        assert_eq!(draws[1].root_tables, vec![(1, 0x1000), (4, 0x4000)]);
        assert_eq!(draws[2].root_constants, expected_after_b2);
        assert_eq!(draws[2].root_tables, vec![(1, 0x1000), (4, 0x4000)]);
        assert_eq!(draws[2].root_views, draws[0].root_views);
    }

    release_draw(&module, &draw, &[b2, b2_alloc, b1, b1_alloc, rs, dev]);
}

#[test]
fn bundle_compute_dispatch_inherits_and_carries_back_root_sig_constants_tables_and_views() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rs = create_root_sig(&module, dev);
    let draw = build_draw_fixture(&module, dev);
    let cs_pso = create_compute_pso(&module, dev);

    let (bundle_alloc, bundle) = create_bundle(&module, dev, cs_pso);
    ok_slot(&module, bundle, 37, &[2, 0xCC00_0002, 2]);
    ok_slot(&module, bundle, 35, &[4, 0x8400]);
    ok_slot(&module, bundle, 43, &[5, 0x8500]);
    ok_slot(&module, bundle, 14, &[1, 1, 1]);
    ok_slot(&module, bundle, 9, &[]);

    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    let cs_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, cs_pso.handle);
    ok_slot(&module, draw.cmd, 25, &[ptr_u64(&raw const cs_pso_proxy)]);
    ok_slot(&module, draw.cmd, 33, &[ptr_u64(&raw const rs_proxy)]);
    let caller_c0 = [0xAA00_0000u32, 0xAA00_0001];
    ok_slot(
        &module,
        draw.cmd,
        39,
        &[0, 2, ptr_u64(caller_c0.as_ptr()), 0],
    );
    ok_slot(&module, draw.cmd, 35, &[1, 0x8100]);
    ok_slot(&module, draw.cmd, 41, &[3, 0x8300]);

    let bundle_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, bundle.handle);
    ok_slot(&module, draw.cmd, 27, &[ptr_u64(&raw const bundle_proxy)]);
    ok_slot(&module, draw.cmd, 14, &[2, 1, 1]);

    {
        let Ok(tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(cmd_state) = tables.command_lists.get(&draw.cmd.handle) else {
            panic!("missing direct cmd state");
        };
        let dispatches: Vec<_> = cmd_state
            .recorded_ops
            .iter()
            .filter_map(|op| match op {
                RecordedCmdOp::Dispatch(state) => Some(state),
                _ => None,
            })
            .collect();
        assert_eq!(dispatches.len(), 2);
        let expected_constants = vec![0xAA00_0000, 0xAA00_0001, 0, 0, 0xCC00_0002];
        let expected_tables = vec![(1, 0x8100), (4, 0x8400)];
        let expected_views = vec![
            BoundRootView {
                param_index: 3,
                source: RootViewSource::RawUma { gpu_va: 0x8300 },
            },
            BoundRootView {
                param_index: 5,
                source: RootViewSource::RawUma { gpu_va: 0x8500 },
            },
        ];
        for dispatch in dispatches {
            assert_eq!(dispatch.root_signature, Some(rs.handle));
            assert_eq!(dispatch.root_constants, expected_constants);
            assert_eq!(dispatch.root_tables, expected_tables);
            assert_eq!(dispatch.root_views, expected_views);
        }
    }

    release_draw(&module, &draw, &[bundle, bundle_alloc, cs_pso, rs, dev]);
}

#[path = "tests_embedded_root_constants.rs"]
mod embedded_root_constants;
