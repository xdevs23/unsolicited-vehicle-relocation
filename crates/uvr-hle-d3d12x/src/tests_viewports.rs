// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, PipelineResolverFactoryConsumer, PresentSurfaceProviderConsumer,
    RecordedGpuOp, ScissorOp, ViewportOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
    D3D12Rect, D3D12Viewport,
};
use crate::error::HRESULT_E_INVALIDARG;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct ViewportFixture {
    module: D3D12XModule,
    mock_state: Arc<Mutex<MockGpuState>>,
    dev: CreatedComObject,
    rtv_h: u64,
    pso: CreatedComObject,
    queue: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

fn setup_viewport_fixture() -> ViewportFixture {
    clear_com_vtables();
    let mock_state = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock_state),
    }));
    module.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));

    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rt = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let heap_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 1,
        flags: 0,
        node_mask: 1,
    };
    let mut out_slot = 0u64;
    let rtv_heap = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let rtv_h = module
        .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
        .return_value;
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&module, dev, 20, &[ptr_u64(&raw const rt_proxy), 0, rtv_h]);

    let vs_bc = make_dummy_dxbc(&[(b"SHEX", b"multi_vp_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs_bc),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let pso = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out_slot)]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let cmd = create_com_obj(
        &module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    let owned = vec![cmd, alloc, queue, pso, rtv_heap, rt, dev];
    ViewportFixture {
        module,
        mock_state,
        dev,
        rtv_h,
        pso,
        queue,
        cmd,
        owned,
    }
}

fn make_viewports(count: usize) -> Vec<D3D12Viewport> {
    (0..count)
        .map(|i| {
            let offset = f32::from(u8::try_from(i).unwrap_or(0));
            D3D12Viewport {
                top_left_x: offset * 2.0,
                top_left_y: offset * 3.0,
                width: 32.0 + offset,
                height: 16.0 + offset,
                min_depth: 0.0,
                max_depth: 1.0,
            }
        })
        .collect()
}

fn make_rects(count: usize) -> Vec<D3D12Rect> {
    (0..count)
        .map(|i| {
            let base = i32::try_from(i).unwrap_or(0);
            D3D12Rect {
                left: base * 2,
                top: base * 3,
                right: base * 2 + 20,
                bottom: base * 3 + 10,
            }
        })
        .collect()
}

fn expected_viewport(vp: D3D12Viewport) -> ViewportOp {
    ViewportOp {
        x: vp.top_left_x,
        y: vp.top_left_y,
        width: vp.width,
        height: vp.height,
        min_depth: vp.min_depth,
        max_depth: vp.max_depth,
    }
}

fn expected_scissor(rect: D3D12Rect) -> ScissorOp {
    ScissorOp {
        x: rect.left,
        y: rect.top,
        width: u32::try_from(rect.right.saturating_sub(rect.left).max(0)).unwrap_or(0),
        height: u32::try_from(rect.bottom.saturating_sub(rect.top).max(0)).unwrap_or(0),
    }
}

fn bind_rtv_and_draw(module: &D3D12XModule, cmd: CreatedComObject, rtv_h: u64) {
    ok_slot(module, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(module, cmd, 20, &[4]);
    ok_slot(module, cmd, 12, &[3, 1, 0, 0]);
}

fn submit_and_take_vp_scissor_ops(fx: &ViewportFixture) -> Vec<RecordedGpuOp> {
    ok_slot(&fx.module, fx.cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, fx.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(&fx.module, fx.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let mut guard = match fx.mock_state.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    guard
        .submitted_ops
        .drain(..)
        .filter(|op| {
            matches!(
                op,
                RecordedGpuOp::SetViewport(_)
                    | RecordedGpuOp::SetViewports(_)
                    | RecordedGpuOp::SetScissor(_)
                    | RecordedGpuOp::SetScissors(_)
            )
        })
        .collect()
}

#[test]
fn rs_set_viewports_and_scissors_support_zero_one_four_sixteen_and_reject_above_sixteen() {
    let fx = setup_viewport_fixture();

    let vps_20 = make_viewports(20);
    let rects_20 = make_rects(20);

    ok_slot(&fx.module, fx.cmd, 21, &[0, 0]);
    ok_slot(&fx.module, fx.cmd, 22, &[0, 0]);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    ok_slot(&fx.module, fx.cmd, 21, &[1, ptr_u64(vps_20.as_ptr())]);
    ok_slot(&fx.module, fx.cmd, 22, &[1, ptr_u64(rects_20.as_ptr())]);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    ok_slot(&fx.module, fx.cmd, 21, &[4, ptr_u64(vps_20.as_ptr())]);
    ok_slot(&fx.module, fx.cmd, 22, &[4, ptr_u64(rects_20.as_ptr())]);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    ok_slot(&fx.module, fx.cmd, 21, &[16, ptr_u64(vps_20.as_ptr())]);
    ok_slot(&fx.module, fx.cmd, 22, &[16, ptr_u64(rects_20.as_ptr())]);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    let vp_over = fx.module.invoke_com(
        fx.cmd.iface_id,
        fx.cmd.handle,
        21,
        &[20, ptr_u64(vps_20.as_ptr())],
    );
    assert_eq!(vp_over.return_value, HRESULT_E_INVALIDARG);
    let sc_over = fx.module.invoke_com(
        fx.cmd.iface_id,
        fx.cmd.handle,
        22,
        &[20, ptr_u64(rects_20.as_ptr())],
    );
    assert_eq!(sc_over.return_value, HRESULT_E_INVALIDARG);

    let ops = submit_and_take_vp_scissor_ops(&fx);
    let expected_16_vps: Vec<ViewportOp> = vps_20[..16]
        .iter()
        .copied()
        .map(expected_viewport)
        .collect();
    let expected_16_sc: Vec<ScissorOp> = rects_20[..16]
        .iter()
        .copied()
        .map(expected_scissor)
        .collect();
    let expected = vec![
        RecordedGpuOp::SetViewport(ViewportOp {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }),
        RecordedGpuOp::SetScissor(ScissorOp {
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        }),
        RecordedGpuOp::SetViewport(expected_viewport(vps_20[0])),
        RecordedGpuOp::SetScissor(expected_scissor(rects_20[0])),
        RecordedGpuOp::SetViewports(expected_16_vps[..4].to_vec()),
        RecordedGpuOp::SetScissors(expected_16_sc[..4].to_vec()),
        RecordedGpuOp::SetViewports(expected_16_vps),
        RecordedGpuOp::SetScissors(expected_16_sc),
    ];
    assert_eq!(ops, expected);

    for obj in fx.owned {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn rs_set_viewports_and_scissors_reject_null_or_overflowing_arrays_and_clamp_negative_rects() {
    let fx = setup_viewport_fixture();

    for slot in [21u16, 22u16] {
        let null_res = fx
            .module
            .invoke_com(fx.cmd.iface_id, fx.cmd.handle, slot, &[2, 0]);
        assert_eq!(null_res.return_value, HRESULT_E_INVALIDARG);

        let overflow_res =
            fx.module
                .invoke_com(fx.cmd.iface_id, fx.cmd.handle, slot, &[4, u64::MAX - 8]);
        assert_eq!(overflow_res.return_value, HRESULT_E_INVALIDARG);
    }

    let rects = [
        D3D12Rect {
            left: -10,
            top: -20,
            right: 50,
            bottom: 30,
        },
        D3D12Rect {
            left: 40,
            top: 50,
            right: 10,
            bottom: 20,
        },
    ];
    ok_slot(&fx.module, fx.cmd, 22, &[2, ptr_u64(rects.as_ptr())]);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    let ops = submit_and_take_vp_scissor_ops(&fx);
    assert_eq!(
        ops[0],
        RecordedGpuOp::SetViewports(vec![
            ViewportOp {
                x: 0.0,
                y: 0.0,
                width: 64.0,
                height: 64.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            2
        ])
    );
    assert_eq!(
        ops[1],
        RecordedGpuOp::SetScissors(vec![
            ScissorOp {
                x: -10,
                y: -20,
                width: 60,
                height: 50,
            },
            ScissorOp {
                x: 40,
                y: 50,
                width: 0,
                height: 0,
            },
        ])
    );

    for obj in fx.owned {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn execute_bundle_inherits_caller_viewports_and_scissors_when_unset() {
    let fx = setup_viewport_fixture();
    let mut out_slot = 0u64;
    let bundle_alloc = create_com_obj(&fx.module, fx.dev, 9, &[1, 0, ptr_u64(&raw mut out_slot)]);
    let bundle_alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, bundle_alloc.handle);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, fx.pso.handle);
    let bundle = create_com_obj(
        &fx.module,
        fx.dev,
        12,
        &[
            0,
            1,
            ptr_u64(&raw const bundle_alloc_proxy),
            ptr_u64(&raw const pso_proxy),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );

    let caller_vps = make_viewports(4);
    let caller_rects = make_rects(4);
    let bundle_vps = make_viewports(2);
    let bundle_rects = make_rects(2);

    ok_slot(&fx.module, bundle, 20, &[4]);
    ok_slot(&fx.module, bundle, 12, &[3, 1, 0, 0]);
    ok_slot(&fx.module, bundle, 21, &[2, ptr_u64(bundle_vps.as_ptr())]);
    ok_slot(&fx.module, bundle, 22, &[2, ptr_u64(bundle_rects.as_ptr())]);
    ok_slot(&fx.module, bundle, 12, &[3, 1, 0, 0]);
    ok_slot(&fx.module, bundle, 9, &[]);

    ok_slot(
        &fx.module,
        fx.cmd,
        50,
        &[1, ptr_u64(&raw const fx.rtv_h), 1, 0],
    );
    ok_slot(&fx.module, fx.cmd, 20, &[4]);
    ok_slot(&fx.module, fx.cmd, 21, &[4, ptr_u64(caller_vps.as_ptr())]);
    ok_slot(&fx.module, fx.cmd, 22, &[4, ptr_u64(caller_rects.as_ptr())]);
    let bundle_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, bundle.handle);
    ok_slot(&fx.module, fx.cmd, 27, &[ptr_u64(&raw const bundle_proxy)]);

    let ops = submit_and_take_vp_scissor_ops(&fx);
    let exp_caller_vps: Vec<ViewportOp> = caller_vps.into_iter().map(expected_viewport).collect();
    let exp_caller_sc: Vec<ScissorOp> = caller_rects.into_iter().map(expected_scissor).collect();
    let exp_bundle_vps: Vec<ViewportOp> = bundle_vps.into_iter().map(expected_viewport).collect();
    let exp_bundle_sc: Vec<ScissorOp> = bundle_rects.into_iter().map(expected_scissor).collect();
    assert_eq!(
        ops,
        vec![
            RecordedGpuOp::SetViewports(exp_caller_vps),
            RecordedGpuOp::SetScissors(exp_caller_sc),
            RecordedGpuOp::SetViewports(exp_bundle_vps),
            RecordedGpuOp::SetScissors(exp_bundle_sc),
        ]
    );

    fx.module.release_com(bundle.iface_id, bundle.handle);
    fx.module
        .release_com(bundle_alloc.iface_id, bundle_alloc.handle);
    for obj in fx.owned {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}
