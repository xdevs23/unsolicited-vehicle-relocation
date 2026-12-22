// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, PipelineResolverFactoryConsumer, PresentSurfaceProviderConsumer,
    RecordedGpuOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::{
    D3D12DepthStencilDesc1Raw, D3D12GraphicsPipelineStateDescRaw, D3D12PipelineStateStreamDescRaw,
};
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::pso_tests::{
    bytecode_ref, make_dummy_dxbc, push_stream_bytes, push_stream_shader, raw_as_bytes,
};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct OmFixture {
    module: D3D12XModule,
    mock_state: MockGpuHandle,
    dev: CreatedComObject,
    rtv_h: u64,
    pso: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

fn setup_om_fixture() -> OmFixture {
    clear_com_vtables();
    let mock_state = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock_state.clone(),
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

    let vs_bc = make_dummy_dxbc(&[(b"SHEX", b"om_state_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs_bc),
        primitive_topology_type: 3,
        num_render_targets: 1,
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
    OmFixture {
        module,
        mock_state,
        dev,
        rtv_h,
        pso,
        queue,
        alloc,
        cmd,
        owned,
    }
}

fn bind_rtv_and_draw(module: &D3D12XModule, cmd: CreatedComObject, rtv_h: u64) {
    ok_slot(module, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(module, cmd, 20, &[4]);
    ok_slot(module, cmd, 12, &[3, 1, 0, 0]);
}

fn submit_and_take_om_ops(fx: &OmFixture) -> (Vec<u32>, Vec<[f32; 4]>) {
    ok_slot(&fx.module, fx.cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, fx.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(&fx.module, fx.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let ops = fx.mock_state.snapshot().submitted_ops;
    fx.mock_state.clear_submitted_ops();
    let mut stencils = Vec::new();
    let mut blends = Vec::new();
    for op in ops {
        match op {
            RecordedGpuOp::SetStencilReference(val) => stencils.push(val),
            RecordedGpuOp::SetBlendConstants(vals) => blends.push(vals),
            _ => {}
        }
    }
    (stencils, blends)
}

#[test]
fn om_set_stencil_ref_and_blend_factor_emit_ops_and_reset_on_clear_and_reset() {
    let fx = setup_om_fixture();

    let factor = [0.25f32, 0.5, 0.75, 0.125];
    ok_slot(&fx.module, fx.cmd, 23, &[ptr_u64(factor.as_ptr())]);
    ok_slot(&fx.module, fx.cmd, 24, &[0xAB]);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    ok_slot(&fx.module, fx.cmd, 23, &[0]);
    ok_slot(&fx.module, fx.cmd, 24, &[0x12]);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, fx.pso.handle);
    ok_slot(&fx.module, fx.cmd, 11, &[ptr_u64(&raw const pso_proxy)]);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    let (stencils, blends) = submit_and_take_om_ops(&fx);
    assert_eq!(stencils, vec![0xAB, 0x12, 0]);
    assert_eq!(blends, vec![factor, [1.0, 1.0, 1.0, 1.0], [1.0; 4]]);

    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, fx.alloc.handle);
    ok_slot(
        &fx.module,
        fx.cmd,
        10,
        &[
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
        ],
    );
    ok_slot(&fx.module, fx.cmd, 23, &[ptr_u64(factor.as_ptr())]);
    ok_slot(&fx.module, fx.cmd, 24, &[0x55]);
    ok_slot(&fx.module, fx.cmd, 9, &[]);
    ok_slot(
        &fx.module,
        fx.cmd,
        10,
        &[
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
        ],
    );
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    let (post_reset_stencils, post_reset_blends) = submit_and_take_om_ops(&fx);
    assert_eq!(post_reset_stencils, vec![0]);
    assert_eq!(post_reset_blends, vec![[1.0; 4]]);

    for obj in fx.owned {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn execute_bundle_inherits_and_propagates_stencil_ref_and_blend_factor() {
    let fx = setup_om_fixture();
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

    let bundle_factor = [0.1f32, 0.2, 0.3, 0.4];
    ok_slot(&fx.module, bundle, 20, &[4]);
    ok_slot(&fx.module, bundle, 12, &[3, 1, 0, 0]);
    ok_slot(&fx.module, bundle, 23, &[ptr_u64(bundle_factor.as_ptr())]);
    ok_slot(&fx.module, bundle, 24, &[0x77]);
    ok_slot(&fx.module, bundle, 12, &[3, 1, 0, 0]);
    ok_slot(&fx.module, bundle, 9, &[]);

    let caller_factor = [0.9f32, 0.8, 0.7, 0.6];
    ok_slot(
        &fx.module,
        fx.cmd,
        50,
        &[1, ptr_u64(&raw const fx.rtv_h), 1, 0],
    );
    ok_slot(&fx.module, fx.cmd, 20, &[4]);
    ok_slot(&fx.module, fx.cmd, 23, &[ptr_u64(caller_factor.as_ptr())]);
    ok_slot(&fx.module, fx.cmd, 24, &[0x33]);
    let bundle_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, bundle.handle);
    ok_slot(&fx.module, fx.cmd, 27, &[ptr_u64(&raw const bundle_proxy)]);
    ok_slot(&fx.module, fx.cmd, 12, &[3, 1, 0, 0]);

    let (stencils, blends) = submit_and_take_om_ops(&fx);
    assert_eq!(stencils, vec![0x33, 0x77, 0x77]);
    assert_eq!(blends, vec![caller_factor, bundle_factor, bundle_factor]);

    fx.module.release_com(bundle.iface_id, bundle.handle);
    fx.module
        .release_com(bundle_alloc.iface_id, bundle_alloc.handle);
    for obj in fx.owned {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}

fn submit_and_take_depth_bounds(fx: &OmFixture) -> Vec<(f32, f32)> {
    ok_slot(&fx.module, fx.cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, fx.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(&fx.module, fx.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let ops = fx.mock_state.snapshot().submitted_ops;
    fx.mock_state.clear_submitted_ops();
    let mut bounds = Vec::new();
    for op in ops {
        if let RecordedGpuOp::SetDepthBounds { min, max } = op {
            bounds.push((min, max));
        }
    }
    bounds
}

fn set_depth_bounds(module: &D3D12XModule, cmd: CreatedComObject, slot: u16, min: f32, max: f32) {
    ok_slot(
        module,
        cmd,
        slot,
        &[u64::from(min.to_bits()), u64::from(max.to_bits())],
    );
}

#[test]
fn om_set_depth_bounds_emits_ops_and_resets_on_clear_and_reset() {
    let fx = setup_om_fixture();

    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);
    set_depth_bounds(&fx.module, fx.cmd, 66, 0.2, 0.8);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);
    set_depth_bounds(&fx.module, fx.cmd, 70, 0.35, 0.65);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, fx.pso.handle);
    ok_slot(&fx.module, fx.cmd, 11, &[ptr_u64(&raw const pso_proxy)]);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    assert_eq!(
        submit_and_take_depth_bounds(&fx),
        vec![(0.2, 0.8), (0.35, 0.65)]
    );

    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, fx.alloc.handle);
    ok_slot(
        &fx.module,
        fx.cmd,
        10,
        &[
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
        ],
    );
    set_depth_bounds(&fx.module, fx.cmd, 66, 0.1, 0.9);
    ok_slot(&fx.module, fx.cmd, 9, &[]);
    ok_slot(
        &fx.module,
        fx.cmd,
        10,
        &[
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
        ],
    );
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    assert_eq!(submit_and_take_depth_bounds(&fx), [] as [(f32, f32); 0]);

    for obj in fx.owned {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn execute_bundle_inherits_and_propagates_depth_bounds() {
    let fx = setup_om_fixture();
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

    ok_slot(&fx.module, bundle, 20, &[4]);
    ok_slot(&fx.module, bundle, 12, &[3, 1, 0, 0]);
    set_depth_bounds(&fx.module, bundle, 70, 0.4, 0.6);
    ok_slot(&fx.module, bundle, 12, &[3, 1, 0, 0]);
    ok_slot(&fx.module, bundle, 9, &[]);

    ok_slot(
        &fx.module,
        fx.cmd,
        50,
        &[1, ptr_u64(&raw const fx.rtv_h), 1, 0],
    );
    ok_slot(&fx.module, fx.cmd, 20, &[4]);
    set_depth_bounds(&fx.module, fx.cmd, 66, 0.1, 0.9);
    let bundle_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, bundle.handle);
    ok_slot(&fx.module, fx.cmd, 27, &[ptr_u64(&raw const bundle_proxy)]);
    ok_slot(&fx.module, fx.cmd, 12, &[3, 1, 0, 0]);

    assert_eq!(
        submit_and_take_depth_bounds(&fx),
        vec![(0.1, 0.9), (0.4, 0.6), (0.4, 0.6)]
    );

    fx.module.release_com(bundle.iface_id, bundle.handle);
    fx.module
        .release_com(bundle_alloc.iface_id, bundle_alloc.handle);
    for obj in fx.owned {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn depth_bounds_test_pso_emits_default_range_until_overridden() {
    let fx = setup_om_fixture();
    let vs_bc = make_dummy_dxbc(&[(b"SHEX", b"om_depth_bounds_vs")]);
    let ds1 = D3D12DepthStencilDesc1Raw {
        depth_bounds_test_enable: 1,
        ..D3D12DepthStencilDesc1Raw::default()
    };
    let mut stream = Vec::new();
    push_stream_shader(&mut stream, 1, &vs_bc);
    push_stream_bytes(&mut stream, 14, false, &3u32.to_le_bytes());
    push_stream_bytes(&mut stream, 21, false, &raw_as_bytes(&ds1));
    let mut rt_bytes = [0u8; 36];
    rt_bytes[0..4].copy_from_slice(&28u32.to_le_bytes());
    rt_bytes[32..36].copy_from_slice(&1u32.to_le_bytes());
    push_stream_bytes(&mut stream, 15, false, &rt_bytes);
    let Ok(stream_bytes) = u64::try_from(stream.len()) else {
        panic!("stream length fits in u64");
    };
    let stream_desc = D3D12PipelineStateStreamDescRaw {
        size_in_bytes: stream_bytes,
        stream_ptr: ptr_u64(stream.as_ptr()),
    };
    let mut out_slot = 0u64;
    let db_pso = create_com_obj(
        &fx.module,
        fx.dev,
        47,
        &[
            ptr_u64(&raw const stream_desc),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    let db_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, db_pso.handle);
    ok_slot(&fx.module, fx.cmd, 25, &[ptr_u64(&raw const db_pso_proxy)]);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);
    set_depth_bounds(&fx.module, fx.cmd, 66, 0.25, 0.75);
    bind_rtv_and_draw(&fx.module, fx.cmd, fx.rtv_h);

    assert_eq!(
        submit_and_take_depth_bounds(&fx),
        vec![(0.0, 1.0), (0.25, 0.75)]
    );

    fx.module.release_com(db_pso.iface_id, db_pso.handle);
    for obj in fx.owned {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}
