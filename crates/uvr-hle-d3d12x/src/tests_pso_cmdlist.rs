// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{DrawVariantKey, PipelineStageMask, PixelFormat, PrimitiveTopology};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, D3D12CommandQueueDesc, D3D12DsvDescRaw,
    D3D12IndexBufferView, D3D12RtvDescRaw, D3D12VertexBufferView, descriptor_increment_size,
};
use crate::device_queues::tests::{create_action_cmd_sig, indirect_buffer_desc};
use crate::error::HRESULT_S_OK;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::tests::direct::DirectTables;
use crate::tests::pso_telemetry_tests::setup_telemetry_fixture;
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::committed_resource;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

fn create_queue_and_alloc(
    module: &D3D12XModule,
    dev: CreatedComObject,
    list_type: u32,
) -> (CreatedComObject, CreatedComObject) {
    let mut out_slot = 0u64;
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let alloc = create_com_obj(
        module,
        dev,
        9,
        &[u64::from(list_type), 0, ptr_u64(&raw mut out_slot)],
    );
    (queue, alloc)
}

fn create_cmdlist(
    module: &D3D12XModule,
    dev: CreatedComObject,
    list_type: u32,
    alloc: CreatedComObject,
    initial_pso: Option<CreatedComObject>,
) -> CreatedComObject {
    let mut out_slot = 0u64;
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_proxy = initial_pso.map(|p| make_proxy(ComInterfaceId::D3D12PipelineState, p.handle));
    let pso_ptr = pso_proxy.as_ref().map_or(0, |p| ptr_u64(p));
    create_com_obj(
        module,
        dev,
        12,
        &[
            0,
            u64::from(list_type),
            ptr_u64(&raw const alloc_proxy),
            pso_ptr,
            0,
            ptr_u64(&raw mut out_slot),
        ],
    )
}

fn submit_one_list(module: &D3D12XModule, queue: CreatedComObject, cmd: CreatedComObject) {
    assert_eq!(
        module
            .invoke_com(cmd.iface_id, cmd.handle, 9, &[])
            .return_value,
        HRESULT_S_OK
    );
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    assert_eq!(
        module
            .invoke_com(
                queue.iface_id,
                queue.handle,
                10,
                &[1, ptr_u64(lists.as_ptr())]
            )
            .return_value,
        HRESULT_S_OK
    );
}

#[test]
fn vertex_buffer_unbind_high_slots_and_single_handle_rtvs() {
    let fx = setup_telemetry_fixture();
    let rtv_inc = u64::from(descriptor_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_RTV));
    let fmt1 = 87u32;
    let rtv1_ptr = fx.rtv_h + rtv_inc;
    assert_eq!(
        fx.module
            .invoke_com(
                fx.dev.iface_id,
                fx.dev.handle,
                20,
                &[0, ptr_u64(&raw const fmt1), rtv1_ptr]
            )
            .return_value,
        HRESULT_S_OK
    );

    let (queue, alloc) = create_queue_and_alloc(&fx.module, fx.dev, 0);
    let cmd = create_cmdlist(&fx.module, fx.dev, 0, alloc, Some(fx.active_pso));
    let rtv_base = fx.rtv_h;
    let vb_two = [
        D3D12VertexBufferView {
            buffer_location: 0,
            size_in_bytes: 64,
            stride_in_bytes: 32,
        },
        D3D12VertexBufferView {
            buffer_location: 0,
            size_in_bytes: 0,
            stride_in_bytes: 0,
        },
    ];
    let vb_high = D3D12VertexBufferView {
        buffer_location: 0,
        size_in_bytes: 64,
        stride_in_bytes: 16,
    };

    for (slot, args) in [
        (50u16, vec![2, ptr_u64(&raw const rtv_base), 1, 0]),
        (20, vec![4]),
        (48, vec![0, 2, ptr_u64(vb_two.as_ptr())]),
        (12, vec![3, 1, 0, 0]),
        (48, vec![0, 1, ptr_u64(vb_two.as_ptr())]),
        (12, vec![3, 1, 0, 0]),
        (48, vec![35, 1, ptr_u64(&raw const vb_high)]),
        (12, vec![3, 1, 0, 0]),
        (48, vec![0, 1, 0]),
        (48, vec![35, 1, 0]),
        (12, vec![3, 1, 0, 0]),
    ] {
        assert_eq!(
            fx.module
                .invoke_com(cmd.iface_id, cmd.handle, slot, &args)
                .return_value,
            HRESULT_S_OK
        );
    }

    submit_one_list(&fx.module, queue, cmd);
    let events = fx.consumer.snapshot();
    assert_eq!(events.len(), 3);
    assert_eq!(
        events[0].variant_key.bound_rtv_formats,
        vec![PixelFormat::Rgba8Unorm, PixelFormat::Bgra8Unorm]
    );
    assert_eq!(events[0].variant_key.vertex_strides, vec![32]);
    let mut expected_high = vec![0u32; 36];
    expected_high[0] = 32;
    expected_high[35] = 16;
    assert_eq!(events[1].variant_key.vertex_strides, expected_high);
    assert_eq!(events[2].variant_key.vertex_strides, Vec::<u32>::new());

    for obj in [
        cmd,
        alloc,
        queue,
        fx.dsv_heap,
        fx.rtv_heap,
        fx.mesh_pso,
        fx.comp_pso,
        fx.active_pso,
        fx.unused_pso,
        fx.rs,
        fx.dev,
    ] {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}

fn invoke_ok(module: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) {
    assert_eq!(
        module
            .invoke_com(obj.iface_id, obj.handle, slot, args)
            .return_value,
        HRESULT_S_OK
    );
}

fn create_direct_view_heap(
    dt: &mut DirectTables,
    dev: CreatedComObject,
    heap_type: u32,
    create_slot: u16,
    fmt: u32,
) -> (CreatedComObject, u64) {
    let (heap, handle, _) = dt.create_heap(dev, heap_type, 4, 0);
    let rtv_desc = D3D12RtvDescRaw {
        format: fmt,
        ..D3D12RtvDescRaw::default()
    };
    let dsv_desc = D3D12DsvDescRaw {
        format: fmt,
        ..D3D12DsvDescRaw::default()
    };
    let desc_ptr = if create_slot == 21 {
        ptr_u64(&raw const dsv_desc)
    } else {
        ptr_u64(&raw const rtv_desc)
    };
    dt.ok_slot(dev, create_slot, &[0, desc_ptr, handle]);
    (heap, handle)
}

#[test]
fn descriptor_copy_and_heap_release_prune_tracked_formats() {
    let mut dt = DirectTables::new();
    let dev = dt.create_device(None, None);
    let (rtv_heap, rtv_h) = create_direct_view_heap(&mut dt, dev, 2, 20, 28);
    let (dsv_heap, dsv_h) = create_direct_view_heap(&mut dt, dev, 3, 21, 45);
    let rtv_inc = u64::from(descriptor_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_RTV));
    let dsv_inc = u64::from(descriptor_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_DSV));
    let (rtv_heap2, second_rtv) = create_direct_view_heap(&mut dt, dev, 2, 20, 91);

    let dst_simple = rtv_h + rtv_inc;
    let empty_src = rtv_h + 2 * rtv_inc;
    let rtv_type = u64::from(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    let dsv_type = u64::from(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    dt.ok_slot(dev, 24, &[1, dst_simple, rtv_h, rtv_type]);

    let dst_starts = [second_rtv + rtv_inc, second_rtv + 2 * rtv_inc];
    let src_starts = [dst_simple, empty_src];
    let dst_dsv = [dsv_h + dsv_inc];
    let src_dsv = [dsv_h];
    let sizes_one = [1u32];
    dt.ok_slot(
        dev,
        23,
        &[
            2,
            ptr_u64(dst_starts.as_ptr()),
            0,
            2,
            ptr_u64(src_starts.as_ptr()),
            0,
            rtv_type,
        ],
    );
    dt.ok_slot(
        dev,
        23,
        &[
            1,
            ptr_u64(dst_dsv.as_ptr()),
            ptr_u64(sizes_one.as_ptr()),
            1,
            ptr_u64(src_dsv.as_ptr()),
            ptr_u64(sizes_one.as_ptr()),
            dsv_type,
        ],
    );
    dt.ok_slot(dev, 24, &[1, dst_simple, empty_src, rtv_type]);

    let Some(dev_state) = dt.tables.devices.get(&dev.handle) else {
        panic!("missing device state");
    };
    assert_eq!(dev_state.rtv_views.get(&dst_simple), None);
    assert_eq!(
        dev_state.rtv_views.get(&dst_starts[0]).map(|v| v.format),
        Some(PixelFormat::Rgba8Unorm)
    );
    assert_eq!(dev_state.rtv_views.get(&dst_starts[1]), None);
    assert_eq!(
        dev_state.dsv_views.get(&dst_dsv[0]).map(|v| v.format),
        Some(PixelFormat::D24UnormS8Uint)
    );

    dt.release_com(rtv_heap.iface_id, rtv_heap.handle);
    let Some(dev_state) = dt.tables.devices.get(&dev.handle) else {
        panic!("missing device state");
    };
    assert_eq!(dev_state.rtv_views.get(&rtv_h), None);
    assert_eq!(
        dev_state.rtv_views.get(&dst_starts[0]).map(|v| v.format),
        Some(PixelFormat::Rgba8Unorm)
    );

    for obj in [rtv_heap2, dsv_heap, dev] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}

fn record_override_bundle(
    module: &D3D12XModule,
    bundle: CreatedComObject,
    pso_b: CreatedComObject,
) {
    let pso_b_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, pso_b.handle);
    let vb_bundle = D3D12VertexBufferView {
        buffer_location: 0,
        size_in_bytes: 96,
        stride_in_bytes: 48,
    };
    let ib_bundle = D3D12IndexBufferView {
        buffer_location: 0,
        size_in_bytes: 64,
        format: 57,
    };
    for (slot, args) in [
        (13u16, vec![3, 1, 0, 0, 0]),
        (25, vec![ptr_u64(&raw const pso_b_proxy)]),
        (20, vec![3]),
        (48, vec![0, 1, ptr_u64(&raw const vb_bundle)]),
        (47, vec![ptr_u64(&raw const ib_bundle)]),
        (13, vec![3, 1, 0, 0, 0]),
        (9, Vec::new()),
    ] {
        invoke_ok(module, bundle, slot, &args);
    }
}

fn assert_bundle_and_indirect_events(
    module: &D3D12XModule,
    events: &[uvr_gfx_core::ShaderTouchEvent],
) {
    assert_eq!(events.len(), 5);
    assert_eq!(
        events[0].variant_key,
        DrawVariantKey {
            primitive_topology: PrimitiveTopology::TriangleList,
            vertex_strides: vec![24],
            index_format: PixelFormat::R32Uint,
            bound_rtv_formats: vec![PixelFormat::Rgba8Unorm],
            bound_dsv_format: PixelFormat::D24UnormS8Uint,
        }
    );
    assert_eq!(
        events[1].variant_key,
        DrawVariantKey {
            primitive_topology: PrimitiveTopology::LineStrip,
            vertex_strides: vec![48],
            index_format: PixelFormat::R16Uint,
            bound_rtv_formats: vec![PixelFormat::Rgba8Unorm],
            bound_dsv_format: PixelFormat::D24UnormS8Uint,
        }
    );
    assert_eq!(events[2].pipeline_digest, events[1].pipeline_digest);
    assert_eq!(
        events[2].variant_key,
        DrawVariantKey {
            primitive_topology: PrimitiveTopology::LineStrip,
            vertex_strides: vec![48],
            index_format: PixelFormat::Unknown,
            bound_rtv_formats: vec![PixelFormat::Rgba8Unorm],
            bound_dsv_format: PixelFormat::D24UnormS8Uint,
        }
    );
    assert_eq!(events[3].stages, PipelineStageMask::COMPUTE);
    assert_eq!(events[3].variant_key, DrawVariantKey::default());
    assert_eq!(
        events[4].stages,
        PipelineStageMask::TASK | PipelineStageMask::MESH | PipelineStageMask::FRAGMENT
    );
    assert_eq!(
        events[4].variant_key.bound_rtv_formats,
        vec![PixelFormat::Rgba8Unorm]
    );
    assert_eq!(
        module
            .shader_touch_count(events[1].pipeline_digest, events[1].variant_key.clone())
            .ok(),
        Some(Some(2))
    );
}

fn create_bundle_indirect_sigs(
    module: &D3D12XModule,
    dev: CreatedComObject,
) -> (
    CreatedComObject,
    CreatedComObject,
    CreatedComObject,
    CreatedComObject,
) {
    let draw_idx =
        create_action_cmd_sig(module, dev, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, 20);
    let disp = create_action_cmd_sig(module, dev, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12);
    let mesh = create_action_cmd_sig(module, dev, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH, 12);
    let arg_buf = committed_resource(
        module,
        dev,
        D3D12_HEAP_TYPE_UPLOAD,
        &indirect_buffer_desc(256),
    );
    (draw_idx, disp, mesh, arg_buf)
}

#[test]
fn execute_bundle_inherits_and_carries_back_state_and_indirect_classifies_by_pso() {
    let fx = setup_telemetry_fixture();
    let pso_b_vs = make_dummy_dxbc(&[(b"SHEX", b"bundle_pso_b_vs")]);
    let pso_b_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&pso_b_vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out_slot = 0u64;
    let pso_b = create_com_obj(
        &fx.module,
        fx.dev,
        10,
        &[
            ptr_u64(&raw const pso_b_desc),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );

    let (queue, alloc) = create_queue_and_alloc(&fx.module, fx.dev, 0);
    let bundle_alloc = create_com_obj(&fx.module, fx.dev, 9, &[1, 0, ptr_u64(&raw mut out_slot)]);
    let bundle = create_cmdlist(&fx.module, fx.dev, 1, bundle_alloc, Some(fx.active_pso));
    record_override_bundle(&fx.module, bundle, pso_b);

    let cmd = create_cmdlist(&fx.module, fx.dev, 0, alloc, None);
    let (draw_idx_sig, disp_sig, mesh_sig, arg_buf) =
        create_bundle_indirect_sigs(&fx.module, fx.dev);
    let bundle_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, bundle.handle);
    let comp_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, fx.comp_pso.handle);
    let mesh_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, fx.mesh_pso.handle);
    let vb_caller = D3D12VertexBufferView {
        buffer_location: 0,
        size_in_bytes: 64,
        stride_in_bytes: 24,
    };
    let ib_caller = D3D12IndexBufferView {
        buffer_location: 0,
        size_in_bytes: 32,
        format: 42,
    };
    let draw_p = make_proxy(ComInterfaceId::D3D12CommandSignature, draw_idx_sig.handle);
    let disp_p = make_proxy(ComInterfaceId::D3D12CommandSignature, disp_sig.handle);
    let mesh_p = make_proxy(ComInterfaceId::D3D12CommandSignature, mesh_sig.handle);
    let buf_proxy = make_proxy(ComInterfaceId::D3D12Resource, arg_buf.handle);
    let buf_p = ptr_u64(&raw const buf_proxy);
    let (rtv_h, dsv_h) = (fx.rtv_h, fx.dsv_h);
    let calls: &[(u16, &[u64])] = &[
        (
            50,
            &[1, ptr_u64(&raw const rtv_h), 0, ptr_u64(&raw const dsv_h)],
        ),
        (20, &[4]),
        (48, &[0, 1, ptr_u64(&raw const vb_caller)]),
        (47, &[ptr_u64(&raw const ib_caller)]),
        (27, &[ptr_u64(&raw const bundle_proxy)]),
        (12, &[3, 1, 0, 0]),
        (14, &[1, 1, 1]),
        (83, &[1, 1, 1]),
        (61, &[ptr_u64(&raw const draw_p), 0, buf_p, 0, 0, 0]),
        (61, &[ptr_u64(&raw const draw_p), 2, buf_p, 0, 0, 0]),
        (25, &[ptr_u64(&raw const comp_proxy)]),
        (12, &[3, 1, 0, 0]),
        (61, &[ptr_u64(&raw const disp_p), 1, buf_p, 0, 0, 0]),
        (25, &[ptr_u64(&raw const mesh_proxy)]),
        (61, &[ptr_u64(&raw const mesh_p), 1, buf_p, 0, 0, 0]),
    ];
    for &(slot, args) in calls {
        invoke_ok(&fx.module, cmd, slot, args);
    }

    submit_one_list(&fx.module, queue, cmd);
    let events = fx.consumer.snapshot();
    assert_bundle_and_indirect_events(&fx.module, &events);

    for obj in [
        cmd,
        bundle,
        bundle_alloc,
        alloc,
        queue,
        arg_buf,
        mesh_sig,
        disp_sig,
        draw_idx_sig,
        pso_b,
        fx.dsv_heap,
        fx.rtv_heap,
        fx.mesh_pso,
        fx.comp_pso,
        fx.active_pso,
        fx.unused_pso,
        fx.rs,
        fx.dev,
    ] {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}
