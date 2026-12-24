// SPDX-License-Identifier: MIT

#[path = "tests_resource_heap_sync_fixture.rs"]
mod fixture;
#[path = "tests_resource_heap_hardening.rs"]
mod hardening;
#[path = "tests_resource_heap_sync_uma.rs"]
mod uma;

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BindDescriptorsOp, BufferFormatLayout, BufferNumericFormat, GraphicsBackend,
    GraphicsBackendConsumer, PipelineResolverFactoryConsumer, RecordedGpuOp, ResourceHeapSlot,
    ResourceHeapUpdate,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

pub(crate) use self::fixture::{
    DualResourceHeapResolverFactory, HEAP_MARKER, HEAP_SAMPLED_MARKER, HEAP_STORAGE_MARKER,
    TABLE_DUAL_IMAGE_MARKER, TABLE_LOAD_ONLY_MARKER, TABLE_STORAGE_MARKER, bind_heap_on_cmd,
    create_comp_pso, create_live_resource_heap, new_guest_buf, ok_live, submit_list_live,
    write_cbv_live, write_tex_srv_live, write_tex_uav_live,
};
use self::fixture::{
    PLAIN_MARKER, buf_resource_desc, create_cmd_sig, create_gfx_pso, create_mesh_pso,
    encode_gfx10_vsharp, write_buf_srv_live,
};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_buffer_element::{raw_element, typed_element};

pub(crate) fn setup_module() -> (D3D12XModule, MockGpuHandle, CreatedComObject) {
    setup_module_with_backend(|backend| backend)
}

pub(crate) fn setup_module_with_backend(
    wrap: impl FnOnce(Arc<dyn GraphicsBackend>) -> Arc<dyn GraphicsBackend>,
) -> (D3D12XModule, MockGpuHandle, CreatedComObject) {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(wrap(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    })));
    module.attach_pipeline_resolver_factory(Arc::new(DualResourceHeapResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    (module, mock, dev)
}

pub(crate) fn create_queue_alloc_cmd(
    module: &D3D12XModule,
    dev: CreatedComObject,
    pso: CreatedComObject,
) -> (CreatedComObject, CreatedComObject, CreatedComObject) {
    let mut out = 0u64;
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let cmd = create_com_obj(
        module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const pso_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    (queue, alloc, cmd)
}

fn create_rtv(
    module: &D3D12XModule,
    dev: CreatedComObject,
) -> (CreatedComObject, CreatedComObject, u64) {
    let rt = committed_resource(
        module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(16, 16, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 1,
        flags: 0,
        node_mask: 1,
    };
    let mut out = 0u64;
    let rtv_heap = create_com_obj(
        module,
        dev,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    );
    let rtv_cpu = module
        .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
        .return_value;
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(module, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_cpu]);
    (rt, rtv_heap, rtv_cpu)
}

fn collect_bind_ops(ops: &[RecordedGpuOp]) -> Vec<&BindDescriptorsOp> {
    ops.iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b),
            _ => None,
        })
        .collect()
}

fn assert_initial_slot_kinds(updates: &[ResourceHeapUpdate]) {
    let indices: Vec<u32> = updates.iter().map(|u| u.index).collect();
    assert_eq!(indices, vec![0, 1, 2, 3, 4, 130]);
    assert!(matches!(
        updates[0].slot,
        ResourceHeapSlot::Buffer {
            offset: 32,
            range: 64,
            element,
            ..
        } if element == raw_element(16)
    ));
    assert!(matches!(
        updates[1].slot,
        ResourceHeapSlot::Buffer {
            range: 256,
            element,
            ..
        } if element == raw_element(0)
    ));
    assert!(matches!(
        updates[2].slot,
        ResourceHeapSlot::SampledImage { .. }
    ));
    assert!(matches!(
        updates[3].slot,
        ResourceHeapSlot::SampledAndStorageImage { .. }
    ));
    assert!(matches!(
        updates[4].slot,
        ResourceHeapSlot::StorageImage { .. }
    ));
    assert!(matches!(
        updates[5].slot,
        ResourceHeapSlot::Buffer {
            offset: 0,
            range: 256,
            element,
            ..
        } if element == typed_element(32, BufferFormatLayout::R8, BufferNumericFormat::Unorm)
    ));
}

fn assert_incremental_diff(diff: &[ResourceHeapUpdate]) {
    assert_eq!(diff.len(), 2);
    assert_eq!(diff[0].index, 0);
    assert!(matches!(
        diff[0].slot,
        ResourceHeapSlot::Buffer {
            offset: 0,
            range: 256,
            element,
            ..
        } if element == raw_element(32)
    ));
    assert_eq!(
        diff[1],
        ResourceHeapUpdate {
            index: 2,
            slot: ResourceHeapSlot::Empty,
        }
    );
}

#[test]
fn syncs_all_slot_kinds_and_diffs_incrementally_across_pages() {
    let (module, mock, dev) = setup_module();
    let heap_mem = new_guest_buf(160 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 160, &heap_mem);

    let buf_a = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &buf_resource_desc(256, 0),
    );
    let buf_b = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &buf_resource_desc(512, 0),
    );
    let raw_uma = new_guest_buf(256);
    assert!(raw_uma.write_at(0, &[0x5Au8; 64]));
    let tex_srv = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(8, 8, 28, 0),
    );
    let tex_uav_both = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(8, 8, 28, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    );
    let tex_uav_only = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(
            8,
            8,
            28,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
        ),
    );

    write_buf_srv_live(&module, dev, buf_a, 2, 4, 16, heap_cpu);
    write_cbv_live(&module, dev, raw_uma.addr(), 256, heap_cpu + 32);
    write_tex_srv_live(&module, dev, tex_srv, heap_cpu + 2 * 32);
    write_tex_uav_live(&module, dev, tex_uav_both, heap_cpu + 3 * 32);
    write_tex_uav_live(&module, dev, tex_uav_only, heap_cpu + 4 * 32);
    let buf_b_va = module
        .invoke_com(buf_b.iface_id, buf_b.handle, 11, &[])
        .return_value;
    let raw_vsharp = encode_gfx10_vsharp(buf_b_va, 32, 8);
    assert!(heap_mem.write_at(130 * 32, &raw_vsharp));

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);
    submit_list_live(&module, queue, cmd);

    let snap = mock.snapshot();
    assert_eq!(snap.created_resource_heaps.len(), 1);
    let (heap_set, count) = snap.created_resource_heaps[0];
    assert_eq!(count, 160);
    assert_eq!(snap.resource_heap_updates.len(), 1);
    assert_eq!(snap.resource_heap_updates[0].0, heap_set);
    assert_initial_slot_kinds(&snap.resource_heap_updates[0].1);

    mock.set_completed_point(1);
    submit_list_live(&module, queue, cmd);
    assert_eq!(mock.snapshot().resource_heap_updates.len(), 1);

    mock.set_completed_point(2);
    write_buf_srv_live(&module, dev, buf_b, 0, 8, 32, heap_cpu);
    assert!(heap_mem.write_at(2 * 32, &[0u8; 32]));
    submit_list_live(&module, queue, cmd);

    let snap2 = mock.snapshot();
    assert_eq!(snap2.resource_heap_updates.len(), 2);
    assert_incremental_diff(&snap2.resource_heap_updates[1].1);

    for obj in [
        cmd,
        alloc,
        queue,
        pso,
        res_heap,
        buf_a,
        buf_b,
        tex_srv,
        tex_uav_both,
        tex_uav_only,
        dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

fn create_draw_bundle(
    module: &D3D12XModule,
    dev: CreatedComObject,
    pso: CreatedComObject,
) -> (CreatedComObject, CreatedComObject) {
    let mut out = 0u64;
    let b_alloc = create_com_obj(
        module,
        dev,
        9,
        &[
            u64::from(D3D12_COMMAND_LIST_TYPE_BUNDLE),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let b_alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, b_alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let bundle = create_com_obj(
        module,
        dev,
        12,
        &[
            0,
            u64::from(D3D12_COMMAND_LIST_TYPE_BUNDLE),
            ptr_u64(&raw const b_alloc_p),
            ptr_u64(&raw const pso_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    ok_slot(module, bundle, 12, &[3, 1, 0, 0]);
    ok_slot(module, bundle, 9, &[]);
    (b_alloc, bundle)
}

#[test]
fn binds_resource_heap_on_graphics_compute_mesh_indirect_and_bundles_only_when_pipeline_uses_it() {
    let (module, mock, dev) = setup_module();
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, _, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);
    let (rt, rtv_heap, rtv_cpu) = create_rtv(&module, dev);

    let gfx_heap_pso = create_gfx_pso(&module, dev, HEAP_MARKER);
    let gfx_plain_pso = create_gfx_pso(&module, dev, PLAIN_MARKER);
    let comp_heap_pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let comp_plain_pso = create_comp_pso(&module, dev, PLAIN_MARKER);
    let mesh_heap_pso = create_mesh_pso(&module, dev, HEAP_MARKER);

    let draw_sig = create_cmd_sig(&module, dev, 16, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW);
    let disp_sig = create_cmd_sig(&module, dev, 12, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH);
    let arg_buf = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &buf_resource_desc(256, 0),
    );

    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, gfx_heap_pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 50, &[1, ptr_u64(&raw const rtv_cpu), 1, 0]);
    ok_slot(&module, cmd, 20, &[4]);
    ok_slot(&module, cmd, 12, &[3, 1, 0, 0]);

    let (b_alloc, bundle) = create_draw_bundle(&module, dev, gfx_heap_pso);
    let bundle_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, bundle.handle);
    ok_slot(&module, cmd, 27, &[ptr_u64(&raw const bundle_p)]);

    let draw_sig_p = make_proxy(ComInterfaceId::D3D12CommandSignature, draw_sig.handle);
    let arg_p = make_proxy(ComInterfaceId::D3D12Resource, arg_buf.handle);
    ok_slot(
        &module,
        cmd,
        61,
        &[
            ptr_u64(&raw const draw_sig_p),
            1,
            ptr_u64(&raw const arg_p),
            0,
            0,
            0,
        ],
    );

    let mesh_p = make_proxy(ComInterfaceId::D3D12PipelineState, mesh_heap_pso.handle);
    ok_slot(&module, cmd, 25, &[ptr_u64(&raw const mesh_p)]);
    ok_slot(&module, cmd, 129, &[1, 1, 1]);

    let comp_p = make_proxy(ComInterfaceId::D3D12PipelineState, comp_heap_pso.handle);
    ok_slot(&module, cmd, 25, &[ptr_u64(&raw const comp_p)]);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);

    let disp_sig_p = make_proxy(ComInterfaceId::D3D12CommandSignature, disp_sig.handle);
    ok_slot(
        &module,
        cmd,
        61,
        &[
            ptr_u64(&raw const disp_sig_p),
            1,
            ptr_u64(&raw const arg_p),
            0,
            0,
            0,
        ],
    );

    let gfx_plain_p = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_plain_pso.handle);
    ok_slot(&module, cmd, 25, &[ptr_u64(&raw const gfx_plain_p)]);
    ok_slot(&module, cmd, 12, &[3, 1, 0, 0]);

    let comp_plain_p = make_proxy(ComInterfaceId::D3D12PipelineState, comp_plain_pso.handle);
    ok_slot(&module, cmd, 25, &[ptr_u64(&raw const comp_plain_p)]);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);

    ok_slot(&module, cmd, 9, &[]);
    submit_list_live(&module, queue, cmd);

    let snap = mock.snapshot();
    assert_eq!(snap.created_resource_heaps.len(), 1);
    let heap_set = snap.created_resource_heaps[0].0;
    let binds = collect_bind_ops(&snap.submitted_ops);
    assert_eq!(binds.len(), 8);
    for bind in &binds[..6] {
        assert_eq!(bind.resource_heap, Some(heap_set));
    }
    assert_eq!(binds[6].resource_heap, None);
    assert_eq!(binds[7].resource_heap, None);

    for obj in [
        bundle,
        b_alloc,
        cmd,
        alloc,
        queue,
        draw_sig,
        disp_sig,
        arg_buf,
        gfx_heap_pso,
        gfx_plain_pso,
        comp_heap_pso,
        comp_plain_pso,
        mesh_heap_pso,
        rtv_heap,
        rt,
        res_heap,
        dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
