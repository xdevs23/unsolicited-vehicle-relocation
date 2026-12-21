// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex, MutexGuard};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BufferHandle, DispatchIndirectOp, DrawIndexedIndirectOp, DrawIndirectOp,
    DrawMeshTasksIndirectOp, DrawMeshTasksOp, GraphicsBackendConsumer,
    PipelineResolverFactoryConsumer, RecordedGpuOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12CommandQueueDesc, D3D12CommandSignatureDesc, D3D12DescriptorHeapDesc,
    D3D12IndexBufferView, D3D12IndirectArgumentDescRaw,
};
use crate::device_queues::tests::{create_action_cmd_sig, indirect_buffer_desc};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::{
    D3D12ComputePipelineStateDescRaw, D3D12GraphicsPipelineStateDescRaw,
    D3D12PipelineStateStreamDescRaw,
};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc, push_stream_shader};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

pub(crate) struct IndirectScene {
    pub(crate) module: D3D12XModule,
    pub(crate) mock: Arc<Mutex<MockGpuState>>,
    pub(crate) dev: CreatedComObject,
    pub(crate) rtv0: u64,
    pub(crate) gfx_pso: CreatedComObject,
    pub(crate) comp_pso: CreatedComObject,
    pub(crate) mesh_pso: CreatedComObject,
    pub(crate) queue: CreatedComObject,
    pub(crate) cmd: CreatedComObject,
    pub(crate) arg_buf: CreatedComObject,
    pub(crate) count_buf: CreatedComObject,
    pub(crate) owned: Vec<CreatedComObject>,
}

pub(crate) fn lock_mock(mock: &Arc<Mutex<MockGpuState>>) -> MutexGuard<'_, MockGpuState> {
    match mock.lock() {
        Ok(guard) => guard,
        Err(err) => panic!("mock state poisoned: {err}"),
    }
}

fn create_mesh_pso(module: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let ms = make_dummy_dxbc(&[(b"SHEX", b"indirect_ms")]);
    let ps = make_dummy_dxbc(&[(b"SHEX", b"indirect_ps")]);
    let mut stream = Vec::new();
    push_stream_shader(&mut stream, 25, &ms);
    push_stream_shader(&mut stream, 2, &ps);
    let desc = D3D12PipelineStateStreamDescRaw {
        size_in_bytes: u64::try_from(stream.len()).unwrap_or(0),
        stream_ptr: ptr_u64(stream.as_ptr()),
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        47,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    )
}

fn create_cmd_sig(
    module: &D3D12XModule,
    dev: CreatedComObject,
    stride: u32,
    args: &[D3D12IndirectArgumentDescRaw],
) -> CreatedComObject {
    let desc = D3D12CommandSignatureDesc {
        byte_stride: stride,
        num_argument_descs: u32::try_from(args.len()).unwrap_or(0),
        argument_descs_ptr: ptr_u64(args.as_ptr()),
        node_mask: 1,
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        41,
        &[ptr_u64(&raw const desc), 0, 0, ptr_u64(&raw mut out)],
    )
}

pub(crate) fn exec_indirect(
    module: &D3D12XModule,
    cmd: CreatedComObject,
    sig: CreatedComObject,
    max_count: u32,
    arg_buf: CreatedComObject,
    arg_off: u64,
    count_buf: Option<(CreatedComObject, u64)>,
) {
    let sig_p = make_proxy(ComInterfaceId::D3D12CommandSignature, sig.handle);
    let arg_p = make_proxy(ComInterfaceId::D3D12Resource, arg_buf.handle);
    let cnt_proxy = count_buf.map(|(obj, _)| make_proxy(ComInterfaceId::D3D12Resource, obj.handle));
    let cnt_ptr = cnt_proxy.as_ref().map_or(0, |p| ptr_u64(p));
    let cnt_off = count_buf.map_or(0, |(_, off)| off);
    ok_slot(
        module,
        cmd,
        61,
        &[
            ptr_u64(&raw const sig_p),
            u64::from(max_count),
            ptr_u64(&raw const arg_p),
            arg_off,
            cnt_ptr,
            cnt_off,
        ],
    );
}

fn create_test_psos(
    module: &D3D12XModule,
    dev: CreatedComObject,
) -> (CreatedComObject, CreatedComObject, CreatedComObject) {
    let mut out = 0u64;
    let vs = make_dummy_dxbc(&[(b"SHEX", b"indirect_vs")]);
    let gfx_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let gfx_pso = create_com_obj(
        module,
        dev,
        10,
        &[ptr_u64(&raw const gfx_desc), 0, ptr_u64(&raw mut out)],
    );
    let cs = make_dummy_dxbc(&[(b"SHEX", b"indirect_cs")]);
    let comp_desc = D3D12ComputePipelineStateDescRaw {
        cs: bytecode_ref(&cs),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let comp_pso = create_com_obj(
        module,
        dev,
        11,
        &[ptr_u64(&raw const comp_desc), 0, ptr_u64(&raw mut out)],
    );
    (gfx_pso, comp_pso, create_mesh_pso(module, dev))
}

pub(crate) fn setup_scene() -> IndirectScene {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let rtv_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 2,
        flags: 0,
        node_mask: 1,
    };
    let mut out = 0u64;
    let rtv_heap = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const rtv_desc), 0, ptr_u64(&raw mut out)],
    );
    let rtv0 = module
        .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
        .return_value;
    let color_target = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(128, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let rt0_p = make_proxy(ComInterfaceId::D3D12Resource, color_target.handle);
    ok_slot(&module, dev, 20, &[ptr_u64(&raw const rt0_p), 0, rtv0]);

    let (gfx_pso, comp_pso, mesh_pso) = create_test_psos(&module, dev);
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_pso.handle);
    let cmd = create_com_obj(
        &module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const gfx_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let arg_buf = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_UPLOAD,
        &indirect_buffer_desc(512),
    );
    let count_buf = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_UPLOAD,
        &indirect_buffer_desc(64),
    );

    IndirectScene {
        module,
        mock,
        dev,
        rtv0,
        gfx_pso,
        comp_pso,
        mesh_pso,
        queue,
        cmd,
        arg_buf,
        count_buf,
        owned: vec![
            cmd,
            alloc,
            queue,
            arg_buf,
            count_buf,
            mesh_pso,
            comp_pso,
            gfx_pso,
            color_target,
            rtv_heap,
            dev,
        ],
    }
}

fn gpu_buffer_handle(module: &D3D12XModule, res_handle: u64) -> BufferHandle {
    let Ok(tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(buf) = tables.resources.get(&res_handle).and_then(|r| r.gpu_buffer) else {
        panic!("expected materialized GPU buffer for resource {res_handle}");
    };
    buf
}

fn close_and_execute(scene: &IndirectScene) -> Vec<RecordedGpuOp> {
    ok_slot(&scene.module, scene.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, scene.cmd.handle);
    let list = [ptr_u64(&raw const cmd_p)];
    ok_slot(&scene.module, scene.queue, 10, &[1, ptr_u64(list.as_ptr())]);
    let mut g = lock_mock(&scene.mock);
    std::mem::take(&mut g.submitted_ops)
}

pub(crate) fn release_scene(scene: IndirectScene) {
    for obj in scene.owned {
        scene.module.release_com(obj.iface_id, obj.handle);
    }
}

fn bind_render_target_and_ib(scene: &IndirectScene) {
    let rtv0 = scene.rtv0;
    ok_slot(
        &scene.module,
        scene.cmd,
        50,
        &[1, ptr_u64(&raw const rtv0), 0, 0],
    );
    ok_slot(&scene.module, scene.cmd, 20, &[4]);
    let ib = D3D12IndexBufferView {
        buffer_location: 0,
        size_in_bytes: 0,
        format: 42,
    };
    ok_slot(&scene.module, scene.cmd, 47, &[ptr_u64(&raw const ib)]);
}

#[test]
fn execute_indirect_draw_draw_indexed_and_mesh_emit_typed_gpu_ops_and_batch_pass() {
    let mut scene = setup_scene();
    let draw_sig = create_action_cmd_sig(
        &scene.module,
        scene.dev,
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        16,
    );
    let draw_idx_sig = create_action_cmd_sig(
        &scene.module,
        scene.dev,
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
        20,
    );
    let mesh_sig = create_action_cmd_sig(
        &scene.module,
        scene.dev,
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
        12,
    );
    scene.owned.extend([draw_sig, draw_idx_sig, mesh_sig]);

    bind_render_target_and_ib(&scene);
    exec_indirect(
        &scene.module,
        scene.cmd,
        draw_sig,
        3,
        scene.arg_buf,
        16,
        None,
    );
    exec_indirect(
        &scene.module,
        scene.cmd,
        draw_idx_sig,
        5,
        scene.arg_buf,
        64,
        Some((scene.count_buf, 8)),
    );
    let mesh_pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, scene.mesh_pso.handle);
    ok_slot(
        &scene.module,
        scene.cmd,
        25,
        &[ptr_u64(&raw const mesh_pso_p)],
    );
    ok_slot(&scene.module, scene.cmd, 83, &[4, 2, 1]);
    exec_indirect(
        &scene.module,
        scene.cmd,
        mesh_sig,
        2,
        scene.arg_buf,
        128,
        Some((scene.count_buf, 16)),
    );

    let ops = close_and_execute(&scene);
    let arg_gpu = gpu_buffer_handle(&scene.module, scene.arg_buf.handle);
    let cnt_gpu = gpu_buffer_handle(&scene.module, scene.count_buf.handle);

    let begin_count = ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::BeginRendering(_)))
        .count();
    assert_eq!(begin_count, 1);
    assert!(ops.contains(&RecordedGpuOp::DrawIndirect(DrawIndirectOp {
        buffer: arg_gpu,
        offset: 16,
        draw_count: 3,
        stride: 16,
        count_buffer: None,
    })));
    assert!(
        ops.contains(&RecordedGpuOp::DrawIndexedIndirect(DrawIndexedIndirectOp {
            buffer: arg_gpu,
            offset: 64,
            draw_count: 5,
            stride: 20,
            count_buffer: Some((cnt_gpu, 8)),
        }))
    );
    assert!(ops.contains(&RecordedGpuOp::DrawMeshTasks(DrawMeshTasksOp {
        group_x: 4,
        group_y: 2,
        group_z: 1,
    })));
    assert!(ops.contains(&RecordedGpuOp::DrawMeshTasksIndirect(
        DrawMeshTasksIndirectOp {
            buffer: arg_gpu,
            offset: 128,
            draw_count: 2,
            stride: 12,
            count_buffer: Some((cnt_gpu, 16)),
        }
    )));
    release_scene(scene);
}

#[test]
fn execute_indirect_dispatch_handles_stepping_count_buffer_and_prefix_diagnostics() {
    let mut scene = setup_scene();
    let disp_sig = create_action_cmd_sig(
        &scene.module,
        scene.dev,
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        16,
    );
    let prefix_args = [
        D3D12IndirectArgumentDescRaw {
            arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            data: [0, 0, 1],
        },
        D3D12IndirectArgumentDescRaw {
            arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            data: [0; 3],
        },
    ];
    let prefix_sig = create_cmd_sig(&scene.module, scene.dev, 20, &prefix_args);
    scene.owned.extend([disp_sig, prefix_sig]);

    let rtv0 = scene.rtv0;
    ok_slot(
        &scene.module,
        scene.cmd,
        50,
        &[1, ptr_u64(&raw const rtv0), 0, 0],
    );
    exec_indirect(
        &scene.module,
        scene.cmd,
        prefix_sig,
        2,
        scene.arg_buf,
        0,
        None,
    );

    let comp_p = make_proxy(ComInterfaceId::D3D12PipelineState, scene.comp_pso.handle);
    ok_slot(&scene.module, scene.cmd, 25, &[ptr_u64(&raw const comp_p)]);
    exec_indirect(
        &scene.module,
        scene.cmd,
        disp_sig,
        3,
        scene.arg_buf,
        32,
        None,
    );
    exec_indirect(
        &scene.module,
        scene.cmd,
        disp_sig,
        1,
        scene.arg_buf,
        96,
        Some((scene.count_buf, 0)),
    );
    exec_indirect(
        &scene.module,
        scene.cmd,
        disp_sig,
        4,
        scene.arg_buf,
        128,
        Some((scene.count_buf, 4)),
    );

    let ops = close_and_execute(&scene);
    let arg_gpu = gpu_buffer_handle(&scene.module, scene.arg_buf.handle);
    let dispatches: Vec<DispatchIndirectOp> = ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::DispatchIndirect(d) => Some(*d),
            _ => None,
        })
        .collect();
    let expected: Vec<DispatchIndirectOp> = [32, 48, 64, 96]
        .into_iter()
        .map(|offset| DispatchIndirectOp {
            buffer: arg_gpu,
            offset,
        })
        .collect();
    assert_eq!(dispatches, expected);
    assert!(
        !ops.iter()
            .any(|op| matches!(op, RecordedGpuOp::DrawIndirect(_)))
    );
    let Ok(tables) = scene.module.inner.lock_tables() else {
        panic!("tables poisoned");
    };
    let Some(dev) = tables.devices.get(&scene.dev.handle) else {
        panic!("missing device");
    };
    assert!(
        dev.indirect_diagnostics
            .prefix_signatures
            .contains(&prefix_sig.handle)
    );
    assert!(dev.indirect_diagnostics.dispatch_count_buffer);
    drop(tables);
    release_scene(scene);
}
