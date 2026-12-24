// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{BufferHandle, DrawIndirectOp, DrawOp, RecordedGpuOp};
use uvr_runtime_core::CreatedComObject;

use crate::abi::{
    D3D12_HEAP_TYPE_UPLOAD, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, D3D12CommandSignatureDesc, D3D12IndirectArgumentDescRaw,
};
use crate::buffer_stride_table::BufferStrideBatch;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::device_queues::tests::{create_action_cmd_sig, indirect_buffer_desc};
use crate::pso_abi::{D3D12ComputePipelineStateDescRaw, D3D12GraphicsPipelineStateDescRaw};
use crate::queue_ops::{TranslateOpsCtx, translate_recorded_ops};
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};

fn create_diag_psos_and_cmd(dt: &mut DirectTables, dev: CreatedComObject) -> [CreatedComObject; 4] {
    let mut out = 0u64;
    let vs = make_dummy_dxbc(&[(b"SHEX", b"indirect_diag_vs")]);
    let gfx_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let gfx_pso = dt.create_com_obj(
        dev,
        10,
        &[ptr_u64(&raw const gfx_desc), 0, ptr_u64(&raw mut out)],
    );
    let cs = make_dummy_dxbc(&[(b"SHEX", b"indirect_diag_cs")]);
    let comp_desc = D3D12ComputePipelineStateDescRaw {
        cs: bytecode_ref(&cs),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let comp_pso = dt.create_com_obj(
        dev,
        11,
        &[ptr_u64(&raw const comp_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = dt.create_com_obj(dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_pso.handle);
    let cmd = dt.create_com_obj(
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
    [gfx_pso, comp_pso, alloc, cmd]
}

fn create_diag_sig(
    dt: &mut DirectTables,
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
    dt.create_com_obj(
        dev,
        41,
        &[ptr_u64(&raw const desc), 0, 0, ptr_u64(&raw mut out)],
    )
}

pub(super) fn assert_direct_indirect_diagnostics(prefix_args: &[D3D12IndirectArgumentDescRaw; 2]) {
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::new(),
    };
    let mut dt = DirectTables::new();
    let dev = dt.create_device(Some(&backend), None);
    let [gfx_pso, comp_pso, alloc, cmd] = create_diag_psos_and_cmd(&mut dt, dev);
    let arg_buf = dt.committed_resource(dev, D3D12_HEAP_TYPE_UPLOAD, &indirect_buffer_desc(512));
    let count_buf = dt.committed_resource(dev, D3D12_HEAP_TYPE_UPLOAD, &indirect_buffer_desc(64));
    for (idx, h) in [arg_buf.handle, count_buf.handle].into_iter().enumerate() {
        if let Some(res) = dt.tables.resources.get_mut(&h) {
            let id = NonZeroU64::MIN.saturating_add(u64::try_from(idx).unwrap_or(0));
            res.gpu_buffer = Some(BufferHandle::new(id));
        }
    }
    let disp_arg = [D3D12IndirectArgumentDescRaw {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        data: [0; 3],
    }];
    let disp_sig = create_diag_sig(&mut dt, dev, 16, &disp_arg);
    let prefix_sig = create_diag_sig(&mut dt, dev, 20, prefix_args);
    let (arg_p, cnt_p) = (
        make_proxy(ComInterfaceId::D3D12Resource, arg_buf.handle),
        make_proxy(ComInterfaceId::D3D12Resource, count_buf.handle),
    );
    let pref_p = make_proxy(ComInterfaceId::D3D12CommandSignature, prefix_sig.handle);
    let disp_p = make_proxy(ComInterfaceId::D3D12CommandSignature, disp_sig.handle);
    let comp_p = make_proxy(ComInterfaceId::D3D12PipelineState, comp_pso.handle);
    dt.ok_slot(
        cmd,
        61,
        &[
            ptr_u64(&raw const pref_p),
            2,
            ptr_u64(&raw const arg_p),
            0,
            0,
            0,
        ],
    );
    dt.ok_slot(cmd, 25, &[ptr_u64(&raw const comp_p)]);
    dt.ok_slot(
        cmd,
        61,
        &[
            ptr_u64(&raw const disp_p),
            4,
            ptr_u64(&raw const arg_p),
            128,
            ptr_u64(&raw const cnt_p),
            4,
        ],
    );
    let recorded = dt
        .tables
        .command_lists
        .get(&cmd.handle)
        .map(|c| c.recorded_ops.clone())
        .unwrap_or_default();
    let mut cache = DescriptorTableCache::new(&dt.tables, dev.handle);
    let mut stride_batch = BufferStrideBatch::new(4);
    let pending_async = crate::pso_resolve::PendingAsyncPipelines::new();
    let services = crate::state_services::D3D12XServices::new();
    let translated = translate_recorded_ops(
        &mut dt.tables,
        TranslateOpsCtx {
            pooled_raw_uma: &crate::raw_uma_bindings::PooledRawUmaBindings::default(),
            dev_handle: dev.handle,
            services: &services,
            page_store: None,
            uma_staging: None,
            query_staging: None,
            global_va_table: None,
            uploaded_images: &[],
            live_guest_mem: false,
            pending_async: &pending_async,
        },
        &recorded,
        &mut cache,
        &mut stride_batch,
    );
    assert_eq!(translated.ops, Vec::new());
    let Some(dev_state) = dt.tables.devices.get(&dev.handle) else {
        panic!("missing device");
    };
    assert!(
        dev_state
            .indirect_diagnostics
            .prefix_signatures
            .contains(&prefix_sig.handle)
    );
    assert!(dev_state.indirect_diagnostics.dispatch_count_buffer);
    for obj in [
        prefix_sig, disp_sig, count_buf, arg_buf, cmd, alloc, comp_pso, gfx_pso, dev,
    ] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn rectlist_indirect_and_vbless_direct_draws_emit_with_geometry_shader() {
    let mut scene = super::setup_scene();
    let draw_sig = create_action_cmd_sig(
        &scene.module,
        scene.dev,
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        16,
    );
    scene.owned.push(draw_sig);

    let rtv0 = scene.rtv0;
    ok_slot(
        &scene.module,
        scene.cmd,
        50,
        &[1, ptr_u64(&raw const rtv0), 0, 0],
    );
    ok_slot(&scene.module, scene.cmd, 20, &[17]);
    ok_slot(&scene.module, scene.cmd, 12, &[3, 1, 0, 0]);
    super::exec_indirect(
        &scene.module,
        scene.cmd,
        draw_sig,
        2,
        scene.arg_buf,
        32,
        None,
    );

    ok_slot(&scene.module, scene.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, scene.cmd.handle);
    let list = [ptr_u64(&raw const cmd_p)];
    ok_slot(&scene.module, scene.queue, 10, &[1, ptr_u64(list.as_ptr())]);
    let ops = scene.mock.take_submitted_ops();
    let Ok((_, Some(arg_gpu))) = scene
        .module
        .inner
        .tables
        .get_resource_buffer(scene.arg_buf.handle)
    else {
        panic!("expected materialized GPU buffer for indirect arg buffer");
    };

    assert!(ops.contains(&RecordedGpuOp::Draw(DrawOp {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    })));
    assert!(ops.contains(&RecordedGpuOp::DrawIndirect(DrawIndirectOp {
        buffer: arg_gpu,
        offset: 32,
        draw_count: 2,
        stride: 16,
        count_buffer: None,
    })));
    super::release_scene(scene);
}
