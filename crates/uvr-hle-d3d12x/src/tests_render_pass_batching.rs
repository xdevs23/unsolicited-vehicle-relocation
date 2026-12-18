// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex, MutexGuard};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{GraphicsBackendConsumer, PipelineResolverFactoryConsumer, RecordedGpuOp};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12CommandQueueDesc, D3D12DescriptorHeapDesc, D3D12ResourceBarrierRaw, D3D12ResourceDesc,
    DxgiSampleDesc, descriptor_increment_size,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::{D3D12ComputePipelineStateDescRaw, D3D12GraphicsPipelineStateDescRaw};
use crate::srv_decode::{D3D12_SRV_DIMENSION_TEXTURE2D, D3D12ShaderResourceViewDescRaw};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct BatchScene {
    module: D3D12XModule,
    mock: Arc<Mutex<MockGpuState>>,
    rtv0: u64,
    rtv1: u64,
    dsv0: u64,
    srv_ext_gpu: u64,
    srv_rt0_gpu: u64,
    buf_src: CreatedComObject,
    buf_dst: CreatedComObject,
    gfx_pso: CreatedComObject,
    comp_pso: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

fn lock_mock(mock: &Arc<Mutex<MockGpuState>>) -> MutexGuard<'_, MockGpuState> {
    match mock.lock() {
        Ok(guard) => guard,
        Err(err) => panic!("mock state poisoned: {err}"),
    }
}

fn create_heap(
    module: &D3D12XModule,
    dev: CreatedComObject,
    heap_type: u32,
    num_descriptors: u32,
    flags: u32,
) -> (CreatedComObject, u64, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type,
        num_descriptors,
        flags,
        node_mask: 1,
    };
    let mut out = 0u64;
    let obj = create_com_obj(
        module,
        dev,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    );
    let cpu = module
        .invoke_com(obj.iface_id, obj.handle, 9, &[])
        .return_value;
    let gpu = module
        .invoke_com(obj.iface_id, obj.handle, 10, &[])
        .return_value;
    (obj, cpu, gpu)
}

fn create_tex_srv(
    module: &D3D12XModule,
    dev: CreatedComObject,
    res: CreatedComObject,
    cpu_handle: u64,
) {
    let proxy = make_proxy(ComInterfaceId::D3D12Resource, res.handle);
    let srv_desc = D3D12ShaderResourceViewDescRaw {
        format: 28,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        payload_u64: 1u64 << 32,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    ok_slot(
        module,
        dev,
        18,
        &[
            ptr_u64(&raw const proxy),
            ptr_u64(&raw const srv_desc),
            cpu_handle,
        ],
    );
}

fn create_batch_execution_objects(
    module: &D3D12XModule,
    dev: CreatedComObject,
) -> (
    CreatedComObject,
    CreatedComObject,
    CreatedComObject,
    CreatedComObject,
    CreatedComObject,
) {
    let mut out = 0u64;
    let vs = make_dummy_dxbc(&[(b"SHEX", b"batch_vs")]);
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
    let cs = make_dummy_dxbc(&[(b"SHEX", b"batch_cs")]);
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
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_pso.handle);
    let cmd = create_com_obj(
        module,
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
    (gfx_pso, comp_pso, queue, alloc, cmd)
}

fn setup_batch_scene() -> BatchScene {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let rt_desc = tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let target_a = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &rt_desc);
    let target_b = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &rt_desc);
    let ext_tex = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 28, 0),
    );
    let ds = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 40, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL),
    );
    let buf_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    };
    let buf_src = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc);
    let buf_dst = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc);

    let (rtv_heap, rtv0, _) = create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, 0);
    let rtv1 = rtv0 + u64::from(descriptor_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_RTV));
    let (dsv_heap, dsv0, _) = create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, 0);
    let (srv_heap, srv_host_base, srv_shader_base) = create_heap(
        &module,
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let srv_inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let srv_target_host = srv_host_base + 2 * srv_inc;
    let srv_target_shader = srv_shader_base + 2 * srv_inc;

    let primary_rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, target_a.handle);
    let secondary_rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, target_b.handle);
    let ds_proxy = make_proxy(ComInterfaceId::D3D12Resource, ds.handle);
    ok_slot(
        &module,
        dev,
        20,
        &[ptr_u64(&raw const primary_rt_proxy), 0, rtv0],
    );
    ok_slot(
        &module,
        dev,
        20,
        &[ptr_u64(&raw const secondary_rt_proxy), 0, rtv1],
    );
    ok_slot(&module, dev, 21, &[ptr_u64(&raw const ds_proxy), 0, dsv0]);
    create_tex_srv(&module, dev, ext_tex, srv_host_base);
    create_tex_srv(&module, dev, target_a, srv_target_host);

    let (gfx_pso, comp_pso, queue, alloc, cmd) = create_batch_execution_objects(&module, dev);
    let owned = vec![
        cmd, alloc, queue, comp_pso, gfx_pso, srv_heap, dsv_heap, rtv_heap, buf_dst, buf_src, ds,
        ext_tex, target_b, target_a, dev,
    ];
    BatchScene {
        module,
        mock,
        rtv0,
        rtv1,
        dsv0,
        srv_ext_gpu: srv_shader_base,
        srv_rt0_gpu: srv_target_shader,
        buf_src,
        buf_dst,
        gfx_pso,
        comp_pso,
        queue,
        alloc,
        cmd,
        owned,
    }
}

fn bind_rt_ds(s: &BatchScene, rtv: u64, dsv: Option<u64>) {
    let dsv_val = dsv.unwrap_or(0);
    let dsv_ptr = if dsv.is_some() {
        ptr_u64(&raw const dsv_val)
    } else {
        0
    };
    ok_slot(
        &s.module,
        s.cmd,
        50,
        &[1, ptr_u64(&raw const rtv), 1, dsv_ptr],
    );
    ok_slot(&s.module, s.cmd, 20, &[4]);
}

fn close_execute_and_take_ops(s: &BatchScene) -> Vec<RecordedGpuOp> {
    ok_slot(&s.module, s.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, s.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&s.module, s.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let mut guard = lock_mock(&s.mock);
    std::mem::take(&mut guard.submitted_ops)
}

fn reset_for_gfx(s: &BatchScene) {
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, s.alloc.handle);
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, s.gfx_pso.handle);
    ok_slot(
        &s.module,
        s.cmd,
        10,
        &[ptr_u64(&raw const alloc_p), ptr_u64(&raw const gfx_p)],
    );
}

fn count_pass_and_draw_ops(ops: &[RecordedGpuOp]) -> (usize, usize, usize) {
    let begins = ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::BeginRendering(_)))
        .count();
    let ends = ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::EndRendering))
        .count();
    let draws = ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::Draw(_) | RecordedGpuOp::DrawIndexed(_)))
        .count();
    (begins, ends, draws)
}

fn assert_op_outside_render_pass(ops: &[RecordedGpuOp], pred: impl Fn(&RecordedGpuOp) -> bool) {
    let mut in_pass = false;
    let mut matched = false;
    for op in ops {
        match op {
            RecordedGpuOp::BeginRendering(_) => {
                assert!(!in_pass, "nested BeginRendering");
                in_pass = true;
            }
            RecordedGpuOp::EndRendering => {
                assert!(in_pass, "unmatched EndRendering");
                in_pass = false;
            }
            other if pred(other) => {
                assert!(!in_pass, "intervening op emitted inside render pass");
                matched = true;
            }
            _ => {}
        }
    }
    assert!(!in_pass, "unclosed render pass");
    assert!(matched, "expected intervening op in submitted ops");
}

#[test]
fn consecutive_draws_with_same_targets_batch_into_single_render_pass() {
    let s = setup_batch_scene();
    bind_rt_ds(&s, s.rtv0, Some(s.dsv0));
    ok_slot(&s.module, s.cmd, 36, &[0, s.srv_ext_gpu]);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&s.module, s.cmd, 13, &[6, 1, 0, 0, 0]);
    let ops = close_execute_and_take_ops(&s);

    assert_eq!(count_pass_and_draw_ops(&ops), (1, 1, 2));
    assert!(matches!(
        ops.first(),
        Some(RecordedGpuOp::BeginRendering(_))
    ));
    assert!(matches!(ops.last(), Some(RecordedGpuOp::EndRendering)));

    for obj in s.owned {
        s.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn barrier_dispatch_clear_copy_and_target_change_split_render_passes() {
    let s = setup_batch_scene();

    bind_rt_ds(&s, s.rtv0, Some(s.dsv0));
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    let barrier_res = make_proxy(ComInterfaceId::D3D12Resource, s.buf_dst.handle);
    let trans_barrier = D3D12ResourceBarrierRaw {
        barrier_type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        flags: 0,
        payload: [ptr_u64(&raw const barrier_res), 0x400u64 << 32, 0x80],
    };
    ok_slot(
        &s.module,
        s.cmd,
        26,
        &[1, ptr_u64(&raw const trans_barrier)],
    );
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    let barrier_ops = close_execute_and_take_ops(&s);
    assert_eq!(count_pass_and_draw_ops(&barrier_ops), (2, 2, 2));
    assert_op_outside_render_pass(&barrier_ops, |op| {
        matches!(op, RecordedGpuOp::MemoryBarrier(_))
    });

    reset_for_gfx(&s);
    bind_rt_ds(&s, s.rtv0, Some(s.dsv0));
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    let comp_p = make_proxy(ComInterfaceId::D3D12PipelineState, s.comp_pso.handle);
    ok_slot(&s.module, s.cmd, 25, &[ptr_u64(&raw const comp_p)]);
    ok_slot(&s.module, s.cmd, 14, &[1, 1, 1]);
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, s.gfx_pso.handle);
    ok_slot(&s.module, s.cmd, 25, &[ptr_u64(&raw const gfx_p)]);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    let dispatch_ops = close_execute_and_take_ops(&s);
    assert_eq!(count_pass_and_draw_ops(&dispatch_ops), (2, 2, 2));
    assert_op_outside_render_pass(&dispatch_ops, |op| matches!(op, RecordedGpuOp::Dispatch(_)));

    reset_for_gfx(&s);
    bind_rt_ds(&s, s.rtv0, Some(s.dsv0));
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    let clear_rgba = [0.0f32, 0.0, 0.0, 1.0];
    ok_slot(
        &s.module,
        s.cmd,
        52,
        &[s.rtv0, ptr_u64(clear_rgba.as_ptr()), 0, 0],
    );
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    let clear_ops = close_execute_and_take_ops(&s);
    assert_eq!(count_pass_and_draw_ops(&clear_ops), (2, 2, 2));
    assert_op_outside_render_pass(&clear_ops, |op| {
        matches!(op, RecordedGpuOp::ClearColorImage(_))
    });

    reset_for_gfx(&s);
    bind_rt_ds(&s, s.rtv0, Some(s.dsv0));
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, s.buf_dst.handle);
    let src_p = make_proxy(ComInterfaceId::D3D12Resource, s.buf_src.handle);
    ok_slot(
        &s.module,
        s.cmd,
        15,
        &[
            ptr_u64(&raw const dst_p),
            0,
            ptr_u64(&raw const src_p),
            0,
            64,
        ],
    );
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    let copy_ops = close_execute_and_take_ops(&s);
    assert_eq!(count_pass_and_draw_ops(&copy_ops), (2, 2, 2));
    assert_op_outside_render_pass(&copy_ops, |op| matches!(op, RecordedGpuOp::CopyBuffer(_)));

    reset_for_gfx(&s);
    bind_rt_ds(&s, s.rtv0, Some(s.dsv0));
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    bind_rt_ds(&s, s.rtv1, Some(s.dsv0));
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    let rtv_switch_ops = close_execute_and_take_ops(&s);
    assert_eq!(count_pass_and_draw_ops(&rtv_switch_ops), (2, 2, 2));

    for obj in s.owned {
        s.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn draw_sampling_active_attachment_splits_render_pass() {
    let s = setup_batch_scene();
    bind_rt_ds(&s, s.rtv0, Some(s.dsv0));
    ok_slot(&s.module, s.cmd, 36, &[0, s.srv_ext_gpu]);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&s.module, s.cmd, 36, &[0, s.srv_rt0_gpu]);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    let ops = close_execute_and_take_ops(&s);

    assert_eq!(count_pass_and_draw_ops(&ops), (2, 2, 2));

    for obj in s.owned {
        s.module.release_com(obj.iface_id, obj.handle);
    }
}
