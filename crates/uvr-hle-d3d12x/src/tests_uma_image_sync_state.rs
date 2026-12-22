// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{GraphicsBackendConsumer, PipelineResolverFactoryConsumer, RecordedGpuOp};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject, SurfaceLayoutCalculator,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12CommandQueueDesc, D3D12DescriptorHeapDesc, D3D12Range, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

pub(crate) struct SyncStateHarness {
    pub module: D3D12XModule,
    pub mock: MockGpuHandle,
    pub dev: CreatedComObject,
    pub rt: CreatedComObject,
    pub rtv_h: u64,
    pub srv_host: u64,
    pub srv_shader: u64,
    pub queue: CreatedComObject,
    pub alloc: CreatedComObject,
    pub pso: CreatedComObject,
    pub cmd: CreatedComObject,
    pub owned: Vec<CreatedComObject>,
}

pub(crate) fn guest_buf(len: usize) -> GuestBuffer {
    match GuestBuffer::new_zeroed(len) {
        Ok(b) => b,
        Err(err) => panic!("guest buffer failed: {err}"),
    }
}

pub(crate) fn placed_tex_desc(
    width: u64,
    height: u32,
    format: u32,
    layout: u32,
    flags: u32,
) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout,
        flags,
        ..D3D12ResourceDesc::default()
    }
}

pub(crate) fn create_placed_tex(
    module: &D3D12XModule,
    dev: CreatedComObject,
    va: u64,
    desc: &D3D12ResourceDesc,
) -> CreatedComObject {
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        133,
        &[va, ptr_u64(desc), 0, 0, 0, ptr_u64(&raw mut out)],
    )
}

fn create_heap(
    module: &D3D12XModule,
    dev: CreatedComObject,
    heap_type: u32,
    flags: u32,
) -> (CreatedComObject, u64, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type,
        num_descriptors: 8,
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

pub(crate) fn setup_sync_harness(
    attach_resolver: bool,
    calc: Option<Arc<dyn SurfaceLayoutCalculator>>,
) -> SyncStateHarness {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    if attach_resolver {
        module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    }
    if let Some(calculator) = calc {
        uvr_runtime_core::SurfaceLayoutCalculatorConsumer::attach_surface_layout_calculator(
            &module, calculator,
        );
    }

    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rt = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(32, 32, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let (rtv_heap, rtv_h, _) = create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 0);
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&module, dev, 20, &[ptr_u64(&raw const rt_proxy), 0, rtv_h]);
    let (srv_heap, srv_host, srv_shader) = create_heap(
        &module,
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );

    let mut out = 0u64;
    let vs_bc = make_dummy_dxbc(&[(b"SHEX", b"sync_state_vs")]);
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
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
    );
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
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
            ptr_u64(&raw mut out),
        ],
    );
    SyncStateHarness {
        module,
        mock,
        dev,
        rt,
        rtv_h,
        srv_host,
        srv_shader,
        queue,
        alloc,
        pso,
        cmd,
        owned: vec![cmd, alloc, queue, pso, srv_heap, rtv_heap, rt, dev],
    }
}

fn resource_va(module: &D3D12XModule, res: CreatedComObject) -> u64 {
    module
        .invoke_com(res.iface_id, res.handle, 11, &[])
        .return_value
}

pub(crate) fn execute_cmd(hx: &SyncStateHarness, live_guest_mem: bool) -> u64 {
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, hx.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    let ctx = ComInvokeContext {
        has_host_allocator: live_guest_mem,
        host_alloc_result: None,
        com_alloc_result: None,
        guest_callback_result: None,
    };
    let outcome = hx.module.invoke_com_with_context(
        hx.queue.iface_id,
        hx.queue.handle,
        10,
        &[1, ptr_u64(lists.as_ptr())],
        ctx,
    );
    let ComInvokeOutcome::Completed(done) = outcome else {
        panic!("unexpected callback outcome");
    };
    done.return_value
}

pub(crate) fn reset_cmd(hx: &SyncStateHarness) {
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, hx.alloc.handle);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, hx.pso.handle);
    ok_slot(
        &hx.module,
        hx.cmd,
        10,
        &[
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
        ],
    );
}

pub(crate) fn take_ops(mock: &MockGpuHandle) -> Vec<RecordedGpuOp> {
    let ops = mock.snapshot().submitted_ops;
    mock.clear_submitted_ops();
    ops
}

pub(crate) fn release_all(module: &D3D12XModule, objs: impl IntoIterator<Item = CreatedComObject>) {
    for obj in objs {
        module.release_com(obj.iface_id, obj.handle);
    }
}

fn has_copy_image(ops: &[RecordedGpuOp]) -> bool {
    ops.iter()
        .any(|op| matches!(op, RecordedGpuOp::CopyImage(_)))
}

fn has_copy_buf_to_img(ops: &[RecordedGpuOp]) -> bool {
    ops.iter()
        .any(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
}

fn record_sample_draw(hx: &SyncStateHarness, tex_handle: u64, rtv_h: u64) {
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex_handle);
    ok_slot(
        &hx.module,
        hx.dev,
        18,
        &[ptr_u64(&raw const tex_proxy), 0, hx.srv_host],
    );
    ok_slot(
        &hx.module,
        hx.cmd,
        50,
        &[1, ptr_u64(&raw const rtv_h), 1, 0],
    );
    ok_slot(&hx.module, hx.cmd, 36, &[0, hx.srv_shader]);
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);
}

#[test]
fn failed_submit_does_not_commit_gpu_written_or_clear_cpu_dirty() {
    let hx = setup_sync_harness(true, None);
    let src_buf = guest_buf(4096);
    assert!(src_buf.write_at(0, &[0x77u8; 64]));
    let src_tex = create_placed_tex(
        &hx.module,
        hx.dev,
        src_buf.addr(),
        &placed_tex_desc(16, 4, 61, 0x100, 0),
    );
    ok_slot(&hx.module, src_tex, 8, &[0, 0, 0]);
    ok_slot(&hx.module, src_tex, 9, &[0, 0]);

    let rt_buf = guest_buf(8192);
    let uma_rt = create_placed_tex(
        &hx.module,
        hx.dev,
        rt_buf.addr(),
        &placed_tex_desc(32, 32, 28, 0x100, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let (rtv2_heap, rtv2_h, _) = create_heap(&hx.module, hx.dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 0);
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, uma_rt.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        20,
        &[ptr_u64(&raw const rt_proxy), 0, rtv2_h],
    );
    record_sample_draw(&hx, src_tex.handle, rtv2_h);

    hx.mock.set_fail_next_submit(true);
    assert_ne!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_ops(&hx.mock), Vec::new());

    let rt_uav_probe = create_placed_tex(
        &hx.module,
        hx.dev,
        rt_buf.addr(),
        &placed_tex_desc(
            32,
            32,
            28,
            0x100,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
    );
    assert!(ensure_resource_backing_gpu(&hx.module.inner, rt_uav_probe.handle).is_ok());
    assert!(!has_copy_image(&take_ops(&hx.mock)));

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert!(has_copy_buf_to_img(&take_ops(&hx.mock)));

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert!(!has_copy_buf_to_img(&take_ops(&hx.mock)));

    ok_slot(&hx.module, uma_rt, 8, &[0, 0, 0]);
    ok_slot(&hx.module, uma_rt, 9, &[0, 0]);
    reset_cmd(&hx);
    record_sample_draw(&hx, uma_rt.handle, hx.rtv_h);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert!(!has_copy_buf_to_img(&take_ops(&hx.mock)));

    release_all(&hx.module, [rt_uav_probe, rtv2_heap, uma_rt, src_tex]);
    release_all(&hx.module, hx.owned);
    drop(rt_buf);
    drop(src_buf);
}

#[test]
fn dropped_draws_without_pipeline_or_render_pass_do_not_mark_images_gpu_written() {
    let no_pipe = setup_sync_harness(false, None);
    assert!(ensure_resource_backing_gpu(&no_pipe.module.inner, no_pipe.rt.handle).is_ok());
    ok_slot(
        &no_pipe.module,
        no_pipe.cmd,
        50,
        &[1, ptr_u64(&raw const no_pipe.rtv_h), 1, 0],
    );
    ok_slot(&no_pipe.module, no_pipe.cmd, 20, &[4]);
    ok_slot(&no_pipe.module, no_pipe.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&no_pipe.module, no_pipe.cmd, 9, &[]);
    assert_eq!(execute_cmd(&no_pipe, false), HRESULT_S_OK);
    assert_eq!(take_ops(&no_pipe.mock), Vec::new());

    let rt_va = resource_va(&no_pipe.module, no_pipe.rt);
    let rt_upgrade = create_placed_tex(
        &no_pipe.module,
        no_pipe.dev,
        rt_va,
        &tex2d_desc(
            32,
            32,
            28,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
    );
    assert!(ensure_resource_backing_gpu(&no_pipe.module.inner, rt_upgrade.handle).is_ok());
    assert!(!has_copy_image(&take_ops(&no_pipe.mock)));
    release_all(&no_pipe.module, [rt_upgrade]);
    release_all(&no_pipe.module, no_pipe.owned);

    let no_pass = setup_sync_harness(true, None);
    let uav_tex = committed_resource(
        &no_pass.module,
        no_pass.dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(32, 32, 28, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    );
    assert!(ensure_resource_backing_gpu(&no_pass.module.inner, uav_tex.handle).is_ok());
    let uav_proxy = make_proxy(ComInterfaceId::D3D12Resource, uav_tex.handle);
    ok_slot(
        &no_pass.module,
        no_pass.dev,
        19,
        &[ptr_u64(&raw const uav_proxy), 0, 0, no_pass.srv_host],
    );
    ok_slot(&no_pass.module, no_pass.cmd, 36, &[0, no_pass.srv_shader]);
    ok_slot(&no_pass.module, no_pass.cmd, 20, &[4]);
    ok_slot(&no_pass.module, no_pass.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&no_pass.module, no_pass.cmd, 9, &[]);
    assert_eq!(execute_cmd(&no_pass, false), HRESULT_S_OK);
    assert_eq!(take_ops(&no_pass.mock), Vec::new());

    let uav_va = resource_va(&no_pass.module, uav_tex);
    let uav_upgrade = create_placed_tex(
        &no_pass.module,
        no_pass.dev,
        uav_va,
        &tex2d_desc(
            32,
            32,
            28,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
    );
    assert!(ensure_resource_backing_gpu(&no_pass.module.inner, uav_upgrade.handle).is_ok());
    assert!(!has_copy_image(&take_ops(&no_pass.mock)));
    release_all(&no_pass.module, [uav_upgrade, uav_tex]);
    release_all(&no_pass.module, no_pass.owned);
}

#[test]
fn unmap_null_on_gpu_written_image_keeps_clean_while_explicit_range_marks_dirty() {
    let hx = setup_sync_harness(true, None);
    let uma_buf = guest_buf(4096);
    assert!(uma_buf.write_at(0, &[0x44u8; 64]));
    let tex = create_placed_tex(
        &hx.module,
        hx.dev,
        uma_buf.addr(),
        &placed_tex_desc(16, 4, 28, 0x100, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );

    let (rtv2_heap, rtv2_h, _) = create_heap(&hx.module, hx.dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 0);
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        20,
        &[ptr_u64(&raw const tex_proxy), 0, rtv2_h],
    );
    let color = [0.2f32, 0.4, 0.6, 1.0];
    ok_slot(
        &hx.module,
        hx.cmd,
        52,
        &[rtv2_h, ptr_u64(color.as_ptr()), 0, 0],
    );
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_ops(&hx.mock).len(), 1);

    ok_slot(&hx.module, tex, 8, &[0, 0, 0]);
    ok_slot(&hx.module, tex, 9, &[0, 0]);

    reset_cmd(&hx);
    record_sample_draw(&hx, tex.handle, hx.rtv_h);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert!(!has_copy_buf_to_img(&take_ops(&hx.mock)));

    ok_slot(&hx.module, tex, 8, &[0, 0, 0]);
    let write_range = D3D12Range { begin: 0, end: 64 };
    ok_slot(&hx.module, tex, 9, &[0, ptr_u64(&raw const write_range)]);

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert!(has_copy_buf_to_img(&take_ops(&hx.mock)));

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert!(!has_copy_buf_to_img(&take_ops(&hx.mock)));

    release_all(&hx.module, [rtv2_heap, tex]);
    release_all(&hx.module, hx.owned);
    drop(uma_buf);
}
