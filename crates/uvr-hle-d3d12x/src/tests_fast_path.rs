// SPDX-License-Identifier: MIT

#[path = "tests_fast_path_hardening.rs"]
mod hardening;

use std::hint::black_box;
use std::sync::Arc;
use std::thread;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, PipelineResolverFactoryConsumer, RecordedGpuOp, ViewportOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12CommandQueueDesc, D3D12DescriptorHeapDesc, D3D12HeapDesc, D3D12HeapProperties, D3D12Luid,
    D3D12ResourceDesc, D3D12Viewport, DxgiSampleDesc, descriptor_increment_size,
};
use crate::error::{HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::rootsig::{
    RootParameterKind, RootParameterModel, RootSignatureModel, RootSignatureVersion,
};
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

fn overwrite_stack<T>(slot: &mut T, value: T) {
    *slot = black_box(value);
}

fn to_u64(value: usize) -> u64 {
    match u64::try_from(value) {
        Ok(v) => v,
        Err(err) => panic!("usize to u64 overflow: {err}"),
    }
}

fn to_u32(value: usize) -> u32 {
    match u32::try_from(value) {
        Ok(v) => v,
        Err(err) => panic!("usize to u32 overflow: {err}"),
    }
}

fn to_usize(value: u32) -> usize {
    match usize::try_from(value) {
        Ok(v) => v,
        Err(err) => panic!("u32 to usize overflow: {err}"),
    }
}

fn ret(module: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) -> u64 {
    module
        .invoke_com(obj.iface_id, obj.handle, slot, args)
        .return_value
}

fn sret_query<T: Default>(module: &D3D12XModule, obj: CreatedComObject, slot: u16) -> T {
    let mut out = T::default();
    let ptr = ptr_u64(&raw mut out);
    assert_eq!(ret(module, obj, slot, &[ptr]), ptr);
    out
}

fn create_const_root_sig(module: &D3D12XModule, dev: CreatedComObject) -> u64 {
    let model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![RootParameterModel {
            shader_visibility: 0,
            kind: RootParameterKind::Constants {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 4,
            },
        }],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let Ok(blob) = model.serialize_dxbc() else {
        panic!("root signature serialize failed");
    };
    let mut out = 0u64;
    let len = to_u64(blob.len());
    create_com_obj(
        module,
        dev,
        16,
        &[0, ptr_u64(blob.as_ptr()), len, 0, ptr_u64(&raw mut out)],
    )
    .handle
}

fn create_desc_obj<T>(
    m: &D3D12XModule,
    dev: CreatedComObject,
    slot: u16,
    desc: &T,
) -> CreatedComObject {
    let mut out = 0u64;
    create_com_obj(m, dev, slot, &[ptr_u64(desc), 0, ptr_u64(&raw mut out)])
}

fn create_gfx_pso(module: &D3D12XModule, dev: CreatedComObject, rs_handle: u64) -> u64 {
    let vs = make_dummy_dxbc(&[(b"SHEX", b"fast_path_vs")]);
    let ps = make_dummy_dxbc(&[(b"SHEX", b"fast_path_ps")]);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs_handle);
    let mut desc = D3D12GraphicsPipelineStateDescRaw {
        root_signature_ptr: ptr_u64(&raw const rs_proxy),
        vs: bytecode_ref(&vs),
        ps: bytecode_ref(&ps),
        num_render_targets: 1,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    desc.rtv_formats[0] = 28;
    create_desc_obj(module, dev, 10, &desc).handle
}

fn create_rtv_tex(
    module: &D3D12XModule,
    dev: CreatedComObject,
    width: u64,
    height: u32,
) -> CreatedComObject {
    let desc = tex2d_desc(width, height, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    committed_resource(module, dev, 1, &desc)
}

fn collect_first_push_dwords(ops: &[RecordedGpuOp]) -> Vec<u32> {
    ops.iter()
        .filter_map(|op| match op {
            RecordedGpuOp::PushConstants(p) if p.data.len() >= 4 => Some(u32::from_le_bytes([
                p.data[0], p.data[1], p.data[2], p.data[3],
            ])),
            _ => None,
        })
        .collect()
}

struct DrawFixture {
    module: D3D12XModule,
    mock: MockGpuHandle,
    dev: CreatedComObject,
    queue: CreatedComObject,
    rs_h: u64,
    pso_h: u64,
}

impl DrawFixture {
    fn release_base(&self) {
        self.module
            .release_com(self.queue.iface_id, self.queue.handle);
        self.module
            .release_com(ComInterfaceId::D3D12PipelineState.as_u32(), self.pso_h);
        self.module
            .release_com(ComInterfaceId::D3D12RootSignature.as_u32(), self.rs_h);
        self.module.release_com(self.dev.iface_id, self.dev.handle);
    }
}

fn setup_draw_module() -> DrawFixture {
    clear_com_vtables();
    let (mock, module) = (MockGpuHandle::new(), D3D12XModule::new());
    let backend = Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    });
    module.attach_graphics_backend(backend);
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rs_h = create_const_root_sig(&module, dev);
    let pso_h = create_gfx_pso(&module, dev, rs_h);
    let queue = create_desc_obj(&module, dev, 8, &D3D12CommandQueueDesc::default());
    DrawFixture {
        module,
        mock,
        dev,
        queue,
        rs_h,
        pso_h,
    }
}

fn fast_read_device_and_resource_queries(m: &D3D12XModule, dev: CreatedComObject) {
    assert_eq!(ret(m, dev, 7, &[]), 1);
    for heap_type in 0u32..4 {
        assert_eq!(
            ret(m, dev, 15, &[u64::from(heap_type)]),
            u64::from(descriptor_increment_size(heap_type))
        );
    }
    assert_ne!(sret_query::<D3D12Luid>(m, dev, 43).low_part, 0);

    let buf_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 4096,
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
    let res = committed_resource(m, dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc);
    assert_ne!(ret(m, res, 11, &[]), 0);
    assert_eq!(sret_query::<D3D12ResourceDesc>(m, res, 10).width, 4096);
    let (mut hp, mut flags) = (D3D12HeapProperties::default(), 99u32);
    ok_slot(m, res, 14, &[ptr_u64(&raw mut hp), ptr_u64(&raw mut flags)]);
    assert_eq!((hp.heap_type, flags), (D3D12_HEAP_TYPE_UPLOAD, 0));

    m.release_com(res.iface_id, res.handle);
    assert_eq!(ret(m, res, 11, &[]), 0);
    assert_eq!(sret_query::<D3D12ResourceDesc>(m, res, 10).width, 0);
    assert_eq!(ret(m, res, 14, &[ptr_u64(&raw mut hp), 0]), HRESULT_E_FAIL);

    let heap_desc = D3D12HeapDesc {
        size_in_bytes: 65_536,
        properties: D3D12HeapProperties {
            heap_type: D3D12_HEAP_TYPE_UPLOAD,
            creation_node_mask: 1,
            visible_node_mask: 1,
            ..D3D12HeapProperties::default()
        },
        alignment: 65_536,
        ..D3D12HeapDesc::default()
    };
    let heap = create_desc_obj(m, dev, 28, &heap_desc);
    assert_eq!(
        sret_query::<D3D12HeapDesc>(m, heap, 8).size_in_bytes,
        65_536
    );
    m.release_com(heap.iface_id, heap.handle);
}

#[test]
fn fast_read_queries_match_live_state_and_clear_on_release_com() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let mut out = 0u64;
    fast_read_device_and_resource_queries(&module, dev);

    let dh_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 16,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let dh = create_desc_obj(&module, dev, 14, &dh_desc);
    assert_ne!(ret(&module, dh, 9, &[]), 0);
    assert_ne!(ret(&module, dh, 10, &[]), 0);
    module.release_com(dh.iface_id, dh.handle);
    assert_eq!(ret(&module, dh, 9, &[]), 0);
    assert_eq!(ret(&module, dh, 10, &[]), 0);

    let fence = create_com_obj(&module, dev, 36, &[7, 2, 0, ptr_u64(&raw mut out)]);
    assert_eq!(ret(&module, fence, 8, &[]), 7);
    assert_eq!(ret(&module, fence, 11, &[]), 2);
    assert_ne!(ret(&module, fence, 12, &[]), 0);
    ok_slot(&module, fence, 10, &[42]);
    assert_eq!(ret(&module, fence, 8, &[]), 42);
    module.release_com(fence.iface_id, fence.handle);
    assert_eq!(ret(&module, fence, 8, &[]), u64::MAX);
    assert_eq!(ret(&module, fence, 11, &[]), HRESULT_E_FAIL);
    assert_eq!(ret(&module, fence, 12, &[]), 0);

    let (alloc, cmd) = create_direct_cmd(&module, dev);
    assert_eq!(ret(&module, alloc, 8, &[]), HRESULT_S_OK);
    assert_eq!(
        ret(&module, cmd, 8, &[]),
        u64::from(D3D12_COMMAND_LIST_TYPE_DIRECT)
    );
    module.release_com(cmd.iface_id, cmd.handle);
    assert_eq!(ret(&module, cmd, 8, &[]), HRESULT_E_FAIL);
    module.release_com(alloc.iface_id, alloc.handle);
    assert_eq!(ret(&module, alloc, 8, &[]), HRESULT_E_FAIL);
    module.release_com(dev.iface_id, dev.handle);
}

fn create_direct_cmd(
    m: &D3D12XModule,
    dev: CreatedComObject,
) -> (CreatedComObject, CreatedComObject) {
    let mut out = 0u64;
    let alloc = create_com_obj(m, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let cmd = create_com_obj(
        m,
        dev,
        12,
        &[0, 0, ptr_u64(&raw const p), 0, 0, ptr_u64(&raw mut out)],
    );
    (alloc, cmd)
}

fn create_rtv_heap(module: &D3D12XModule, dev: CreatedComObject) -> (CreatedComObject, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 2,
        flags: 0,
        node_mask: 1,
    };
    let heap = create_desc_obj(module, dev, 14, &desc);
    (heap, ret(module, heap, 9, &[]))
}

#[test]
fn local_recording_preserves_fifo_order_stack_safety_and_overflow_flush() {
    let f = setup_draw_module();
    let (alloc, cmd) = create_direct_cmd(&f.module, f.dev);
    let (rtv_heap, rtv_slot0) = create_rtv_heap(&f.module, f.dev);
    let first_tex = create_rtv_tex(&f.module, f.dev, 64, 64);
    let second_tex = create_rtv_tex(&f.module, f.dev, 128, 128);
    let first_proxy = make_proxy(ComInterfaceId::D3D12Resource, first_tex.handle);
    let second_proxy = make_proxy(ComInterfaceId::D3D12Resource, second_tex.handle);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, f.rs_h);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, f.pso_h);

    ok_slot(&f.module, cmd, 34, &[ptr_u64(&raw const rs_proxy)]);
    ok_slot(&f.module, cmd, 25, &[ptr_u64(&raw const pso_proxy)]);
    ok_slot(&f.module, cmd, 20, &[4]);

    ok_slot(
        &f.module,
        f.dev,
        20,
        &[ptr_u64(&raw const first_proxy), 0, rtv_slot0],
    );
    let mut rtv_stack = [rtv_slot0];
    ok_slot(&f.module, cmd, 50, &[1, ptr_u64(rtv_stack.as_ptr()), 0, 0]);
    overwrite_stack(&mut rtv_stack[0], 0);

    let mut vp_stack = D3D12Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 64.0,
        height: 64.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    ok_slot(&f.module, cmd, 21, &[1, ptr_u64(&raw const vp_stack)]);
    overwrite_stack(&mut vp_stack.width, 999.0);

    let mut rc_stack = [0x1111_0001u32, 0x2222_0002];
    ok_slot(&f.module, cmd, 40, &[0, 2, ptr_u64(rc_stack.as_ptr()), 0]);
    overwrite_stack(&mut rc_stack[0], 0xBAD0_BAD0);
    ok_slot(&f.module, cmd, 12, &[3, 1, 0, 0]);

    ok_slot(
        &f.module,
        f.dev,
        20,
        &[ptr_u64(&raw const second_proxy), 0, rtv_slot0],
    );
    let rtv_stack_b = [rtv_slot0];
    ok_slot(
        &f.module,
        cmd,
        50,
        &[1, ptr_u64(rtv_stack_b.as_ptr()), 0, 0],
    );

    let total_extra_draws = 1100u32;
    for i in 0..total_extra_draws {
        ok_slot(&f.module, cmd, 38, &[0, u64::from(i + 1), 0]);
        ok_slot(&f.module, cmd, 12, &[3, 1, 0, 0]);
    }
    ok_slot(&f.module, cmd, 9, &[]);
    assert_eq!(ret(&f.module, cmd, 12, &[3, 1, 0, 0]), HRESULT_E_INVALIDARG);

    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(&f.module, f.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let snap = f.mock.snapshot();
    let draw_count = snap
        .submitted_ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::Draw { .. }))
        .count();
    assert_eq!(draw_count, to_usize(total_extra_draws + 1));
    let push_dwords = collect_first_push_dwords(&snap.submitted_ops);
    assert_eq!(push_dwords.first().copied(), Some(0x1111_0001));
    assert_eq!(push_dwords.get(1).copied(), Some(1));
    assert_eq!(push_dwords.last().copied(), Some(total_extra_draws));
    let has_64_vp = snap.submitted_ops.iter().any(|op| {
        matches!(
            op,
            RecordedGpuOp::SetViewport(ViewportOp { width, height, .. })
                if (*width - 64.0).abs() < f32::EPSILON && (*height - 64.0).abs() < f32::EPSILON
        )
    });
    assert!(has_64_vp);
    let passes = snap
        .submitted_ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::BeginRendering(_)))
        .count();
    assert_eq!(passes, 2);

    for obj in [cmd, alloc, second_tex, first_tex, rtv_heap] {
        f.module.release_com(obj.iface_id, obj.handle);
    }
    f.release_base();
}

#[test]
fn parallel_multithreaded_command_list_recording_submits_all_draws_in_order() {
    let f = setup_draw_module();
    let (rtv_heap, rtv_slot0) = create_rtv_heap(&f.module, f.dev);
    let tex = create_rtv_tex(&f.module, f.dev, 64, 64);
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    ok_slot(
        &f.module,
        f.dev,
        20,
        &[ptr_u64(&raw const tex_proxy), 0, rtv_slot0],
    );

    let (worker_count, draws_per_worker) = (4usize, 64u32);
    let (allocs, cmds): (Vec<_>, Vec<_>) = (0..worker_count)
        .map(|_| create_direct_cmd(&f.module, f.dev))
        .unzip();

    thread::scope(|scope| {
        let handles: Vec<_> = cmds
            .iter()
            .copied()
            .enumerate()
            .map(|(w, cmd)| {
                let (m, rs_h, pso_h) = (&f.module, f.rs_h, f.pso_h);
                scope.spawn(move || {
                    let rs = make_proxy(ComInterfaceId::D3D12RootSignature, rs_h);
                    let pso = make_proxy(ComInterfaceId::D3D12PipelineState, pso_h);
                    let rtv = [rtv_slot0];
                    ok_slot(m, cmd, 34, &[ptr_u64(&raw const rs)]);
                    ok_slot(m, cmd, 25, &[ptr_u64(&raw const pso)]);
                    ok_slot(m, cmd, 20, &[4]);
                    ok_slot(m, cmd, 50, &[1, ptr_u64(rtv.as_ptr()), 0, 0]);
                    let base = to_u32(w + 1) * 1000;
                    for d in 0..draws_per_worker {
                        ok_slot(m, cmd, 38, &[0, u64::from(base + d), 0]);
                        ok_slot(m, cmd, 12, &[3, 1, 0, 0]);
                    }
                    ok_slot(m, cmd, 9, &[]);
                })
            })
            .collect();
        for handle in handles {
            assert!(handle.join().is_ok());
        }
    });

    let proxies: Vec<_> = cmds
        .iter()
        .map(|c| make_proxy(ComInterfaceId::D3D12GraphicsCommandList, c.handle))
        .collect();
    let ptrs: Vec<u64> = proxies.iter().map(|p| ptr_u64(&raw const *p)).collect();
    ok_slot(
        &f.module,
        f.queue,
        10,
        &[to_u64(ptrs.len()), ptr_u64(ptrs.as_ptr())],
    );

    let expected: Vec<u32> = (1..=worker_count)
        .flat_map(|w| {
            let base = to_u32(w) * 1000;
            (0..draws_per_worker).map(move |d| base + d)
        })
        .collect();
    assert_eq!(
        collect_first_push_dwords(&f.mock.snapshot().submitted_ops),
        expected
    );

    for obj in cmds.into_iter().chain(allocs).chain([tex, rtv_heap]) {
        f.module.release_com(obj.iface_id, obj.handle);
    }
    f.release_base();
}
