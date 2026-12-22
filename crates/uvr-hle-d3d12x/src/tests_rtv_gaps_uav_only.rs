// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, ImageSubresourceRange, PipelineResolverFactoryConsumer, PixelFormat,
    RecordedGpuOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RTV_DIMENSION_TEXTURE2D, D3D12CommandQueueDesc,
    D3D12DescriptorHeapDesc, D3D12Rect, D3D12ResourceDesc, D3D12RtvDescRaw, D3D12Viewport,
    DxgiSampleDesc, descriptor_increment_size,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct Scene {
    module: D3D12XModule,
    mock: MockGpuHandle,
    dev: CreatedComObject,
    rtv_base: u64,
    rtv_inc: u64,
    color_tex: CreatedComObject,
    queue: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

fn setup_scene(num_rtvs: u32, rtv_formats: [u32; 8]) -> Scene {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let tex_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 128,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 3,
        format: 28,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..D3D12ResourceDesc::default()
    };
    let color_tex = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &tex_desc);

    let mut out = 0u64;
    let heap_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 4,
        flags: 0,
        node_mask: 1,
    };
    let rtv_heap = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out)],
    );
    let rtv_base = module
        .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
        .return_value;
    let rtv_inc = u64::from(descriptor_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_RTV));

    let vs = make_dummy_dxbc(&[(b"SHEX", b"rtv_gaps_uav_only_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        num_render_targets: num_rtvs,
        rtv_formats,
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
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let cmd = create_com_obj(
        &module,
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
    let owned = vec![cmd, alloc, queue, pso, rtv_heap, color_tex, dev];
    Scene {
        module,
        mock,
        dev,
        rtv_base,
        rtv_inc,
        color_tex,
        queue,
        cmd,
        owned,
    }
}

fn submit_and_take_ops(s: &Scene) -> Vec<RecordedGpuOp> {
    ok_slot(&s.module, s.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, s.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&s.module, s.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    s.mock.take_submitted_ops()
}

fn release_scene(s: Scene) {
    for obj in s.owned {
        s.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn sparse_rtv_slots_preserve_null_positions_for_whole_and_subresource_passes() {
    let s = setup_scene(2, [0, 28, 0, 0, 0, 0, 0, 0]);
    let proxy = make_proxy(ComInterfaceId::D3D12Resource, s.color_tex.handle);
    let rtv_whole = s.rtv_base + s.rtv_inc;
    ok_slot(
        &s.module,
        s.dev,
        20,
        &[ptr_u64(&raw const proxy), 0, rtv_whole],
    );
    let mip1_desc = D3D12RtvDescRaw {
        format: 28,
        view_dimension: D3D12_RTV_DIMENSION_TEXTURE2D,
        params: [1, 0, 0, 0],
    };
    let rtv_mip1 = s.rtv_base + 2 * s.rtv_inc;
    ok_slot(
        &s.module,
        s.dev,
        20,
        &[
            ptr_u64(&raw const proxy),
            ptr_u64(&raw const mip1_desc),
            rtv_mip1,
        ],
    );

    ok_slot(&s.module, s.cmd, 20, &[4]);

    let sparse_handles = [0u64, rtv_whole, 0u64];
    ok_slot(
        &s.module,
        s.cmd,
        50,
        &[3, ptr_u64(sparse_handles.as_ptr()), 0, 0],
    );
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);

    let sparse_sub_handles = [0u64, rtv_mip1];
    ok_slot(
        &s.module,
        s.cmd,
        50,
        &[2, ptr_u64(sparse_sub_handles.as_ptr()), 0, 0],
    );
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);

    let ops = submit_and_take_ops(&s);
    let whole = ops.iter().find_map(|op| match op {
        RecordedGpuOp::BeginRendering(pass) => Some(pass),
        _ => None,
    });
    let Some(whole) = whole else {
        panic!("expected BeginRendering op, got {ops:?}");
    };
    assert_eq!(whole.color_attachments.len(), 2);
    assert!(whole.color_attachments[0].is_none());
    assert!(whole.color_attachments[1].is_some());
    assert_eq!(
        whole.color_attachment_formats,
        vec![PixelFormat::Unknown, PixelFormat::Rgba8Unorm]
    );
    assert_eq!((whole.width, whole.height), (128, 64));

    let sub = ops.iter().find_map(|op| match op {
        RecordedGpuOp::BeginRenderingSubresource(pass) => Some(pass),
        _ => None,
    });
    let Some(sub) = sub else {
        panic!("expected BeginRenderingSubresource op, got {ops:?}");
    };
    assert_eq!(sub.color_attachments.len(), 2);
    assert!(sub.color_attachments[0].is_none());
    let Some(slot1) = sub.color_attachments[1] else {
        panic!("expected Some attachment at slot 1");
    };
    assert_eq!(slot1.format, PixelFormat::Rgba8Unorm);
    assert_eq!(
        slot1.subresource,
        ImageSubresourceRange {
            base_mip: 1,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        }
    );
    assert_eq!((sub.width, sub.height), (64, 32));

    release_scene(s);
}

#[test]
fn pass_color_attachment_count_matches_pso_rt_count_for_null_truncation_and_empty_rtvs() {
    let s2 = setup_scene(2, [28, 0, 0, 0, 0, 0, 0, 0]);
    let proxy = make_proxy(ComInterfaceId::D3D12Resource, s2.color_tex.handle);
    let rtv0 = s2.rtv_base;
    let null_rtv = s2.rtv_base + s2.rtv_inc;
    ok_slot(
        &s2.module,
        s2.dev,
        20,
        &[ptr_u64(&raw const proxy), 0, rtv0],
    );
    let null_desc = D3D12RtvDescRaw {
        format: 28,
        view_dimension: D3D12_RTV_DIMENSION_TEXTURE2D,
        params: [0; 4],
    };
    ok_slot(
        &s2.module,
        s2.dev,
        20,
        &[0, ptr_u64(&raw const null_desc), null_rtv],
    );
    ok_slot(&s2.module, s2.cmd, 20, &[4]);
    let pair = [rtv0, null_rtv];
    ok_slot(&s2.module, s2.cmd, 50, &[2, ptr_u64(pair.as_ptr()), 0, 0]);
    ok_slot(&s2.module, s2.cmd, 12, &[3, 1, 0, 0]);

    let vp = D3D12Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 128.0,
        height: 64.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    ok_slot(&s2.module, s2.cmd, 21, &[1, ptr_u64(&raw const vp)]);
    ok_slot(&s2.module, s2.cmd, 50, &[0, 0, 0, 0]);
    ok_slot(&s2.module, s2.cmd, 12, &[3, 1, 0, 0]);

    let ops2 = submit_and_take_ops(&s2);
    let passes2: Vec<_> = ops2
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BeginRendering(pass) => Some(pass),
            _ => None,
        })
        .collect();
    assert_eq!(passes2.len(), 2);
    assert_eq!(passes2[0].color_attachments.len(), 2);
    assert!(passes2[0].color_attachments[0].is_some());
    assert!(passes2[0].color_attachments[1].is_none());
    assert_eq!(
        passes2[0].color_attachment_formats,
        vec![PixelFormat::Rgba8Unorm, PixelFormat::Unknown]
    );
    assert_eq!(passes2[1].color_attachments, vec![None, None]);
    assert_eq!(
        passes2[1].color_attachment_formats,
        vec![PixelFormat::Unknown, PixelFormat::Unknown]
    );
    assert_eq!((passes2[1].width, passes2[1].height), (128, 64));
    release_scene(s2);

    let s1 = setup_scene(1, [28, 0, 0, 0, 0, 0, 0, 0]);
    let proxy1 = make_proxy(ComInterfaceId::D3D12Resource, s1.color_tex.handle);
    let r0 = s1.rtv_base;
    let r1 = s1.rtv_base + s1.rtv_inc;
    let r2 = s1.rtv_base + 2 * s1.rtv_inc;
    for r in [r0, r1, r2] {
        ok_slot(&s1.module, s1.dev, 20, &[ptr_u64(&raw const proxy1), 0, r]);
    }
    ok_slot(&s1.module, s1.cmd, 20, &[4]);
    let triple = [r0, r1, r2];
    ok_slot(&s1.module, s1.cmd, 50, &[3, ptr_u64(triple.as_ptr()), 0, 0]);
    ok_slot(&s1.module, s1.cmd, 12, &[3, 1, 0, 0]);
    let ops1 = submit_and_take_ops(&s1);
    let pass1 = ops1.iter().find_map(|op| match op {
        RecordedGpuOp::BeginRendering(pass) => Some(pass),
        _ => None,
    });
    let Some(pass1) = pass1 else {
        panic!("expected BeginRendering op, got {ops1:?}");
    };
    assert_eq!(pass1.color_attachments.len(), 1);
    assert!(pass1.color_attachments[0].is_some());
    assert_eq!(
        pass1.color_attachment_formats,
        vec![PixelFormat::Rgba8Unorm]
    );
    release_scene(s1);
}

#[test]
fn uav_only_draw_prefers_viewport_reuses_pass_across_scissor_changes_and_clamps_to_max_fb() {
    let s = setup_scene(0, [0; 8]);
    ok_slot(&s.module, s.cmd, 20, &[4]);

    let vp = D3D12Viewport {
        top_left_x: 10.2,
        top_left_y: 5.5,
        width: 240.0,
        height: 120.25,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    ok_slot(&s.module, s.cmd, 21, &[1, ptr_u64(&raw const vp)]);
    let sc1 = D3D12Rect {
        left: 0,
        top: 0,
        right: 100,
        bottom: 80,
    };
    ok_slot(&s.module, s.cmd, 22, &[1, ptr_u64(&raw const sc1)]);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);

    let sc2 = D3D12Rect {
        left: 0,
        top: 0,
        right: 320,
        bottom: 180,
    };
    ok_slot(&s.module, s.cmd, 22, &[1, ptr_u64(&raw const sc2)]);
    ok_slot(&s.module, s.cmd, 12, &[6, 1, 0, 0]);

    let huge_vp = D3D12Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 32_767.0,
        height: 40_000.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    ok_slot(&s.module, s.cmd, 21, &[1, ptr_u64(&raw const huge_vp)]);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);

    let ops = submit_and_take_ops(&s);
    let passes: Vec<_> = ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BeginRendering(pass) => Some(pass),
            _ => None,
        })
        .collect();
    assert_eq!(passes.len(), 2);
    assert_eq!(passes[0].color_attachments, Vec::new());
    assert_eq!(passes[0].color_attachment_formats, Vec::new());
    assert!(passes[0].depth_stencil.is_none());
    assert_eq!((passes[0].width, passes[0].height), (251, 126));
    assert_eq!((passes[1].width, passes[1].height), (16_384, 16_384));
    assert_eq!(
        ops.iter()
            .filter(|op| matches!(op, RecordedGpuOp::Draw(_)))
            .count(),
        3
    );
    release_scene(s);

    let sc_only = setup_scene(0, [0; 8]);
    ok_slot(&sc_only.module, sc_only.cmd, 20, &[4]);
    let max_sc = D3D12Rect {
        left: 0,
        top: 0,
        right: i32::MAX,
        bottom: i32::MAX,
    };
    ok_slot(
        &sc_only.module,
        sc_only.cmd,
        22,
        &[1, ptr_u64(&raw const max_sc)],
    );
    ok_slot(&sc_only.module, sc_only.cmd, 12, &[3, 1, 0, 0]);
    let sc_ops = submit_and_take_ops(&sc_only);
    let sc_pass = sc_ops.iter().find_map(|op| match op {
        RecordedGpuOp::BeginRendering(pass) => Some(pass),
        _ => None,
    });
    let Some(sc_pass) = sc_pass else {
        panic!("expected BeginRendering op, got {sc_ops:?}");
    };
    assert_eq!(sc_pass.color_attachments, Vec::new());
    assert_eq!((sc_pass.width, sc_pass.height), (16_384, 16_384));
    release_scene(sc_only);
}

#[test]
fn uav_only_draw_without_viewport_or_scissor_is_not_emitted() {
    let s = setup_scene(0, [0; 8]);
    ok_slot(&s.module, s.cmd, 20, &[4]);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);

    let ops = submit_and_take_ops(&s);
    assert!(!ops.iter().any(|op| matches!(
        op,
        RecordedGpuOp::BeginRendering(_) | RecordedGpuOp::Draw(_)
    )));

    release_scene(s);
}
