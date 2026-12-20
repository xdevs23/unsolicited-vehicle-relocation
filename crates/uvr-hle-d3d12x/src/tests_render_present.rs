// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, ImageHandle, PipelineResolverFactoryConsumer,
    PresentSurfaceProviderConsumer, RecordedGpuOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
    D3D12HeapProperties, D3D12IndexBufferView, D3D12PlacedSubresourceFootprint,
    D3D12PresentPlaneParameters, D3D12Rect, D3D12ResourceDesc, D3D12SubresourceFootprint,
    D3D12TextureCopyLocationRaw, D3D12VertexBufferView, D3D12Viewport, DxgiSampleDesc,
};
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::{D3D12ComputePipelineStateDescRaw, D3D12GraphicsPipelineStateDescRaw};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::pso_tests::{bytecode_ref, create_test_root_sig, make_dummy_dxbc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

pub(crate) fn tex2d_desc(width: u64, height: u32, format: u32, flags: u32) -> D3D12ResourceDesc {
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
        flags,
        ..D3D12ResourceDesc::default()
    }
}

fn buf_desc(size: u64) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    }
}

pub(crate) fn committed_resource(
    module: &D3D12XModule,
    dev: CreatedComObject,
    heap_type: u32,
    desc: &D3D12ResourceDesc,
) -> CreatedComObject {
    let props = D3D12HeapProperties {
        heap_type,
        creation_node_mask: 1,
        visible_node_mask: 1,
        ..D3D12HeapProperties::default()
    };
    let mut out_slot = 0u64;
    create_com_obj(
        module,
        dev,
        27,
        &[
            ptr_u64(&raw const props),
            0,
            ptr_u64(desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out_slot),
        ],
    )
}

pub(crate) fn ok_slot(module: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) {
    assert_eq!(
        module
            .invoke_com(obj.iface_id, obj.handle, slot, args)
            .return_value,
        HRESULT_S_OK
    );
}

fn create_view_heap(
    module: &D3D12XModule,
    dev: CreatedComObject,
    heap_type: u32,
) -> (CreatedComObject, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type,
        num_descriptors: 2,
        flags: 0,
        node_mask: 1,
    };
    let mut out_slot = 0u64;
    let heap = create_com_obj(
        module,
        dev,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let start = module
        .invoke_com(heap.iface_id, heap.handle, 9, &[])
        .return_value;
    (heap, start)
}

struct RenderScene {
    module: D3D12XModule,
    mock_state: Arc<Mutex<MockGpuState>>,
    rt: CreatedComObject,
    upload: CreatedComObject,
    vb_res: CreatedComObject,
    ib_res: CreatedComObject,
    rtv_h: u64,
    dsv_h: u64,
    comp_pso: CreatedComObject,
    root_sig: CreatedComObject,
    queue: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

fn setup_render_scene() -> RenderScene {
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
        &tex2d_desc(128, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let ds = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(128, 64, 40, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL),
    );
    let upload = committed_resource(&module, dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc(65_536));
    let vb_res = committed_resource(&module, dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc(4096));
    let ib_res = committed_resource(&module, dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc(1024));
    let (rtv_heap, rtv_h) = create_view_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    let (dsv_heap, dsv_h) = create_view_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    let ds_proxy = make_proxy(ComInterfaceId::D3D12Resource, ds.handle);
    ok_slot(&module, dev, 20, &[ptr_u64(&raw const rt_proxy), 0, rtv_h]);
    ok_slot(&module, dev, 21, &[ptr_u64(&raw const ds_proxy), 0, dsv_h]);

    let mut out_slot = 0u64;
    let vs_bc = make_dummy_dxbc(&[(b"SHEX", b"render_vs")]);
    let gfx_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs_bc),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let gfx_pso = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const gfx_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let cs_bc = make_dummy_dxbc(&[(b"SHEX", b"render_cs")]);
    let cs_desc = D3D12ComputePipelineStateDescRaw {
        cs: bytecode_ref(&cs_bc),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let comp_pso = create_com_obj(
        &module,
        dev,
        11,
        &[ptr_u64(&raw const cs_desc), 0, ptr_u64(&raw mut out_slot)],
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
    let gfx_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_pso.handle);
    let cmd = create_com_obj(
        &module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const gfx_pso_proxy),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    let root_sig = create_test_root_sig(&module, dev);
    let owned = vec![
        cmd, alloc, queue, root_sig, comp_pso, gfx_pso, dsv_heap, rtv_heap, ib_res, vb_res, upload,
        ds, rt, dev,
    ];
    RenderScene {
        module,
        mock_state,
        rt,
        upload,
        vb_res,
        ib_res,
        rtv_h,
        dsv_h,
        comp_pso,
        root_sig,
        queue,
        cmd,
        owned,
    }
}

fn record_copy_and_clears(scene: &RenderScene) {
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, scene.rt.handle);
    let upload_proxy = make_proxy(ComInterfaceId::D3D12Resource, scene.upload.handle);
    let dst_loc = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const rt_proxy),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint::default(),
    };
    let src_loc = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const upload_proxy),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint {
            offset: 0,
            footprint: D3D12SubresourceFootprint {
                format: 28,
                width: 128,
                height: 64,
                depth: 1,
                row_pitch: 512,
            },
            pad0: 0,
        },
    };
    ok_slot(
        &scene.module,
        scene.cmd,
        16,
        &[
            ptr_u64(&raw const dst_loc),
            0,
            0,
            0,
            ptr_u64(&raw const src_loc),
            0,
        ],
    );
    let clear_color = [0.25f32, 0.5, 0.75, 1.0];
    ok_slot(
        &scene.module,
        scene.cmd,
        52,
        &[scene.rtv_h, ptr_u64(clear_color.as_ptr()), 0, 0],
    );
    ok_slot(
        &scene.module,
        scene.cmd,
        51,
        &[
            scene.dsv_h,
            u64::from(D3D12_CLEAR_FLAG_DEPTH),
            u64::from(1.0f32.to_bits()),
            0,
            0,
            0,
        ],
    );
    ok_slot(
        &scene.module,
        scene.cmd,
        50,
        &[
            1,
            ptr_u64(&raw const scene.rtv_h),
            1,
            ptr_u64(&raw const scene.dsv_h),
        ],
    );
}

fn record_draw_and_dispatch(scene: &RenderScene) {
    let vp = D3D12Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 128.0,
        height: 64.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let rect = D3D12Rect {
        left: 0,
        top: 0,
        right: 128,
        bottom: 64,
    };
    ok_slot(&scene.module, scene.cmd, 21, &[1, ptr_u64(&raw const vp)]);
    ok_slot(&scene.module, scene.cmd, 22, &[1, ptr_u64(&raw const rect)]);
    ok_slot(&scene.module, scene.cmd, 20, &[4]);
    let vb_va = scene
        .module
        .invoke_com(scene.vb_res.iface_id, scene.vb_res.handle, 11, &[])
        .return_value;
    let ib_va = scene
        .module
        .invoke_com(scene.ib_res.iface_id, scene.ib_res.handle, 11, &[])
        .return_value;
    let vbv = D3D12VertexBufferView {
        buffer_location: vb_va,
        size_in_bytes: 128,
        stride_in_bytes: 16,
    };
    let ibv = D3D12IndexBufferView {
        buffer_location: ib_va,
        size_in_bytes: 24,
        format: 42,
    };
    ok_slot(
        &scene.module,
        scene.cmd,
        48,
        &[0, 1, ptr_u64(&raw const vbv)],
    );
    ok_slot(&scene.module, scene.cmd, 47, &[ptr_u64(&raw const ibv)]);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, scene.root_sig.handle);
    ok_slot(
        &scene.module,
        scene.cmd,
        34,
        &[ptr_u64(&raw const rs_proxy)],
    );
    let constants = [0x1122_3344u32, 0x5566_7788u32];
    ok_slot(
        &scene.module,
        scene.cmd,
        40,
        &[0, 2, ptr_u64(constants.as_ptr()), 0],
    );
    ok_slot(&scene.module, scene.cmd, 42, &[1, vb_va]);
    ok_slot(&scene.module, scene.cmd, 13, &[6, 1, 0, 0, 0]);
    let comp_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, scene.comp_pso.handle);
    ok_slot(
        &scene.module,
        scene.cmd,
        25,
        &[ptr_u64(&raw const comp_pso_proxy)],
    );
    ok_slot(
        &scene.module,
        scene.cmd,
        33,
        &[ptr_u64(&raw const rs_proxy)],
    );
    ok_slot(&scene.module, scene.cmd, 37, &[0, 0xCAFE_BABEu32.into(), 0]);
    ok_slot(&scene.module, scene.cmd, 14, &[4, 2, 1]);
    ok_slot(&scene.module, scene.cmd, 9, &[]);
}

fn assert_expected_gpu_ops(ops: &[RecordedGpuOp]) {
    let mut seen = [false; 15];
    for op in ops {
        let idx = match op {
            RecordedGpuOp::CopyBufferToImage(_) => 0,
            RecordedGpuOp::ClearColorImage(_) => 1,
            RecordedGpuOp::ClearDepthStencilImage(_) => 2,
            RecordedGpuOp::BeginRendering(_) => 3,
            RecordedGpuOp::BindGraphicsPipeline(_) => 4,
            RecordedGpuOp::SetViewport(_) => 5,
            RecordedGpuOp::SetScissor(_) => 6,
            RecordedGpuOp::BindVertexBuffers { .. } => 7,
            RecordedGpuOp::BindIndexBuffer(_) => 8,
            RecordedGpuOp::PushConstants(_) => 9,
            RecordedGpuOp::BindDescriptors(_) => 10,
            RecordedGpuOp::DrawIndexed(_) => 11,
            RecordedGpuOp::EndRendering => 12,
            RecordedGpuOp::BindComputePipeline(_) => 13,
            RecordedGpuOp::Dispatch(_) => 14,
            _ => continue,
        };
        seen[idx] = true;
    }
    assert!(seen.into_iter().all(|ok| ok), "missing GPU op: {seen:?}");
}

#[test]
fn clear_rtv_draw_dispatch_and_present_x_drive_real_gpu_images_and_swapchain() {
    let scene = setup_render_scene();
    record_copy_and_clears(&scene);
    record_draw_and_dispatch(&scene);

    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, scene.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(
        &scene.module,
        scene.queue,
        10,
        &[1, ptr_u64(lists.as_ptr())],
    );

    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, scene.rt.handle);
    let rt_ptr_arr = [ptr_u64(&raw const rt_proxy)];
    let plane = D3D12PresentPlaneParameters {
        token: 1,
        resource_count: 1,
        pad0: 0,
        pp_resources: ptr_u64(rt_ptr_arr.as_ptr()),
    };
    ok_slot(
        &scene.module,
        scene.queue,
        32,
        &[1, ptr_u64(&raw const plane), 0],
    );

    let guard = match scene.mock_state.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    assert_eq!(guard.created_images, 2);
    assert_eq!(
        guard.presented_images,
        vec![ImageHandle::new(NonZeroU64::MIN)]
    );
    assert_expected_gpu_ops(&guard.submitted_ops);
    drop(guard);

    for obj in scene.owned {
        scene.module.release_com(obj.iface_id, obj.handle);
    }
    let guard = match scene.mock_state.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    assert_eq!(guard.destroyed_images, 2);
}
