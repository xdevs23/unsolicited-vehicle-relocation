// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, PipelineResolverFactoryConsumer, PixelFormat,
    PresentSurfaceProviderConsumer, RecordedGpuOp, ScissorOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12Box, D3D12CommandQueueDesc,
    D3D12DescriptorHeapDesc, D3D12PlacedSubresourceFootprint, D3D12Rect, D3D12ResourceDesc,
    D3D12SubresourceFootprint, D3D12TextureCopyLocationRaw, DxgiSampleDesc,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::resource_image::images_can_alias;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct RenderFixFixture {
    module: D3D12XModule,
    mock_state: Arc<Mutex<MockGpuState>>,
    dev: CreatedComObject,
    rt_src: CreatedComObject,
    rt_dst: CreatedComObject,
    upload: CreatedComObject,
    rtv_h: u64,
    dsv_h: u64,
    queue: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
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

fn create_heap(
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
    let mut out = 0u64;
    let heap = create_com_obj(
        module,
        dev,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    );
    let start = module
        .invoke_com(heap.iface_id, heap.handle, 9, &[])
        .return_value;
    (heap, start)
}

fn setup_fixture(rt_format: u32, rtv_desc_format: Option<u32>) -> RenderFixFixture {
    clear_com_vtables();
    let mock_state = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock_state),
    }));
    module.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));

    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rt_src = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(128, 128, rt_format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let rt_dst = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(128, 128, rt_format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let ds = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(128, 128, 45, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL),
    );
    let upload = committed_resource(&module, dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc(65_536));

    let (rtv_heap, rtv_h) = create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    let (dsv_heap, dsv_h) = create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt_dst.handle);
    let rtv_desc_raw: [u32; 5] = [rtv_desc_format.unwrap_or(0), 4, 0, 0, 0];
    let rtv_desc_ptr = if rtv_desc_format.is_some() {
        ptr_u64(rtv_desc_raw.as_ptr())
    } else {
        0
    };
    ok_slot(
        &module,
        dev,
        20,
        &[ptr_u64(&raw const rt_proxy), rtv_desc_ptr, rtv_h],
    );
    let ds_proxy = make_proxy(ComInterfaceId::D3D12Resource, ds.handle);
    ok_slot(&module, dev, 21, &[ptr_u64(&raw const ds_proxy), 0, dsv_h]);

    let mut out = 0u64;
    let vs_bc = make_dummy_dxbc(&[(b"SHEX", b"fix_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs_bc),
        primitive_topology_type: 3,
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
    let owned = vec![
        cmd, alloc, queue, pso, dsv_heap, rtv_heap, upload, ds, rt_dst, rt_src, dev,
    ];
    RenderFixFixture {
        module,
        mock_state,
        dev,
        rt_src,
        rt_dst,
        upload,
        rtv_h,
        dsv_h,
        queue,
        cmd,
        owned,
    }
}

fn submit_and_take_ops(fx: &RenderFixFixture) -> Vec<RecordedGpuOp> {
    ok_slot(&fx.module, fx.cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, fx.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(&fx.module, fx.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let mut guard = match fx.mock_state.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    std::mem::take(&mut guard.submitted_ops)
}

fn release_fixture(fx: RenderFixFixture) {
    for obj in fx.owned {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}

fn rect(left: i32, top: i32, right: i32, bottom: i32) -> D3D12Rect {
    D3D12Rect {
        left,
        top,
        right,
        bottom,
    }
}

fn subresource_loc(resource_ptr: u64) -> D3D12TextureCopyLocationRaw {
    D3D12TextureCopyLocationRaw {
        resource_ptr,
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint::default(),
    }
}

fn footprint_loc(
    resource_ptr: u64,
    offset: u64,
    format: u32,
    dims: [u32; 3],
    row_pitch: u32,
) -> D3D12TextureCopyLocationRaw {
    D3D12TextureCopyLocationRaw {
        resource_ptr,
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint {
            offset,
            footprint: D3D12SubresourceFootprint {
                format,
                width: dims[0],
                height: dims[1],
                depth: dims[2],
                row_pitch,
            },
            pad0: 0,
        },
    }
}

#[test]
fn clear_rtv_and_dsv_forward_valid_rects_and_skip_all_degenerate_rects() {
    let fx = setup_fixture(28, None);
    let color = [1.0f32, 0.25, 0.5, 1.0];
    let mixed = [
        rect(10, 20, 50, 80),
        rect(30, 10, 30, 40),
        rect(-4, 5, 12, 25),
    ];
    let degenerate = [rect(20, 10, 10, 30), rect(0, 5, 10, 5)];

    for rects in [mixed.as_slice(), degenerate.as_slice()] {
        let count = u64::try_from(rects.len()).unwrap_or(0);
        let ptr = ptr_u64(rects.as_ptr());
        ok_slot(
            &fx.module,
            fx.cmd,
            52,
            &[fx.rtv_h, ptr_u64(color.as_ptr()), count, ptr],
        );
    }
    let dsv_calls = [
        (
            D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            0.5f32,
            7u64,
            mixed.as_slice(),
        ),
        (D3D12_CLEAR_FLAG_DEPTH, 1.0f32, 0u64, degenerate.as_slice()),
    ];
    for (flags, depth, stencil, rects) in dsv_calls {
        let count = u64::try_from(rects.len()).unwrap_or(0);
        ok_slot(
            &fx.module,
            fx.cmd,
            51,
            &[
                fx.dsv_h,
                u64::from(flags),
                u64::from(depth.to_bits()),
                stencil,
                count,
                ptr_u64(rects.as_ptr()),
            ],
        );
    }

    let ops = submit_and_take_ops(&fx);
    let expected = vec![
        ScissorOp {
            x: 10,
            y: 20,
            width: 40,
            height: 60,
        },
        ScissorOp {
            x: -4,
            y: 5,
            width: 16,
            height: 20,
        },
    ];
    assert_eq!(ops.len(), 2);
    match &ops[0] {
        RecordedGpuOp::ClearColorImage(c) => {
            assert_eq!(c.view_format, PixelFormat::Rgba8Unorm);
            assert_eq!(c.color, color);
            assert_eq!(c.rects, expected);
        }
        other => panic!("expected ClearColorImage, got {other:?}"),
    }
    match &ops[1] {
        RecordedGpuOp::ClearDepthStencilImage(d) => {
            assert_eq!(d.depth, Some(0.5));
            assert_eq!(d.stencil, Some(7));
            assert_eq!(d.rects, expected);
        }
        other => panic!("expected ClearDepthStencilImage, got {other:?}"),
    }
    release_fixture(fx);
}

fn box3d(left: u32, top: u32, front: u32, right: u32, bottom: u32, back: u32) -> D3D12Box {
    D3D12Box {
        left,
        top,
        front,
        right,
        bottom,
        back,
    }
}

fn record_copy_box(
    fx: &RenderFixFixture,
    dst: &D3D12TextureCopyLocationRaw,
    dst_xyz: [u64; 3],
    src: &D3D12TextureCopyLocationRaw,
    src_box: &D3D12Box,
) {
    ok_slot(
        &fx.module,
        fx.cmd,
        16,
        &[
            ptr_u64(dst),
            dst_xyz[0],
            dst_xyz[1],
            dst_xyz[2],
            ptr_u64(src),
            ptr_u64(src_box),
        ],
    );
}

#[test]
fn copy_texture_region_forwards_image_offsets_and_buffer_footprint_box_offsets() {
    let fx = setup_fixture(28, None);
    let src_proxy = make_proxy(ComInterfaceId::D3D12Resource, fx.rt_src.handle);
    let dst_proxy = make_proxy(ComInterfaceId::D3D12Resource, fx.rt_dst.handle);
    let upload_proxy = make_proxy(ComInterfaceId::D3D12Resource, fx.upload.handle);

    let img_dst_loc = subresource_loc(ptr_u64(&raw const dst_proxy));
    let img_src_loc = subresource_loc(ptr_u64(&raw const src_proxy));
    let img_box = box3d(8, 12, 0, 40, 60, 1);
    record_copy_box(&fx, &img_dst_loc, [16, 24, 0], &img_src_loc, &img_box);

    let buf_src_loc = footprint_loc(ptr_u64(&raw const upload_proxy), 512, 28, [64, 32, 2], 256);
    let buf_box = box3d(5, 3, 1, 21, 19, 2);
    record_copy_box(&fx, &img_dst_loc, [4, 6, 0], &buf_src_loc, &buf_box);

    let bc1_src_loc = footprint_loc(ptr_u64(&raw const upload_proxy), 1024, 71, [64, 64, 1], 256);
    let bc1_box = box3d(8, 12, 0, 24, 28, 1);
    record_copy_box(&fx, &img_dst_loc, [0, 0, 0], &bc1_src_loc, &bc1_box);

    let buf_dst_loc = footprint_loc(ptr_u64(&raw const upload_proxy), 2048, 28, [64, 32, 1], 256);
    let readback_box = box3d(2, 4, 0, 18, 20, 1);
    record_copy_box(&fx, &buf_dst_loc, [4, 2, 0], &img_src_loc, &readback_box);

    let ops = submit_and_take_ops(&fx);
    assert_eq!(ops.len(), 4);
    match &ops[0] {
        RecordedGpuOp::CopyImage(c) => {
            assert_eq!(c.src_offset, [8, 12, 0]);
            assert_eq!(c.dst_offset, [16, 24, 0]);
            assert_eq!(c.extent, [32, 48, 1]);
        }
        other => panic!("expected CopyImage, got {other:?}"),
    }
    match &ops[1] {
        RecordedGpuOp::CopyBufferToImage(c) => {
            assert_eq!(c.buffer_offset, 512 + 5 * 4 + 3 * 256 + 32 * 256);
            assert_eq!(c.image_offset, [4, 6, 0]);
            assert_eq!(c.image_extent, [16, 16, 1]);
        }
        other => panic!("expected CopyBufferToImage, got {other:?}"),
    }
    match &ops[2] {
        RecordedGpuOp::CopyBufferToImage(c) => {
            assert_eq!(c.buffer_offset, 1024 + (8 / 4) * 8 + (12 / 4) * 256);
            assert_eq!(c.image_extent, [16, 16, 1]);
        }
        other => panic!("expected CopyBufferToImage for BC1, got {other:?}"),
    }
    match &ops[3] {
        RecordedGpuOp::CopyImageToBuffer(c) => {
            assert_eq!(c.buffer_offset, 2048 + 4 * 4 + 2 * 256);
            assert_eq!(c.image_offset, [2, 4, 0]);
            assert_eq!(c.image_extent, [16, 16, 1]);
        }
        other => panic!("expected CopyImageToBuffer, got {other:?}"),
    }
    release_fixture(fx);
}

#[test]
fn images_can_alias_rejects_a8_and_unrelated_formats_while_allowing_srgb_and_typeless() {
    let a8 = tex2d_desc(128, 128, 65, 0);
    let r8 = tex2d_desc(128, 128, 61, 0);
    let r8_typeless = tex2d_desc(128, 128, 60, 0);
    let rgba8 = tex2d_desc(128, 128, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rgba8_srgb = tex2d_desc(128, 128, 29, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rgba8_typeless = tex2d_desc(128, 128, 27, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let bgra8 = tex2d_desc(128, 128, 87, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let bgra8_srgb = tex2d_desc(128, 128, 91, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let r32f = tex2d_desc(128, 128, 41, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let r32_typeless_color = tex2d_desc(128, 128, 39, 0);
    let r32_typeless_depth = tex2d_desc(128, 128, 39, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let r16_typeless_color = tex2d_desc(128, 128, 53, 0);
    let r16_typeless_depth = tex2d_desc(128, 128, 53, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let d32f = tex2d_desc(128, 128, 40, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let d16 = tex2d_desc(128, 128, 55, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let d24s8 = tex2d_desc(128, 128, 45, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let d16s8 = tex2d_desc(128, 128, 118, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let bc1 = tex2d_desc(128, 128, 71, 0);

    assert!(images_can_alias(&a8, &a8));
    assert!(!images_can_alias(&a8, &r8));
    assert!(!images_can_alias(&a8, &r8_typeless));
    assert!(!images_can_alias(&rgba8, &r32f));
    assert!(!images_can_alias(&rgba8, &bgra8));
    assert!(!images_can_alias(&r32f, &d24s8));
    assert!(!images_can_alias(&rgba8_typeless, &r32f));
    assert!(!images_can_alias(&d32f, &d24s8));
    assert!(!images_can_alias(&d24s8, &d16s8));
    assert!(!images_can_alias(&bc1, &rgba8));
    assert!(!images_can_alias(&r32_typeless_color, &d32f));
    assert!(!images_can_alias(&r16_typeless_color, &d16));

    assert!(images_can_alias(&rgba8, &rgba8_srgb));
    assert!(images_can_alias(&bgra8, &bgra8_srgb));
    assert!(images_can_alias(&rgba8_typeless, &rgba8_srgb));
    assert!(images_can_alias(&r32_typeless_depth, &d32f));
    assert!(images_can_alias(&r16_typeless_depth, &d16));

    let mut rgba8_mips = rgba8;
    rgba8_mips.mip_levels = 4;
    assert!(!images_can_alias(&rgba8, &rgba8_mips));
}

#[test]
fn begin_rendering_carries_per_view_srgb_rtv_format_for_typeless_resource() {
    let fx = setup_fixture(27, Some(29));
    let dev = fx.dev;
    assert_ne!(dev.handle, 0);
    ok_slot(
        &fx.module,
        fx.cmd,
        50,
        &[1, ptr_u64(&raw const fx.rtv_h), 1, 0],
    );
    ok_slot(&fx.module, fx.cmd, 20, &[4]);
    ok_slot(&fx.module, fx.cmd, 12, &[3, 1, 0, 0]);

    let ops = submit_and_take_ops(&fx);
    let begin = ops.iter().find_map(|op| match op {
        RecordedGpuOp::BeginRendering(pass) => Some(pass),
        _ => None,
    });
    let Some(pass) = begin else {
        panic!("expected BeginRendering op");
    };
    assert_eq!(pass.color_attachments.len(), 1);
    assert_eq!(
        pass.color_attachment_formats,
        vec![PixelFormat::Rgba8UnormSrgb]
    );

    release_fixture(fx);
}
