// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex, MutexGuard};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, ImageSubresourceRange, PipelineResolverFactoryConsumer, PixelFormat,
    RecordedGpuOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_DSV_DIMENSION_TEXTURE1D, D3D12_DSV_DIMENSION_TEXTURE1DARRAY,
    D3D12_DSV_DIMENSION_TEXTURE2D, D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
    D3D12_DSV_DIMENSION_TEXTURE2DMS, D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RTV_DIMENSION_TEXTURE1D,
    D3D12_RTV_DIMENSION_TEXTURE1DARRAY, D3D12_RTV_DIMENSION_TEXTURE2D,
    D3D12_RTV_DIMENSION_TEXTURE2DARRAY, D3D12_RTV_DIMENSION_TEXTURE2DMS,
    D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY, D3D12_RTV_DIMENSION_TEXTURE3D, D3D12CommandQueueDesc,
    D3D12DescriptorHeapDesc, D3D12DsvDescRaw, D3D12ResourceDesc, D3D12RtvDescRaw, DxgiSampleDesc,
    decode_dsv_subresource, decode_rtv_subresource, descriptor_increment_size,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

fn sub(base_mip: u32, base_layer: u32, layer_count: u32) -> ImageSubresourceRange {
    ImageSubresourceRange {
        base_mip,
        mip_count: 1,
        base_layer,
        layer_count,
    }
}

fn rtv_desc(view_dimension: u32, params: [u32; 4]) -> D3D12RtvDescRaw {
    D3D12RtvDescRaw {
        format: 28,
        view_dimension,
        params,
    }
}

fn dsv_desc(view_dimension: u32, params: [u32; 3]) -> D3D12DsvDescRaw {
    D3D12DsvDescRaw {
        format: 40,
        view_dimension,
        flags: 0,
        params,
    }
}

fn lock_mock(mock: &Arc<Mutex<MockGpuState>>) -> MutexGuard<'_, MockGpuState> {
    match mock.lock() {
        Ok(guard) => guard,
        Err(err) => panic!("mock state poisoned: {err}"),
    }
}

fn tex2d_array_desc(
    width: u64,
    height: u32,
    format: u32,
    array_size: u16,
    mip_levels: u16,
    flags: u32,
) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width,
        height,
        depth_or_array_size: array_size,
        mip_levels,
        format,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        flags,
        ..D3D12ResourceDesc::default()
    }
}

struct SubresourceScene {
    module: D3D12XModule,
    mock: Arc<Mutex<MockGpuState>>,
    dev: CreatedComObject,
    rtv_base: u64,
    rtv_inc: u64,
    dsv_base: u64,
    dsv_inc: u64,
    color_tex: CreatedComObject,
    depth_tex: CreatedComObject,
    pso: CreatedComObject,
    queue: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

fn create_heap(
    module: &D3D12XModule,
    dev: CreatedComObject,
    heap_type: u32,
    num_descriptors: u32,
) -> (CreatedComObject, u64, u64) {
    let mut out = 0u64;
    let desc = D3D12DescriptorHeapDesc {
        heap_type,
        num_descriptors,
        flags: 0,
        node_mask: 1,
    };
    let heap = create_com_obj(
        module,
        dev,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    );
    let base = module
        .invoke_com(heap.iface_id, heap.handle, 9, &[])
        .return_value;
    (heap, base, u64::from(descriptor_increment_size(heap_type)))
}

fn setup_scene() -> SubresourceScene {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let color_tex = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_array_desc(64, 32, 28, 6, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let depth_tex = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_array_desc(64, 32, 40, 6, 4, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL),
    );
    let (rtv_heap, rtv_base, rtv_inc) =
        create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 6);
    let (dsv_heap, dsv_base, dsv_inc) =
        create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 4);

    let mut out = 0u64;

    let vs = make_dummy_dxbc(&[(b"SHEX", b"rtv_dsv_sub_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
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
    let owned = vec![
        cmd, alloc, queue, pso, dsv_heap, rtv_heap, depth_tex, color_tex, dev,
    ];
    SubresourceScene {
        module,
        mock,
        dev,
        rtv_base,
        rtv_inc,
        dsv_base,
        dsv_inc,
        color_tex,
        depth_tex,
        pso,
        queue,
        cmd,
        owned,
    }
}

fn create_rtv(s: &SubresourceScene, slot: u64, desc: Option<&D3D12RtvDescRaw>) -> u64 {
    let proxy = make_proxy(ComInterfaceId::D3D12Resource, s.color_tex.handle);
    let handle = s.rtv_base + slot * s.rtv_inc;
    let desc_ptr = desc.map_or(0, |d| ptr_u64(d));
    ok_slot(
        &s.module,
        s.dev,
        20,
        &[ptr_u64(&raw const proxy), desc_ptr, handle],
    );
    handle
}

fn create_dsv(s: &SubresourceScene, slot: u64, desc: Option<&D3D12DsvDescRaw>) -> u64 {
    let proxy = make_proxy(ComInterfaceId::D3D12Resource, s.depth_tex.handle);
    let handle = s.dsv_base + slot * s.dsv_inc;
    let desc_ptr = desc.map_or(0, |d| ptr_u64(d));
    ok_slot(
        &s.module,
        s.dev,
        21,
        &[ptr_u64(&raw const proxy), desc_ptr, handle],
    );
    handle
}

fn bind_rt_ds(s: &SubresourceScene, cmd: CreatedComObject, rtv: u64, dsv: Option<u64>) {
    let dsv_val = dsv.unwrap_or(0);
    let dsv_ptr = if dsv.is_some() {
        ptr_u64(&raw const dsv_val)
    } else {
        0
    };
    ok_slot(
        &s.module,
        cmd,
        50,
        &[1, ptr_u64(&raw const rtv), 1, dsv_ptr],
    );
    ok_slot(&s.module, cmd, 20, &[4]);
}

fn submit_and_take_ops(s: &SubresourceScene) -> Vec<RecordedGpuOp> {
    ok_slot(&s.module, s.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, s.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&s.module, s.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let mut guard = lock_mock(&s.mock);
    std::mem::take(&mut guard.submitted_ops)
}

#[test]
fn decodes_rtv_and_dsv_subresource_ranges() {
    let r = |base_mip, base_layer, layer_count| {
        Some(ImageSubresourceRange {
            base_mip,
            mip_count: 1,
            base_layer,
            layer_count,
        })
    };

    let rtv_cases = [
        (D3D12_RTV_DIMENSION_TEXTURE2D, [0, 0, 0, 0], None),
        (D3D12_RTV_DIMENSION_TEXTURE1D, [3, 0, 0, 0], r(3, 0, 1)),
        (D3D12_RTV_DIMENSION_TEXTURE1DARRAY, [1, 2, 3, 0], r(1, 2, 3)),
        (D3D12_RTV_DIMENSION_TEXTURE2D, [2, 0, 0, 0], r(2, 0, 1)),
        (D3D12_RTV_DIMENSION_TEXTURE2DARRAY, [1, 3, 2, 0], r(1, 3, 2)),
        (
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            [0, 2, u32::MAX, 0],
            r(0, 2, 0),
        ),
        (
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            [0, 0, u32::MAX, 0],
            None,
        ),
        (D3D12_RTV_DIMENSION_TEXTURE2DMS, [9, 9, 9, 0], None),
        (
            D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY,
            [4, 2, 0, 0],
            r(0, 4, 2),
        ),
        (D3D12_RTV_DIMENSION_TEXTURE3D, [1, 5, 3, 0], r(1, 0, 0)),
    ];
    for (view_dimension, params, expected) in rtv_cases {
        let desc = D3D12RtvDescRaw {
            format: 28,
            view_dimension,
            params,
        };
        assert_eq!(decode_rtv_subresource(&desc), expected);
    }

    let dsv_cases = [
        (D3D12_DSV_DIMENSION_TEXTURE1D, [2, 0, 0], r(2, 0, 1)),
        (D3D12_DSV_DIMENSION_TEXTURE1DARRAY, [0, 1, 4], r(0, 1, 4)),
        (D3D12_DSV_DIMENSION_TEXTURE2D, [3, 0, 0], r(3, 0, 1)),
        (
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
            [1, 2, u32::MAX],
            r(1, 2, 0),
        ),
        (D3D12_DSV_DIMENSION_TEXTURE2DMS, [1, 2, 3], None),
        (D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY, [1, 3, 0], r(0, 1, 3)),
    ];
    for (view_dimension, params, expected) in dsv_cases {
        let desc = D3D12DsvDescRaw {
            format: 40,
            view_dimension,
            flags: 0,
            params,
        };
        assert_eq!(decode_dsv_subresource(&desc), expected);
    }
}

#[test]
fn clears_emit_subresource_ops_only_for_non_default_views() {
    let s = setup_scene();
    let rtv_default = create_rtv(&s, 0, None);
    let rtv_sub_d = rtv_desc(D3D12_RTV_DIMENSION_TEXTURE2DARRAY, [2, 3, 1, 0]);
    let rtv_sub = create_rtv(&s, 1, Some(&rtv_sub_d));
    let dsv_default = create_dsv(&s, 0, None);
    let dsv_sub_d = dsv_desc(D3D12_DSV_DIMENSION_TEXTURE2DARRAY, [1, 4, 2]);
    let dsv_sub = create_dsv(&s, 1, Some(&dsv_sub_d));

    let rgba = [0.1f32, 0.2, 0.3, 1.0];
    let clear_rtv = |h| ok_slot(&s.module, s.cmd, 52, &[h, ptr_u64(rgba.as_ptr()), 0, 0]);
    let clear_dsv = |h, d: f32| {
        let flags = u64::from(D3D12_CLEAR_FLAG_DEPTH);
        ok_slot(
            &s.module,
            s.cmd,
            51,
            &[h, flags, u64::from(d.to_bits()), 0, 0, 0],
        );
    };
    clear_rtv(rtv_default);
    clear_rtv(rtv_sub);
    clear_dsv(dsv_default, 1.0);
    clear_dsv(dsv_sub, 0.5);

    let ops = submit_and_take_ops(&s);
    assert_eq!(ops.len(), 4);
    assert!(matches!(ops[0], RecordedGpuOp::ClearColorImage(_)));
    match &ops[1] {
        RecordedGpuOp::ClearColorSubresource(op) => {
            assert_eq!(op.clear.view_format, PixelFormat::Rgba8Unorm);
            assert_eq!(op.clear.color, rgba);
            assert_eq!(op.subresource, sub(2, 3, 1));
        }
        other => panic!("expected ClearColorSubresource, got {other:?}"),
    }
    assert!(matches!(ops[2], RecordedGpuOp::ClearDepthStencilImage(_)));
    match &ops[3] {
        RecordedGpuOp::ClearDepthStencilSubresource(op) => {
            assert_eq!(op.clear.depth, Some(0.5));
            assert_eq!(op.subresource, sub(1, 4, 2));
        }
        other => panic!("expected ClearDepthStencilSubresource, got {other:?}"),
    }

    for obj in s.owned {
        s.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn render_pass_scales_extent_by_mip_and_splits_when_switching_array_slices() {
    let s = setup_scene();
    let rtv_mip2_d = rtv_desc(D3D12_RTV_DIMENSION_TEXTURE2D, [2, 0, 0, 0]);
    let rtv_slice1_d = rtv_desc(D3D12_RTV_DIMENSION_TEXTURE2DARRAY, [1, 1, 1, 0]);
    let rtv_slice2_d = rtv_desc(D3D12_RTV_DIMENSION_TEXTURE2DARRAY, [1, 2, 1, 0]);
    let dsv_mip2_d = dsv_desc(D3D12_DSV_DIMENSION_TEXTURE2D, [2, 0, 0]);
    let rtv_mip2 = create_rtv(&s, 0, Some(&rtv_mip2_d));
    let rtv_slice1 = create_rtv(&s, 1, Some(&rtv_slice1_d));
    let rtv_slice2 = create_rtv(&s, 2, Some(&rtv_slice2_d));
    let rtv_default = create_rtv(&s, 3, None);
    let dsv_mip2 = create_dsv(&s, 0, Some(&dsv_mip2_d));

    bind_rt_ds(&s, s.cmd, rtv_mip2, None);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    bind_rt_ds(&s, s.cmd, rtv_slice1, None);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    bind_rt_ds(&s, s.cmd, rtv_slice2, None);
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);
    bind_rt_ds(&s, s.cmd, rtv_default, Some(dsv_mip2));
    ok_slot(&s.module, s.cmd, 12, &[3, 1, 0, 0]);

    let ops = submit_and_take_ops(&s);
    let passes: Vec<_> = ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BeginRenderingSubresource(pass) => Some(pass),
            _ => None,
        })
        .collect();
    assert_eq!(passes.len(), 4);
    assert!(
        !ops.iter()
            .any(|op| matches!(op, RecordedGpuOp::BeginRendering(_)))
    );
    assert_eq!(
        ops.iter()
            .filter(|op| matches!(op, RecordedGpuOp::EndRendering))
            .count(),
        4
    );

    assert_eq!((passes[0].width, passes[0].height), (16, 8));
    assert_eq!(passes[0].color_attachments[0].subresource, sub(2, 0, 1));
    assert_eq!((passes[1].width, passes[1].height), (32, 16));
    assert_eq!(passes[1].color_attachments[0].subresource, sub(1, 1, 1));
    assert_eq!((passes[2].width, passes[2].height), (32, 16));
    assert_eq!(passes[2].color_attachments[0].subresource, sub(1, 2, 1));
    assert_eq!((passes[3].width, passes[3].height), (16, 8));
    assert_eq!(passes[3].color_attachments[0].subresource, sub(0, 0, 0));
    assert_eq!(
        passes[3].depth_stencil.map(|a| a.subresource),
        Some(sub(2, 0, 1))
    );

    for obj in s.owned {
        s.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn execute_bundle_inherits_caller_rtv_and_dsv_subresources() {
    let s = setup_scene();
    let rtv_d = rtv_desc(D3D12_RTV_DIMENSION_TEXTURE2DARRAY, [2, 3, 1, 0]);
    let dsv_d = dsv_desc(D3D12_DSV_DIMENSION_TEXTURE2DARRAY, [2, 3, 1]);
    let rtv_h = create_rtv(&s, 0, Some(&rtv_d));
    let dsv_h = create_dsv(&s, 0, Some(&dsv_d));

    let mut out = 0u64;
    let bundle_alloc = create_com_obj(&s.module, s.dev, 9, &[1, 0, ptr_u64(&raw mut out)]);
    let bundle_alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, bundle_alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, s.pso.handle);
    let bundle = create_com_obj(
        &s.module,
        s.dev,
        12,
        &[
            0,
            1,
            ptr_u64(&raw const bundle_alloc_p),
            ptr_u64(&raw const pso_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    ok_slot(&s.module, bundle, 20, &[4]);
    ok_slot(&s.module, bundle, 12, &[3, 1, 0, 0]);
    ok_slot(&s.module, bundle, 9, &[]);

    bind_rt_ds(&s, s.cmd, rtv_h, Some(dsv_h));
    let bundle_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, bundle.handle);
    ok_slot(&s.module, s.cmd, 27, &[ptr_u64(&raw const bundle_p)]);

    let ops = submit_and_take_ops(&s);
    let pass = ops
        .iter()
        .find_map(|op| match op {
            RecordedGpuOp::BeginRenderingSubresource(pass) => Some(pass),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected BeginRenderingSubresource, got {ops:?}"));
    assert_eq!((pass.width, pass.height), (16, 8));
    let expected = sub(2, 3, 1);
    assert_eq!(pass.color_attachments[0].subresource, expected);
    assert_eq!(pass.depth_stencil.map(|a| a.subresource), Some(expected));

    s.module.release_com(bundle.iface_id, bundle.handle);
    s.module
        .release_com(bundle_alloc.iface_id, bundle_alloc.handle);
    for obj in s.owned {
        s.module.release_com(obj.iface_id, obj.handle);
    }
}
