// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, PipelineResolverFactoryConsumer, PresentSurfaceProviderConsumer,
    RecordedGpuOp, ResolveImageOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12CommandQueueDesc, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::HRESULT_E_INVALIDARG;
use crate::guids::IID_ID3D12DEVICE;
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct CopyFixture {
    module: D3D12XModule,
    mock_state: MockGpuHandle,
    dev: CreatedComObject,
    queue: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

fn setup_copy_fixture() -> CopyFixture {
    clear_com_vtables();
    let mock_state = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock_state.clone(),
    }));
    module.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));

    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let mut out = 0u64;
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let cmd = create_com_obj(
        &module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_proxy),
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    CopyFixture {
        module,
        mock_state,
        dev,
        queue,
        cmd,
        owned: vec![cmd, alloc, queue, dev],
    }
}

fn tex_desc(
    dimension: u32,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension,
        width,
        height,
        depth_or_array_size,
        mip_levels,
        format,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        ..D3D12ResourceDesc::default()
    }
}

fn record_copy_resource(fx: &CopyFixture, dst: CreatedComObject, src: CreatedComObject) {
    let dst_proxy = make_proxy(ComInterfaceId::D3D12Resource, dst.handle);
    let src_proxy = make_proxy(ComInterfaceId::D3D12Resource, src.handle);
    ok_slot(
        &fx.module,
        fx.cmd,
        17,
        &[ptr_u64(&raw const dst_proxy), ptr_u64(&raw const src_proxy)],
    );
}

fn submit_and_take_ops(fx: &CopyFixture) -> Vec<RecordedGpuOp> {
    ok_slot(&fx.module, fx.cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, fx.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(&fx.module, fx.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let ops = fx.mock_state.snapshot().submitted_ops;
    fx.mock_state.clear_submitted_ops();
    ops
}

fn release_all(fx: CopyFixture, extra: Vec<CreatedComObject>) {
    for obj in extra.into_iter().chain(fx.owned) {
        fx.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn copy_resource_copies_all_matching_mips_and_array_layers() {
    let fx = setup_copy_fixture();
    let src_desc = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, 2, 3, 28);
    let dst_desc = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, 3, 4, 28);
    let src = committed_resource(&fx.module, fx.dev, D3D12_HEAP_TYPE_DEFAULT, &src_desc);
    let dst = committed_resource(&fx.module, fx.dev, D3D12_HEAP_TYPE_DEFAULT, &dst_desc);

    record_copy_resource(&fx, dst, src);
    let ops = submit_and_take_ops(&fx);
    let summaries: Vec<(u32, u32, [u32; 3])> = ops
        .iter()
        .map(|op| match op {
            RecordedGpuOp::CopyImage(c) => {
                assert_eq!(c.src_mip, c.dst_mip);
                assert_eq!(c.src_layer, c.dst_layer);
                assert_eq!(c.src_offset, [0, 0, 0]);
                assert_eq!(c.dst_offset, [0, 0, 0]);
                (c.src_layer, c.src_mip, c.extent)
            }
            other => panic!("expected CopyImage, got {other:?}"),
        })
        .collect();
    assert_eq!(
        summaries,
        vec![
            (0, 0, [64, 64, 1]),
            (0, 1, [32, 32, 1]),
            (0, 2, [16, 16, 1]),
            (1, 0, [64, 64, 1]),
            (1, 1, [32, 32, 1]),
            (1, 2, [16, 16, 1]),
        ]
    );
    release_all(fx, vec![dst, src]);
}

#[test]
fn copy_resource_preserves_source_texel_extents_for_compressed_uncompressed_and_3d() {
    let fx = setup_copy_fixture();
    let rgba32_desc = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 32, 32, 1, 3, 3);
    let bc7_desc = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 128, 128, 1, 3, 98);
    let vol_desc = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 16, 8, 4, 3, 28);

    let rgba32 = committed_resource(&fx.module, fx.dev, D3D12_HEAP_TYPE_DEFAULT, &rgba32_desc);
    let bc7 = committed_resource(&fx.module, fx.dev, D3D12_HEAP_TYPE_DEFAULT, &bc7_desc);
    let vol_src = committed_resource(&fx.module, fx.dev, D3D12_HEAP_TYPE_DEFAULT, &vol_desc);
    let vol_dst = committed_resource(&fx.module, fx.dev, D3D12_HEAP_TYPE_DEFAULT, &vol_desc);

    record_copy_resource(&fx, bc7, rgba32);
    record_copy_resource(&fx, rgba32, bc7);
    record_copy_resource(&fx, vol_dst, vol_src);

    let ops = submit_and_take_ops(&fx);
    let extents: Vec<(u32, u32, [u32; 3])> = ops
        .iter()
        .map(|op| match op {
            RecordedGpuOp::CopyImage(c) => (c.src_layer, c.src_mip, c.extent),
            other => panic!("expected CopyImage, got {other:?}"),
        })
        .collect();
    assert_eq!(
        extents,
        vec![
            (0, 0, [32, 32, 1]),
            (0, 1, [16, 16, 1]),
            (0, 2, [8, 8, 1]),
            (0, 0, [128, 128, 1]),
            (0, 1, [64, 64, 1]),
            (0, 2, [32, 32, 1]),
            (0, 0, [16, 8, 4]),
            (0, 1, [8, 4, 2]),
            (0, 2, [4, 2, 1]),
        ]
    );
    release_all(fx, vec![vol_dst, vol_src, bc7, rgba32]);
}

fn record_resolve_subresource(
    fx: &CopyFixture,
    dst: CreatedComObject,
    dst_subresource: u32,
    src: CreatedComObject,
    src_subresource: u32,
    format: u32,
) -> u64 {
    let dst_proxy = make_proxy(ComInterfaceId::D3D12Resource, dst.handle);
    let src_proxy = make_proxy(ComInterfaceId::D3D12Resource, src.handle);
    fx.module
        .invoke_com(
            fx.cmd.iface_id,
            fx.cmd.handle,
            19,
            &[
                ptr_u64(&raw const dst_proxy),
                u64::from(dst_subresource),
                ptr_u64(&raw const src_proxy),
                u64::from(src_subresource),
                u64::from(format),
            ],
        )
        .return_value
}

#[test]
fn resolve_subresource_decodes_subresources_materializes_and_marks_dst_written() {
    let fx = setup_copy_fixture();
    let mut src_desc = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 32, 3, 1, 28);
    src_desc.sample_desc = DxgiSampleDesc {
        count: 4,
        quality: 0,
    };
    let dst_desc = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 128, 64, 4, 4, 28);
    let src = committed_resource(&fx.module, fx.dev, D3D12_HEAP_TYPE_DEFAULT, &src_desc);
    let dst = committed_resource(&fx.module, fx.dev, D3D12_HEAP_TYPE_DEFAULT, &dst_desc);

    let src_subresource = 1;
    let dst_subresource = 2 * 4 + 1;
    let hr = record_resolve_subresource(&fx, dst, dst_subresource, src, src_subresource, 28);
    assert_eq!(hr, 0);

    let ops = submit_and_take_ops(&fx);
    assert_eq!(fx.mock_state.snapshot().created_images, 2);
    let [RecordedGpuOp::ResolveImage(resolve)] = ops.as_slice() else {
        panic!("expected single ResolveImage op, got {ops:?}");
    };
    assert_ne!(resolve.src_image, resolve.dst_image);
    assert_eq!(
        *resolve,
        ResolveImageOp {
            src_image: resolve.src_image,
            src_mip_level: 0,
            src_array_layer: 1,
            dst_image: resolve.dst_image,
            dst_mip_level: 1,
            dst_array_layer: 2,
            width: 64,
            height: 32,
        }
    );

    let dst_va = fx
        .module
        .invoke_com(dst.iface_id, dst.handle, 11, &[])
        .return_value;
    let dst_rtv_desc = D3D12ResourceDesc {
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..dst_desc
    };
    let mut out = 0u64;
    let dst_probe = create_com_obj(
        &fx.module,
        fx.dev,
        133,
        &[
            dst_va,
            ptr_u64(&raw const dst_rtv_desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    assert!(ensure_resource_backing_gpu(&fx.module.inner, dst_probe.handle).is_ok());
    assert!(
        fx.mock_state
            .snapshot()
            .submitted_ops
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::CopyImage(_)))
    );
    fx.mock_state.clear_submitted_ops();

    let src_va = fx
        .module
        .invoke_com(src.iface_id, src.handle, 11, &[])
        .return_value;
    let src_rtv_desc = D3D12ResourceDesc {
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..src_desc
    };
    let src_probe = create_com_obj(
        &fx.module,
        fx.dev,
        133,
        &[
            src_va,
            ptr_u64(&raw const src_rtv_desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    assert!(ensure_resource_backing_gpu(&fx.module.inner, src_probe.handle).is_ok());
    assert!(
        !fx.mock_state
            .snapshot()
            .submitted_ops
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::CopyImage(_)))
    );
    release_all(fx, vec![src_probe, dst_probe, dst, src]);
}

#[test]
fn resolve_subresource_rejects_short_args_and_invalid_plane_slice() {
    let fx = setup_copy_fixture();
    let desc = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 32, 32, 1, 2, 28);
    let src = committed_resource(&fx.module, fx.dev, D3D12_HEAP_TYPE_DEFAULT, &desc);
    let dst = committed_resource(&fx.module, fx.dev, D3D12_HEAP_TYPE_DEFAULT, &desc);

    let dst_proxy = make_proxy(ComInterfaceId::D3D12Resource, dst.handle);
    let src_proxy = make_proxy(ComInterfaceId::D3D12Resource, src.handle);
    assert_eq!(
        fx.module
            .invoke_com(
                fx.cmd.iface_id,
                fx.cmd.handle,
                19,
                &[
                    ptr_u64(&raw const dst_proxy),
                    0,
                    ptr_u64(&raw const src_proxy),
                    0,
                ],
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        record_resolve_subresource(&fx, dst, 2, src, 0, 28),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        record_resolve_subresource(&fx, dst, 0, src, 2, 28),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        record_resolve_subresource(&fx, dst, 0, src, 0, 0),
        HRESULT_E_INVALIDARG
    );

    let ops = submit_and_take_ops(&fx);
    assert_eq!(ops, [] as [RecordedGpuOp; 0]);
    release_all(fx, vec![dst, src]);
}
