// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BufferHandle, GraphicsBackendConsumer, ImageHandle, ImageUsageFlags, PixelFormat,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
    D3D12HeapProperties, D3D12PresentPlaneParameters, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::resource_image::{ImageUsageHints, image_desc_from_d3d12, images_can_alias_with_dsv};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

fn tex2d_desc(format: u32, flags: u32) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 256,
        height: 256,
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

fn buffer_desc(width: u64) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width,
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

fn ok_slot(module: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) {
    let outcome = module.invoke_com(obj.iface_id, obj.handle, slot, args);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
}

fn create_placed_resource_x(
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

fn create_queue_alloc_cmd(
    module: &D3D12XModule,
    dev: CreatedComObject,
) -> (CreatedComObject, CreatedComObject, CreatedComObject) {
    let mut out = 0u64;
    let q_desc = D3D12CommandQueueDesc::default();
    let q = create_com_obj(
        module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let cmd = create_com_obj(
        module,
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
    (q, alloc, cmd)
}

fn execute_cmd(module: &D3D12XModule, queue: CreatedComObject, cmd: CreatedComObject) {
    ok_slot(module, cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(module, queue, 10, &[1, ptr_u64(lists.as_ptr())]);
}

fn alloc_counts(mock: &Mutex<MockGpuState>) -> (usize, usize, usize, usize) {
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    (
        guard.created_buffers,
        guard.destroyed_buffers,
        guard.created_images,
        guard.destroyed_images,
    )
}

fn resource_gpu_image(module: &D3D12XModule, handle: u64) -> Option<ImageHandle> {
    let Ok(tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    tables.resources.get(&handle).and_then(|r| r.gpu_image)
}

fn resource_gpu_buffer(module: &D3D12XModule, handle: u64) -> Option<BufferHandle> {
    let Ok(tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    tables.resources.get(&handle).and_then(|r| r.gpu_buffer)
}

fn expect_image_desc(format: u32, flags: u32, rtv: bool, dsv: bool) -> uvr_gfx_core::ImageDesc {
    let hints = ImageUsageHints {
        rtv,
        dsv,
        uav: false,
    };
    let Some(desc) = image_desc_from_d3d12(&tex2d_desc(format, flags), hints) else {
        panic!("expected valid image desc for format {format}");
    };
    desc
}

#[test]
fn disambiguates_typeless_depth_versus_color_and_gates_color_attachment_by_rtv_usage() {
    let r32_sampled = expect_image_desc(39, 0, false, false);
    assert_eq!(r32_sampled.format, PixelFormat::R32Float);
    assert!(
        !r32_sampled
            .usage
            .contains(ImageUsageFlags::COLOR_ATTACHMENT)
    );
    assert!(
        !r32_sampled
            .usage
            .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    );

    let r32_rtv = expect_image_desc(39, 0, true, false);
    assert_eq!(r32_rtv.format, PixelFormat::R32Float);
    assert!(r32_rtv.usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));

    let r32_flag_rtv = expect_image_desc(39, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, false, false);
    assert!(
        r32_flag_rtv
            .usage
            .contains(ImageUsageFlags::COLOR_ATTACHMENT)
    );

    let r32_depth = expect_image_desc(39, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, false, false);
    assert_eq!(r32_depth.format, PixelFormat::D32Float);
    assert!(
        r32_depth
            .usage
            .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    );
    assert!(!r32_depth.usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));

    let r32_used_dsv = expect_image_desc(39, 0, false, true);
    assert_eq!(r32_used_dsv.format, PixelFormat::D32Float);
    assert!(
        r32_used_dsv
            .usage
            .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    );
    assert!(
        !r32_used_dsv
            .usage
            .contains(ImageUsageFlags::COLOR_ATTACHMENT)
    );

    let r16_sampled = expect_image_desc(53, 0, false, false);
    assert_eq!(r16_sampled.format, PixelFormat::R16Unorm);
    assert!(
        !r16_sampled
            .usage
            .contains(ImageUsageFlags::COLOR_ATTACHMENT)
    );

    let r16_depth = expect_image_desc(53, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, false, false);
    assert_eq!(r16_depth.format, PixelFormat::D16Unorm);
    assert!(
        r16_depth
            .usage
            .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    );

    let d32s8 = expect_image_desc(19, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, false, false);
    assert_eq!(d32s8.format, PixelFormat::D32FloatS8X24Uint);

    let d24s8 = expect_image_desc(44, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, false, false);
    assert_eq!(d24s8.format, PixelFormat::D24UnormS8Uint);

    let d16s8 = expect_image_desc(118, 0, false, false);
    assert_eq!(d16s8.format, PixelFormat::D16UnormS8Uint);
    assert!(
        d16s8
            .usage
            .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    );
    assert!(!d16s8.usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));
}

#[test]
fn lazy_materialization_defers_gpu_allocations_until_submit_or_present_and_releases_cleanly() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev);

    let heap_props = D3D12HeapProperties {
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        ..D3D12HeapProperties::default()
    };
    let tex_desc = tex2d_desc(28, 0);
    let buf_desc = buffer_desc(4096);
    let mut out = 0u64;
    let unused_tex = create_com_obj(
        &module,
        dev,
        27,
        &[
            ptr_u64(&raw const heap_props),
            0,
            ptr_u64(&raw const tex_desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let used_tex = create_placed_resource_x(&module, dev, 0x0000_0500_0000_0000, &tex_desc);
    let unused_buf = create_placed_resource_x(&module, dev, 0x0000_0500_0010_0000, &buf_desc);
    let used_buf_a = create_placed_resource_x(&module, dev, 0x0000_0500_0020_0000, &buf_desc);
    let used_buf_b = create_placed_resource_x(&module, dev, 0x0000_0500_0030_0000, &buf_desc);

    assert_eq!(alloc_counts(&mock), (0, 0, 0, 0));

    module.release_com(unused_tex.iface_id, unused_tex.handle);
    module.release_com(unused_buf.iface_id, unused_buf.handle);
    assert_eq!(alloc_counts(&mock), (0, 0, 0, 0));

    let src_proxy = make_proxy(ComInterfaceId::D3D12Resource, used_buf_a.handle);
    let dst_proxy = make_proxy(ComInterfaceId::D3D12Resource, used_buf_b.handle);
    ok_slot(
        &module,
        cmd,
        15,
        &[
            ptr_u64(&raw const dst_proxy),
            0,
            ptr_u64(&raw const src_proxy),
            0,
            256,
        ],
    );
    execute_cmd(&module, queue, cmd);
    assert_eq!(alloc_counts(&mock), (2, 0, 0, 0));
    assert!(resource_gpu_buffer(&module, used_buf_a.handle).is_some());
    assert!(resource_gpu_buffer(&module, used_buf_b.handle).is_some());
    assert!(resource_gpu_image(&module, used_tex.handle).is_none());

    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, used_tex.handle);
    let tex_ptrs = [ptr_u64(&raw const tex_proxy)];
    let plane = D3D12PresentPlaneParameters {
        token: 0,
        resource_count: 1,
        pad0: 0,
        pp_resources: ptr_u64(tex_ptrs.as_ptr()),
    };
    ok_slot(&module, queue, 32, &[1, ptr_u64(&raw const plane), 0]);
    assert_eq!(alloc_counts(&mock), (2, 0, 1, 0));
    assert!(resource_gpu_image(&module, used_tex.handle).is_some());

    for obj in [used_tex, used_buf_a, used_buf_b, cmd, alloc, queue, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    assert_eq!(alloc_counts(&mock), (2, 2, 1, 1));
}

#[test]
fn placed_images_at_same_va_alias_image_handle_with_refcounting() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev);

    let unorm = tex2d_desc(28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let srgb = tex2d_desc(29, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let mut diff_dim = unorm;
    diff_dim.width = 128;
    let mut buf_desc = unorm;
    buf_desc.dimension = D3D12_RESOURCE_DIMENSION_BUFFER;

    assert!(images_can_alias_with_dsv(&unorm, false, &srgb, false));
    assert!(!images_can_alias_with_dsv(&unorm, false, &diff_dim, false));
    assert!(!images_can_alias_with_dsv(&unorm, false, &buf_desc, false));

    let shared_va = 0x0000_0400_0000_0000u64;
    let res_unorm = create_placed_resource_x(&module, dev, shared_va, &unorm);
    let res_srgb = create_placed_resource_x(&module, dev, shared_va, &srgb);
    let res_diff = create_placed_resource_x(&module, dev, shared_va, &diff_dim);
    assert_eq!(alloc_counts(&mock), (0, 0, 0, 0));

    let heap_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 3,
        flags: 0,
        node_mask: 0,
    };
    let mut out = 0u64;
    let rtv_heap = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out)],
    );
    let rtv_base = module
        .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
        .return_value;
    assert_ne!(rtv_base, 0);
    let inc = module
        .invoke_com(
            dev.iface_id,
            dev.handle,
            15,
            &[u64::from(D3D12_DESCRIPTOR_HEAP_TYPE_RTV)],
        )
        .return_value;
    let clear_color = [0.1f32, 0.2, 0.3, 1.0];
    for (idx, res) in [res_unorm, res_srgb, res_diff].into_iter().enumerate() {
        let proxy = make_proxy(ComInterfaceId::D3D12Resource, res.handle);
        let rtv_h = rtv_base + u64::try_from(idx).unwrap_or(0) * inc;
        ok_slot(&module, dev, 20, &[ptr_u64(&raw const proxy), 0, rtv_h]);
        ok_slot(
            &module,
            cmd,
            52,
            &[rtv_h, ptr_u64(clear_color.as_ptr()), 0, 0],
        );
    }
    execute_cmd(&module, queue, cmd);

    let Some(img_unorm) = resource_gpu_image(&module, res_unorm.handle) else {
        panic!("missing gpu_image on unorm resource");
    };
    let Some(img_srgb) = resource_gpu_image(&module, res_srgb.handle) else {
        panic!("missing gpu_image on srgb resource");
    };
    let Some(img_diff) = resource_gpu_image(&module, res_diff.handle) else {
        panic!("missing gpu_image on diff resource");
    };
    assert_eq!(img_unorm, img_srgb);
    assert_ne!(img_unorm, img_diff);
    assert_eq!(alloc_counts(&mock), (0, 0, 2, 0));

    module.release_com(res_unorm.iface_id, res_unorm.handle);
    assert_eq!(alloc_counts(&mock), (0, 0, 2, 0));

    module.release_com(res_srgb.iface_id, res_srgb.handle);
    assert_eq!(alloc_counts(&mock), (0, 0, 2, 1));

    module.release_com(res_diff.iface_id, res_diff.handle);
    for obj in [rtv_heap, cmd, alloc, queue, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    assert_eq!(alloc_counts(&mock), (0, 0, 2, 2));
}

#[test]
fn placed_buffers_at_same_va_and_size_alias_buffer_handle_with_refcounting() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev);

    let shared_va = 0x0000_0600_0000_0000u64;
    let desc_4k = buffer_desc(4096);
    let desc_8k = buffer_desc(8192);
    let buf_a = create_placed_resource_x(&module, dev, shared_va, &desc_4k);
    let buf_b = create_placed_resource_x(&module, dev, shared_va, &desc_4k);
    let buf_diff = create_placed_resource_x(&module, dev, shared_va, &desc_8k);
    assert_eq!(alloc_counts(&mock), (0, 0, 0, 0));

    let proxy_a = make_proxy(ComInterfaceId::D3D12Resource, buf_a.handle);
    let proxy_b = make_proxy(ComInterfaceId::D3D12Resource, buf_b.handle);
    let proxy_diff = make_proxy(ComInterfaceId::D3D12Resource, buf_diff.handle);
    for dst in [&proxy_b, &proxy_diff] {
        ok_slot(
            &module,
            cmd,
            15,
            &[ptr_u64(dst), 0, ptr_u64(&raw const proxy_a), 0, 64],
        );
    }
    execute_cmd(&module, queue, cmd);

    let (Some(gpu_a), Some(gpu_b), Some(gpu_diff)) = (
        resource_gpu_buffer(&module, buf_a.handle),
        resource_gpu_buffer(&module, buf_b.handle),
        resource_gpu_buffer(&module, buf_diff.handle),
    ) else {
        panic!("missing materialized gpu_buffer handles");
    };
    assert_eq!(gpu_a, gpu_b);
    assert_ne!(gpu_a, gpu_diff);
    assert_eq!(alloc_counts(&mock), (2, 0, 0, 0));

    module.release_com(buf_a.iface_id, buf_a.handle);
    assert_eq!(alloc_counts(&mock), (2, 0, 0, 0));
    module.release_com(buf_b.iface_id, buf_b.handle);
    assert_eq!(alloc_counts(&mock), (2, 1, 0, 0));
    module.release_com(buf_diff.iface_id, buf_diff.handle);
    for obj in [cmd, alloc, queue, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    assert_eq!(alloc_counts(&mock), (2, 2, 0, 0));
}
