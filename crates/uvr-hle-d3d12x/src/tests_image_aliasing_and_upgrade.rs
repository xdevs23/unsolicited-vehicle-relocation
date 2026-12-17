// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BufferHandle, DescriptorResourceRef, GraphicsBackendConsumer, ImageHandle, ImageUsageFlags,
    PipelineResolverFactoryConsumer, PresentSurfaceProviderConsumer, RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12ConstantBufferViewDesc,
    D3D12PresentPlaneParameters, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_root_uma_and_upgrade::{
    create_heap, create_queue_alloc_cmd, execute_cmd, resource_gpu_image as image_info,
};

pub(crate) fn make_guest_buf(len: usize, fill: u8) -> GuestBuffer {
    let Ok(buf) = GuestBuffer::new_zeroed(len) else {
        panic!("guest buffer alloc failed");
    };
    assert!(buf.write_at(0, &vec![fill; len]));
    buf
}

pub(crate) fn setup_module(
    with_present: bool,
    with_resolver: bool,
) -> (D3D12XModule, Arc<Mutex<MockGpuState>>, CreatedComObject) {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    if with_present {
        module.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));
    }
    if with_resolver {
        module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    }
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    (module, mock, dev)
}

pub(crate) fn placed_tex(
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

pub(crate) fn mip_tex_desc(width: u64, height: u32, mips: u16, flags: u32) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        mip_levels: mips,
        ..tex2d_desc(width, height, 28, flags)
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

fn buffer_of(module: &D3D12XModule, handle: u64) -> Option<BufferHandle> {
    let Ok(tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    tables.resources.get(&handle).and_then(|r| r.gpu_buffer)
}

fn resource_va(module: &D3D12XModule, handle: u64) -> u64 {
    let Ok(tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    tables.resources.get(&handle).map_or(0, |r| r.gpu_va)
}

pub(crate) fn sync_state(module: &D3D12XModule, dev_h: u64, img: ImageHandle) -> (bool, bool) {
    let Ok(tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    tables
        .devices
        .get(&dev_h)
        .and_then(|d| d.image_sync.get(&img))
        .map_or((false, false), |s| (s.gpu_written, s.cpu_image_dirty))
}

pub(crate) fn release_objs(module: &D3D12XModule, objs: &[CreatedComObject]) {
    for &obj in objs {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn placed_srv_at_committed_rtv_uav_va_shares_single_image_with_uav_and_rtv_usage() {
    let (module, mock, dev) = setup_module(false, false);
    let flags =
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let committed = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(128, 128, 28, flags),
    );
    let va = resource_va(&module, committed.handle);
    assert_ne!(va, 0);
    let placed_srv = placed_tex(&module, dev, va, &tex2d_desc(128, 128, 28, 0));

    assert!(ensure_resource_backing_gpu(&module.inner, placed_srv.handle).is_ok());
    assert!(ensure_resource_backing_gpu(&module.inner, committed.handle).is_ok());

    let (Some((srv_img, srv_usage)), Some((comm_img, comm_usage))) = (
        image_info(&module, placed_srv.handle),
        image_info(&module, committed.handle),
    ) else {
        panic!("missing materialized images");
    };
    assert_eq!(srv_img, comm_img);
    assert!(srv_usage.contains(ImageUsageFlags::COLOR_ATTACHMENT | ImageUsageFlags::STORAGE));
    assert_eq!(srv_usage, comm_usage);
    assert_eq!(mock.lock().map_or(0, |g| g.created_images), 1);

    module.release_com(placed_srv.iface_id, placed_srv.handle);
    assert_eq!(mock.lock().map_or(0, |g| g.destroyed_images), 0);
    module.release_com(committed.iface_id, committed.handle);
    assert_eq!(mock.lock().map_or(0, |g| g.destroyed_images), 1);
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn late_uav_rtv_sibling_upgrades_existing_image_in_place_without_splitting() {
    let (module, mock, dev) = setup_module(false, false);
    let va = 0x0000_0800_0000_0000u64;

    let srv_first = placed_tex(&module, dev, va, &tex2d_desc(64, 64, 28, 0));
    assert!(ensure_resource_backing_gpu(&module.inner, srv_first.handle).is_ok());
    let Some((initial_img, initial_usage)) = image_info(&module, srv_first.handle) else {
        panic!("missing initial image");
    };
    assert!(!initial_usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));
    assert!(!initial_usage.contains(ImageUsageFlags::STORAGE));

    let flags =
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let late_rtv_uav = placed_tex(&module, dev, va, &tex2d_desc(64, 64, 28, flags));
    assert!(ensure_resource_backing_gpu(&module.inner, late_rtv_uav.handle).is_ok());

    let (Some((srv_img, srv_usage)), Some((uav_img, uav_usage))) = (
        image_info(&module, srv_first.handle),
        image_info(&module, late_rtv_uav.handle),
    ) else {
        panic!("missing upgraded images");
    };
    assert_ne!(srv_img, initial_img);
    assert_eq!(srv_img, uav_img);
    assert!(uav_usage.contains(ImageUsageFlags::COLOR_ATTACHMENT | ImageUsageFlags::STORAGE));
    assert_eq!(srv_usage, uav_usage);
    assert_eq!(mock.lock().map_or(0, |g| g.created_images), 2);
    assert_eq!(mock.lock().map_or(0, |g| g.destroyed_images), 1);

    module.release_com(srv_first.iface_id, srv_first.handle);
    assert_eq!(mock.lock().map_or(0, |g| g.destroyed_images), 1);
    module.release_com(late_rtv_uav.iface_id, late_rtv_uav.handle);
    assert_eq!(mock.lock().map_or(0, |g| g.destroyed_images), 2);
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn present_x_does_not_force_color_attachment_upgrade_on_uav_backbuffer() {
    let (module, mock, dev) = setup_module(true, false);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, None);
    let uav_desc = tex2d_desc(128, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let backbuf = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &uav_desc);
    let src = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(128, 64, 28, 0),
    );
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, backbuf.handle);
    let src_p = make_proxy(ComInterfaceId::D3D12Resource, src.handle);
    ok_slot(
        &module,
        cmd,
        17,
        &[ptr_u64(&raw const dst_p), ptr_u64(&raw const src_p)],
    );
    execute_cmd(&module, queue, cmd);

    let Some((img_before, usage_before)) = image_info(&module, backbuf.handle) else {
        panic!("missing backbuffer image");
    };
    assert!(!usage_before.contains(ImageUsageFlags::COLOR_ATTACHMENT));

    let backbuf_ptrs = [ptr_u64(&raw const dst_p)];
    let plane = D3D12PresentPlaneParameters {
        token: 1,
        resource_count: 1,
        pad0: 0,
        pp_resources: ptr_u64(backbuf_ptrs.as_ptr()),
    };
    ok_slot(&module, queue, 32, &[1, ptr_u64(&raw const plane), 0]);

    assert_eq!(
        image_info(&module, backbuf.handle).map(|(i, _)| i),
        Some(img_before)
    );
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    assert_eq!(guard.created_images, 2);
    assert_eq!(guard.destroyed_images, 0);
    assert_eq!(guard.presented_images, vec![img_before]);
    drop(guard);
    release_objs(&module, &[src, backbuf, cmd, alloc, queue, dev]);
}

#[test]
fn upgrade_of_gpu_written_uma_image_copies_all_mips_and_keeps_cpu_clean() {
    let (module, mock, dev) = setup_module(false, false);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, None);
    let uma_backing = make_guest_buf(65_536, 0);
    let dst = placed_tex(
        &module,
        dev,
        uma_backing.addr(),
        &mip_tex_desc(64, 32, 3, 0),
    );
    let src = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &mip_tex_desc(64, 32, 3, 0),
    );
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, dst.handle);
    let src_p = make_proxy(ComInterfaceId::D3D12Resource, src.handle);
    ok_slot(
        &module,
        cmd,
        17,
        &[ptr_u64(&raw const dst_p), ptr_u64(&raw const src_p)],
    );
    execute_cmd(&module, queue, cmd);

    let Some((old_img, _)) = image_info(&module, dst.handle) else {
        panic!("missing old image");
    };
    assert_eq!(sync_state(&module, dev.handle, old_img), (true, false));
    if let Ok(mut guard) = mock.lock() {
        guard.submitted_ops.clear();
    }

    let rtv_desc = mip_tex_desc(64, 32, 3, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rtv_sibling = placed_tex(&module, dev, uma_backing.addr(), &rtv_desc);
    assert!(ensure_resource_backing_gpu(&module.inner, rtv_sibling.handle).is_ok());

    let Some((new_img, _)) = image_info(&module, dst.handle) else {
        panic!("missing upgraded image");
    };
    assert_ne!(new_img, old_img);
    assert_eq!(
        image_info(&module, rtv_sibling.handle).map(|(i, _)| i),
        Some(new_img)
    );
    assert_eq!(sync_state(&module, dev.handle, new_img), (true, false));

    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    let copies: Vec<_> = guard
        .submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::CopyImage(c) => Some(*c),
            _ => None,
        })
        .collect();
    assert_eq!(copies.len(), 3);
    for (mip, expected) in [[64, 32, 1], [32, 16, 1], [16, 8, 1]]
        .into_iter()
        .enumerate()
    {
        let Ok(mip_u32) = u32::try_from(mip) else {
            panic!("mip index {mip} exceeds u32");
        };
        assert_eq!((copies[mip].src, copies[mip].dst), (old_img, new_img));
        assert_eq!(
            (copies[mip].src_mip, copies[mip].dst_mip),
            (mip_u32, mip_u32)
        );
        assert_eq!(copies[mip].extent, expected);
    }
    drop(guard);
    release_objs(&module, &[rtv_sibling, src, dst, cmd, alloc, queue, dev]);
    drop(uma_backing);
}

fn assert_slot_priority(
    mock: &Mutex<MockGpuState>,
    table_gpu_buf: BufferHandle,
    root_res_gpu_buf: BufferHandle,
) {
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    let Some(bind) = guard.submitted_ops.iter().find_map(|op| match op {
        RecordedGpuOp::BindDescriptors(b) => Some(b),
        _ => None,
    }) else {
        panic!("missing BindDescriptors op");
    };
    let bound_buf = |slot: u32| {
        bind.writes
            .iter()
            .find(|w| w.set == 0 && w.binding == slot)
            .and_then(|w| match w.resource {
                DescriptorResourceRef::Buffer { buffer, .. } => Some(buffer),
                _ => None,
            })
    };
    assert_eq!(bound_buf(0), Some(table_gpu_buf));
    assert_eq!(bound_buf(1), Some(root_res_gpu_buf));
    let slot2 = bound_buf(2);
    assert!(slot2.is_some() && slot2 != Some(table_gpu_buf) && slot2 != Some(root_res_gpu_buf));
}

#[test]
fn raw_uma_root_view_fills_unbound_slots_without_clobbering_descriptor_table() {
    let (module, mock, dev) = setup_module(false, true);
    let rt_desc = tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &rt_desc);
    let table_buf = committed_resource(&module, dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc(256));
    let root_res_buf = committed_resource(&module, dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc(256));

    let (rtv_heap, rtv_h, _) = create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&module, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_h]);

    let (cbv_heap, cbv_host, cbv_shader) = create_heap(
        &module,
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let inc = module
        .invoke_com(
            dev.iface_id,
            dev.handle,
            15,
            &[u64::from(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)],
        )
        .return_value;
    let cbv_desc = D3D12ConstantBufferViewDesc {
        buffer_location: resource_va(&module, table_buf.handle),
        size_in_bytes: 256,
        pad0: 0,
    };
    ok_slot(&module, dev, 17, &[ptr_u64(&raw const cbv_desc), cbv_host]);
    ok_slot(
        &module,
        dev,
        17,
        &[ptr_u64(&raw const cbv_desc), cbv_host + inc],
    );

    let vs = make_dummy_dxbc(&[(b"SHEX", b"prio_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    let pso = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
    );
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, Some(pso));

    let raw_uma_0 = make_guest_buf(128, 0xAA);
    let raw_uma_2 = make_guest_buf(128, 0xBB);
    ok_slot(&module, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&module, cmd, 20, &[4]);
    ok_slot(&module, cmd, 44, &[0, raw_uma_0.addr()]);
    ok_slot(
        &module,
        cmd,
        42,
        &[1, resource_va(&module, root_res_buf.handle)],
    );
    ok_slot(&module, cmd, 44, &[2, raw_uma_2.addr()]);
    ok_slot(&module, cmd, 36, &[0, cbv_shader]);
    ok_slot(&module, cmd, 12, &[3, 1, 0, 0]);
    execute_cmd(&module, queue, cmd);

    let (Some(table_gpu), Some(root_gpu)) = (
        buffer_of(&module, table_buf.handle),
        buffer_of(&module, root_res_buf.handle),
    ) else {
        panic!("missing materialized buffers");
    };
    assert_slot_priority(&mock, table_gpu, root_gpu);
    release_objs(
        &module,
        &[
            cmd,
            alloc,
            queue,
            pso,
            cbv_heap,
            rtv_heap,
            root_res_buf,
            table_buf,
            rt,
            dev,
        ],
    );
    drop(raw_uma_0);
    drop(raw_uma_2);
}
