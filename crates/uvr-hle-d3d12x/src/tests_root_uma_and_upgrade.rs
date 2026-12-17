// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BufferHandle, DescriptorResourceRef, GraphicsBackendConsumer, ImageHandle, ImageUsageFlags,
    PipelineResolverFactoryConsumer, RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
    D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::{D3D12ComputePipelineStateDescRaw, D3D12GraphicsPipelineStateDescRaw};
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

fn make_guest_buffer(bytes: &[u8]) -> GuestBuffer {
    let buf = match GuestBuffer::new_zeroed(bytes.len()) {
        Ok(b) => b,
        Err(err) => panic!("guest buffer alloc failed: {err}"),
    };
    assert!(buf.write_at(0, bytes));
    buf
}

pub(crate) fn create_queue_alloc_cmd(
    module: &D3D12XModule,
    dev: CreatedComObject,
    pso: Option<CreatedComObject>,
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
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_p = pso.map(|p| make_proxy(ComInterfaceId::D3D12PipelineState, p.handle));
    let pso_ptr = pso_p.as_ref().map_or(0, |p| ptr_u64(&raw const *p));
    let cmd = create_com_obj(
        module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_p),
            pso_ptr,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    (q, alloc, cmd)
}

pub(crate) fn create_heap(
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

pub(crate) fn execute_cmd(module: &D3D12XModule, queue: CreatedComObject, cmd: CreatedComObject) {
    ok_slot(module, cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(module, queue, 10, &[1, ptr_u64(lists.as_ptr())]);
}

pub(crate) fn resource_gpu_image(
    module: &D3D12XModule,
    res_handle: u64,
) -> Option<(ImageHandle, ImageUsageFlags)> {
    let Ok(tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    tables
        .resources
        .get(&res_handle)
        .and_then(|r| r.gpu_image.map(|img| (img, r.gpu_image_usage)))
}

#[test]
fn sampled_first_texture_upgrades_to_color_attachment_with_placed_alias_and_reclaims_old_image() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, None);

    let shared_va = 0x0000_0700_0000_0000u64;
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 128,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        flags: 0,
        ..D3D12ResourceDesc::default()
    };
    let mut out = 0u64;
    let tex_a = create_com_obj(
        &module,
        dev,
        133,
        &[
            shared_va,
            ptr_u64(&raw const desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let tex_b = create_com_obj(
        &module,
        dev,
        133,
        &[
            shared_va,
            ptr_u64(&raw const desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );

    assert!(ensure_resource_backing_gpu(&module.inner, tex_a.handle).is_ok());
    assert!(ensure_resource_backing_gpu(&module.inner, tex_b.handle).is_ok());
    let Some((initial_img, initial_usage)) = resource_gpu_image(&module, tex_a.handle) else {
        panic!("missing initial gpu_image");
    };
    assert_eq!(
        resource_gpu_image(&module, tex_b.handle),
        Some((initial_img, initial_usage))
    );
    assert!(!initial_usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));

    let (rtv_heap, rtv_h, _) = create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let tex_a_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex_a.handle);
    ok_slot(
        &module,
        dev,
        20,
        &[ptr_u64(&raw const tex_a_proxy), 0, rtv_h],
    );
    let color = [0.25f32, 0.5, 0.75, 1.0];
    ok_slot(&module, cmd, 52, &[rtv_h, ptr_u64(color.as_ptr()), 0, 0]);
    execute_cmd(&module, queue, cmd);

    let Some((upgraded_img, upgraded_usage)) = resource_gpu_image(&module, tex_a.handle) else {
        panic!("missing upgraded gpu_image");
    };
    assert_ne!(upgraded_img, initial_img);
    assert!(upgraded_usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));
    assert_eq!(
        resource_gpu_image(&module, tex_b.handle),
        Some((upgraded_img, upgraded_usage))
    );

    {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        assert_eq!(guard.created_images, 2);
        assert_eq!(guard.destroyed_images, 1);
        assert!(
            guard
                .created_image_usages
                .iter()
                .any(|&(h, u)| h == upgraded_img && u.contains(ImageUsageFlags::COLOR_ATTACHMENT))
        );
    }

    module.release_com(tex_a.iface_id, tex_a.handle);
    assert_eq!(mock.lock().map_or(0, |g| g.destroyed_images), 1);
    module.release_com(tex_b.iface_id, tex_b.handle);
    assert_eq!(mock.lock().map_or(0, |g| g.destroyed_images), 2);
    for obj in [rtv_heap, cmd, alloc, queue, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn transient_oom_does_not_permanently_latch_backing_failed() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rt = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    if let Ok(mut guard) = mock.lock() {
        guard.fail_next_alloc_oom = 1;
    }

    assert!(ensure_resource_backing_gpu(&module.inner, rt.handle).is_ok());
    assert!(resource_gpu_image(&module, rt.handle).is_none());

    assert!(ensure_resource_backing_gpu(&module.inner, rt.handle).is_ok());
    assert!(resource_gpu_image(&module, rt.handle).is_some());

    for obj in [rt, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn unresolved_pipeline_skips_unbounded_bindless_descriptor_heap_scan() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let vs = make_dummy_dxbc(&[(b"SHEX", b"unresolved_vs")]);
    let gfx_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    let pso = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const gfx_desc), 0, ptr_u64(&raw mut out)],
    );
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, Some(pso));
    let (srv_heap, cpu_base, gpu_base) = create_heap(
        &module,
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        64,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let tex = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(32, 32, 28, 0),
    );
    let tex_p = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    ok_slot(&module, dev, 18, &[ptr_u64(&raw const tex_p), 0, cpu_base]);

    ok_slot(&module, cmd, 36, &[0, gpu_base]);
    ok_slot(&module, cmd, 20, &[4]);
    ok_slot(&module, cmd, 12, &[3, 1, 0, 0]);
    execute_cmd(&module, queue, cmd);

    assert!(resource_gpu_image(&module, tex.handle).is_none());
    for obj in [tex, srv_heap, cmd, alloc, queue, pso, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

fn assert_raw_uma_root_view_binds(mock: &Mutex<MockGpuState>) {
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    let binds: Vec<_> = guard
        .submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b),
            _ => None,
        })
        .collect();
    assert_eq!(binds.len(), 2);
    assert!(!binds[0].is_compute);
    assert!(binds[1].is_compute);
    assert_eq!(binds[0].writes.len(), 3);
    assert_eq!(binds[1].writes.len(), 3);

    let staging_buf: BufferHandle = match binds[0].writes[0].resource {
        DescriptorResourceRef::Buffer { buffer, .. } => buffer,
        _ => panic!("expected staging buffer write"),
    };
    let Some(staging_bytes) = guard
        .uploads
        .iter()
        .find(|(buf, off, _)| *buf == staging_buf && *off == 0)
        .map(|(_, _, bytes)| bytes.as_slice())
    else {
        panic!("missing staging upload for raw UMA root views");
    };

    let expected_patterns: [(usize, u32, u8, usize); 6] = [
        (0, 0, 0x11, 128),
        (0, 1, 0x22, 256),
        (0, 2, 0x33, 64),
        (1, 0, 0x44, 96),
        (1, 1, 0x55, 160),
        (1, 2, 0x66, 80),
    ];
    for (bind_idx, slot, byte, min_len) in expected_patterns {
        let Some(write) = binds[bind_idx]
            .writes
            .iter()
            .find(|w| w.set == 0 && w.binding == slot)
        else {
            panic!("missing binding write for bind={bind_idx} slot={slot}");
        };
        let DescriptorResourceRef::Buffer {
            buffer,
            offset,
            range,
        } = write.resource
        else {
            panic!("expected buffer resource ref");
        };
        assert_eq!(buffer, staging_buf);
        assert!(range >= u64::try_from(min_len).unwrap_or(0));
        let off = usize::try_from(offset).unwrap_or(0);
        assert_eq!(
            &staging_bytes[off..off + min_len],
            vec![byte; min_len].as_slice()
        );
    }
}

#[test]
fn raw_uma_root_views_mirror_and_bind_on_graphics_and_compute_slots() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rt = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let (rtv_heap, rtv_h, _) = create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&module, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_h]);

    let vs = make_dummy_dxbc(&[(b"SHEX", b"root_uma_vs")]);
    let cs = make_dummy_dxbc(&[(b"SHEX", b"root_uma_cs")]);
    let gfx_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let comp_desc = D3D12ComputePipelineStateDescRaw {
        cs: bytecode_ref(&cs),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    let gfx_pso = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const gfx_desc), 0, ptr_u64(&raw mut out)],
    );
    let comp_pso = create_com_obj(
        &module,
        dev,
        11,
        &[ptr_u64(&raw const comp_desc), 0, ptr_u64(&raw mut out)],
    );
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, Some(gfx_pso));

    let gfx_cbv = make_guest_buffer(&[0x11u8; 128]);
    let gfx_srv = make_guest_buffer(&[0x22u8; 256]);
    let gfx_uav = make_guest_buffer(&[0x33u8; 64]);
    let comp_cbv = make_guest_buffer(&[0x44u8; 96]);
    let comp_srv = make_guest_buffer(&[0x55u8; 160]);
    let comp_uav = make_guest_buffer(&[0x66u8; 80]);

    ok_slot(&module, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&module, cmd, 20, &[4]);
    ok_slot(&module, cmd, 42, &[0, gfx_cbv.addr()]);
    ok_slot(&module, cmd, 44, &[1, gfx_srv.addr()]);
    ok_slot(&module, cmd, 46, &[2, gfx_uav.addr()]);
    ok_slot(&module, cmd, 12, &[3, 1, 0, 0]);

    let comp_p = make_proxy(ComInterfaceId::D3D12PipelineState, comp_pso.handle);
    ok_slot(&module, cmd, 25, &[ptr_u64(&raw const comp_p)]);
    ok_slot(&module, cmd, 41, &[0, comp_cbv.addr()]);
    ok_slot(&module, cmd, 43, &[1, comp_srv.addr()]);
    ok_slot(&module, cmd, 45, &[2, comp_uav.addr()]);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);

    execute_cmd(&module, queue, cmd);
    assert_raw_uma_root_view_binds(&mock);

    for obj in [cmd, alloc, queue, comp_pso, gfx_pso, rtv_heap, rt, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
