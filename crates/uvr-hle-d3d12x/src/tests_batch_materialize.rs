// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{GraphicsBackendConsumer, RecordedGpuOp};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    D3D12CommandQueueDesc, D3D12HeapProperties, D3D12PlacedSubresourceFootprint, D3D12ResourceDesc,
    D3D12SubresourceFootprint, D3D12TextureCopyLocationRaw, DxgiSampleDesc,
};
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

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

fn tex2d_desc() -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 16,
        height: 16,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        ..D3D12ResourceDesc::default()
    }
}

fn ok_slot(module: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) {
    let outcome = module.invoke_com(obj.iface_id, obj.handle, slot, args);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
}

fn create_committed_res(
    module: &D3D12XModule,
    dev: CreatedComObject,
    desc: &D3D12ResourceDesc,
) -> CreatedComObject {
    let heap = D3D12HeapProperties {
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        ..D3D12HeapProperties::default()
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        27,
        &[
            ptr_u64(&raw const heap),
            0,
            ptr_u64(desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    )
}

fn create_placed_res_x(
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

fn execute_cmd(
    module: &D3D12XModule,
    queue: CreatedComObject,
    cmd: CreatedComObject,
    live_guest_mem: bool,
) {
    ok_slot(module, cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    let ctx = ComInvokeContext {
        has_host_allocator: live_guest_mem,
        ..ComInvokeContext::default()
    };
    let outcome = module.invoke_com_with_context(
        queue.iface_id,
        queue.handle,
        10,
        &[1, ptr_u64(lists.as_ptr())],
        ctx,
    );
    let uvr_runtime_core::ComInvokeOutcome::Completed(call) = outcome else {
        panic!("ExecuteCommandLists must complete synchronously");
    };
    assert_eq!(call.return_value, HRESULT_S_OK);
}

#[test]
fn batched_materialization_creates_multiple_buffers_in_one_batch() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let mock = MockGpuHandle::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev);

    let desc = buffer_desc(256);
    let b1 = create_committed_res(&module, dev, &desc);
    let b2 = create_committed_res(&module, dev, &desc);
    let b3 = create_committed_res(&module, dev, &desc);
    let b4 = create_committed_res(&module, dev, &desc);

    let p1 = make_proxy(ComInterfaceId::D3D12Resource, b1.handle);
    let p2 = make_proxy(ComInterfaceId::D3D12Resource, b2.handle);
    let p3 = make_proxy(ComInterfaceId::D3D12Resource, b3.handle);
    let p4 = make_proxy(ComInterfaceId::D3D12Resource, b4.handle);

    ok_slot(
        &module,
        cmd,
        15,
        &[ptr_u64(&raw const p2), 0, ptr_u64(&raw const p1), 0, 128],
    );
    ok_slot(
        &module,
        cmd,
        15,
        &[ptr_u64(&raw const p4), 0, ptr_u64(&raw const p3), 0, 128],
    );

    execute_cmd(&module, queue, cmd, false);

    let snap = mock.snapshot();
    assert_eq!(snap.created_buffers, 4);
    assert_eq!(snap.create_buffers_batch_sizes, vec![4]);
    let copy_count = snap
        .submitted_ops
        .iter()
        .filter(|op| matches!(op, RecordedGpuOp::CopyBuffer(_)))
        .count();
    assert_eq!(copy_count, 2);

    for obj in [b4, b3, b2, b1, cmd, alloc, queue, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn batched_materialization_deduplicates_placed_va_aliased_buffers() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let mock = MockGpuHandle::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev);

    let desc = buffer_desc(512);
    let shared_va = 0x2000_0000u64;
    let alias_a = create_placed_res_x(&module, dev, shared_va, &desc);
    let alias_b = create_placed_res_x(&module, dev, shared_va, &desc);
    let distinct = create_placed_res_x(&module, dev, 0x2001_0000u64, &desc);

    let pa = make_proxy(ComInterfaceId::D3D12Resource, alias_a.handle);
    let pb = make_proxy(ComInterfaceId::D3D12Resource, alias_b.handle);
    let pd = make_proxy(ComInterfaceId::D3D12Resource, distinct.handle);

    ok_slot(
        &module,
        cmd,
        15,
        &[ptr_u64(&raw const pd), 0, ptr_u64(&raw const pa), 0, 256],
    );
    ok_slot(
        &module,
        cmd,
        15,
        &[ptr_u64(&raw const pd), 256, ptr_u64(&raw const pb), 0, 256],
    );

    execute_cmd(&module, queue, cmd, false);

    let snap = mock.snapshot();
    assert_eq!(snap.created_buffers, 2);
    assert_eq!(snap.destroyed_buffers, 0);
    assert_eq!(snap.create_buffers_batch_sizes, vec![2]);

    let (_, buf_a) = module
        .inner
        .tables
        .get_resource_buffer(alias_a.handle)
        .unwrap_or((None, None));
    let (_, buf_b) = module
        .inner
        .tables
        .get_resource_buffer(alias_b.handle)
        .unwrap_or((None, None));
    assert!(buf_a.is_some());
    assert_eq!(buf_a, buf_b);

    module.release_com(alias_a.iface_id, alias_a.handle);
    assert_eq!(mock.snapshot().destroyed_buffers, 0);
    module.release_com(alias_b.iface_id, alias_b.handle);
    assert_eq!(mock.snapshot().destroyed_buffers, 1);

    for obj in [distinct, cmd, alloc, queue, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn batched_materialization_handles_mixed_buffers_and_images() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let mock = MockGpuHandle::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev);

    let b1 = create_committed_res(&module, dev, &buffer_desc(4096));
    let b2 = create_committed_res(&module, dev, &buffer_desc(4096));
    let tex = create_committed_res(&module, dev, &tex2d_desc());

    let p1 = make_proxy(ComInterfaceId::D3D12Resource, b1.handle);
    let p2 = make_proxy(ComInterfaceId::D3D12Resource, b2.handle);
    let pt = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);

    ok_slot(
        &module,
        cmd,
        15,
        &[ptr_u64(&raw const p2), 0, ptr_u64(&raw const p1), 0, 256],
    );

    let dst_loc = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const pt),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint::default(),
    };
    let src_loc = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const p2),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint {
            offset: 0,
            footprint: D3D12SubresourceFootprint {
                format: 28,
                width: 16,
                height: 16,
                depth: 1,
                row_pitch: 256,
            },
            pad0: 0,
        },
    };
    ok_slot(
        &module,
        cmd,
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

    execute_cmd(&module, queue, cmd, false);

    let snap = mock.snapshot();
    assert_eq!(snap.created_buffers, 2);
    assert_eq!(snap.create_buffers_batch_sizes, vec![2]);
    assert_eq!(snap.created_images, 1);

    for obj in [tex, b2, b1, cmd, alloc, queue, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn execute_prepared_submission_batches_multiple_buffer_flushes() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let mock = MockGpuHandle::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev);

    let Ok(guest_a) = GuestBuffer::new_zeroed(256) else {
        panic!("guest_a allocation failed");
    };
    let Ok(guest_b) = GuestBuffer::new_zeroed(256) else {
        panic!("guest_b allocation failed");
    };
    let Ok(guest_dst) = GuestBuffer::new_zeroed(512) else {
        panic!("guest_dst allocation failed");
    };
    assert!(guest_a.write_at(0, &[0x11u8; 256]));
    assert!(guest_b.write_at(0, &[0x22u8; 256]));

    let res_a = create_placed_res_x(&module, dev, guest_a.addr(), &buffer_desc(256));
    let res_b = create_placed_res_x(&module, dev, guest_b.addr(), &buffer_desc(256));
    let res_dst = create_placed_res_x(&module, dev, guest_dst.addr(), &buffer_desc(512));

    let pa = make_proxy(ComInterfaceId::D3D12Resource, res_a.handle);
    let pb = make_proxy(ComInterfaceId::D3D12Resource, res_b.handle);
    let pd = make_proxy(ComInterfaceId::D3D12Resource, res_dst.handle);

    ok_slot(
        &module,
        cmd,
        15,
        &[ptr_u64(&raw const pd), 0, ptr_u64(&raw const pa), 0, 256],
    );
    ok_slot(
        &module,
        cmd,
        15,
        &[ptr_u64(&raw const pd), 256, ptr_u64(&raw const pb), 0, 256],
    );

    execute_cmd(&module, queue, cmd, true);

    let snap = mock.snapshot();
    assert_eq!(snap.create_buffers_batch_sizes, vec![3]);
    assert_eq!(snap.upload_buffers_batch_sizes, vec![2]);
    assert_eq!(snap.uploads.len(), 2);

    for obj in [res_dst, res_b, res_a, cmd, alloc, queue, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn batched_materialization_creates_and_deduplicates_images_in_one_batch() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let mock = MockGpuHandle::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev);

    let desc = tex2d_desc();
    let shared_va = 0x3000_0000u64;
    let alias_a = create_placed_res_x(&module, dev, shared_va, &desc);
    let alias_b = create_placed_res_x(&module, dev, shared_va, &desc);
    let distinct_c = create_placed_res_x(&module, dev, 0x3001_0000u64, &desc);
    let distinct_d = create_placed_res_x(&module, dev, 0x3002_0000u64, &desc);

    let pa = make_proxy(ComInterfaceId::D3D12Resource, alias_a.handle);
    let pb = make_proxy(ComInterfaceId::D3D12Resource, alias_b.handle);
    let pc = make_proxy(ComInterfaceId::D3D12Resource, distinct_c.handle);
    let pd = make_proxy(ComInterfaceId::D3D12Resource, distinct_d.handle);

    ok_slot(
        &module,
        cmd,
        17,
        &[ptr_u64(&raw const pc), ptr_u64(&raw const pa)],
    );
    ok_slot(
        &module,
        cmd,
        17,
        &[ptr_u64(&raw const pd), ptr_u64(&raw const pb)],
    );

    execute_cmd(&module, queue, cmd, false);

    let snap = mock.snapshot();
    assert_eq!(snap.created_images, 3);
    assert_eq!(snap.destroyed_images, 0);
    assert_eq!(snap.create_images_batch_sizes, vec![3]);

    module.release_com(alias_a.iface_id, alias_a.handle);
    assert_eq!(mock.snapshot().destroyed_images, 0);
    module.release_com(alias_b.iface_id, alias_b.handle);
    assert_eq!(mock.snapshot().destroyed_images, 1);

    for obj in [distinct_d, distinct_c, cmd, alloc, queue, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
