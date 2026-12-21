// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BindDescriptorsOp, BufferHandle, DescriptorBindingWrite, DescriptorResourceRef, ImageHandle,
    RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use super::{buf, create_exec_objects, heap, setup_mock, tex};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12ConstantBufferViewDesc, D3D12DescriptorHeapDesc, descriptor_increment_size,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::HRESULT_S_OK;
use crate::state::CbvSrvUavDescriptor;
use crate::tests::mock_gfx::MockGpuState;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};

const LIVE_CTX: ComInvokeContext = ComInvokeContext {
    has_host_allocator: true,
    host_alloc_result: None,
    com_alloc_result: None,
    guest_callback_result: None,
};

fn ok_live(m: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) {
    let outcome = m.invoke_com_with_context(obj.iface_id, obj.handle, slot, args, LIVE_CTX);
    let ComInvokeOutcome::Completed(done) = outcome else {
        panic!("expected completed outcome for live slot {slot}");
    };
    assert_eq!(done.return_value, HRESULT_S_OK);
}

fn new_guest_buf(len: usize) -> GuestBuffer {
    match GuestBuffer::new_zeroed(len) {
        Ok(b) => b,
        Err(err) => panic!("guest buffer allocation failed: {err}"),
    }
}

fn create_live_sv_heap(
    m: &D3D12XModule,
    dev: CreatedComObject,
    num_descriptors: u32,
    backing: &GuestBuffer,
) -> (CreatedComObject, u64, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let mut out = 0u64;
    let args = [ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)];
    let created = m.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        14,
        &args,
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(backing.addr()),
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(done) = created else {
        panic!("expected completed descriptor heap creation");
    };
    assert_eq!(done.return_value, HRESULT_S_OK);
    let Some(obj) = done.created_object else {
        panic!("missing descriptor heap COM object");
    };
    let host_h = m.invoke_com(obj.iface_id, obj.handle, 9, &[]).return_value;
    let shader_h = m.invoke_com(obj.iface_id, obj.handle, 10, &[]).return_value;
    (obj, host_h, shader_h)
}

fn resource_gpu_buf(m: &D3D12XModule, handle: u64) -> BufferHandle {
    let Ok(t) = m.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(b) = t.resources.get(&handle).and_then(|r| r.gpu_buffer) else {
        panic!("missing GPU buffer for resource {handle}");
    };
    b
}

fn resource_gpu_img(m: &D3D12XModule, handle: u64) -> ImageHandle {
    let Ok(t) = m.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(i) = t.resources.get(&handle).and_then(|r| r.gpu_image) else {
        panic!("missing GPU image for resource {handle}");
    };
    i
}

fn submitted_binds(mock: &Arc<Mutex<MockGpuState>>) -> Vec<BindDescriptorsOp> {
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    guard
        .submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b.clone()),
            _ => None,
        })
        .collect()
}

fn assert_live_memcpy_results(
    m: &D3D12XModule,
    mock: &Arc<Mutex<MockGpuState>>,
    dev_h: u64,
    ring_gpu: u64,
    uma_addr: u64,
    uma_payload: &[u8],
    handles: (u64, u64, u64),
) {
    let (cb_h, srv_h, uav_h) = handles;
    {
        let Ok(t) = m.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        assert_eq!(
            DescriptorTableCache::new(&t, dev_h)
                .get_or_scan(&t, ring_gpu, true, None)
                .as_ref(),
            &[
                (
                    0,
                    CbvSrvUavDescriptor::Buffer {
                        resource_handle: cb_h,
                        offset: 128,
                        size: 256,
                        is_uav: false,
                        stride: 0,
                    },
                ),
                (
                    1,
                    CbvSrvUavDescriptor::RawUmaBuffer {
                        gpu_va: uma_addr,
                        size: 64,
                        stride: 0,
                    },
                ),
                (
                    3,
                    CbvSrvUavDescriptor::Image {
                        resource_handle: srv_h,
                        is_uav: false,
                        view: None,
                    },
                ),
                (
                    4,
                    CbvSrvUavDescriptor::Image {
                        resource_handle: uav_h,
                        is_uav: true,
                        view: None,
                    },
                ),
            ]
        );
    }
    let staging_buf = {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        assert_eq!(guard.uploads.len(), 1);
        assert_eq!(guard.uploads[0].2, uma_payload);
        guard.uploads[0].0
    };
    let binds = submitted_binds(mock);
    assert_eq!(binds.len(), 1);
    assert_eq!(
        binds[0].writes,
        vec![
            DescriptorBindingWrite {
                set: 0,
                binding: 0,
                resource: DescriptorResourceRef::Buffer {
                    buffer: resource_gpu_buf(m, cb_h),
                    offset: 128,
                    range: 256,
                },
            },
            DescriptorBindingWrite {
                set: 0,
                binding: 1,
                resource: DescriptorResourceRef::Buffer {
                    buffer: staging_buf,
                    offset: 0,
                    range: 64,
                },
            },
            DescriptorBindingWrite {
                set: 1,
                binding: 3,
                resource: DescriptorResourceRef::Image {
                    image: resource_gpu_img(m, srv_h),
                    view: None,
                },
            },
            DescriptorBindingWrite {
                set: 3,
                binding: 4,
                resource: DescriptorResourceRef::Image {
                    image: resource_gpu_img(m, uav_h),
                    view: None,
                },
            },
        ]
    );
}

#[test]
fn live_guest_mem_memcpy_descriptors_with_null_slot_and_ring_stop() {
    let (m, mock, dev) = setup_mock();
    let rt = tex(&m, dev, 64, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let srv_tex = tex(&m, dev, 32, 0);
    let uav_tex = tex(&m, dev, 32, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let cb_buf = buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 4096, 0);
    let bleed_buf = buf(&m, dev, D3D12_HEAP_TYPE_DEFAULT, 1024, 0);

    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_h]);

    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let inc_usize = usize::try_from(inc).unwrap_or(32);
    let local_mem = new_guest_buf(6 * inc_usize);
    let ring_mem = new_guest_buf(8 * inc_usize);
    let uma_const = new_guest_buf(64);
    let uma_payload: Vec<u8> = (0u8..64).map(|i| i.wrapping_add(0x40)).collect();
    assert!(uma_const.write_at(0, &uma_payload));

    let (ring_heap, _, ring_gpu) = create_live_sv_heap(&m, dev, 8, &ring_mem);
    let cb_va = m
        .invoke_com(cb_buf.iface_id, cb_buf.handle, 11, &[])
        .return_value;
    let cbv0 = D3D12ConstantBufferViewDesc {
        buffer_location: cb_va + 128,
        size_in_bytes: 256,
        pad0: 0,
    };
    let cbv_uma = D3D12ConstantBufferViewDesc {
        buffer_location: uma_const.addr(),
        size_in_bytes: 64,
        pad0: 0,
    };
    let srv_p = make_proxy(ComInterfaceId::D3D12Resource, srv_tex.handle);
    let uav_p = make_proxy(ComInterfaceId::D3D12Resource, uav_tex.handle);
    let bleed_p = make_proxy(ComInterfaceId::D3D12Resource, bleed_buf.handle);

    ok_live(&m, dev, 17, &[ptr_u64(&raw const cbv0), local_mem.addr()]);
    ok_live(
        &m,
        dev,
        17,
        &[ptr_u64(&raw const cbv_uma), local_mem.addr() + inc],
    );
    ok_live(&m, dev, 18, &[0, 0, local_mem.addr() + 2 * inc]);
    ok_live(
        &m,
        dev,
        18,
        &[ptr_u64(&raw const srv_p), 0, local_mem.addr() + 3 * inc],
    );
    ok_live(
        &m,
        dev,
        19,
        &[ptr_u64(&raw const uav_p), 0, 0, local_mem.addr() + 4 * inc],
    );
    ok_live(
        &m,
        dev,
        18,
        &[ptr_u64(&raw const bleed_p), 0, local_mem.addr() + 5 * inc],
    );

    let Some(table_bytes) = local_mem.read_at(0, 5 * inc_usize) else {
        panic!("failed reading local descriptor bytes");
    };
    assert!(ring_mem.write_at(0, &table_bytes));
    let Some(bleed_bytes) = local_mem.read_at(5 * inc_usize, inc_usize) else {
        panic!("failed reading bleed descriptor bytes");
    };
    assert!(ring_mem.write_at(6 * inc_usize, &bleed_bytes));

    let [gfx_pso, comp_pso, queue, alloc, cmd] = create_exec_objects(&m, dev);
    ok_slot(&m, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&m, cmd, 20, &[4]);
    ok_slot(&m, cmd, 36, &[0, ring_gpu]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&m, cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    assert_live_memcpy_results(
        &m,
        &mock,
        dev.handle,
        ring_gpu,
        uma_const.addr(),
        &uma_payload,
        (cb_buf.handle, srv_tex.handle, uav_tex.handle),
    );

    for obj in [
        cmd, alloc, queue, comp_pso, gfx_pso, ring_heap, rtv_heap, bleed_buf, cb_buf, uav_tex,
        srv_tex, rt, dev,
    ] {
        m.release_com(obj.iface_id, obj.handle);
    }
}

fn assert_copied_live_views(
    m: &D3D12XModule,
    dev_h: u64,
    dst_host: u64,
    dst_shader: u64,
    inc: u64,
    expected_cbv: CbvSrvUavDescriptor,
    expected_srv: CbvSrvUavDescriptor,
) {
    let Ok(t) = m.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(dev_state) = t.devices.get(&dev_h) else {
        panic!("missing device state");
    };
    assert_eq!(
        dev_state.cbv_srv_uav_views.get(&dst_host),
        Some(&expected_cbv)
    );
    assert!(!dev_state.cbv_srv_uav_views.contains_key(&(dst_host + inc)));
    assert_eq!(
        dev_state.cbv_srv_uav_views.get(&(dst_host + 2 * inc)),
        Some(&expected_srv)
    );
    assert_eq!(
        dev_state.cbv_srv_uav_views.get(&(dst_host + 4 * inc)),
        Some(&expected_srv)
    );
    assert_eq!(
        DescriptorTableCache::new(&t, dev_h)
            .get_or_scan(&t, dst_shader, true, None)
            .as_ref(),
        &[(0, expected_cbv), (2, expected_srv)]
    );
}

#[test]
fn copy_descriptors_and_simple_copy_live_guest_memory_bytes() {
    let (m, _mock, dev) = setup_mock();
    let cb_buf = buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 2048, 0);
    let srv_tex = tex(&m, dev, 32, 0);
    let heap_ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let inc = u64::from(descriptor_increment_size(heap_ty));
    let inc_usize = usize::try_from(inc).unwrap_or(32);

    let src_mem = new_guest_buf(3 * inc_usize);
    let copied_mem = new_guest_buf(3 * inc_usize);
    let dst_mem = new_guest_buf(6 * inc_usize);
    let (dst_heap, dst_host_handle, dst_shader_handle) = create_live_sv_heap(&m, dev, 6, &dst_mem);

    let cb_va = m
        .invoke_com(cb_buf.iface_id, cb_buf.handle, 11, &[])
        .return_value;
    let cbv_desc = D3D12ConstantBufferViewDesc {
        buffer_location: cb_va + 64,
        size_in_bytes: 512,
        pad0: 0,
    };
    let srv_p = make_proxy(ComInterfaceId::D3D12Resource, srv_tex.handle);
    ok_live(&m, dev, 17, &[ptr_u64(&raw const cbv_desc), src_mem.addr()]);
    ok_live(&m, dev, 18, &[0, 0, src_mem.addr() + inc]);
    ok_live(
        &m,
        dev,
        18,
        &[ptr_u64(&raw const srv_p), 0, src_mem.addr() + 2 * inc],
    );

    let Some(raw_src) = src_mem.read_at(0, 3 * inc_usize) else {
        panic!("failed reading src descriptor bytes");
    };
    assert!(copied_mem.write_at(0, &raw_src));
    ok_live(
        &m,
        dev,
        24,
        &[3, dst_host_handle, copied_mem.addr(), u64::from(heap_ty)],
    );
    let dst_starts = [dst_host_handle + 4 * inc];
    let src_starts = [dst_host_handle + 2 * inc];
    let range_sizes = [1u32];
    ok_live(
        &m,
        dev,
        23,
        &[
            1,
            ptr_u64(dst_starts.as_ptr()),
            ptr_u64(range_sizes.as_ptr()),
            1,
            ptr_u64(src_starts.as_ptr()),
            ptr_u64(range_sizes.as_ptr()),
            u64::from(heap_ty),
        ],
    );

    assert_eq!(dst_mem.read_at(0, 3 * inc_usize), Some(raw_src.clone()));
    assert_eq!(
        dst_mem.read_at(4 * inc_usize, inc_usize),
        Some(raw_src[2 * inc_usize..3 * inc_usize].to_vec())
    );
    assert_copied_live_views(
        &m,
        dev.handle,
        dst_host_handle,
        dst_shader_handle,
        inc,
        CbvSrvUavDescriptor::Buffer {
            resource_handle: cb_buf.handle,
            offset: 64,
            size: 512,
            is_uav: false,
            stride: 0,
        },
        CbvSrvUavDescriptor::Image {
            resource_handle: srv_tex.handle,
            is_uav: false,
            view: None,
        },
    );

    for obj in [dst_heap, srv_tex, cb_buf, dev] {
        m.release_com(obj.iface_id, obj.handle);
    }
}
