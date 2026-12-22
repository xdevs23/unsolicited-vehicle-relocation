// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BufferHandle, GraphicsBackendConsumer, PresentSurfaceProviderConsumer, RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12CommandQueueDesc, D3D12QueryHeapDesc, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fence_cascade::dispatch_fence_effects;
use crate::guids::IID_ID3D12DEVICE;
use crate::tables_msg::FenceWaitStep;
use crate::tests::mock_gfx::{
    MockGpuHandle, MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider, TicketWaitMode,
};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::uma_read::read_live_uma_bytes;

struct QueryHarness {
    module: D3D12XModule,
    mock: MockGpuHandle,
    dev: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
    heap: CreatedComObject,
}

impl QueryHarness {
    fn with_gpu_state(state: MockGpuState, query_count: u32) -> Self {
        clear_com_vtables();
        let mock = MockGpuHandle::with_state(state);
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
            state: mock.clone(),
        }));
        module.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));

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
        let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
        let cmd = create_com_obj(
            &module,
            dev,
            12,
            &[
                0,
                0,
                ptr_u64(&raw const alloc_p),
                0,
                0,
                ptr_u64(&raw mut out),
            ],
        );
        let heap = create_query_heap_obj(&module, dev, 0, query_count);
        Self {
            module,
            mock,
            dev,
            queue,
            alloc,
            cmd,
            heap,
        }
    }

    fn new(query_count: u32) -> Self {
        let mut state = MockGpuState::new();
        state.completed_point = u64::MAX;
        Self::with_gpu_state(state, query_count)
    }

    fn new_deferred(query_count: u32) -> Self {
        let mut state = MockGpuState::new();
        state.ticket_wait_mode = TicketWaitMode::Deferred;
        Self::with_gpu_state(state, query_count)
    }

    fn create_query_heap(&self, heap_type: u32, count: u32) -> CreatedComObject {
        create_query_heap_obj(&self.module, self.dev, heap_type, count)
    }

    fn placed_buffer(&self, gpu_va: u64, size: u64) -> CreatedComObject {
        let desc = buffer_desc(size);
        let mut out = 0u64;
        create_com_obj(
            &self.module,
            self.dev,
            133,
            &[
                gpu_va,
                ptr_u64(&raw const desc),
                0,
                0,
                0,
                ptr_u64(&raw mut out),
            ],
        )
    }

    fn execute(&self, live_guest_mem: bool) {
        ok_slot(&self.module, self.cmd, 9, &[]);
        let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, self.cmd.handle);
        let lists = [ptr_u64(&raw const cmd_p)];
        let ctx = ComInvokeContext {
            has_host_allocator: live_guest_mem,
            ..ComInvokeContext::default()
        };
        let outcome = self.module.invoke_com_with_context(
            self.queue.iface_id,
            self.queue.handle,
            10,
            &[1, ptr_u64(lists.as_ptr())],
            ctx,
        );
        let ComInvokeOutcome::Completed(done) = outcome else {
            panic!("expected Completed outcome from ExecuteCommandLists");
        };
        assert_eq!(done.status, ApiStatus::Ok);
        assert_eq!(done.return_value, HRESULT_S_OK);
    }

    fn resource_gpu_buffer(&self, res: CreatedComObject) -> BufferHandle {
        let Ok((_, Some(buf))) = self.module.inner.tables.get_resource_buffer(res.handle) else {
            panic!("expected materialized GPU buffer");
        };
        buf
    }

    fn release_all(self, extra: &[CreatedComObject]) {
        for &obj in extra {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        for obj in [self.heap, self.cmd, self.alloc, self.queue, self.dev] {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module.shutdown();
    }
}

fn create_query_heap_obj(
    module: &D3D12XModule,
    dev: CreatedComObject,
    heap_type: u32,
    count: u32,
) -> CreatedComObject {
    let mut out = 0u64;
    let desc = D3D12QueryHeapDesc {
        heap_type,
        count,
        node_mask: 1,
    };
    create_com_obj(
        module,
        dev,
        39,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    )
}

fn buffer_desc(size: u64) -> D3D12ResourceDesc {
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

fn guest_buf_filled(len: usize, fill: u8) -> GuestBuffer {
    let Ok(buf) = GuestBuffer::new_zeroed(len) else {
        panic!("GuestBuffer allocation failed");
    };
    assert!(buf.write_at(0, &vec![fill; len]));
    buf
}

fn read_u64_le(buf: &GuestBuffer, offset: usize) -> u64 {
    let Some(bytes) = buf.read_at(offset, 8) else {
        panic!("guest buffer read out of bounds at {offset}");
    };
    let Ok(arr) = <[u8; 8]>::try_from(bytes.as_slice()) else {
        panic!("expected 8 bytes");
    };
    u64::from_le_bytes(arr)
}

fn staged_bytes_for_copy(
    mock: &MockGpuHandle,
    dst_gpu: BufferHandle,
    dst_offset: u64,
    expected_size: u64,
) -> Vec<u8> {
    let snap = mock.snapshot();
    let Some(copy) = snap.submitted_ops.iter().find_map(|op| match op {
        RecordedGpuOp::CopyBuffer(c)
            if c.dst == dst_gpu && c.dst_offset == dst_offset && c.size == expected_size =>
        {
            Some(*c)
        }
        _ => None,
    }) else {
        panic!("expected CopyBuffer for dst_offset={dst_offset} size={expected_size}");
    };
    let Ok(len) = usize::try_from(expected_size) else {
        panic!("size must fit in usize");
    };
    snap.uploads
        .iter()
        .find_map(|(buf, off, data)| {
            (*buf == copy.src && copy.src_offset >= *off)
                .then(|| usize::try_from(copy.src_offset - *off).ok())
                .flatten()
                .and_then(|rel| data.get(rel..rel + len))
                .map(ToOwned::to_owned)
        })
        .unwrap_or_else(|| panic!("expected staged upload bytes matching CopyBuffer source"))
}

fn wait_for_fence(module: &D3D12XModule, fence: CreatedComObject, target: u64) {
    while module
        .invoke_com(fence.iface_id, fence.handle, 8, &[])
        .return_value
        < target
    {
        match module
            .inner
            .tables
            .poll_or_register_fence_wait(fence.handle, u64::MAX)
        {
            Ok(FenceWaitStep::WaitForNotification { notify }) => assert!(notify.recv().is_ok()),
            Ok(
                FenceWaitStep::Completed { effects }
                | FenceWaitStep::RetryAfterEffects { effects }
                | FenceWaitStep::WaitGpuTickets { effects, .. },
            ) => dispatch_fence_effects(&module.inner, effects),
            Err(err) => panic!("poll_or_register_fence_wait failed: {err}"),
        }
    }
}

#[test]
fn query_slots_validate_types_heap_types_bounds_alignment_and_dst_bounds() {
    let h = QueryHarness::new(8);
    let ts_heap = h.create_query_heap(1, 8);
    let stats_heap = h.create_query_heap(2, 8);
    let so_heap = h.create_query_heap(3, 8);
    let dst = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_READBACK, &buffer_desc(64));
    let tex = committed_resource(
        &h.module,
        h.dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(16, 16, 28, 0),
    );
    let heap_p = make_proxy(ComInterfaceId::D3D12QueryHeap, h.heap.handle);
    let ts_p = make_proxy(ComInterfaceId::D3D12QueryHeap, ts_heap.handle);
    let stats_p = make_proxy(ComInterfaceId::D3D12QueryHeap, stats_heap.handle);
    let so_p = make_proxy(ComInterfaceId::D3D12QueryHeap, so_heap.handle);
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, dst.handle);
    let tex_p = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    let (heap_ptr, ts_ptr, stats_ptr, so_ptr) = (
        ptr_u64(&raw const heap_p),
        ptr_u64(&raw const ts_p),
        ptr_u64(&raw const stats_p),
        ptr_u64(&raw const so_p),
    );
    let (dst_ptr, tex_ptr) = (ptr_u64(&raw const dst_p), ptr_u64(&raw const tex_p));

    for (slot, args) in [
        (28u16, &[ts_ptr, 2, 0][..]),
        (28, &[][..]),
        (29, &[][..]),
        (28, &[0, 0, 0][..]),
        (29, &[0, 0, 0][..]),
        (28, &[heap_ptr, 8, 0][..]),
        (29, &[heap_ptr, 8, 0][..]),
        (28, &[heap_ptr, 0, 8][..]),
        (29, &[heap_ptr, 0, 8][..]),
        (28, &[heap_ptr, 2, 0][..]),
        (29, &[heap_ptr, 2, 0][..]),
        (28, &[heap_ptr, 3, 0][..]),
        (29, &[heap_ptr, 3, 0][..]),
        (28, &[ts_ptr, 0, 0][..]),
        (29, &[ts_ptr, 0, 0][..]),
        (28, &[stats_ptr, 1, 0][..]),
        (29, &[stats_ptr, 4, 0][..]),
        (28, &[so_ptr, 3, 0][..]),
        (30, &[heap_ptr, 0, 0, 1, dst_ptr][..]),
        (30, &[heap_ptr, 9, 0, 1, dst_ptr, 0][..]),
        (30, &[heap_ptr, 0, 6, 3, dst_ptr, 0][..]),
        (30, &[heap_ptr, 0, 0, 1, dst_ptr, 4][..]),
        (30, &[heap_ptr, 0, 0, 1, dst_ptr, 64][..]),
        (30, &[stats_ptr, 3, 0, 1, dst_ptr, 0][..]),
        (30, &[heap_ptr, 2, 0, 1, dst_ptr, 0][..]),
        (30, &[ts_ptr, 0, 0, 1, dst_ptr, 0][..]),
        (30, &[so_ptr, 10, 0, 1, dst_ptr, 0][..]),
        (30, &[heap_ptr, 0, 0, 1, tex_ptr, 0][..]),
    ] {
        assert_eq!(
            h.module
                .invoke_com(h.cmd.iface_id, h.cmd.handle, slot, args)
                .return_value,
            HRESULT_E_INVALIDARG
        );
    }
    ok_slot(&h.module, h.cmd, 29, &[ts_ptr, 2, 0]);
    ok_slot(&h.module, h.cmd, 30, &[heap_ptr, 0, 0, 0, dst_ptr, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    for (slot, args) in [
        (28u16, &[heap_ptr, 0, 0][..]),
        (30, &[heap_ptr, 0, 0, 1, dst_ptr, 0][..]),
    ] {
        assert_eq!(
            h.module
                .invoke_com(h.cmd.iface_id, h.cmd.handle, slot, args)
                .return_value,
            HRESULT_E_INVALIDARG
        );
    }

    h.release_all(&[tex, dst, so_heap, stats_heap, ts_heap]);
}

#[test]
fn resolve_query_data_writes_occlusion_binary_and_timestamps_to_gpu_and_cpu() {
    let h = QueryHarness::new(16);
    let ts_heap = h.create_query_heap(1, 16);
    let stats_heap = h.create_query_heap(2, 8);
    let so_heap = h.create_query_heap(3, 8);
    let uma_mem = guest_buf_filled(4096, 0xFF);
    let uma_dst = h.placed_buffer(uma_mem.addr(), 4096);
    let readback_dst = committed_resource(
        &h.module,
        h.dev,
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(512),
    );
    let heap_p = make_proxy(ComInterfaceId::D3D12QueryHeap, h.heap.handle);
    let ts_p = make_proxy(ComInterfaceId::D3D12QueryHeap, ts_heap.handle);
    let stats_p = make_proxy(ComInterfaceId::D3D12QueryHeap, stats_heap.handle);
    let so_p = make_proxy(ComInterfaceId::D3D12QueryHeap, so_heap.handle);
    let uma_p = make_proxy(ComInterfaceId::D3D12Resource, uma_dst.handle);
    let rb_p = make_proxy(ComInterfaceId::D3D12Resource, readback_dst.handle);
    let (heap_ptr, ts_ptr, stats_ptr, so_ptr) = (
        ptr_u64(&raw const heap_p),
        ptr_u64(&raw const ts_p),
        ptr_u64(&raw const stats_p),
        ptr_u64(&raw const so_p),
    );
    let (uma_ptr, rb_ptr) = (ptr_u64(&raw const uma_p), ptr_u64(&raw const rb_p));

    let mut cal_before = 0u64;
    let mut cal_after = 0u64;
    ok_slot(&h.module, h.queue, 19, &[ptr_u64(&raw mut cal_before), 0]);

    ok_slot(&h.module, h.cmd, 28, &[heap_ptr, 0, 0]);
    ok_slot(&h.module, h.cmd, 29, &[heap_ptr, 0, 0]);
    ok_slot(&h.module, h.cmd, 28, &[heap_ptr, 1, 2]);
    ok_slot(&h.module, h.cmd, 29, &[heap_ptr, 1, 2]);
    ok_slot(&h.module, h.cmd, 29, &[ts_ptr, 2, 4]);
    ok_slot(&h.module, h.cmd, 29, &[ts_ptr, 2, 5]);

    ok_slot(&h.module, h.cmd, 30, &[heap_ptr, 0, 0, 2, uma_ptr, 16]);
    ok_slot(&h.module, h.cmd, 30, &[heap_ptr, 1, 2, 1, rb_ptr, 8]);
    ok_slot(&h.module, h.cmd, 30, &[ts_ptr, 2, 4, 2, uma_ptr, 64]);
    ok_slot(&h.module, h.cmd, 30, &[stats_ptr, 3, 0, 1, uma_ptr, 128]);
    ok_slot(&h.module, h.cmd, 30, &[so_ptr, 4, 0, 1, uma_ptr, 256]);
    ok_slot(&h.module, h.cmd, 30, &[stats_ptr, 10, 0, 1, uma_ptr, 320]);

    h.execute(true);
    ok_slot(&h.module, h.queue, 19, &[ptr_u64(&raw mut cal_after), 0]);

    let uma_gpu = h.resource_gpu_buffer(uma_dst);
    let rb_gpu = h.resource_gpu_buffer(readback_dst);

    let occ_gpu = staged_bytes_for_copy(&h.mock, uma_gpu, 16, 16);
    assert_eq!(&occ_gpu[0..8], &1u64.to_le_bytes());
    assert_eq!(&occ_gpu[8..16], &1u64.to_le_bytes());
    assert_eq!(
        (read_u64_le(&uma_mem, 16), read_u64_le(&uma_mem, 24)),
        (1, 1)
    );

    assert_eq!(
        staged_bytes_for_copy(&h.mock, rb_gpu, 8, 8),
        1u64.to_le_bytes()
    );
    let mut mapped_ptr = 0u64;
    ok_slot(
        &h.module,
        readback_dst,
        8,
        &[0, 0, ptr_u64(&raw mut mapped_ptr)],
    );
    assert_ne!(mapped_ptr, 0);
    let Ok(Some(rb_bytes)) = read_live_uma_bytes(mapped_ptr + 8, 8, None) else {
        panic!("expected readable mapped readback buffer");
    };
    assert_eq!(rb_bytes.as_slice(), &1u64.to_le_bytes());
    ok_slot(&h.module, readback_dst, 9, &[0, 0]);

    let ts_gpu = staged_bytes_for_copy(&h.mock, uma_gpu, 64, 16);
    let (ts0, ts1) = (read_u64_le(&uma_mem, 64), read_u64_le(&uma_mem, 72));
    assert_eq!(&ts_gpu[0..8], &ts0.to_le_bytes());
    assert_eq!(&ts_gpu[8..16], &ts1.to_le_bytes());
    assert!(ts0 > 0 && ts0 >= cal_before && ts1 >= ts0 && cal_after >= ts1);

    for (off, sz) in [(128u64, 88usize), (256, 16), (320, 112)] {
        assert_eq!(
            staged_bytes_for_copy(&h.mock, uma_gpu, off, u64::try_from(sz).unwrap_or(0)),
            vec![0u8; sz]
        );
        assert_eq!(
            uma_mem.read_at(usize::try_from(off).unwrap_or(0), sz),
            Some(vec![0u8; sz])
        );
    }

    h.release_all(&[readback_dst, uma_dst, so_heap, stats_heap, ts_heap]);
}

#[test]
fn resolve_query_data_waits_for_deferred_gpu_ticket_before_writing_uma_guest_mem() {
    let h = QueryHarness::new_deferred(4);
    let mut out = 0u64;
    let fence = create_com_obj(&h.module, h.dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let uma_mem = guest_buf_filled(4096, 0);
    let uma_dst = h.placed_buffer(uma_mem.addr(), 4096);
    let marker = AtomicU32::new(0);

    let heap_p = make_proxy(ComInterfaceId::D3D12QueryHeap, h.heap.handle);
    let uma_p = make_proxy(ComInterfaceId::D3D12Resource, uma_dst.handle);
    ok_slot(
        &h.module,
        h.cmd,
        30,
        &[
            ptr_u64(&raw const heap_p),
            0,
            0,
            1,
            ptr_u64(&raw const uma_p),
            0,
        ],
    );
    ok_slot(
        &h.module,
        h.cmd,
        71,
        &[ptr_u64(&raw const marker), 0xABCD_1234],
    );
    h.execute(true);

    let fence_p = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
    ok_slot(&h.module, h.queue, 14, &[ptr_u64(&raw const fence_p), 7]);

    h.mock.wait_for_wait_ticket_calls(1);
    assert_eq!(read_u64_le(&uma_mem, 0), 0);
    assert_eq!(marker.load(Ordering::Acquire), 0);

    h.mock.set_completed_point(1);
    wait_for_fence(&h.module, fence, 7);
    assert_eq!(read_u64_le(&uma_mem, 0), 1);
    assert_eq!(marker.load(Ordering::Acquire), 0xABCD_1234);

    h.release_all(&[uma_dst, fence]);
}
