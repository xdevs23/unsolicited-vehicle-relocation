// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BarrierStage, BufferCopyOp, BufferHandle, GraphicsBackendConsumer, MemoryBarrierOp,
    PresentSurfaceProviderConsumer, RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12CommandQueueDesc, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::{HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fence_cascade::dispatch_fence_effects;
use crate::guids::IID_ID3D12DEVICE;
use crate::tables_msg::FenceWaitStep;
use crate::tests::mock_gfx::{
    MockGpuHandle, MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider, TicketWaitMode,
};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::uma_read::read_live_uma_bytes;

struct CopyMemHarness {
    module: D3D12XModule,
    mock: MockGpuHandle,
    dev: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
}

impl CopyMemHarness {
    fn with_gpu_state(state: MockGpuState) -> Self {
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
        Self {
            module,
            mock,
            dev,
            queue,
            alloc,
            cmd,
        }
    }

    fn new() -> Self {
        Self::with_gpu_state(MockGpuState::new())
    }

    fn new_deferred() -> Self {
        let mut state = MockGpuState::new();
        state.ticket_wait_mode = TicketWaitMode::Deferred;
        Self::with_gpu_state(state)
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

    fn execute_live(&self) {
        ok_slot(&self.module, self.cmd, 9, &[]);
        let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, self.cmd.handle);
        let lists = [ptr_u64(&raw const cmd_p)];
        let ctx = ComInvokeContext {
            has_host_allocator: true,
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

    fn reset_cmd(&self) {
        let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, self.alloc.handle);
        ok_slot(
            &self.module,
            self.cmd,
            10,
            &[ptr_u64(&raw const alloc_p), 0],
        );
    }

    fn resource_gpu_buffer(&self, res: CreatedComObject) -> BufferHandle {
        let Ok((_, Some(buf))) = self.module.inner.tables.get_resource_buffer(res.handle) else {
            panic!("expected materialized GPU buffer for resource");
        };
        buf
    }

    fn release_all(self, extra: &[CreatedComObject]) {
        for &obj in extra {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        for obj in [self.cmd, self.alloc, self.queue, self.dev] {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module.shutdown();
    }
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

#[test]
fn copy_memory_slot_62_validates_args_bounds_and_cmdlist_state() {
    let h = CopyMemHarness::new();

    for bad_args in [
        &[][..],
        &[0x10000][..],
        &[0x10000, 0x20000][..],
        &[0, 0x20000, 64, 0][..],
        &[0x10000, 0, 64, 0][..],
        &[u64::MAX - 8, 0x20000, 64, 0][..],
        &[0x10000, u64::MAX - 8, 64, 0][..],
    ] {
        let out = h
            .module
            .invoke_com(h.cmd.iface_id, h.cmd.handle, 62, bad_args);
        assert_eq!(out.return_value, HRESULT_E_INVALIDARG);
    }

    ok_slot(&h.module, h.cmd, 62, &[0, 0, 0, 0x7]);
    ok_slot(&h.module, h.cmd, 9, &[]);

    let closed_out =
        h.module
            .invoke_com(h.cmd.iface_id, h.cmd.handle, 62, &[0x10000, 0x20000, 16, 0]);
    assert_eq!(closed_out.return_value, HRESULT_E_INVALIDARG);

    let unknown_out =
        h.module
            .invoke_com(h.cmd.iface_id, 0xDEAD_BEEF, 62, &[0x10000, 0x20000, 16, 0]);
    assert_eq!(unknown_out.return_value, HRESULT_E_FAIL);

    h.release_all(&[]);
}

#[test]
fn copy_memory_slot_62_resolves_va_offsets_syncs_uma_src_and_tracks_gpu_written_dst() {
    let h = CopyMemHarness::new();
    let src_mem = crate::tests_raw_uma_bound_fixture::PageAlignedGuestBuffer::new(1);
    let dst_mem = crate::tests_raw_uma_bound_fixture::PageAlignedGuestBuffer::new(1);
    let sink_mem = crate::tests_raw_uma_bound_fixture::PageAlignedGuestBuffer::new(1);
    assert!(src_mem.write_at(0, &[0xAA; 4096]));
    assert!(dst_mem.write_at(0, &[0x11; 4096]));

    let src_res = h.placed_buffer(src_mem.va(), 4096);
    let dst_res = h.placed_buffer(dst_mem.va(), 4096);
    let sink_res = h.placed_buffer(sink_mem.va(), 4096);

    ok_slot(
        &h.module,
        h.cmd,
        62,
        &[dst_mem.va() + 64, src_mem.va() + 128, 96, 0x3],
    );
    h.execute_live();

    let src_gpu = h.resource_gpu_buffer(src_res);
    let dst_gpu = h.resource_gpu_buffer(dst_res);

    let snap1 = h.mock.snapshot();
    assert!(
        snap1
            .uploads
            .iter()
            .any(|(buf, off, data)| *buf == src_gpu && *off == 0 && data.starts_with(&[0xAA; 16]))
    );
    assert!(!snap1.uploads.iter().any(|(buf, _, _)| *buf == dst_gpu));
    assert!(
        snap1
            .submitted_ops
            .contains(&RecordedGpuOp::CopyBuffer(BufferCopyOp {
                src: src_gpu,
                src_offset: 128,
                dst: dst_gpu,
                dst_offset: 64,
                size: 96,
            }))
    );

    let uploads_before = snap1.uploads.len();
    h.reset_cmd();
    let sink_p = make_proxy(ComInterfaceId::D3D12Resource, sink_res.handle);
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, dst_res.handle);
    ok_slot(
        &h.module,
        h.cmd,
        15,
        &[
            ptr_u64(&raw const sink_p),
            0,
            ptr_u64(&raw const dst_p),
            64,
            96,
        ],
    );
    h.execute_live();

    let sink_gpu = h.resource_gpu_buffer(sink_res);
    let snap2 = h.mock.snapshot();
    let new_uploads = &snap2.uploads[uploads_before..];
    assert!(!new_uploads.iter().any(|(buf, _, _)| *buf == dst_gpu));
    assert!(
        snap2
            .submitted_ops
            .contains(&RecordedGpuOp::CopyBuffer(BufferCopyOp {
                src: dst_gpu,
                src_offset: 64,
                dst: sink_gpu,
                dst_offset: 0,
                size: 96,
            }))
    );

    h.release_all(&[sink_res, dst_res, src_res]);
}

#[test]
fn copy_memory_slot_62_stages_unregistered_live_uma_source_into_dst_buffer() {
    let h = CopyMemHarness::new();
    let raw_src = guest_buf_filled(4096, 0);
    let payload: Vec<u8> = (0u8..48u8)
        .map(|i| i.wrapping_mul(5).wrapping_add(7))
        .collect();
    assert!(raw_src.write_at(16, &payload));

    let dst_res = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &buffer_desc(512));
    let dst_va = h
        .module
        .invoke_com(dst_res.iface_id, dst_res.handle, 11, &[])
        .return_value;
    assert_ne!(dst_va, 0);

    ok_slot(
        &h.module,
        h.cmd,
        62,
        &[dst_va + 32, raw_src.addr() + 16, 48, 0],
    );
    h.execute_live();

    let dst_gpu = h.resource_gpu_buffer(dst_res);
    let snap = h.mock.snapshot();
    let copy_op = snap.submitted_ops.iter().find_map(|op| match op {
        RecordedGpuOp::CopyBuffer(c) if c.dst == dst_gpu => Some(*c),
        _ => None,
    });
    let Some(copy) = copy_op else {
        panic!("expected CopyBuffer from UMA staging into dst buffer");
    };
    assert_eq!(copy.dst_offset, 32);
    assert_eq!(copy.size, 48);

    let staged_matches = snap.uploads.iter().any(|(buf, off, data)| {
        if *buf != copy.src || copy.src_offset < *off {
            return false;
        }
        let Ok(rel) = usize::try_from(copy.src_offset - *off) else {
            return false;
        };
        data.get(rel..rel + 48) == Some(payload.as_slice())
    });
    assert!(staged_matches);

    h.release_all(&[dst_res]);
}

#[test]
fn copy_memory_slot_62_routes_overlapping_same_buffer_copy_through_two_step_staging() {
    let h = CopyMemHarness::new();
    let mem = guest_buf_filled(4096, 0x55);
    let buf_res = h.placed_buffer(mem.addr(), 4096);

    ok_slot(
        &h.module,
        h.cmd,
        62,
        &[mem.addr() + 32, mem.addr() + 16, 64, 0],
    );
    h.execute_live();

    let gpu_buf = h.resource_gpu_buffer(buf_res);
    let snap = h.mock.snapshot();
    let mut copies = snap.submitted_ops.iter().filter_map(|op| match op {
        RecordedGpuOp::CopyBuffer(c) => Some(*c),
        _ => None,
    });
    let Some(step1) = copies.next() else {
        panic!("expected first staging CopyBuffer op");
    };
    let Some(step2) = copies.next() else {
        panic!("expected second staging CopyBuffer op");
    };
    assert!(copies.next().is_none());
    assert_eq!(step1.src, gpu_buf);
    assert_eq!(step1.src_offset, 16);
    assert_eq!(step1.size, 64);
    assert_ne!(step1.dst, gpu_buf);
    assert_eq!(step2.src, step1.dst);
    assert_eq!(step2.src_offset, step1.dst_offset);
    assert_eq!(step2.dst, gpu_buf);
    assert_eq!(step2.dst_offset, 32);
    assert_eq!(step2.size, 64);
    assert!(
        snap.submitted_ops
            .contains(&RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
                src_stage: BarrierStage::Copy,
                dst_stage: BarrierStage::Copy,
            }))
    );

    h.release_all(&[buf_res]);
}

#[test]
fn copy_memory_slot_62_mirrors_staged_live_uma_bytes_to_uma_dst_after_ticket_completion() {
    let h = CopyMemHarness::new_deferred();
    let mut out = 0u64;
    let fence = create_com_obj(&h.module, h.dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let raw_src = guest_buf_filled(4096, 0);
    let payload: Vec<u8> = (0u8..32u8).map(|i| i.wrapping_mul(3) ^ 0xA5).collect();
    assert!(raw_src.write_at(64, &payload));
    let dst_mem = guest_buf_filled(4096, 0x11);
    let dst_res = h.placed_buffer(dst_mem.addr(), 4096);

    ok_slot(
        &h.module,
        h.cmd,
        62,
        &[dst_mem.addr() + 128, raw_src.addr() + 64, 32, 0],
    );
    h.execute_live();

    let fence_p = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
    ok_slot(&h.module, h.queue, 14, &[ptr_u64(&raw const fence_p), 5]);
    h.mock.wait_for_wait_ticket_calls(1);
    assert_eq!(dst_mem.read_at(128, 32), Some(vec![0x11; 32]));

    h.mock.set_completed_point(1);
    loop {
        if h.module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value
            >= 5
        {
            break;
        }
        match h
            .module
            .inner
            .tables
            .poll_or_register_fence_wait(fence.handle, u64::MAX)
        {
            Ok(FenceWaitStep::WaitForNotification { notify }) => {
                assert!(notify.recv().is_ok());
            }
            Ok(
                FenceWaitStep::Completed { effects }
                | FenceWaitStep::RetryAfterEffects { effects }
                | FenceWaitStep::WaitGpuTickets { effects, .. },
            ) => dispatch_fence_effects(&h.module.inner, effects),
            Err(err) => panic!("fence wait failed: {err}"),
        }
    }
    assert_eq!(dst_mem.read_at(128, 32), Some(payload));

    h.release_all(&[dst_res, fence]);
}

#[test]
fn copy_memory_from_gpu_default_buffer_does_not_zero_fill_mapped_readback_dst() {
    let h = CopyMemHarness::new();
    let gpu_src = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &buffer_desc(256));
    let rb_dst = committed_resource(
        &h.module,
        h.dev,
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(256),
    );
    let mut mapped_ptr = 0u64;
    ok_slot(&h.module, rb_dst, 8, &[0, 0, ptr_u64(&raw mut mapped_ptr)]);
    let sentinel = [0x7Eu8; 32];
    assert_ne!(mapped_ptr, 0);
    let src_va = h
        .module
        .invoke_com(gpu_src.iface_id, gpu_src.handle, 11, &[])
        .return_value;
    let dst_va = h
        .module
        .invoke_com(rb_dst.iface_id, rb_dst.handle, 11, &[])
        .return_value;
    let uma_src_mem = guest_buf_filled(4096, 0x7E);
    let uma_src = h.placed_buffer(uma_src_mem.addr(), 4096);
    ok_slot(&h.module, h.cmd, 62, &[dst_va, uma_src_mem.addr(), 32, 0]);
    h.execute_live();
    let Ok(Some(after_uma)) = read_live_uma_bytes(mapped_ptr, 32, None) else {
        panic!("expected readable readback mapping");
    };
    assert_eq!(after_uma.as_slice(), &sentinel);

    h.reset_cmd();
    ok_slot(&h.module, h.cmd, 62, &[dst_va, src_va, 32, 0]);
    h.execute_live();
    let Ok(Some(after_default)) = read_live_uma_bytes(mapped_ptr, 32, None) else {
        panic!("expected readable readback mapping");
    };
    assert_eq!(after_default.as_slice(), &sentinel);
    ok_slot(&h.module, rb_dst, 9, &[0, 0]);

    h.release_all(&[uma_src, rb_dst, gpu_src]);
}
