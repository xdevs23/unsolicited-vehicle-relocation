// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BarrierStage, GraphicsBackendConsumer, MemoryBarrierOp, PresentSurfaceProviderConsumer,
    RecordedGpuOp,
};
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject,
};

use crate::D3D12XModule;
use crate::abi::D3D12CommandQueueDesc;
use crate::cmdlist_com::invoke_command_list;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fence_cascade::dispatch_fence_effects;
use crate::guids::IID_ID3D12DEVICE;
use crate::state::{CommandListState, ObjectTables, insert_unique};
use crate::state_services::D3D12XServices;
use crate::tables_msg::FenceWaitStep;
use crate::tests::mock_gfx::{
    MockGpuHandle, MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider, TicketWaitMode,
};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct WriteValueHarness {
    module: D3D12XModule,
    mock: MockGpuHandle,
    dev: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
}

impl WriteValueHarness {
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
        let mut state = MockGpuState::new();
        state.completed_point = u64::MAX;
        Self::with_gpu_state(state)
    }

    fn new_deferred() -> Self {
        let mut state = MockGpuState::new();
        state.ticket_wait_mode = TicketWaitMode::Deferred;
        Self::with_gpu_state(state)
    }

    fn execute(&self, live_guest_mem: bool) {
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

    fn take_submitted_ops(&self) -> Vec<RecordedGpuOp> {
        self.mock.take_submitted_ops()
    }

    fn release_all(self) {
        for obj in [self.cmd, self.alloc, self.queue, self.dev] {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module.shutdown();
    }
}

fn wait_for_fence_value(module: &D3D12XModule, fence: CreatedComObject, target: u64) {
    loop {
        if module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value
            >= target
        {
            return;
        }
        match module
            .inner
            .tables
            .poll_or_register_fence_wait(fence.handle, u64::MAX)
        {
            Ok(FenceWaitStep::WaitForNotification { notify }) => {
                if let Err(err) = notify.recv() {
                    panic!("fence notification wait failed: {err}");
                }
            }
            Ok(
                FenceWaitStep::Completed { effects }
                | FenceWaitStep::RetryAfterEffects { effects }
                | FenceWaitStep::WaitGpuTickets { effects, .. },
            ) => {
                dispatch_fence_effects(&module.inner, effects);
            }
            Err(err) => panic!("poll_or_register_fence_wait failed: {err}"),
        }
    }
}

#[test]
fn write_value_32_defers_until_live_execute_and_writes_little_endian_u32() {
    let h = WriteValueHarness::new();
    let mut marker = 0u32;
    let addr = ptr_u64(&raw mut marker);

    ok_slot(&h.module, h.cmd, 71, &[addr, 0xFFFF_FFFF_1234_5678, 0, 0]);
    assert_eq!(marker, 0);

    ok_slot(&h.module, h.cmd, 9, &[]);
    h.execute(false);
    assert_eq!(marker, 0);

    h.execute(true);
    assert_eq!(marker, 0x1234_5678);
    h.release_all();
}

#[test]
fn write_value_64_handles_immediate_and_monotonic_timestamps_sharing_queue_clock() {
    let h = WriteValueHarness::new();
    let mut imm_zero_flags = 0u64;
    let mut imm_hint_flags = 0u64;
    let mut gpu_ts = 0u64;
    let mut sys_ts = 0u64;
    let mut cal_before = 0u64;
    let mut cal_after = 0u64;

    ok_slot(&h.module, h.queue, 19, &[ptr_u64(&raw mut cal_before), 0]);
    ok_slot(
        &h.module,
        h.cmd,
        72,
        &[
            ptr_u64(&raw mut imm_zero_flags),
            0xDEAD_BEEF_CAFE_BABE,
            0,
            0,
        ],
    );
    ok_slot(
        &h.module,
        h.cmd,
        72,
        &[
            ptr_u64(&raw mut imm_hint_flags),
            0x0102_0304_0506_0708,
            0,
            0x10,
        ],
    );
    ok_slot(&h.module, h.cmd, 72, &[ptr_u64(&raw mut gpu_ts), 0, 0, 1]);
    ok_slot(&h.module, h.cmd, 72, &[ptr_u64(&raw mut sys_ts), 0, 0, 2]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    h.execute(true);
    ok_slot(&h.module, h.queue, 19, &[ptr_u64(&raw mut cal_after), 0]);

    assert_eq!(imm_zero_flags, 0xDEAD_BEEF_CAFE_BABE);
    assert_eq!(imm_hint_flags, 0x0102_0304_0506_0708);
    assert!(gpu_ts > 0);
    assert!(gpu_ts >= cal_before);
    assert!(sys_ts >= gpu_ts);
    assert!(cal_after >= sys_ts);

    let first_gpu = gpu_ts;
    let first_sys = sys_ts;
    h.execute(true);
    assert!(gpu_ts >= first_gpu);
    assert!(sys_ts >= first_sys);
    assert!(sys_ts >= gpu_ts);
    h.release_all();
}

#[test]
fn write_value_validates_missing_args_alignment_and_timestamp_flags() {
    let h = WriteValueHarness::new();
    let mut word = 0u32;
    let mut quad = 0u64;
    let word_addr = ptr_u64(&raw mut word);
    let quad_addr = ptr_u64(&raw mut quad);

    for bad_args in [&[][..], &[word_addr][..]] {
        let out = h
            .module
            .invoke_com(h.cmd.iface_id, h.cmd.handle, 71, bad_args);
        assert_eq!(out.return_value, HRESULT_E_INVALIDARG);
    }
    for bad_args in [&[][..], &[quad_addr, 1, 0][..]] {
        let out = h
            .module
            .invoke_com(h.cmd.iface_id, h.cmd.handle, 72, bad_args);
        assert_eq!(out.return_value, HRESULT_E_INVALIDARG);
    }

    let unaligned_32 =
        h.module
            .invoke_com(h.cmd.iface_id, h.cmd.handle, 71, &[word_addr + 2, 0x55]);
    assert_eq!(unaligned_32.return_value, HRESULT_E_INVALIDARG);

    let unaligned_64 = h.module.invoke_com(
        h.cmd.iface_id,
        h.cmd.handle,
        72,
        &[quad_addr + 4, 0x55, 0, 0],
    );
    assert_eq!(unaligned_64.return_value, HRESULT_E_INVALIDARG);

    for bad_flags in [3u64, 0x13u64] {
        let out = h.module.invoke_com(
            h.cmd.iface_id,
            h.cmd.handle,
            72,
            &[quad_addr, 0, 0, bad_flags],
        );
        assert_eq!(out.return_value, HRESULT_E_INVALIDARG);
    }

    h.release_all();
}

#[test]
fn write_value_zero_address_closed_cmdlist_and_unmapped_address_behave_safely() {
    let h = WriteValueHarness::new();
    let mut after_unmapped = 0u32;

    ok_slot(&h.module, h.cmd, 71, &[0, 0x1111_2222, 0, 0]);
    ok_slot(&h.module, h.cmd, 72, &[0, 0x3333_4444_5555_6666, 0, 0]);
    ok_slot(&h.module, h.cmd, 71, &[0x1000, 0xAAAA_BBBB, 0, 0]);
    ok_slot(&h.module, h.cmd, 72, &[0x1000, 0xCCCC_DDDD, 0, 1]);
    ok_slot(
        &h.module,
        h.cmd,
        71,
        &[ptr_u64(&raw mut after_unmapped), 0x7788_99AA, 0, 0],
    );
    ok_slot(&h.module, h.cmd, 9, &[]);

    let closed_32 = h
        .module
        .invoke_com(h.cmd.iface_id, h.cmd.handle, 71, &[0, 1, 0, 0]);
    assert_eq!(closed_32.return_value, HRESULT_E_INVALIDARG);
    let closed_64 = h
        .module
        .invoke_com(h.cmd.iface_id, h.cmd.handle, 72, &[0, 1, 0, 0]);
    assert_eq!(closed_64.return_value, HRESULT_E_INVALIDARG);

    h.execute(true);
    assert_eq!(after_unmapped, 0x7788_99AA);
    h.release_all();
}

#[test]
fn write_value_waits_for_gpu_completion_and_orders_before_queue_signal() {
    let h = WriteValueHarness::new_deferred();
    let mut out = 0u64;
    let fence = create_com_obj(&h.module, h.dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let marker = AtomicU32::new(0);
    let gpu_ts = AtomicU64::new(0);

    ok_slot(
        &h.module,
        h.cmd,
        71,
        &[ptr_u64(&raw const marker), 0xCAFE_BABE],
    );
    ok_slot(&h.module, h.cmd, 72, &[ptr_u64(&raw const gpu_ts), 0, 0, 1]);
    ok_slot(&h.module, h.cmd, 9, &[]);

    h.execute(true);

    let fence_p = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
    ok_slot(&h.module, h.queue, 14, &[ptr_u64(&raw const fence_p), 42]);

    h.mock.wait_for_wait_ticket_calls(1);
    assert_eq!(marker.load(Ordering::Acquire), 0);
    assert_eq!(gpu_ts.load(Ordering::Acquire), 0);

    let mut cal_before_complete = 0u64;
    ok_slot(
        &h.module,
        h.queue,
        19,
        &[ptr_u64(&raw mut cal_before_complete), 0],
    );
    h.mock.set_completed_point(1);

    wait_for_fence_value(&h.module, fence, 42);
    assert_eq!(marker.load(Ordering::Acquire), 0xCAFE_BABE);
    assert!(gpu_ts.load(Ordering::Acquire) >= cal_before_complete);

    h.module.release_com(fence.iface_id, fence.handle);
    h.release_all();
}

#[test]
fn scarlett_depth_bounds_slot_70_and_wait_for_value_slots_73_74_work() {
    let services = D3D12XServices::new();
    let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    let cmd_h = 10u64;
    assert!(
        insert_unique(
            &mut tables.command_lists,
            cmd_h,
            CommandListState::new(1, 0, 2, None, false)
        )
        .is_ok()
    );
    let ComInvokeOutcome::Completed(out_66) = invoke_command_list(
        &services,
        &mut tables,
        cmd_h,
        66,
        &[u64::from(0.1f32.to_bits()), u64::from(0.9f32.to_bits())],
        ComInvokeContext::default(),
    ) else {
        panic!("expected completed slot 66");
    };
    assert_eq!(out_66.return_value, HRESULT_S_OK);
    assert_eq!(
        tables
            .command_lists
            .get(&cmd_h)
            .and_then(|c| c.last_depth_bounds),
        Some((0.1f32, 0.9f32))
    );

    let ComInvokeOutcome::Completed(out_70) = invoke_command_list(
        &services,
        &mut tables,
        cmd_h,
        70,
        &[u64::from(0.25f32.to_bits()), u64::from(0.75f32.to_bits())],
        ComInvokeContext::default(),
    ) else {
        panic!("expected completed slot 70");
    };
    assert_eq!(out_70.return_value, HRESULT_S_OK);
    assert_eq!(
        tables
            .command_lists
            .get(&cmd_h)
            .and_then(|c| c.last_depth_bounds),
        Some((0.25f32, 0.75f32))
    );

    let h = WriteValueHarness::new();
    ok_slot(&h.module, h.cmd, 73, &[0x2000, 1, 0]);
    ok_slot(&h.module, h.cmd, 74, &[0x2008, 2, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    h.execute(false);

    let barriers: Vec<MemoryBarrierOp> = h
        .take_submitted_ops()
        .into_iter()
        .filter_map(|op| match op {
            RecordedGpuOp::MemoryBarrier(barrier) => Some(barrier),
            _ => None,
        })
        .collect();
    assert_eq!(
        barriers,
        vec![
            MemoryBarrierOp {
                src_stage: BarrierStage::All,
                dst_stage: BarrierStage::All,
            };
            2
        ]
    );
    h.release_all();
}

#[test]
fn write_value_recorded_in_bundle_executes_on_primary_submit() {
    let h = WriteValueHarness::new();
    let mut out = 0u64;
    let bundle_alloc = create_com_obj(&h.module, h.dev, 9, &[1, 0, ptr_u64(&raw mut out)]);
    let bundle_alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, bundle_alloc.handle);
    let bundle = create_com_obj(
        &h.module,
        h.dev,
        12,
        &[
            0,
            1,
            ptr_u64(&raw const bundle_alloc_p),
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );

    let mut marker = 0u64;
    ok_slot(
        &h.module,
        bundle,
        72,
        &[ptr_u64(&raw mut marker), 0x1122_3344_5566_7788, 0, 0],
    );
    ok_slot(&h.module, bundle, 9, &[]);

    let bundle_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, bundle.handle);
    ok_slot(&h.module, h.cmd, 27, &[ptr_u64(&raw const bundle_p)]);
    ok_slot(&h.module, h.cmd, 9, &[]);

    assert_eq!(marker, 0);
    h.execute(true);
    assert_eq!(marker, 0x1122_3344_5566_7788);

    h.module.release_com(bundle.iface_id, bundle.handle);
    h.module
        .release_com(bundle_alloc.iface_id, bundle_alloc.handle);
    h.release_all();
}
