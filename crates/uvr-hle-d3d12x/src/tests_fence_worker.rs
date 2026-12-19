// SPDX-License-Identifier: MIT

use std::mem::align_of;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::GraphicsBackendConsumer;
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject,
};

use crate::D3D12XModule;
use crate::abi::D3D12CommandQueueDesc;
use crate::error::{HRESULT_DXGI_ERROR_DEVICE_REMOVED, HRESULT_S_OK};
use crate::guids::IID_ID3D12DEVICE;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend, TicketWaitMode};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct FenceTestHarness {
    module: D3D12XModule,
    mock_state: Arc<Mutex<MockGpuState>>,
    dev: CreatedComObject,
    alloc: CreatedComObject,
    queue: CreatedComObject,
    fence: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

impl FenceTestHarness {
    fn create_queue(&mut self) -> CreatedComObject {
        let mut out_slot = 0u64;
        let q_desc = D3D12CommandQueueDesc::default();
        let queue = create_com_obj(
            &self.module,
            self.dev,
            8,
            &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
        );
        self.owned.insert(0, queue);
        queue
    }

    fn create_fence(&mut self) -> CreatedComObject {
        let mut out_slot = 0u64;
        let fence = create_com_obj(
            &self.module,
            self.dev,
            36,
            &[0, 0, 0, ptr_u64(&raw mut out_slot)],
        );
        self.owned.insert(0, fence);
        fence
    }

    fn create_open_cmd(&mut self) -> CreatedComObject {
        let mut out_slot = 0u64;
        let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, self.alloc.handle);
        let cmd = create_com_obj(
            &self.module,
            self.dev,
            12,
            &[
                0,
                0,
                ptr_u64(&raw const alloc_proxy),
                0,
                0,
                ptr_u64(&raw mut out_slot),
            ],
        );
        self.owned.insert(0, cmd);
        cmd
    }

    fn execute_live_cmd_on(&self, queue: CreatedComObject, cmd: CreatedComObject) {
        let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
        let lists = [ptr_u64(&raw const cmd_proxy)];
        let ctx = ComInvokeContext {
            has_host_allocator: true,
            ..ComInvokeContext::default()
        };
        let outcome = self.module.invoke_com_with_context(
            queue.iface_id,
            queue.handle,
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

    fn record_write_u32_and_execute(
        &mut self,
        queue: CreatedComObject,
        marker: &AtomicU32,
        value: u64,
    ) {
        let cmd = self.create_open_cmd();
        assert_eq!(
            self.module
                .invoke_com(cmd.iface_id, cmd.handle, 71, &[ptr_u64(marker), value])
                .return_value,
            HRESULT_S_OK
        );
        assert_eq!(
            self.module
                .invoke_com(cmd.iface_id, cmd.handle, 9, &[])
                .return_value,
            HRESULT_S_OK
        );
        self.execute_live_cmd_on(queue, cmd);
    }

    fn signal_queue(&self, queue: CreatedComObject, fence: CreatedComObject, value: u64) {
        let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
        assert_eq!(
            self.module
                .invoke_com(
                    queue.iface_id,
                    queue.handle,
                    14,
                    &[ptr_u64(&raw const fence_proxy), value],
                )
                .return_value,
            HRESULT_S_OK
        );
    }

    fn wait_queue(&self, queue: CreatedComObject, fence: CreatedComObject, value: u64) {
        let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
        assert_eq!(
            self.module
                .invoke_com(
                    queue.iface_id,
                    queue.handle,
                    15,
                    &[ptr_u64(&raw const fence_proxy), value],
                )
                .return_value,
            HRESULT_S_OK
        );
    }

    fn fence_completed_value(&self, fence: CreatedComObject) -> u64 {
        self.module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value
    }

    fn wait_for_ticket_wait_and_complete_point(&self, min_calls: usize, completed_point: u64) {
        let wait_cv = match self.mock_state.lock() {
            Ok(guard) => Arc::clone(&guard.wait_cv),
            Err(err) => panic!("mock state poisoned: {err}"),
        };
        let guard = match self.mock_state.lock() {
            Ok(guard) => guard,
            Err(err) => panic!("mock state poisoned: {err}"),
        };
        let mut guard = match wait_cv.wait_while(guard, |st| st.wait_ticket_calls < min_calls) {
            Ok(guard) => guard,
            Err(err) => panic!("wait_while poisoned: {err}"),
        };
        guard.completed_point = completed_point;
    }

    fn release_held_ticket(&self) {
        let mut guard = match self.mock_state.lock() {
            Ok(guard) => guard,
            Err(err) => panic!("mock state poisoned: {err}"),
        };
        guard.ticket_wait_mode = TicketWaitMode::Deferred;
        guard.wait_cv.notify_all();
    }

    fn release_all(self) {
        for obj in self.owned {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module.shutdown();
    }
}

fn setup_queue_and_fence(
    ticket_wait_mode: TicketWaitMode,
    submit_initial: bool,
) -> FenceTestHarness {
    clear_com_vtables();
    let mut state = MockGpuState::new();
    state.ticket_wait_mode = ticket_wait_mode;
    let mock_state = Arc::new(Mutex::new(state));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock_state),
    }));

    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let mut out_slot = 0u64;
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out_slot)]);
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
            ptr_u64(&raw mut out_slot),
        ],
    );
    if submit_initial {
        assert_eq!(
            module
                .invoke_com(cmd.iface_id, cmd.handle, 9, &[])
                .return_value,
            HRESULT_S_OK
        );
        let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
        let lists = [ptr_u64(&raw const cmd_proxy)];
        assert_eq!(
            module
                .invoke_com(
                    queue.iface_id,
                    queue.handle,
                    10,
                    &[1, ptr_u64(lists.as_ptr())]
                )
                .return_value,
            HRESULT_S_OK
        );
    }
    let fence = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out_slot)]);
    let owned = vec![cmd, alloc, fence, queue, dev];
    FenceTestHarness {
        module,
        mock_state,
        dev,
        alloc,
        queue,
        fence,
        owned,
    }
}

fn setup_executed_queue_and_fence(ticket_wait_mode: TicketWaitMode) -> FenceTestHarness {
    setup_queue_and_fence(ticket_wait_mode, true)
}

fn wait_for_fence_value(module: &D3D12XModule, fence_handle: u64, target: u64) -> usize {
    let mut tables = match module.inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => panic!("tables lock poisoned: {err}"),
    };
    loop {
        let Some(fence) = tables.fences.get(&fence_handle) else {
            panic!("fence handle missing from tables");
        };
        if fence.completed_value() >= target {
            return fence.pending_signals.len();
        }
        tables = match module.inner.wait_fences(tables) {
            Ok(guard) => guard,
            Err(err) => panic!("wait_fences failed: {err}"),
        };
    }
}

#[test]
fn get_completed_value_ptr_advances_asynchronously_without_polling_or_events() {
    let harness = setup_executed_queue_and_fence(TicketWaitMode::Deferred);

    let ptr_addr = harness
        .module
        .invoke_com(harness.fence.iface_id, harness.fence.handle, 12, &[])
        .return_value;
    assert_ne!(ptr_addr, 0);
    let Ok(raw_addr) = usize::try_from(ptr_addr) else {
        panic!("fence completed_value_ptr out of usize range");
    };
    assert!(raw_addr.is_multiple_of(align_of::<AtomicU64>()));
    let cell_ptr = std::ptr::with_exposed_provenance::<AtomicU64>(raw_addr);

    // SAFETY: `ID3D12Fence::slot_12` returned the live boxed `AtomicU64` address for `fence`, which remains alive until `release_all` below.
    assert_eq!(unsafe { (*cell_ptr).load(Ordering::Acquire) }, 0);

    harness.signal_queue(harness.queue, harness.fence, 42);

    let wait_cv = match harness.mock_state.lock() {
        Ok(guard) => Arc::clone(&guard.wait_cv),
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    let guard = match harness.mock_state.lock() {
        Ok(guard) => guard,
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    let guard = match wait_cv.wait_while(guard, |st| st.wait_ticket_calls < 1) {
        Ok(guard) => guard,
        Err(err) => panic!("wait_while poisoned: {err}"),
    };
    assert_eq!(guard.wait_ticket_calls, 1);
    drop(guard);

    // SAFETY: `fence` is still alive and its boxed `AtomicU64` remains valid until `release_all` below.
    assert_eq!(unsafe { (*cell_ptr).load(Ordering::Acquire) }, 0);

    let state_bg = Arc::clone(&harness.mock_state);
    let completer = thread::spawn(move || {
        let mut guard = match state_bg.lock() {
            Ok(guard) => guard,
            Err(err) => panic!("mock state poisoned: {err}"),
        };
        guard.completed_point = 1;
        guard.wait_cv.notify_all();
    });

    let remaining_pending = wait_for_fence_value(&harness.module, harness.fence.handle, 42);
    assert_eq!(remaining_pending, 0);

    // SAFETY: `fence` is still alive until `release_all` below, so the `AtomicU64` cell remains valid.
    assert_eq!(unsafe { (*cell_ptr).load(Ordering::Acquire) }, 42);

    if let Err(err) = completer.join() {
        panic!("completer thread panicked: {err:?}");
    }

    harness.release_all();
}

#[test]
fn module_shutdown_stops_and_joins_fence_worker_without_hanging() {
    let harness = setup_executed_queue_and_fence(TicketWaitMode::Immediate);

    harness.signal_queue(harness.queue, harness.fence, 9);

    let remaining_pending = wait_for_fence_value(&harness.module, harness.fence.handle, 9);
    assert_eq!(remaining_pending, 0);

    harness.module.shutdown();
    harness.release_all();
}

#[test]
fn queue_signal_and_get_completed_value_wait_for_queued_write_value_after_ticket_completes() {
    let mut harness = setup_queue_and_fence(TicketWaitMode::DeferredHeld, false);

    let marker = AtomicU32::new(0);
    harness.record_write_u32_and_execute(harness.queue, &marker, 0xCAFE_BABE);
    harness.wait_for_ticket_wait_and_complete_point(1, 1);

    harness.signal_queue(harness.queue, harness.fence, 42);
    assert_eq!(harness.fence_completed_value(harness.fence), 0);
    assert_eq!(marker.load(Ordering::Acquire), 0);

    harness.release_held_ticket();

    let remaining_pending = wait_for_fence_value(&harness.module, harness.fence.handle, 42);
    assert_eq!(remaining_pending, 0);
    assert_eq!(marker.load(Ordering::Acquire), 0xCAFE_BABE);
    assert_eq!(harness.fence_completed_value(harness.fence), 42);

    harness.release_all();
}

#[test]
fn queued_write_value_is_not_overtaken_by_subsequent_completed_write_value() {
    let mut harness = setup_queue_and_fence(TicketWaitMode::DeferredHeld, false);

    let marker = AtomicU32::new(0);
    harness.record_write_u32_and_execute(harness.queue, &marker, 0x1111_1111);
    harness.wait_for_ticket_wait_and_complete_point(1, u64::MAX);

    harness.record_write_u32_and_execute(harness.queue, &marker, 0x2222_2222);
    assert_eq!(marker.load(Ordering::Acquire), 0);

    harness.signal_queue(harness.queue, harness.fence, 7);
    assert_eq!(harness.fence_completed_value(harness.fence), 0);

    harness.release_held_ticket();

    let remaining_pending = wait_for_fence_value(&harness.module, harness.fence.handle, 7);
    assert_eq!(remaining_pending, 0);
    assert_eq!(marker.load(Ordering::Acquire), 0x2222_2222);

    harness.release_all();
}

#[test]
fn cross_queue_signal_isolates_unrelated_write_values_and_propagates_through_queue_wait() {
    let mut harness = setup_queue_and_fence(TicketWaitMode::DeferredHeld, false);
    let queue_b = harness.create_queue();
    let fence_b = harness.create_fence();

    let marker = AtomicU32::new(0);
    harness.record_write_u32_and_execute(harness.queue, &marker, 0xCAFE_BABE);
    harness.wait_for_ticket_wait_and_complete_point(1, 1);

    harness.signal_queue(harness.queue, harness.fence, 1);
    {
        let Ok(tables) = harness.module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(fence_a) = tables.fences.get(&harness.fence.handle) else {
            panic!("missing fence A");
        };
        assert_eq!(fence_a.pending_signals.len(), 1);
        assert_eq!(fence_a.pending_signals[0].tickets, Vec::new());
    }

    harness.signal_queue(queue_b, fence_b, 1);
    assert_eq!(harness.fence_completed_value(fence_b), 1);

    harness.wait_queue(queue_b, harness.fence, 1);
    harness.signal_queue(queue_b, fence_b, 2);
    assert_eq!(harness.fence_completed_value(fence_b), 1);
    assert_eq!(marker.load(Ordering::Acquire), 0);

    harness.release_held_ticket();

    let remaining_pending = wait_for_fence_value(&harness.module, fence_b.handle, 2);
    assert_eq!(remaining_pending, 0);
    assert_eq!(marker.load(Ordering::Acquire), 0xCAFE_BABE);
    assert_eq!(harness.fence_completed_value(harness.fence), 1);
    assert_eq!(harness.fence_completed_value(fence_b), 2);

    harness.release_all();
}

#[test]
fn shutdown_wakes_synchronous_fence_wait_without_advancing_unapplied_write_values() {
    let mut harness = setup_queue_and_fence(TicketWaitMode::DeferredHeld, false);

    let marker = AtomicU32::new(0);
    harness.record_write_u32_and_execute(harness.queue, &marker, 0xDEAD_BEEF);
    harness.wait_for_ticket_wait_and_complete_point(1, 1);

    harness.signal_queue(harness.queue, harness.fence, 5);
    assert_eq!(harness.fence_completed_value(harness.fence), 0);

    thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            harness
                .module
                .invoke_com(harness.fence.iface_id, harness.fence.handle, 9, &[5, 0])
        });
        let shutdown_thread = scope.spawn(|| {
            harness.module.shutdown();
        });
        {
            let mut tables = match harness.module.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => panic!("tables lock poisoned: {err}"),
            };
            while !harness.module.inner.is_fence_worker_shut_down() {
                tables = match harness.module.inner.wait_fences(tables) {
                    Ok(guard) => guard,
                    Err(err) => panic!("wait_fences failed: {err}"),
                };
            }
        }
        harness.release_held_ticket();
        if let Err(err) = shutdown_thread.join() {
            panic!("shutdown thread panicked: {err:?}");
        }
        let outcome = match waiter.join() {
            Ok(outcome) => outcome,
            Err(err) => panic!("waiter thread panicked: {err:?}"),
        };
        assert_eq!(outcome.return_value, HRESULT_DXGI_ERROR_DEVICE_REMOVED);
    });

    assert_eq!(marker.load(Ordering::Acquire), 0);
    assert_eq!(harness.fence_completed_value(harness.fence), 0);
    assert_eq!(
        harness
            .module
            .invoke_com(harness.fence.iface_id, harness.fence.handle, 9, &[5, 0])
            .return_value,
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );

    harness.release_all();
}
