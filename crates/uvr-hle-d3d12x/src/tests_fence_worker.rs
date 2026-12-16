// SPDX-License-Identifier: MIT

use std::mem::align_of;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::GraphicsBackendConsumer;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::D3D12CommandQueueDesc;
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend, TicketWaitMode};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct FenceTestHarness {
    module: D3D12XModule,
    mock_state: Arc<Mutex<MockGpuState>>,
    queue: CreatedComObject,
    fence: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

impl FenceTestHarness {
    fn release_all(self) {
        for obj in self.owned {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module.shutdown();
    }
}

fn setup_executed_queue_and_fence(ticket_wait_mode: TicketWaitMode) -> FenceTestHarness {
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
    let fence = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out_slot)]);
    let owned = vec![cmd, alloc, fence, queue, dev];
    FenceTestHarness {
        module,
        mock_state,
        queue,
        fence,
        owned,
    }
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

    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, harness.fence.handle);
    assert_eq!(
        harness
            .module
            .invoke_com(
                harness.queue.iface_id,
                harness.queue.handle,
                14,
                &[ptr_u64(&raw const fence_proxy), 42],
            )
            .return_value,
        HRESULT_S_OK
    );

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

    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, harness.fence.handle);
    assert_eq!(
        harness
            .module
            .invoke_com(
                harness.queue.iface_id,
                harness.queue.handle,
                14,
                &[ptr_u64(&raw const fence_proxy), 9],
            )
            .return_value,
        HRESULT_S_OK
    );

    let remaining_pending = wait_for_fence_value(&harness.module, harness.fence.handle, 9);
    assert_eq!(remaining_pending, 0);

    harness.module.shutdown();
    harness.release_all();
}
