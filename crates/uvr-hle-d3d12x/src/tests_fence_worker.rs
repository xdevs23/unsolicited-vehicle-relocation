// SPDX-License-Identifier: MIT

#[path = "tests_fence_worker_fx.rs"]
mod fx;

use std::mem::align_of;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::thread;

use uvr_runtime_core::ComDispatcher;

use self::fx::{
    assert_direct_write_value_signal_isolation_and_drain, setup_executed_queue_and_fence,
    setup_queue_and_fence, wait_for_fence_value,
};
use crate::error::HRESULT_DXGI_ERROR_DEVICE_REMOVED;
use crate::tables_msg::FenceWaitStep;
use crate::tests::mock_gfx::TicketWaitMode;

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

    harness.mock_state.wait_for_wait_ticket_calls(1);
    assert_eq!(harness.mock_state.snapshot().wait_ticket_calls, 1);

    // SAFETY: `fence` is still alive and its boxed `AtomicU64` remains valid until `release_all` below.
    assert_eq!(unsafe { (*cell_ptr).load(Ordering::Acquire) }, 0);

    let notify = match harness
        .module
        .inner
        .tables
        .poll_or_register_fence_wait(harness.fence.handle, u64::MAX)
    {
        Ok(FenceWaitStep::WaitForNotification { notify }) => notify,
        Ok(_) => panic!("expected WaitForNotification before GPU completes"),
        Err(err) => panic!("register fence waiter failed: {err}"),
    };

    let state_bg = harness.mock_state.clone();
    let completer = thread::spawn(move || {
        state_bg.set_completed_point(1);
    });

    if let Err(err) = notify.recv() {
        panic!("fence notification failed: {err}");
    }
    let remaining_pending = wait_for_fence_value(&harness.module, harness.fence, 42);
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

    let remaining_pending = wait_for_fence_value(&harness.module, harness.fence, 9);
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

    let remaining_pending = wait_for_fence_value(&harness.module, harness.fence, 42);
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

    let remaining_pending = wait_for_fence_value(&harness.module, harness.fence, 7);
    assert_eq!(remaining_pending, 0);
    assert_eq!(marker.load(Ordering::Acquire), 0x2222_2222);

    harness.release_all();
}

#[test]
fn cross_queue_signal_isolates_unrelated_write_values_and_propagates_through_queue_wait() {
    assert_direct_write_value_signal_isolation_and_drain();

    let mut harness = setup_queue_and_fence(TicketWaitMode::DeferredHeld, false);
    let queue_b = harness.create_queue();
    let fence_b = harness.create_fence();

    let marker = AtomicU32::new(0);
    harness.record_write_u32_and_execute(harness.queue, &marker, 0xCAFE_BABE);
    harness.wait_for_ticket_wait_and_complete_point(1, 1);

    harness.signal_queue(harness.queue, harness.fence, 1);
    assert_eq!(harness.fence_completed_value(harness.fence), 0);
    assert_eq!(harness.mock_state.snapshot().wait_ticket_calls, 1);

    harness.signal_queue(queue_b, fence_b, 1);
    assert_eq!(harness.fence_completed_value(fence_b), 1);

    harness.wait_queue(queue_b, harness.fence, 1);
    harness.signal_queue(queue_b, fence_b, 2);
    assert_eq!(harness.fence_completed_value(fence_b), 1);
    assert_eq!(marker.load(Ordering::Acquire), 0);

    harness.release_held_ticket();

    let remaining_pending = wait_for_fence_value(&harness.module, fence_b, 2);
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
        let shutdown_notify = match harness
            .module
            .inner
            .tables
            .poll_or_register_fence_wait(harness.fence.handle, u64::MAX)
        {
            Ok(FenceWaitStep::WaitForNotification { notify }) => notify,
            Ok(_) => panic!("expected WaitForNotification before shutdown"),
            Err(err) => panic!("register shutdown waiter failed: {err}"),
        };
        let waiter = scope.spawn(|| {
            harness
                .module
                .invoke_com(harness.fence.iface_id, harness.fence.handle, 9, &[5, 0])
        });
        let shutdown_thread = scope.spawn(|| {
            harness.module.shutdown();
        });
        if let Err(err) = shutdown_notify.recv() {
            panic!("shutdown notification failed: {err}");
        }
        assert!(harness.module.inner.services.fence_sync.is_shut_down());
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

#[test]
fn write_value_watermark_advances_only_contiguously_across_out_of_order_completions() {
    let flags = crate::state_services::FenceSyncFlags::new();
    assert_eq!(flags.completed_write_seq(), 0);
    assert!(!flags.mark_write_values_completed(0));
    assert!(flags.mark_write_values_completed(1));
    assert_eq!(flags.completed_write_seq(), 1);

    assert!(!flags.mark_write_values_completed(3));
    assert_eq!(flags.completed_write_seq(), 1);
    assert!(flags.has_pending_write_values(2));
    assert!(flags.has_pending_write_values(3));

    assert!(!flags.mark_write_values_completed(4));
    assert!(!flags.mark_write_values_completed(3));
    assert_eq!(flags.completed_write_seq(), 1);

    assert!(flags.mark_write_values_completed(2));
    assert_eq!(flags.completed_write_seq(), 4);
    assert!(!flags.has_pending_write_values(2));
    assert!(!flags.has_pending_write_values(4));
    assert!(!flags.mark_write_values_completed(2));
}
