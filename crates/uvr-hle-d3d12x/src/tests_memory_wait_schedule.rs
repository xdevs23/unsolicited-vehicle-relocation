// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::thread;

use uvr_gfx_core::QueueRole;
use uvr_runtime_core::{ComDispatcher, DxMetricKind};

use crate::abi::D3D12_COMMAND_LIST_TYPE_COMPUTE;
use crate::error::HRESULT_S_OK;
use crate::tests::ptr_u64;
use crate::tests::render_present_tests::ok_slot;
use crate::tests_memory_wait_fixture::{
    GREATER_EQUAL,
    ListOp::{Dispatch, Wait32, Wait64, Write32, Write64},
    MemoryWaitRig,
};

#[test]
fn queue_waiting_before_the_write_runs_in_order_after_the_writers_ticket() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let marker = AtomicU64::new(0);
    let addr = ptr_u64(&raw const marker);
    let waiter = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let writer = rig.queue(0);
    let fence = rig.fence();

    rig.execute(
        waiter,
        true,
        &[Wait64(addr, GREATER_EQUAL, 1), Dispatch(10)],
    );
    rig.execute(waiter, true, &[Dispatch(11)]);
    rig.signal(waiter, fence, 5);
    assert_eq!(rig.submitted_waits(), Vec::<Vec<_>>::new());

    rig.execute(writer, true, &[Dispatch(20)]);
    assert_eq!(rig.submitted_dispatches(), vec![20]);
    rig.mock.set_role_completed_point(QueueRole::Graphics, 1);
    rig.mock
        .set_role_completed_point(QueueRole::Compute, u64::MAX);
    assert_eq!(rig.fence_value(fence), 0);

    rig.execute(writer, true, &[Dispatch(21), Write64(addr, 1)]);
    ok_slot(&rig.module, fence, 9, &[5, 0]);
    assert_eq!(rig.submitted_dispatches(), vec![20, 21, 10, 11]);
    assert_eq!(
        rig.submitted_waits(),
        vec![vec![], vec![], vec![(QueueRole::Graphics, 2)], vec![]]
    );
    assert_eq!(marker.load(Ordering::Acquire), 0);
    assert_eq!(rig.fence_value(fence), 5);

    rig.mock.set_role_completed_point(QueueRole::Graphics, 2);
    rig.module.shutdown();
}

#[test]
fn blocked_queue_leaves_other_queues_free_to_execute_and_signal() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let blocked = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let free = rig.queue(0);
    let (blocked_fence, free_fence) = (rig.fence(), rig.fence());

    rig.execute(
        blocked,
        true,
        &[
            Wait32(ptr_u64(&raw const marker), GREATER_EQUAL, 1),
            Dispatch(1),
        ],
    );
    rig.signal(blocked, blocked_fence, 1);
    for round in 1..=3 {
        rig.execute(free, true, &[Dispatch(100 + round)]);
        rig.signal(free, free_fence, u64::from(round));
        assert_eq!(rig.fence_value(free_fence), u64::from(round));
    }
    assert_eq!(rig.submitted_dispatches(), vec![101, 102, 103]);
    assert_eq!(rig.fence_value(blocked_fence), 0);
    rig.module.shutdown();
}

#[test]
fn one_list_splits_at_its_own_wait_and_counts_as_one_submission() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let marker = AtomicU64::new(0);
    let addr = ptr_u64(&raw const marker);
    let queue = rig.queue(0);
    rig.execute(
        queue,
        true,
        &[
            Dispatch(1),
            Write64(addr, 1),
            Wait64(addr, GREATER_EQUAL, 1),
            Dispatch(2),
        ],
    );
    assert_eq!(rig.submitted_dispatches(), vec![1, 2]);
    assert_eq!(
        rig.submitted_waits(),
        vec![vec![], vec![(QueueRole::Graphics, 1)]]
    );
    assert_eq!(rig.sink.total(DxMetricKind::Submit), 1);
    assert_eq!(rig.sink.total(DxMetricKind::GpuWorkStart), 1);
    assert_eq!(rig.resolver.compute_calls.load(Ordering::SeqCst), 1);
    assert_eq!(rig.resolver.frame_boundaries.load(Ordering::SeqCst), 1);
    assert_eq!(rig.module.shader_touch_seen_count().ok(), Some(1));

    rig.mock.set_completed_point(2);
    rig.module.shutdown();
}

#[test]
fn deferred_batch_reports_its_submission_once_after_the_last_segment() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let waiter = rig.queue(0);
    let writer = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    rig.execute(
        waiter,
        true,
        &[
            Dispatch(1),
            Wait32(addr, GREATER_EQUAL, 1),
            Dispatch(2),
            Wait32(addr, GREATER_EQUAL, 2),
            Dispatch(3),
        ],
    );
    assert_eq!(rig.submitted_dispatches(), vec![1]);
    assert_eq!(rig.sink.total(DxMetricKind::Submit), 0);
    assert_eq!(rig.resolver.frame_boundaries.load(Ordering::SeqCst), 0);

    rig.execute(writer, true, &[Write32(addr, 1)]);
    rig.execute(writer, true, &[Write32(addr, 2)]);
    rig.drain_fence(waiter);
    assert_eq!(rig.submitted_dispatches(), vec![1, 2, 3]);
    assert_eq!(rig.sink.total(DxMetricKind::Submit), 3);
    assert_eq!(rig.resolver.frame_boundaries.load(Ordering::SeqCst), 1);
    assert_eq!(
        rig.sink.total(DxMetricKind::GpuWorkStart),
        rig.sink.total(DxMetricKind::GpuWorkDone)
    );
    rig.module.shutdown();
}

#[test]
fn consecutive_waits_all_hold_back_the_work_behind_them() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let markers = [AtomicU64::new(0), AtomicU64::new(0)];
    let [first, second] = [0, 1].map(|idx| ptr_u64(&raw const markers[idx]));
    let waiter = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let writer = rig.queue(0);
    rig.execute(
        waiter,
        true,
        &[
            Wait64(first, GREATER_EQUAL, 1),
            Wait64(second, GREATER_EQUAL, 1),
            Dispatch(1),
        ],
    );
    rig.execute(writer, true, &[Dispatch(20), Write64(second, 1)]);
    rig.execute(writer, true, &[Dispatch(21)]);
    assert_eq!(rig.submitted_dispatches(), vec![20, 21]);

    rig.execute(writer, true, &[Dispatch(22), Write64(first, 1)]);
    rig.wait_submits(4);
    assert_eq!(rig.submitted_dispatches(), vec![20, 21, 22, 1]);
    assert_eq!(
        rig.submitted_waits().last(),
        Some(&vec![(QueueRole::Graphics, 3)])
    );
    rig.mock.set_completed_point(4);
    rig.module.shutdown();
}

#[test]
fn values_already_in_guest_memory_run_immediately_without_a_gpu_wait() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let quad = AtomicU64::new(0x7_0000_0000);
    let dwords = [AtomicU32::new(3), AtomicU32::new(u32::MAX)];
    let queue = rig.queue(0);
    rig.execute(
        queue,
        true,
        &[
            Wait64(ptr_u64(&raw const quad), GREATER_EQUAL, 0x7_0000_0000),
            Wait32(ptr_u64(&raw const dwords[0]), 3, 0x5_0000_0003),
            Dispatch(4),
        ],
    );
    assert_eq!(rig.submitted_dispatches(), vec![4]);
    assert_eq!(rig.submitted_waits(), vec![vec![]]);
    rig.mock.set_completed_point(1);
    rig.module.shutdown();
}

#[test]
fn present_runs_only_after_deferred_work_of_its_queue_was_submitted() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let presenter = rig.queue(0);
    let writer = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    rig.execute(
        presenter,
        true,
        &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)],
    );
    assert_eq!(rig.present(presenter), HRESULT_S_OK);
    rig.execute(writer, true, &[Dispatch(20)]);
    assert_eq!(rig.sink.total(DxMetricKind::Present), 0);
    rig.execute(writer, true, &[Write32(addr, 1)]);
    rig.wait_presents(1);
    assert_eq!(rig.submitted_dispatches(), vec![20, 1]);
    assert_eq!(
        rig.sink
            .recorded_kinds(&[DxMetricKind::Submit, DxMetricKind::Present])
            .last(),
        Some(&DxMetricKind::Present)
    );
    assert_eq!(rig.sink.total(DxMetricKind::Submit), 3);
    rig.module.shutdown();
}

#[test]
fn compiling_queue_does_not_stop_another_queue_from_releasing_a_third() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let compiling = rig.queue(0);
    let writer = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let waiter = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let fence = rig.fence();
    let gate = rig.resolver.hold_compute_compiles();
    thread::scope(|scope| {
        let compile = scope.spawn(|| rig.execute(compiling, true, &[Dispatch(1)]));
        gate.wait_for_compile();
        rig.execute(waiter, true, &[Wait32(addr, GREATER_EQUAL, 1)]);
        rig.signal(waiter, fence, 3);
        assert_eq!(rig.fence_value(fence), 0);
        rig.execute(writer, true, &[Write32(addr, 1)]);
        rig.drain_fence(waiter);
        assert_eq!(rig.fence_value(fence), 3);
        assert!(!compile.is_finished());
        gate.open();
        assert!(compile.join().is_ok());
    });
    assert_eq!(rig.submitted_dispatches(), vec![1]);
    ok_slot(&rig.module, fence, 9, &[3, 0]);
    rig.module.shutdown();
}

#[test]
fn uncontended_fast_path_skips_scheduler_and_fifo_engages_when_blocked() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let queue = rig.queue(0);
    let writer = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let fence = rig.fence();

    assert_eq!(rig.module.inner.queue_waits.active_lane_count(), 0);
    rig.execute(queue, true, &[Dispatch(1)]);
    assert_eq!(rig.module.inner.queue_waits.active_lane_count(), 0);
    rig.signal(queue, fence, 1);
    assert_eq!(rig.module.inner.queue_waits.active_lane_count(), 0);
    rig.wait(queue, fence, 1);
    assert_eq!(rig.module.inner.queue_waits.active_lane_count(), 0);
    assert_eq!(rig.present(queue), HRESULT_S_OK);
    assert_eq!(rig.module.inner.queue_waits.active_lane_count(), 0);

    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    rig.execute(queue, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(2)]);
    assert_eq!(rig.module.inner.queue_waits.active_lane_count(), 1);
    rig.signal(queue, fence, 5);
    assert_eq!(rig.present(queue), HRESULT_S_OK);
    rig.execute(queue, true, &[Dispatch(3)]);
    assert_eq!(rig.fence_value(fence), 1);
    assert_eq!(rig.sink.total(DxMetricKind::Present), 1);
    assert_eq!(rig.submitted_dispatches(), vec![1]);

    rig.execute(writer, true, &[Write32(addr, 1)]);
    rig.wait_presents(2);
    rig.drain_fence(queue);
    assert_eq!(rig.fence_value(fence), 5);
    assert_eq!(rig.submitted_dispatches(), vec![1, 2, 3]);

    rig.module.release_com(queue.iface_id, queue.handle);
    assert_eq!(rig.module.inner.queue_waits.active_lane_count(), 0);
    rig.module.shutdown();
}
