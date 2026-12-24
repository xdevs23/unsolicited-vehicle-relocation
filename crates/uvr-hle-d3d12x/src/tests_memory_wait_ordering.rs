// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;

use uvr_gfx_core::QueueRole;
use uvr_runtime_core::{ComDispatcher, DxMetricKind};

use crate::abi::D3D12_COMMAND_LIST_TYPE_COMPUTE;
use crate::error::HRESULT_S_OK;
use crate::tests::ptr_u64;
use crate::tests::render_present_tests::ok_slot;
use crate::tests_memory_wait_fixture::{
    GREATER_EQUAL,
    ListOp::{Dispatch, Wait32, Write32},
    MemoryWaitRig,
};

const NEVER: u64 = 1;
const ALWAYS: u64 = 8;

#[test]
fn guest_cpu_write_releases_wait_promptly_on_com_and_direct_store() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let queue = rig.queue(0);
    let other = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let fence = rig.fence();

    rig.execute(queue, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)]);
    rig.signal(queue, fence, 1);
    assert_eq!(rig.fence_value(fence), 0);
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());
    marker.store(1, Ordering::Release);
    ok_slot(&rig.module, fence, 9, &[1, 0]);
    assert_eq!(rig.submitted_dispatches(), vec![1]);

    rig.execute(queue, true, &[Wait32(addr, GREATER_EQUAL, 2), Dispatch(2)]);
    marker.store(2, Ordering::Release);
    rig.signal(other, rig.fence(), 1);
    rig.drain_fence(queue);
    assert_eq!(rig.submitted_dispatches(), vec![1, 2]);
    rig.module.shutdown();
}

#[test]
fn queue_that_resets_its_marker_ignores_the_stale_value_still_in_memory() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let marker = AtomicU32::new(5);
    let addr = ptr_u64(&raw const marker);
    let waiter = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let writer = rig.queue(0);
    rig.execute(
        waiter,
        true,
        &[
            Write32(addr, 0),
            Wait32(addr, GREATER_EQUAL, 1),
            Dispatch(1),
        ],
    );
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());
    rig.execute(writer, true, &[Dispatch(20), Write32(addr, 1)]);
    rig.wait_submits(2);
    assert_eq!(rig.submitted_dispatches(), vec![20, 1]);
    assert_eq!(
        rig.submitted_waits().last(),
        Some(&vec![(QueueRole::Graphics, 2)])
    );
    rig.mock.set_completed_point(3);
    rig.module.shutdown();
}

#[test]
fn landed_gpu_write_no_longer_satisfies_waits_after_the_cpu_resets_the_marker() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let waiter = rig.queue(0);
    let writer = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    rig.execute(writer, true, &[Write32(addr, 1)]);
    assert_eq!(marker.swap(0, Ordering::AcqRel), 1);

    rig.execute(waiter, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)]);
    rig.execute(writer, true, &[Dispatch(20)]);
    assert_eq!(rig.submitted_dispatches(), vec![20]);
    rig.execute(writer, true, &[Write32(addr, 1)]);
    rig.drain_fence(waiter);
    assert_eq!(rig.submitted_dispatches(), vec![20, 1]);
    rig.module.shutdown();
}

#[test]
fn fence_wait_on_a_deferred_signal_holds_back_the_waiting_queue() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let signaling = rig.queue(0);
    let dependent = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let writer = rig.queue(0);
    let fence = rig.fence();

    rig.signal(signaling, fence, 1);
    rig.execute(
        signaling,
        true,
        &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)],
    );
    rig.signal(signaling, fence, 5);
    rig.wait(dependent, fence, 1);
    rig.execute(dependent, true, &[Dispatch(30)]);
    assert_eq!(rig.submitted_dispatches(), vec![30]);
    rig.wait(dependent, fence, 5);
    rig.execute(dependent, true, &[Dispatch(31)]);
    assert_eq!(rig.submitted_dispatches(), vec![30]);

    rig.execute(writer, true, &[Write32(addr, 1)]);
    rig.wait_submits(4);
    assert_eq!(rig.submitted_dispatches(), vec![30, 1, 31]);
    assert_eq!(
        rig.submitted_waits().last(),
        Some(&vec![(QueueRole::Graphics, 3)])
    );
    rig.mock.set_completed_point(4);
    rig.module.shutdown();
}

#[test]
fn failed_writer_submission_does_not_write_marker_or_release_waiting_queue() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let waiter = rig.queue(0);
    let writer = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    rig.execute(waiter, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)]);
    rig.mock.set_fail_next_submit(true);
    assert_ne!(
        rig.execute_result(writer, true, &[Dispatch(20), Write32(addr, 1)]),
        HRESULT_S_OK
    );
    rig.drain_fence(writer);
    assert_eq!(marker.load(Ordering::Acquire), 0);
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

    rig.execute(writer, true, &[Write32(addr, 1)]);
    rig.drain_fence(waiter);
    assert_eq!(marker.load(Ordering::Acquire), 1);
    assert_eq!(rig.submitted_dispatches(), vec![1]);
    rig.module.shutdown();
}

#[test]
fn tracked_writes_release_waits_when_guest_memory_is_not_live() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let waiter = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let writer = rig.queue(0);
    let addr = 0x2000;
    rig.execute(writer, false, &[Write32(addr, 1)]);
    rig.execute(
        waiter,
        false,
        &[Wait32(addr, GREATER_EQUAL, 2), Dispatch(2)],
    );
    rig.execute(waiter, false, &[Wait32(addr, ALWAYS, 0), Dispatch(3)]);
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());
    rig.execute(writer, false, &[Write32(addr, 2)]);
    rig.wait_submits(4);
    assert_eq!(rig.submitted_dispatches(), vec![2, 3]);
    assert_eq!(
        rig.submitted_waits().get(2),
        Some(&vec![(QueueRole::Graphics, 2)])
    );
    rig.module.shutdown();
}

#[test]
fn releasing_a_blocked_queue_discards_blocked_ops_including_deferred_present() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let blocked = rig.queue(0);
    let other = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    rig.execute(blocked, true, &[Wait32(addr, NEVER, 0), Dispatch(1)]);
    assert_eq!(rig.present(blocked), HRESULT_S_OK);
    rig.module.release_com(blocked.iface_id, blocked.handle);
    rig.execute(other, true, &[Dispatch(2), Write32(addr, 1)]);
    assert_eq!(rig.submitted_dispatches(), vec![2]);
    assert_eq!(rig.sink.total(DxMetricKind::Present), 0);

    let presenting = rig.queue(0);
    rig.execute(presenting, true, &[Wait32(addr, NEVER, 0)]);
    assert_eq!(rig.present(presenting), HRESULT_S_OK);
    rig.module.shutdown();
    assert_eq!(rig.sink.total(DxMetricKind::Present), 0);
}

#[test]
fn releasing_queue_drains_runnable_ops_and_trailing_signal() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let q1 = rig.queue(0);
    let q2 = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let fence = rig.fence();

    rig.execute(q1, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)]);
    rig.execute(q1, true, &[Write32(addr, 2)]);
    rig.signal(q1, fence, 1);

    rig.execute(q2, true, &[Write32(addr, 1)]);
    rig.module.release_com(q1.iface_id, q1.handle);

    assert_eq!(marker.load(Ordering::Acquire), 2);
    assert_eq!(rig.fence_value(fence), 1);
    assert_eq!(rig.submitted_dispatches(), vec![1]);
    rig.module.shutdown();
}

fn run_token_ring(rig: &MemoryWaitRig) {
    const ROUNDS: u32 = 40;
    let tokens = [const { AtomicU32::new(0) }; 4];
    let addresses = [0, 1, 2, 3].map(|idx| ptr_u64(&raw const tokens[idx]));
    let queues = [
        0,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        0,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
    ]
    .map(|queue_type| rig.queue(queue_type));
    thread::scope(|scope| {
        let mut runners = Vec::new();
        for (idx, queue) in (0u32..).zip(queues) {
            let own = addresses[usize::try_from(idx).unwrap_or(0)];
            let next = addresses[usize::try_from((idx + 1) % 4).unwrap_or(0)];
            runners.push(scope.spawn(move || {
                for round in 1..=ROUNDS {
                    let passed = if idx == 3 { round + 1 } else { round };
                    rig.execute(
                        queue,
                        true,
                        &[
                            Wait32(own, GREATER_EQUAL, u64::from(round)),
                            Dispatch(round * 10 + idx),
                            Write32(next, u64::from(passed)),
                        ],
                    );
                }
                ok_slot(&rig.module, queue, 32, &[0, 0]);
            }));
        }
        let starter = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
        rig.execute(starter, true, &[Write32(addresses[0], 1)]);
        assert!(runners.into_iter().all(|runner| runner.join().is_ok()));
        rig.wait_presents(4);
    });
    let expected: Vec<u32> = (1..=ROUNDS)
        .flat_map(|round| (0..4).map(move |idx| round * 10 + idx))
        .collect();
    assert_eq!(rig.submitted_dispatches(), expected);
    rig.mock.set_completed_point(u64::MAX);
    rig.module.shutdown();
}

#[test]
fn queues_passing_a_token_in_a_ring_from_many_threads_never_deadlock_or_reorder() {
    run_token_ring(&MemoryWaitRig::with_instant_gpu());
    run_token_ring(&MemoryWaitRig::with_unfinished_gpu());
}
