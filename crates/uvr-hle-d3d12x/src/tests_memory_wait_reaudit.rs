// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;

use uvr_actor::reply_channel;
use uvr_gfx_core::QueueRole;
use uvr_runtime_core::{ComDispatcher, DxMetricKind};

use crate::abi::D3D12_COMMAND_LIST_TYPE_COMPUTE;
use crate::error::HRESULT_S_OK;
use crate::tests::ptr_u64;
use crate::tests::render_present_tests::ok_slot;
use crate::tests_memory_wait_fixture::{
    GREATER_EQUAL,
    ListOp::{Dispatch, Wait32, Write32},
    MemoryWaitRig, execute_recorded_list, guest_buf_filled, placed_buffer,
};

fn wait_until_nonzero(flag: &AtomicU32) -> u32 {
    let mut polls = 0u64;
    loop {
        let value = flag.load(Ordering::Acquire);
        if value != 0 {
            return value;
        }
        polls = std::hint::black_box(polls.wrapping_add(1));
    }
}

#[test]
fn fence_wait_before_deferred_signal_holds_execute_until_signal_runs() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let q1 = rig.queue(0);
    let q2 = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let fence = rig.fence();

    rig.execute(q1, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)]);
    rig.wait(q2, fence, 1);
    rig.signal(q1, fence, 1);
    rig.execute(q2, true, &[Dispatch(2)]);

    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

    marker.store(1, Ordering::Release);
    rig.wait_submits(2);
    assert_eq!(rig.submitted_dispatches(), vec![1, 2]);
    assert_eq!(
        rig.submitted_waits(),
        vec![vec![], vec![(QueueRole::Graphics, 1)]]
    );
    rig.mock.set_completed_point(u64::MAX);
    rig.module.shutdown();
}

#[test]
fn fence_wait_before_deferred_signal_holds_present_until_signal_runs() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let q1 = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let q2 = rig.queue(0);
    let fence = rig.fence();

    rig.execute(q1, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)]);
    rig.wait(q2, fence, 1);
    rig.signal(q1, fence, 1);
    assert_eq!(rig.present(q2), HRESULT_S_OK);

    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());
    assert_eq!(rig.sink.total(DxMetricKind::Present), 0);

    marker.store(1, Ordering::Release);
    rig.wait_presents(1);
    assert_eq!(rig.submitted_dispatches(), vec![1]);
    assert_eq!(rig.sink.total(DxMetricKind::Present), 1);
    assert_eq!(
        rig.sink
            .recorded_kinds(&[DxMetricKind::Submit, DxMetricKind::Present])
            .last(),
        Some(&DxMetricKind::Present)
    );
    rig.module.shutdown();
}

#[test]
fn fence_wait_before_other_queue_blocks_still_holds_later_execute() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let marker = AtomicU32::new(0);
    let addr = ptr_u64(&raw const marker);
    let q1 = rig.queue(0);
    let q2 = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let fence = rig.fence();

    rig.wait(q2, fence, 1);
    assert_eq!(rig.module.inner.queue_waits.active_lane_count(), 0);
    rig.execute(q1, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)]);
    rig.signal(q1, fence, 1);
    rig.execute(q2, true, &[Dispatch(2)]);

    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

    marker.store(1, Ordering::Release);
    rig.wait_submits(2);
    assert_eq!(rig.submitted_dispatches(), vec![1, 2]);
    assert_eq!(
        rig.submitted_waits(),
        vec![vec![], vec![(QueueRole::Graphics, 1)]]
    );
    rig.mock.set_completed_point(u64::MAX);
    rig.module.shutdown();
}

#[test]
fn multi_segment_batch_never_overtaken_by_signal_across_200_rounds() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let x = AtomicU32::new(0);
    let y = AtomicU32::new(0);
    let x_addr = ptr_u64(&raw const x);
    let y_addr = ptr_u64(&raw const y);
    let queue = rig.queue(0);
    let fence = rig.fence();

    for round in 1u64..=200 {
        x.store(0, Ordering::Release);
        y.store(0, Ordering::Release);
        thread::scope(|scope| {
            let t1 = scope.spawn(|| {
                rig.execute(
                    queue,
                    true,
                    &[
                        Dispatch(1),
                        Write32(x_addr, 1),
                        Wait32(y_addr, GREATER_EQUAL, 1),
                        Dispatch(2),
                    ],
                );
            });
            let t2 = scope.spawn(|| {
                assert_eq!(wait_until_nonzero(&x), 1);
                rig.signal(queue, fence, round);
            });
            assert!(t1.join().is_ok());
            assert!(t2.join().is_ok());
        });

        assert_eq!(rig.fence_value(fence), round - 1);
        let d2_count = rig
            .submitted_dispatches()
            .into_iter()
            .filter(|&group| group == 2)
            .count();
        assert_eq!(d2_count, usize::try_from(round - 1).unwrap_or(0));

        y.store(1, Ordering::Release);
        ok_slot(&rig.module, fence, 9, &[round, 0]);
        assert_eq!(rig.fence_value(fence), round);
    }

    let d2_count = rig
        .submitted_dispatches()
        .into_iter()
        .filter(|&group| group == 2)
        .count();
    assert_eq!(d2_count, 200);
    rig.module.shutdown();
}

#[test]
fn multi_segment_batch_never_overtaken_by_execute_across_200_rounds() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let x = AtomicU32::new(0);
    let y = AtomicU32::new(0);
    let x_addr = ptr_u64(&raw const x);
    let y_addr = ptr_u64(&raw const y);
    let queue = rig.queue(0);
    let fence = rig.fence();

    for round in 1u64..=200 {
        x.store(0, Ordering::Release);
        y.store(0, Ordering::Release);
        thread::scope(|scope| {
            let t1 = scope.spawn(|| {
                rig.execute(
                    queue,
                    true,
                    &[
                        Dispatch(1),
                        Write32(x_addr, 1),
                        Wait32(y_addr, GREATER_EQUAL, 1),
                        Dispatch(2),
                    ],
                );
            });
            let t2 = scope.spawn(|| {
                assert_eq!(wait_until_nonzero(&x), 1);
                rig.execute(queue, true, &[Dispatch(3)]);
            });
            assert!(t1.join().is_ok());
            assert!(t2.join().is_ok());
        });

        let expected_done = usize::try_from(round - 1).unwrap_or(0);
        let dispatches = rig.submitted_dispatches();
        assert_eq!(
            dispatches.iter().filter(|&&group| group == 2).count(),
            expected_done
        );
        assert_eq!(
            dispatches.iter().filter(|&&group| group == 3).count(),
            expected_done
        );

        y.store(1, Ordering::Release);
        rig.signal(queue, fence, round);
        ok_slot(&rig.module, fence, 9, &[round, 0]);
    }

    let expected: Vec<u32> = (0..200).flat_map(|_| [1, 2, 3]).collect();
    assert_eq!(rig.submitted_dispatches(), expected);
    rig.module.shutdown();
}

#[test]
fn begin_landing_prevents_mid_batch_cpu_reset_false_release_across_50_rounds() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    rig.mock
        .set_role_completed_point(QueueRole::Compute, u64::MAX);
    let x = AtomicU32::new(0);
    let others: Vec<AtomicU32> = (0..2000).map(|_| AtomicU32::new(0)).collect();
    let x_addr = ptr_u64(&raw const x);
    let q1 = rig.queue(0);
    let q2 = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let f_landed = rig.fence();

    for round in 1u64..=50 {
        x.store(0, Ordering::Release);
        let mut ops = Vec::with_capacity(2002);
        ops.push(Dispatch(10));
        ops.push(Write32(x_addr, 1));
        for other in &others {
            ops.push(Write32(ptr_u64(&raw const *other), round));
        }
        rig.execute(q1, true, &ops);
        rig.signal(q1, f_landed, round);

        let (started_tx, started_rx) = reply_channel();
        thread::scope(|scope| {
            let cpu = scope.spawn(|| {
                started_tx.send(());
                assert_eq!(wait_until_nonzero(&x), 1);
                x.store(0, Ordering::Release);
                rig.execute(q2, true, &[Wait32(x_addr, GREATER_EQUAL, 1), Dispatch(1)]);
            });
            assert_eq!(started_rx.recv(), Ok(()));
            rig.mock
                .set_role_completed_point(QueueRole::Graphics, round * 2 - 1);
            assert!(cpu.join().is_ok());
        });
        ok_slot(&rig.module, f_landed, 9, &[round, 0]);

        assert_eq!(x.load(Ordering::Acquire), 0);
        let released = rig
            .submitted_dispatches()
            .into_iter()
            .filter(|&group| group == 1)
            .count();
        assert_eq!(released, usize::try_from(round - 1).unwrap_or(0));

        x.store(1, Ordering::Release);
        rig.drain_fence(q2);
    }

    assert_eq!(
        rig.submitted_dispatches()
            .into_iter()
            .filter(|&group| group == 1)
            .count(),
        50
    );
    rig.mock.set_completed_point(u64::MAX);
    rig.module.shutdown();
}

#[test]
fn releasing_queue_waits_for_inflight_copy_memory_to_unblock_pending_ops() {
    let rig = MemoryWaitRig::with_unfinished_gpu();
    let dst_mem = guest_buf_filled(4096, 0x00);
    let src_mem = guest_buf_filled(4096, 0x01);
    let _dst_res = placed_buffer(&rig, dst_mem.addr(), 4096);
    let queue = rig.queue(0);
    let probe = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let fence = rig.fence();
    let probe_fence = rig.fence();

    let copy_list = rig.open_list();
    ok_slot(
        &rig.module,
        copy_list,
        62,
        &[dst_mem.addr(), src_mem.addr(), 64, 0],
    );
    execute_recorded_list(&rig, queue, copy_list, true);
    rig.execute(
        queue,
        true,
        &[Wait32(dst_mem.addr(), GREATER_EQUAL, 1), Dispatch(7)],
    );
    rig.signal(queue, fence, 1);
    assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

    let (started_tx, started_rx) = reply_channel();
    thread::scope(|scope| {
        let releaser = scope.spawn(|| {
            started_tx.send(());
            rig.module.release_com(queue.iface_id, queue.handle);
        });
        assert_eq!(started_rx.recv(), Ok(()));
        rig.signal(probe, probe_fence, 1);
        assert!(!releaser.is_finished());
        assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

        rig.mock.set_completed_point(u64::MAX);
        assert!(releaser.join().is_ok());
    });

    assert_eq!(dst_mem.read_at(0, 4), Some(vec![1, 1, 1, 1]));
    assert_eq!(rig.submitted_dispatches(), vec![7]);
    assert_eq!(rig.fence_value(fence), 1);
    rig.module.shutdown();
}

#[test]
fn releasing_queue_waits_for_other_lanes_running_signal_to_unblock_wait() {
    let rig = MemoryWaitRig::with_instant_gpu();
    let marker = AtomicU32::new(1);
    let addr = ptr_u64(&raw const marker);
    let q1 = rig.queue(0);
    let q2 = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let probe = rig.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let fence = rig.fence();
    let probe_fence = rig.fence();
    let gate = rig.resolver.hold_compute_compiles();

    thread::scope(|scope| {
        let runner = scope.spawn(|| {
            rig.execute(q1, true, &[Wait32(addr, GREATER_EQUAL, 1), Dispatch(1)]);
        });
        gate.wait_for_compile();

        rig.signal(q1, fence, 1);
        rig.wait(q2, fence, 1);
        rig.execute(q2, true, &[Dispatch(2)]);

        let (started_tx, started_rx) = reply_channel();
        let releaser = scope.spawn(|| {
            started_tx.send(());
            rig.module.release_com(q2.iface_id, q2.handle);
        });
        assert_eq!(started_rx.recv(), Ok(()));
        rig.signal(probe, probe_fence, 1);
        assert!(!releaser.is_finished());
        assert_eq!(rig.submitted_dispatches(), Vec::<u32>::new());

        gate.open();
        assert!(runner.join().is_ok());
        assert!(releaser.join().is_ok());
    });

    assert_eq!(rig.submitted_dispatches(), vec![1, 2]);
    assert_eq!(rig.fence_value(fence), 1);
    rig.module.shutdown();
}
