// SPDX-License-Identifier: MIT

use std::panic;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

use crate::sync::lock_unpoisoned;
use crate::{
    AskError, HeadroomGate, OnceInit, PoolClosedError, PoolMetrics, Priority, PriorityPool,
    PriorityPoolHandle, SpawnError, default_parallelism, fork_join, fork_join_all,
    fork_join_indexed,
};

use super::{Signal, TestBarrier, TestError, join_thread, non_zero};

struct ToggleGate {
    allow_background: Arc<AtomicBool>,
}

impl HeadroomGate for ToggleGate {
    fn permit(&self, priority: Priority, _: PoolMetrics) -> bool {
        match priority {
            Priority::Background => self.allow_background.load(Ordering::Acquire),
            Priority::Critical | Priority::High | Priority::Normal => true,
        }
    }
}

struct ReentrantPanickingGate {
    handle_slot: Arc<OnceLock<PriorityPoolHandle>>,
    panic_background: Arc<AtomicBool>,
    allow_background: Arc<AtomicBool>,
    saw_panic: Arc<Signal>,
}

impl HeadroomGate for ReentrantPanickingGate {
    fn permit(&self, priority: Priority, _: PoolMetrics) -> bool {
        if let Some(handle) = self.handle_slot.get() {
            let observed = handle.metrics();
            assert_eq!(observed.worker_count, 2);
        }
        match priority {
            Priority::Background => {
                if self.panic_background.load(Ordering::Acquire) {
                    self.saw_panic.notify();
                    panic!("simulated gate panic");
                }
                self.allow_background.load(Ordering::Acquire)
            }
            Priority::Critical | Priority::High | Priority::Normal => true,
        }
    }
}

#[test]
fn fork_join_and_fork_join_all_preserve_order_and_propagate_panics() -> Result<(), TestError> {
    let (left, right) = fork_join(|| 20 + 22, || String::from("ok"))?;
    assert_eq!(left, 42);
    assert_eq!(right, "ok");

    let empty: Vec<u64> = fork_join_all(Vec::new(), non_zero(4), |x: u64| x * 2)?;
    assert_eq!(empty, Vec::<u64>::new());

    let single = fork_join_all(vec![7_u64], non_zero(4), |x| x * 3)?;
    assert_eq!(single, vec![21]);

    let items: Vec<u64> = (0..128).collect();
    let doubled = fork_join_all(items, default_parallelism(), |x| x * 2 + 1)?;
    let expected: Vec<u64> = (0..128).map(|x| x * 2 + 1).collect();
    assert_eq!(doubled, expected);

    let panicked = panic::catch_unwind(|| {
        let pair = fork_join(|| -> u64 { panic!("left panic") }, || 1_u64);
        assert!(pair.is_ok());
    });
    assert!(panicked.is_err());
    Ok(())
}

#[test]
fn fork_join_and_fork_join_indexed_execute_every_item_strictly_once() -> Result<(), TestError> {
    let left_hits = AtomicUsize::new(0);
    let right_hits = AtomicUsize::new(0);
    let (left_val, right_val) = fork_join(
        || left_hits.fetch_add(1, Ordering::AcqRel) + 10,
        || right_hits.fetch_add(1, Ordering::AcqRel) + 20,
    )?;
    assert_eq!((left_val, right_val), (10, 20));
    assert_eq!(left_hits.load(Ordering::Acquire), 1);
    assert_eq!(right_hits.load(Ordering::Acquire), 1);

    let empty: Vec<usize> = fork_join_indexed(0, non_zero(4), |idx| idx)?;
    assert_eq!(empty, Vec::<usize>::new());

    let single = fork_join_indexed(1, non_zero(4), |idx| idx + 7)?;
    assert_eq!(single, vec![7]);

    for (count, workers) in [(1, 1), (16, 1), (3, 8), (128, 4), (97, 7)] {
        let hits: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
        let results = fork_join_indexed(count, non_zero(workers), |idx| {
            let prev = hits[idx].fetch_add(1, Ordering::AcqRel);
            assert_eq!(prev, 0);
            idx * 3 + 1
        })?;
        let expected: Vec<usize> = (0..count).map(|idx| idx * 3 + 1).collect();
        assert_eq!(results, expected);
        for hit in &hits {
            assert_eq!(hit.load(Ordering::Acquire), 1);
        }
    }

    let indexed_panic = panic::catch_unwind(|| {
        let res = fork_join_indexed(8, non_zero(4), |idx| {
            assert_ne!(idx, 5, "indexed panic");
            idx
        });
        assert!(res.is_ok());
    });
    assert!(indexed_panic.is_err());
    Ok(())
}

#[test]
fn priority_pool_uses_dynamic_parallelism_and_strict_dispatch_order() -> Result<(), TestError> {
    assert!(matches!(
        PriorityPool::with_workers("bad\0pool", non_zero(1)),
        Err(SpawnError::InvalidName)
    ));

    let default_pool = PriorityPool::new("dyn-pool")?;
    assert_eq!(default_pool.worker_count(), default_parallelism().get());
    drop(default_pool);

    assert!(Priority::Critical > Priority::High);
    assert!(Priority::High > Priority::Normal);
    assert!(Priority::Normal > Priority::Background);

    let pool = PriorityPool::with_workers("strict-order", non_zero(1))?;

    let entered = Arc::new(TestBarrier::new(2));
    let release = Arc::new(TestBarrier::new(2));
    let entered_ref = Arc::clone(&entered);
    let release_ref = Arc::clone(&release);

    pool.submit(Priority::Critical, move || {
        entered_ref.wait();
        release_ref.wait();
    })?;
    entered.wait();

    let order: Arc<Mutex<Vec<Priority>>> = Arc::new(Mutex::new(Vec::new()));
    let mut replies = Vec::new();
    for priority in [
        Priority::Background,
        Priority::Normal,
        Priority::High,
        Priority::Critical,
    ] {
        let order_ref = Arc::clone(&order);
        let rx = pool.submit_with_reply(priority, move || {
            lock_unpoisoned(&order_ref).push(priority);
            priority
        })?;
        replies.push(rx);
    }

    release.wait();

    for rx in replies {
        assert!(rx.recv().is_ok());
    }

    let observed = lock_unpoisoned(&order).clone();
    assert_eq!(
        observed,
        vec![
            Priority::Critical,
            Priority::High,
            Priority::Normal,
            Priority::Background,
        ]
    );
    Ok(())
}

#[test]
fn priority_pool_reserves_capacity_for_urgent_lanes_and_respects_gate() -> Result<(), TestError> {
    let allow_background = Arc::new(AtomicBool::new(false));
    let pool = PriorityPool::with_gate(
        "headroom-pool",
        non_zero(2),
        ToggleGate {
            allow_background: Arc::clone(&allow_background),
        },
    )?;

    let bg_ran = Arc::new(AtomicBool::new(false));
    let bg_ran_ref = Arc::clone(&bg_ran);
    let bg_reply = pool.submit_with_reply(Priority::Background, move || {
        bg_ran_ref.store(true, Ordering::Release);
        77_u64
    })?;

    let crit_reply = pool.submit_with_reply(Priority::Critical, || 99_u64)?;
    assert_eq!(crit_reply.recv()?, 99);
    assert!(!bg_ran.load(Ordering::Acquire));

    let metrics = pool.metrics();
    assert_eq!(metrics.queued_for(Priority::Background), 1);

    allow_background.store(true, Ordering::Release);
    pool.notify_headroom_changed();
    assert_eq!(bg_reply.recv()?, 77);
    assert!(bg_ran.load(Ordering::Acquire));

    let bg_entered = Arc::new(TestBarrier::new(2));
    let bg_release = Arc::new(TestBarrier::new(2));
    let bg_entered_ref = Arc::clone(&bg_entered);
    let bg_release_ref = Arc::clone(&bg_release);
    pool.submit(Priority::Background, move || {
        bg_entered_ref.wait();
        bg_release_ref.wait();
    })?;
    bg_entered.wait();

    let second_bg_started = Arc::new(AtomicBool::new(false));
    let second_bg_started_ref = Arc::clone(&second_bg_started);
    let second_bg_reply = pool.submit_with_reply(Priority::Background, move || {
        second_bg_started_ref.store(true, Ordering::Release);
        2_u64
    })?;

    let urgent_reply = pool.submit_with_reply(Priority::Critical, || 1_u64)?;
    assert_eq!(urgent_reply.recv()?, 1);

    let high_reply = pool.submit_with_reply(Priority::High, || 4_u64)?;
    assert_eq!(high_reply.recv()?, 4);

    assert!(!second_bg_started.load(Ordering::Acquire));
    let mid_metrics = pool.metrics();
    assert_eq!(mid_metrics.queued_for(Priority::Background), 1);

    let uncontended_normal_reply = pool.submit_with_reply(Priority::Normal, || 3_u64)?;
    assert_eq!(uncontended_normal_reply.recv()?, 3);
    assert!(!second_bg_started.load(Ordering::Acquire));

    bg_release.wait();
    assert_eq!(second_bg_reply.recv()?, 2);
    assert!(second_bg_started.load(Ordering::Acquire));

    let high_entered = Arc::new(TestBarrier::new(2));
    let high_release = Arc::new(TestBarrier::new(2));
    let high_entered_ref = Arc::clone(&high_entered);
    let high_release_ref = Arc::clone(&high_release);
    pool.submit(Priority::High, move || {
        high_entered_ref.wait();
        high_release_ref.wait();
    })?;
    high_entered.wait();

    let contended_normal_started = Arc::new(AtomicBool::new(false));
    let contended_normal_ref = Arc::clone(&contended_normal_started);
    let contended_normal_reply = pool.submit_with_reply(Priority::Normal, move || {
        contended_normal_ref.store(true, Ordering::Release);
        5_u64
    })?;

    let urgent_during_high = pool.submit_with_reply(Priority::Critical, || 6_u64)?;
    assert_eq!(urgent_during_high.recv()?, 6);
    assert!(!contended_normal_started.load(Ordering::Acquire));
    assert_eq!(pool.metrics().queued_for(Priority::Normal), 1);

    high_release.wait();
    assert_eq!(contended_normal_reply.recv()?, 5);
    assert!(contended_normal_started.load(Ordering::Acquire));

    let handle = pool.handle();
    assert_eq!(handle.worker_count(), 2);
    drop(pool);
    assert_eq!(
        handle.submit(Priority::Critical, || {}),
        Err(PoolClosedError)
    );
    Ok(())
}

#[test]
fn priority_pool_shutdown_and_drop_fail_queued_reply_waiters() -> Result<(), TestError> {
    let allow_background = Arc::new(AtomicBool::new(false));
    let shutdown_pool = PriorityPool::with_gate(
        "shutdown-drain-pool",
        non_zero(1),
        ToggleGate {
            allow_background: Arc::clone(&allow_background),
        },
    )?;

    let pending_rx = shutdown_pool.submit_with_reply(Priority::Background, || 123_u64)?;
    shutdown_pool.shutdown();
    assert_eq!(pending_rx.recv(), Err(AskError::ActorStopped));
    drop(shutdown_pool);

    let drop_only_pool = PriorityPool::with_gate(
        "drop-only-pool",
        non_zero(1),
        ToggleGate {
            allow_background: Arc::clone(&allow_background),
        },
    )?;
    let drop_rx = drop_only_pool.submit_with_reply(Priority::Background, || 456_u64)?;
    drop(drop_only_pool);
    assert_eq!(drop_rx.recv(), Err(AskError::ActorStopped));
    Ok(())
}

#[test]
fn priority_pool_survives_panicking_jobs_and_panicking_reentrant_gate() -> Result<(), TestError> {
    let pool = PriorityPool::with_workers("panic-survive", non_zero(1))?;
    let panicked_rx = pool.submit_with_reply(Priority::Critical, || -> u64 {
        panic!("simulated pool job panic");
    })?;
    assert_eq!(panicked_rx.recv(), Err(AskError::ActorStopped));

    let after_rx = pool.submit_with_reply(Priority::Critical, || 42_u64)?;
    assert_eq!(after_rx.recv()?, 42);
    let metrics = pool.metrics();
    assert_eq!(metrics.panicked_jobs, 1);
    assert_eq!(metrics.panicked_workers, 0);
    drop(pool);

    let handle_slot = Arc::new(OnceLock::new());
    let panic_background = Arc::new(AtomicBool::new(true));
    let allow_background = Arc::new(AtomicBool::new(false));
    let saw_panic = Arc::new(Signal::new());
    let gated_pool = PriorityPool::with_gate(
        "gate-panic-pool",
        non_zero(2),
        ReentrantPanickingGate {
            handle_slot: Arc::clone(&handle_slot),
            panic_background: Arc::clone(&panic_background),
            allow_background: Arc::clone(&allow_background),
            saw_panic: Arc::clone(&saw_panic),
        },
    )?;
    assert!(handle_slot.set(gated_pool.handle()).is_ok());

    let bg_rx = gated_pool.submit_with_reply(Priority::Background, || 88_u64)?;
    saw_panic.wait();
    let crit_rx = gated_pool.submit_with_reply(Priority::Critical, || 11_u64)?;
    assert_eq!(crit_rx.recv()?, 11);

    panic_background.store(false, Ordering::Release);
    allow_background.store(true, Ordering::Release);
    gated_pool.notify_headroom_changed();
    assert_eq!(bg_rx.recv()?, 88);
    let gated_metrics = gated_pool.metrics();
    assert!(gated_metrics.panicked_gates >= 1);
    assert_eq!(gated_metrics.panicked_workers, 0);
    Ok(())
}

#[test]
fn priority_pool_drain_and_shutdown_completes_all_queued_jobs() -> Result<(), TestError> {
    let pool = PriorityPool::with_workers("drain-shutdown-pool", non_zero(1))?;
    let entered = Arc::new(TestBarrier::new(2));
    let release = Arc::new(TestBarrier::new(2));
    let completed = Arc::new(AtomicUsize::new(0));

    let entered_ref = Arc::clone(&entered);
    let release_ref = Arc::clone(&release);
    pool.submit(Priority::High, move || {
        entered_ref.wait();
        release_ref.wait();
    })?;
    entered.wait();

    let total_queued = 32_usize;
    for _ in 0..total_queued {
        let completed_ref = Arc::clone(&completed);
        pool.submit(Priority::High, move || {
            assert!(completed_ref.fetch_add(1, Ordering::AcqRel) < total_queued);
        })?;
    }

    let handle = pool.handle();
    let drainer = thread::spawn(move || {
        pool.drain_and_shutdown();
    });
    release.wait();
    join_thread(drainer, "drain_and_shutdown")?;

    assert_eq!(completed.load(Ordering::Acquire), total_queued);
    assert_eq!(handle.submit(Priority::High, || {}), Err(PoolClosedError));
    Ok(())
}

#[test]
fn once_init_initializes_strictly_once_under_concurrency() -> Result<(), TestError> {
    let cell: Arc<OnceInit<usize>> = Arc::new(OnceInit::new());
    assert_eq!(cell.get(), None);
    let init_calls = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(TestBarrier::new(4));

    let mut threads = Vec::new();
    for _ in 0..4 {
        let cell_ref = Arc::clone(&cell);
        let calls_ref = Arc::clone(&init_calls);
        let barrier_ref = Arc::clone(&barrier);
        threads.push(thread::spawn(move || {
            barrier_ref.wait();
            *cell_ref.get_or_init(|| calls_ref.fetch_add(1, Ordering::AcqRel) + 100)
        }));
    }

    for thread_handle in threads {
        assert_eq!(join_thread(thread_handle, "once_init")?, 100);
    }
    assert_eq!(init_calls.load(Ordering::Acquire), 1);
    assert_eq!(cell.get(), Some(&100));
    Ok(())
}
