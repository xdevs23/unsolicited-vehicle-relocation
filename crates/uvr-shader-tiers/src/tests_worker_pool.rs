// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use uvr_actor::{ConsistentCell, ReplySender, reply_channel};
use uvr_gfx_core::{ContentDigest, GraphicsDevice};

use crate::cache_types::PipelineCacheKind;
use crate::tests_mock::MockDevice;
use crate::worker::{CompileJob, CompilePriority, CompileWorkerPool, HeadroomRegime};

fn digest(tag: u8) -> ContentDigest {
    ContentDigest::from_bytes([tag; 32])
}

fn non_zero(n: usize) -> NonZeroUsize {
    match NonZeroUsize::new(n) {
        Some(v) => v,
        None => panic!("expected non-zero worker count"),
    }
}

fn spawn_pool(workers: usize) -> CompileWorkerPool {
    let (device, _) = MockDevice::new(true);
    match CompileWorkerPool::spawn_with_workers(
        device as Arc<dyn GraphicsDevice>,
        non_zero(workers),
    ) {
        Ok(p) => p,
        Err(err) => panic!("spawn pool failed: {err}"),
    }
}

fn task_job(
    kind: PipelineCacheKind,
    tag: u8,
    priority: CompilePriority,
    secondary_rank: u64,
    work: impl FnOnce() + Send + 'static,
) -> CompileJob {
    CompileJob {
        key: (kind, digest(tag)),
        priority,
        secondary_rank,
        tertiary_rank: 0,
        tier2_key: None,
        work: Box::new(move || {
            work();
            None
        }),
    }
}

fn hold_single_worker(pool: &CompileWorkerPool, tag: u8) -> ReplySender<()> {
    let (started_tx, started_rx) = reply_channel();
    let (release_tx, release_rx) = reply_channel();
    assert_eq!(
        pool.enqueue(task_job(
            PipelineCacheKind::Graphics,
            tag,
            CompilePriority::UrgentAsyncDraw,
            0,
            move || {
                started_tx.send(());
                assert_eq!(release_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert_eq!(started_rx.recv(), Ok(()));
    release_tx
}

fn enqueue_tag_recorder(
    pool: &CompileWorkerPool,
    kind: PipelineCacheKind,
    tag: u8,
    priority: CompilePriority,
    rank: u64,
    order: &ConsistentCell<Vec<(PipelineCacheKind, u8)>>,
    runs: Option<&Arc<AtomicUsize>>,
) {
    let log = order.clone();
    let counter = runs.map(Arc::clone);
    assert_eq!(
        pool.enqueue(task_job(kind, tag, priority, rank, move || {
            if let Some(c) = counter {
                assert!(c.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            }
            log.modify(|cur| {
                let mut next = cur.clone();
                next.push((kind, tag));
                (next, ())
            });
        })),
        Ok(())
    );
}

#[test]
fn priority_ordering_dispatches_all_five_lanes_in_strict_order() {
    let pool = spawn_pool(1);
    let release_tx = hold_single_worker(&pool, 0);
    let order = ConsistentCell::new(Vec::<CompilePriority>::new());
    let lanes_reverse = [
        (1u8, CompilePriority::HotSpecialize),
        (2u8, CompilePriority::Tier2Optimize),
        (3u8, CompilePriority::PsoRegistrationWarm),
        (4u8, CompilePriority::ObservedPrewarm),
        (5u8, CompilePriority::UrgentAsyncDraw),
    ];
    for (tag, priority) in lanes_reverse {
        let log = order.clone();
        assert_eq!(
            pool.enqueue(task_job(
                PipelineCacheKind::Graphics,
                tag,
                priority,
                0,
                move || {
                    log.modify(|cur| {
                        let mut next = cur.clone();
                        next.push(priority);
                        (next, ())
                    });
                },
            )),
            Ok(())
        );
    }
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    release_tx.send(());
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(
        *order.read(),
        vec![
            CompilePriority::UrgentAsyncDraw,
            CompilePriority::ObservedPrewarm,
            CompilePriority::PsoRegistrationWarm,
            CompilePriority::Tier2Optimize,
            CompilePriority::HotSpecialize,
        ]
    );
}

#[test]
fn priority_promotion_and_canonical_key_deduplication() {
    let pool = spawn_pool(1);
    let release_tx = hold_single_worker(&pool, 10);

    let order = ConsistentCell::new(Vec::<(PipelineCacheKind, u8)>::new());
    let gfx_a_runs = Arc::new(AtomicUsize::new(0));
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Graphics,
        21,
        CompilePriority::HotSpecialize,
        1,
        &order,
        Some(&gfx_a_runs),
    );
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Graphics,
        22,
        CompilePriority::ObservedPrewarm,
        5,
        &order,
        None,
    );
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Graphics,
        21,
        CompilePriority::UrgentAsyncDraw,
        10,
        &order,
        Some(&gfx_a_runs),
    );
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Compute,
        21,
        CompilePriority::PsoRegistrationWarm,
        1,
        &order,
        None,
    );

    release_tx.send(());
    assert!(pool.flush_and_drain().is_ok());

    assert_eq!(gfx_a_runs.load(Ordering::SeqCst), 1);
    assert_eq!(
        *order.read(),
        vec![
            (PipelineCacheKind::Graphics, 21),
            (PipelineCacheKind::Graphics, 22),
            (PipelineCacheKind::Compute, 21),
        ]
    );
}

#[test]
fn boot_and_tight_regimes_gate_lanes_and_lower_worker_priority() {
    let pool = spawn_pool(2);
    assert_eq!(pool.worker_count(), 2);
    let caller_nice = rustix::process::getpriority_process(Some(rustix::thread::gettid())).ok();

    let (boot_tx, boot_rx) = reply_channel();
    let tier2_ran = Arc::new(AtomicUsize::new(0));
    let tier2_flag = Arc::clone(&tier2_ran);
    assert_eq!(
        pool.enqueue(task_job(
            PipelineCacheKind::Graphics,
            30,
            CompilePriority::Tier2Optimize,
            1,
            move || {
                assert!(tier2_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool.enqueue(task_job(
            PipelineCacheKind::Compute,
            31,
            CompilePriority::ObservedPrewarm,
            1,
            move || {
                let worker_nice =
                    rustix::process::getpriority_process(Some(rustix::thread::gettid())).ok();
                boot_tx.send(worker_nice);
            },
        )),
        Ok(())
    );
    let worker_nice = match boot_rx.recv() {
        Ok(n) => n,
        Err(err) => panic!("boot prewarm did not execute: {err}"),
    };
    if caller_nice.is_some_and(|n| n < 19) {
        assert_eq!(worker_nice, Some(19));
    }
    assert_eq!(tier2_ran.load(Ordering::SeqCst), 0);

    assert!(pool.set_regime_and_drain(HeadroomRegime::Tight).is_ok());
    let tight_prewarm_ran = Arc::new(AtomicUsize::new(0));
    let tight_flag = Arc::clone(&tight_prewarm_ran);
    assert_eq!(
        pool.enqueue(task_job(
            PipelineCacheKind::Compute,
            32,
            CompilePriority::ObservedPrewarm,
            1,
            move || {
                assert!(tight_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            },
        )),
        Ok(())
    );
    let (urgent_tx, urgent_rx) = reply_channel();
    assert_eq!(
        pool.enqueue(task_job(
            PipelineCacheKind::Graphics,
            33,
            CompilePriority::UrgentAsyncDraw,
            1,
            move || urgent_tx.send(()),
        )),
        Ok(())
    );
    assert_eq!(urgent_rx.recv(), Ok(()));
    assert_eq!(tight_prewarm_ran.load(Ordering::SeqCst), 0);
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(tier2_ran.load(Ordering::SeqCst), 1);
    assert_eq!(tight_prewarm_ran.load(Ordering::SeqCst), 1);
}

#[test]
fn open_regime_runs_multiple_workers_concurrently() {
    let pool = spawn_pool(2);
    assert!(pool.set_regime_and_drain(HeadroomRegime::Tight).is_ok());
    let (w1_start_tx, w1_start_rx) = reply_channel();
    let (w2_start_tx, w2_start_rx) = reply_channel();
    let (go1_tx, go1_rx) = reply_channel();
    let (go2_tx, go2_rx) = reply_channel();
    assert_eq!(
        pool.enqueue(task_job(
            PipelineCacheKind::Graphics,
            34,
            CompilePriority::PsoRegistrationWarm,
            1,
            move || {
                w1_start_tx.send(());
                assert_eq!(go1_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool.enqueue(task_job(
            PipelineCacheKind::Graphics,
            35,
            CompilePriority::PsoRegistrationWarm,
            1,
            move || {
                w2_start_tx.send(());
                assert_eq!(go2_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 2 })
            .is_ok()
    );
    assert_eq!(w1_start_rx.recv(), Ok(()));
    assert_eq!(w2_start_rx.recv(), Ok(()));
    go1_tx.send(());
    go2_tx.send(());
    assert!(pool.flush_and_drain().is_ok());
}

#[test]
fn concurrent_enqueue_panic_cancel_and_shutdown_do_not_deadlock() {
    let pool = Arc::new(spawn_pool(2));
    let completed = Arc::new(AtomicUsize::new(0));
    assert_eq!(
        pool.enqueue(task_job(
            PipelineCacheKind::Graphics,
            40,
            CompilePriority::ObservedPrewarm,
            1,
            || {
                panic!("simulated worker task panic");
            },
        )),
        Ok(())
    );

    let mut threads = Vec::new();
    for worker_idx in 0u8..4 {
        let pool_ref = Arc::clone(&pool);
        let done = Arc::clone(&completed);
        threads.push(thread::spawn(move || {
            for item in 0u8..8 {
                let tag = 50u8
                    .saturating_add(worker_idx.saturating_mul(16))
                    .saturating_add(item);
                let c = Arc::clone(&done);
                let priority = if item % 2 == 0 {
                    CompilePriority::ObservedPrewarm
                } else {
                    CompilePriority::PsoRegistrationWarm
                };
                if pool_ref
                    .enqueue(task_job(
                        PipelineCacheKind::Compute,
                        tag,
                        priority,
                        u64::from(item),
                        move || {
                            assert!(c.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                        },
                    ))
                    .is_err()
                {
                    break;
                }
            }
        }));
    }
    for handle in threads {
        if let Err(err) = handle.join() {
            panic!("producer thread panicked: {err:?}");
        }
    }
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(completed.load(Ordering::SeqCst), 32);
    assert!(pool.cancel_pending_and_wait_in_flight().is_ok());
    assert!(pool.shutdown_and_join().is_empty());
}
