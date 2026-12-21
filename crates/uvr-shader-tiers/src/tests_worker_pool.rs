// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use uvr_actor::{ConsistentCell, ReplySender, reply_channel};
use uvr_gfx_core::{ContentDigest, GraphicsDevice};

use crate::cache_types::PipelineCacheKind;
use crate::tests_mock::MockDevice;
use crate::worker::{
    CompileJob, CompileKey, CompilePriority, CompileWorkerPool, HeadroomRegime, PsoWarmKind,
};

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
    key: CompileKey,
    priority: CompilePriority,
    secondary_rank: u64,
    counts_as_prewarm_pipeline: bool,
    work: impl FnOnce() + Send + 'static,
) -> CompileJob {
    CompileJob {
        key,
        priority,
        secondary_rank,
        tertiary_rank: 0,
        tier2_key: None,
        counts_as_prewarm_pipeline,
        pso_warm_permit: None,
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
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(tag)),
            CompilePriority::ObservedPrewarm,
            0,
            false,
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
        pool.enqueue(task_job(
            CompileKey::Pipeline(kind, digest(tag)),
            priority,
            rank,
            true,
            move || {
                if let Some(c) = counter {
                    assert!(c.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                }
                log.modify(|cur| {
                    let mut next = cur.clone();
                    next.push((kind, tag));
                    (next, ())
                });
            },
        )),
        Ok(())
    );
}

#[test]
fn priority_ordering_dispatches_all_three_lanes_in_strict_order() {
    let pool = spawn_pool(1);
    let release_tx = hold_single_worker(&pool, 0);
    let order = ConsistentCell::new(Vec::<CompilePriority>::new());
    let lanes_reverse = [
        (4u8, CompilePriority::SpeculativeGraphicsStageWarm),
        (1u8, CompilePriority::Tier2Optimize),
        (2u8, CompilePriority::PsoRegistrationWarm),
        (3u8, CompilePriority::ObservedPrewarm),
    ];
    let mut batch = Vec::new();
    for (tag, priority) in lanes_reverse {
        let log = order.clone();
        batch.push(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(tag)),
            priority,
            0,
            priority == CompilePriority::ObservedPrewarm,
            move || {
                log.modify(|cur| {
                    let mut next = cur.clone();
                    next.push(priority);
                    (next, ())
                });
            },
        ));
    }
    assert_eq!(pool.enqueue_batch(batch), Ok(()));
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    release_tx.send(());
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(
        *order.read(),
        vec![
            CompilePriority::ObservedPrewarm,
            CompilePriority::PsoRegistrationWarm,
            CompilePriority::Tier2Optimize,
            CompilePriority::SpeculativeGraphicsStageWarm,
        ]
    );
    assert_eq!(pool.prewarm_queued_count(), 1);
}

#[test]
fn priority_promotion_canonical_key_dedup_and_cancel_key() {
    let pool = spawn_pool(1);
    let release_tx = hold_single_worker(&pool, 10);

    let order = ConsistentCell::new(Vec::<(PipelineCacheKind, u8)>::new());
    let gfx_a_runs = Arc::new(AtomicUsize::new(0));
    let cancelled_runs = Arc::new(AtomicUsize::new(0));
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Graphics,
        21,
        CompilePriority::Tier2Optimize,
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
        CompilePriority::ObservedPrewarm,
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
    enqueue_tag_recorder(
        &pool,
        PipelineCacheKind::Compute,
        23,
        CompilePriority::ObservedPrewarm,
        20,
        &order,
        Some(&cancelled_runs),
    );
    assert_eq!(
        pool.cancel_key(CompileKey::Pipeline(PipelineCacheKind::Compute, digest(23))),
        Ok(())
    );

    release_tx.send(());
    assert!(pool.flush_and_drain().is_ok());

    assert_eq!(gfx_a_runs.load(Ordering::SeqCst), 1);
    assert_eq!(cancelled_runs.load(Ordering::SeqCst), 0);
    assert_eq!(pool.prewarm_queued_count(), 4);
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
    let caller_nice = rustix::process::getpriority_process(Some(rustix::thread::gettid())).ok();

    let (boot_tx, boot_rx) = reply_channel();
    let tier2_ran = Arc::new(AtomicUsize::new(0));
    let tier2_flag = Arc::clone(&tier2_ran);
    let spec_ran = Arc::new(AtomicUsize::new(0));
    let spec_flag = Arc::clone(&spec_ran);
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(30)),
            CompilePriority::Tier2Optimize,
            1,
            false,
            move || {
                assert!(tier2_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::PsoStages(digest(29)),
            CompilePriority::SpeculativeGraphicsStageWarm,
            1,
            false,
            move || {
                assert!(spec_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Compute, digest(31)),
            CompilePriority::ObservedPrewarm,
            1,
            true,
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
    assert_eq!(spec_ran.load(Ordering::SeqCst), 0);

    assert!(pool.set_regime_and_drain(HeadroomRegime::Tight).is_ok());
    let tight_prewarm_ran = Arc::new(AtomicUsize::new(0));
    let tight_flag = Arc::clone(&tight_prewarm_ran);
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Compute, digest(32)),
            CompilePriority::ObservedPrewarm,
            1,
            true,
            move || {
                assert!(tight_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            },
        )),
        Ok(())
    );
    assert!(pool.set_regime_and_drain(HeadroomRegime::Tight).is_ok());
    assert_eq!(tight_prewarm_ran.load(Ordering::SeqCst), 0);
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(tier2_ran.load(Ordering::SeqCst), 1);
    assert_eq!(spec_ran.load(Ordering::SeqCst), 1);
    assert_eq!(tight_prewarm_ran.load(Ordering::SeqCst), 1);
}

#[test]
fn atomic_pso_warm_cap_blocks_burst_and_releases_permits_on_completion() {
    let pool = spawn_pool(2);
    assert!(pool.set_regime_and_drain(HeadroomRegime::Tight).is_ok());

    let mut accepted = 0usize;
    let mut rejected = 0usize;
    let executed = Arc::new(AtomicUsize::new(0));
    for idx in 0u16..500 {
        let mut bytes = [0u8; 32];
        bytes[0..2].copy_from_slice(&idx.to_le_bytes());
        let done = Arc::clone(&executed);
        match pool.try_enqueue_pso_warm(PsoWarmKind::SpeculativeGraphicsStages, || {
            task_job(
                CompileKey::PsoStages(ContentDigest::from_bytes(bytes)),
                CompilePriority::SpeculativeGraphicsStageWarm,
                0,
                false,
                move || {
                    assert!(done.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                },
            )
        }) {
            Ok(true) => accepted += 1,
            Ok(false) => rejected += 1,
            Err(err) => panic!("try_enqueue_pso_warm failed: {err}"),
        }
    }
    assert_eq!(accepted, 2);
    assert_eq!(rejected, 498);

    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(executed.load(Ordering::SeqCst), 2);

    let after = pool.try_enqueue_pso_warm(PsoWarmKind::SpeculativeGraphicsStages, || {
        task_job(
            CompileKey::PsoStages(digest(0xEE)),
            CompilePriority::SpeculativeGraphicsStageWarm,
            0,
            false,
            || {},
        )
    });
    assert_eq!(after, Ok(true));
    assert!(pool.flush_and_drain().is_ok());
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
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(34)),
            CompilePriority::PsoRegistrationWarm,
            1,
            false,
            move || {
                w1_start_tx.send(());
                assert_eq!(go1_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(35)),
            CompilePriority::PsoRegistrationWarm,
            1,
            false,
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
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(40)),
            CompilePriority::ObservedPrewarm,
            1,
            true,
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
                        CompileKey::Pipeline(PipelineCacheKind::Compute, digest(tag)),
                        priority,
                        u64::from(item),
                        true,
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
